"""Hardware-free API tests. Run from Example/YOLOLocalTrain."""

from concurrent.futures import CancelledError, ThreadPoolExecutor
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import Mock, patch
import zipfile

from PIL import Image
from werkzeug.exceptions import Conflict

from .engine import Hardware, _segment
from .server import create_app
from .store import read, write


def picture(color, name="image.png"):
    file = io.BytesIO()
    Image.new("RGB", (34, 24), color).save(file, format="PNG")
    file.seek(0)
    return file, name


class SamWorkerTest(unittest.TestCase):
    @patch("studio.sam.Segmenter")
    def test_cancellation_keeps_model_alive(self, segmenter):
        pipe = Mock()
        pipe.recv.side_effect = [("a.png", None), ("b.png", None), None]
        segmenter.return_value.predict.side_effect = [CancelledError(), dict(cache="none")]
        _segment(pipe)
        segmenter.assert_called_once_with()
        first, second = [call.args[0] for call in pipe.send.call_args_list]
        self.assertTrue(first[0] and first[1]["cancelled"])
        self.assertTrue(second[0] and second[1]["model_reused"])
        self.assertEqual(second[1]["cache"], "none")

    @patch("studio.sam.Segmenter")
    def test_worker_initializes_once_across_images(self, segmenter):
        pipe = Mock()
        pipe.recv.side_effect = [("a.png", "pill"), ("b.png", "pill"), None]
        segmenter.return_value.predict.side_effect = [dict(items=[]), dict(items=[])]
        with patch("studio.engine.time.perf_counter", side_effect=[5.0, 7.5]):
            _segment(pipe)
        segmenter.assert_called_once_with()
        segmenter.return_value.close.assert_called_once_with()
        first, second = [call.args[0] for call in pipe.send.call_args_list]
        self.assertEqual(first, (True, dict(items=[], model_reused=False, model_init_ms=2500)))
        self.assertEqual(second, (True, dict(items=[], model_reused=True, model_init_ms=0)))


class SamSchedulingTest(unittest.TestCase):
    def setUp(self):
        self.hw = Hardware()
        self.hw._cancel = threading.Event()
        self.started, self.finish = threading.Event(), threading.Event()
        self.calls = []

        def send(args):
            self.calls.append(args)
            if len(self.calls) == 1:
                self.started.set()
                self.assertTrue(self.finish.wait(4))

        self.hw.process = Mock()
        self.hw.pipe = Mock()
        self.hw.pipe.send.side_effect = send
        self.hw.pipe.recv.return_value = (True, dict(cache="features"))
        self.addCleanup(setattr, self.hw, "process", None)
        self.pool = ThreadPoolExecutor(3)
        self.addCleanup(self.pool.shutdown)
        self.addCleanup(self.finish.set)

    def submit(self, seq, path="a.png", text=None, mode="balanced"):
        return self.pool.submit(
            self.hw.segment, path, text, None, .05, mode, view=("tab", seq)
        )

    def test_latest_only_and_out_of_order(self):
        first = self.submit(1)
        self.assertTrue(self.started.wait(2))
        middle = self.submit(2, "b.png")
        self.assertTrue(self.hw._cancel.wait(2))
        last = self.submit(4, "c.png")
        self.assertTrue(middle.result(2)["cancelled"])
        self.assertTrue(self.submit(3).result(2)["cancelled"])
        self.finish.set()
        self.assertTrue(first.result(2)["cancelled"])
        self.assertEqual(last.result(2)["cache"], "features")
        self.assertEqual([task[0] for task in self.calls], ["a.png", "c.png"])

    def test_early_click_waits_and_does_not_cancel_same_image(self):
        first = self.submit(1)
        self.assertTrue(self.started.wait(2))
        clicked = self.submit(2, text="pill")
        with self.hw._condition:
            self.assertTrue(self.hw._condition.wait_for(lambda: self.hw._pending is not None, 2))
        self.assertFalse(self.hw._cancel.is_set())
        self.finish.set()
        self.assertNotIn("cancelled", first.result(2))
        self.assertEqual(clicked.result(2)["cache"], "features")

    def test_change_mode_then_leave(self):
        first = self.submit(1)
        self.assertTrue(self.started.wait(2))
        other = self.submit(2, mode="fast")
        self.assertTrue(self.hw._cancel.wait(2))
        self.hw.cancel(("tab", 3))
        self.assertTrue(other.result(2)["cancelled"])
        self.finish.set()
        self.assertTrue(first.result(2)["cancelled"])
        self.assertEqual(len(self.calls), 1)

    def test_training_preempts_background_work(self):
        first = self.submit(1)
        self.assertTrue(self.started.wait(2))
        self.hw.cancel(("another-tab", 2))
        self.assertFalse(self.hw._cancel.is_set())
        self.hw.acquire("train")
        self.assertEqual(self.hw.busy, "train")
        self.assertTrue(self.hw._cancel.is_set())
        self.finish.set()
        self.assertTrue(first.result(2)["cancelled"])
        self.assertEqual(self.hw.busy, "train")
        with self.assertRaises(Conflict):
            self.submit(2).result(2)
        self.hw.release()
        self.assertIsNone(self.hw.busy)


class StudioTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.app = create_app(self.root, self.root)
        self.app.testing = True
        self.client = self.app.test_client()
        self.client.environ_base["HTTP_X_STUDIO"] = "1"
        self.pid = self.project("test")
        self.url = "/api/" + self.pid
        self.folder = self.root / self.pid
        (self.root / "yolo11n.pt").touch()
        self.train = dict(kind="train", model="yolo11n", freeze=11, epochs=2, batch=2, threads=1)

    def project(self, name):
        response = self.client.post("/api/projects", json=dict(name=name, classes=["pill"]))
        self.assertEqual(response.status_code, 201)
        return response.json["id"]

    def upload(self, *files, split="train"):
        return self.client.post(self.url + "/upload", data=dict(images=list(files), split=split))

    def assets(self):
        return self.client.get(self.url).json["assets"]

    @patch("studio.engine.Hardware.segment", return_value={"cache": "none"})
    def test_background_encode_api(self, segment):
        self.upload(picture("blue"))
        path = self.url + "/sam/" + next(iter(self.assets())) + "/encode"
        body = dict(client="a" * 32, seq=1, mode="fast")
        with patch.dict("os.environ", SAM3_CHECKPOINT=str(self.root / "yolo11n.pt")):
            for k, v in [("client", "bad"), ("seq", True), ("seq", 0), ("mode", "bad")]:
                self.assertEqual(self.client.post(path, json={**body, k: v}).status_code, 400)
            self.assertEqual(self.client.post(path, json=body).status_code, 200)
            self.assertEqual(segment.call_args.args[1:], (None, None, .05, "fast"))
            self.assertEqual(segment.call_args.kwargs["view"], ("a" * 32, 1))
            self.assertEqual(self.client.post("/api/sam/cancel", json=body).status_code, 200)
            self.assertEqual(self.client.post("/api/sam/cancel", json={}).status_code, 400)
        self.assertFalse(next(iter(self.assets().values()))["reviewed"])

    @patch("studio.engine.Hardware.segment", return_value={"items": []})
    def test_encoding_profiles(self, segment):
        self.upload(picture("pink"))
        path = self.url + "/sam/" + next(iter(self.assets()))
        with patch.dict("os.environ", SAM3_CHECKPOINT=str(self.root / "yolo11n.pt")):
            for mode in ("fast", "balanced", "quality"):
                self.assertEqual(
                    self.client.post(path, json=dict(text="pill", mode=mode)).status_code, 200
                )
                self.assertEqual(segment.call_args.args[-1], mode)
            for mode in ("preview", "../", 672, []):
                self.assertEqual(
                    self.client.post(path, json=dict(text="pill", mode=mode)).status_code, 400
                )
        self.assertEqual(segment.call_count, 3)

    @patch("studio.engine.Hardware.launch")
    def test_validation_snapshot_artifacts(self, launch):
        for split, color in [("train", "red"), ("val", "green")]:
            self.upload(picture(color), (io.BytesIO(b"0 .5 .5 .4 .4"), "image.txt"), split=split)
        jobs = self.url + "/jobs"
        job = self.client.post(jobs, json=self.train).json
        folder = self.folder / "jobs" / job["id"]
        url = jobs + "/" + job["id"]
        write(folder / "validation-plots.json", {"matrix": [[1]]})
        val = next((folder / "data/images/val").iterdir()).name
        train = next((folder / "data/images/train").iterdir()).name
        self.assertEqual(self.client.get(url + "/val/" + val).status_code, 400)
        self.assertEqual(self.client.get(url + "/validation-plots.json").status_code, 400)
        write(folder / "status.json", dict(job, stage="done"))
        self.assertTrue(self.client.get(jobs).json["jobs"][0]["has_plots"])
        with self.client.get(url + "/validation-plots.json") as response:
            self.assertEqual(response.json["matrix"], [[1]])
        with self.client.get(url + "/val/" + val) as response:
            self.assertEqual(response.mimetype, "image/png")
        for name in [train, "status.json", "model.pt", "a.png"]:
            self.assertEqual(self.client.get(url + "/val/" + name).status_code, 400)

    def test_labels_isolation_and_revision(self):
        self.assertEqual(
            self.upload(picture("red", "../../image.png"), picture("red")).json,
            dict(count=1, duplicates=1),
        )
        row = next(iter(self.assets().values()))
        self.assertEqual(row["name"], "image.png")
        key = row["id"]
        other = self.project("other")
        self.assertEqual(self.client.get(f"/api/{other}/images/{key}").status_code, 400)
        path = self.url + "/labels/" + key
        for box in [
            dict(cls=1, box=[0, 0, 1, 1]),
            dict(cls=0, box=[0.9, 0, 0.2, 0.1]),
            dict(cls=0, box=[0, 0, float("nan"), 1]),
        ]:
            self.assertEqual(self.client.post(path, json=dict(rev=0, boxes=[box])).status_code, 400)
        response = self.client.post(path, json=dict(rev=0, boxes=[]))
        self.assertTrue(response.json["reviewed"])
        self.assertEqual(self.client.post(path, json=dict(rev=0, boxes=[])).status_code, 400)
        self.assertEqual(
            self.client.post(self.url + "/assets", json=dict(ids=[key], action="val")).status_code,
            200,
        )
        self.assertEqual(self.assets()[key]["split"], "val")

    def test_upload_rollback(self):
        for bad in [
            (io.BytesIO(b"not an image"), "x.jpg"),
            (io.BytesIO(b"0 1 1 1 1"), "image.txt"),
        ]:
            self.assertEqual(self.upload(picture("red"), bad).status_code, 400)
            self.assertFalse(self.assets())
            self.assertFalse(list(self.folder.glob("*.png")))

    def test_yolo_zip(self):
        self.upload(picture("green"), (io.BytesIO(b"0 0.5 0.5 0.25 0.25"), "image.txt"))
        self.upload(picture("red"))
        response = self.client.get(self.url + "/dataset.zip")
        with response, zipfile.ZipFile(io.BytesIO(response.data)) as archive:
            self.assertEqual(json.loads(archive.read("data.yaml"))["names"], ["pill"])
            self.assertEqual(len(archive.namelist()), 4)
            lab = next(n for n in archive.namelist() if n.startswith("labels/train/"))
            self.assertEqual(
                archive.read(lab).split()[1:], [b"0.500000000"] * 2 + [b"0.250000000"] * 2
            )

    def test_start_checks(self):
        url = self.url + "/jobs"
        for args in [
            self.train,
            {**self.train, "freeze": 4},
            {**self.train, "model": "../../x"},
            dict(kind="extend", parent="../", epochs=2),
        ]:
            self.assertIn(self.client.post(url, json=args).status_code, (400, 404))
        self.assertFalse(list((self.folder / "jobs").iterdir()))
        self.assertEqual(
            self.client.post(url, json=self.train, headers={"X-Studio": ""}).status_code, 400
        )
        self.assertEqual(
            self.client.get("/api/projects", headers={"Host": "bad.example"}).status_code, 400
        )

    @patch("studio.engine.Hardware.launch")
    def test_image_size_choices(self, launch):
        config = self.client.get("/api/projects").json
        self.assertEqual(config["image_sizes"], [320, 416, 512, 640])
        self.assertEqual(config["default_imgsz"], 320)
        for split, color in [("train", "red"), ("val", "green")]:
            self.upload(picture(color), (io.BytesIO(b"0 .5 .5 .4 .4"), "image.txt"), split=split)
        url = self.url + "/jobs"
        for size in (0, 321, 641, 640.0, True, "640", None, [640, 640]):
            self.assertEqual(self.client.post(url, json=dict(self.train, imgsz=size)).status_code, 400)
        launch.assert_not_called()
        self.assertFalse(list((self.folder / "jobs").iterdir()))
        res = self.client.post(url, json=dict(self.train, imgsz=640))
        self.assertEqual(res.status_code, 202)
        self.assertEqual(res.json["imgsz"], 640)
        self.assertEqual(self.client.get(url).json["jobs"][0]["imgsz"], 640)
        self.assertEqual(read(launch.call_args.args[0] / "status.json")["imgsz"], 640)

    @patch("studio.engine.Hardware.launch")
    def test_snapshot_and_busy(self, launch):
        for split, color in [("train", "red"), ("val", "green")]:
            self.upload(picture(color), (io.BytesIO(b"0 .5 .5 .4 .4"), "image.txt"), split=split)
        self.upload(picture("blue"))
        url = self.url + "/jobs"
        job = self.client.post(url, json=self.train)
        self.assertEqual(job.status_code, 202)
        self.assertEqual(job.json["imgsz"], 320)
        launch.assert_called_once()
        self.assertEqual(job.json["counts"], dict(train=1, val=1))
        self.assertEqual(self.client.post(url, json=self.train).status_code, 409)
        dest = self.folder / "jobs" / job.json["id"]
        self.client.post(self.url + "/assets", json=dict(ids=list(self.assets()), action="delete"))
        self.assertEqual(len(list((dest / "data/images").glob("*/*.png"))), 2)
        with Image.open(next((dest / "data/images/train").glob("*.png"))) as im:
            self.assertEqual(im.getpixel((0, 0)), (255, 0, 0))
        self.assertEqual(
            self.client.get(url + "/" + job.json["id"] + "/status.json").status_code, 400
        )
        create_app(self.root, self.root)
        self.assertEqual(read(dest / "status.json")["stage"], "failed")

    @patch("studio.engine.Hardware.launch")
    def test_extend_keeps_history(self, launch):
        fake = self.folder / "jobs" / ("e" * 32)
        fake.mkdir()
        write(
            fake / "status.json",
            dict(
                self.train,
                id=fake.name,
                started=1,
                stage="done",
                epoch=2,
                loss=[3.5, 2.2],
                sha256="a" * 64,
                counts=dict(train=2, val=1),
                classes=["pill"],
                snapshot=fake.name,
            ),
        )
        res = self.client.post(
            self.url + "/jobs", json=dict(kind="extend", parent=fake.name, epochs=3)
        )
        self.assertEqual(res.status_code, 202)
        self.assertEqual(res.json["total"], 5)
        self.assertEqual(res.json["imgsz"], 320)
        self.assertEqual(res.json["snapshot"], fake.name)
        self.assertEqual(res.json["loss"], [3.5, 2.2])

    @patch("studio.engine.Hardware.launch")
    def test_inherit_image_size(self, launch):
        parent = self.folder / "jobs" / ("b" * 32)
        parent.mkdir()
        write(parent / "status.json", dict(
            self.train, id=parent.name, started=1, stage="done", imgsz=640,
            epoch=2, loss=[3.5, 2.2], sha256="a" * 64, counts=dict(train=2, val=1),
            classes=["pill"], snapshot=parent.name,
        ))
        url = self.url + "/jobs"
        for kind in ("extend", "export"):
            body = dict(kind=kind, parent=parent.name, epochs=1)
            self.assertEqual(self.client.post(url, json=dict(body, imgsz=320)).status_code, 400)
            with patch("studio.engine.Hardware.acquire"):
                res = self.client.post(url, json=body)
            self.assertEqual(res.status_code, 202)
            self.assertEqual(res.json["imgsz"], 640)
        self.assertEqual(launch.call_count, 2)
