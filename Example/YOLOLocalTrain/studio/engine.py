"""Serialize hardware work. SAM3 is kept warm between requests, released before training."""

import atexit
from collections import OrderedDict
from concurrent.futures import CancelledError
from dataclasses import dataclass
import multiprocessing
from pathlib import Path
import subprocess
import sys
import threading
import time
import traceback

from werkzeug.exceptions import Conflict, ServiceUnavailable

from .store import read, write


def _segment(pipe, cancel=None):
    try:
        start = time.perf_counter()
        from .sam import Segmenter

        engine = Segmenter()
        init_ms = round((time.perf_counter() - start) * 1000, 2)
        try:
            while True:
                task = pipe.recv()
                if task is None:
                    break
                try:
                    result = engine.predict(*task, cancel=cancel)
                except CancelledError:
                    result = dict(cancelled=True)
                result.update(model_reused=init_ms is None, model_init_ms=init_ms or 0)
                pipe.send((True, result))
                init_ms = None
        finally:
            engine.close()
    except EOFError:
        pass
    except Exception as exc:
        traceback.print_exc()
        pipe.send((False, str(exc)))
    finally:
        pipe.close()


@dataclass
class _Request:
    target: tuple
    client: str | None
    prepare: bool


class Hardware:
    def __init__(self):
        self._condition = threading.Condition()
        self._active = self._pending = None
        self._latest = OrderedDict()
        self._ctx = multiprocessing.get_context("spawn")
        self._cancel = None
        self.process = None
        self._job = None
        atexit.register(self.close)

    @property
    def busy(self):
        with self._condition:
            if self._job:
                return self._job
            # Background encoding can always yield to training.
            if self._active and not self._active.prepare and not self._cancel.is_set():
                return "sam"
            return None

    def _interrupt(self):
        self._pending = None
        if self._active:
            self._cancel.set()
        self._condition.notify_all()

    def close(self):
        with self._condition:
            self._interrupt()
            self._condition.wait_for(lambda: self._active is None)
            self._stop_worker()

    def _stop_worker(self):
        if self.process:
            if self.process.is_alive():
                try:
                    self.pipe.send(None)
                except OSError:
                    pass
                self.process.join(5)
                if self.process.is_alive():
                    self.process.terminate()
                    self.process.join()
            self.pipe.close()
            self.process = None

    def acquire(self, name):
        with self._condition:
            if self.busy:
                raise Conflict("设备正在执行其他任务，请稍后再试")
            self._job = name
            self._interrupt()

    def release(self):
        with self._condition:
            self._job = None

    def _newer(self, view):
        # HTTP requests may arrive out of order even after a browser abort.
        if view is None:
            return True
        client, seq = view
        if seq <= self._latest.get(client, -1):
            return False
        self._latest[client] = seq
        self._latest.move_to_end(client)
        if len(self._latest) > 64:
            self._latest.popitem(last=False)
        return True

    def cancel(self, view):
        with self._condition:
            if not self._newer(view):
                return
            if self._pending and self._pending.client == view[0]:
                self._pending = None
            if self._active and self._active.client == view[0]:
                self._cancel.set()
            self._condition.notify_all()

    def segment(self, path, text, box, threshold, mode, *, view=None):
        start = time.perf_counter()
        request = _Request((path, mode), view[0] if view else None, text is None and box is None)
        with self._condition:
            if not self._newer(view):
                return dict(cancelled=True)
            if self._job:
                raise Conflict("设备正在执行其他任务，请稍后再试")
            for other in (self._active, self._pending):
                if other and not other.prepare and (not view or other.client != request.client):
                    raise Conflict("设备正在识别目标，请稍后再试")
            # One owner of the pipe and at most one waiter. A same-image
            # prompt joins the running encode, a different image interrupts it.
            if self._active and self._active.target != request.target:
                self._cancel.set()
            self._pending = request
            self._condition.notify_all()
            self._condition.wait_for(lambda: self._active is None or self._pending is not request)
            if self._pending is not request:
                return dict(cancelled=True)
            if self._cancel is None:
                self._cancel = self._ctx.Event()
            self._cancel.clear()
            self._active, self._pending = request, None
        try:
            result = self._exchange((path, text, box, threshold, mode))
            if self._cancel.is_set():
                result = dict(cancelled=True)
            result["request_ms"] = round((time.perf_counter() - start) * 1000, 2)
            return result
        finally:
            with self._condition:
                self._active = None
                self._condition.notify_all()

    def _exchange(self, args):
        try:
            if not self.process or not self.process.is_alive():
                self._stop_worker()
                self.pipe, child = self._ctx.Pipe()
                self.process = self._ctx.Process(target=_segment, args=(child, self._cancel), daemon=True)
                self.process.start()
                child.close()
            self.pipe.send(args)
            if not self.pipe.poll(150):
                raise TimeoutError("SAM3 推理超时")
            ok, result = self.pipe.recv()
            if not ok:
                raise RuntimeError(result)
            return result
        except (RuntimeError, OSError, EOFError) as exc:
            self._stop_worker()
            raise ServiceUnavailable(
                "SAM3 运行失败，请检查权重、依赖和设备。" + str(exc)[:350]
            ) from exc

    def launch(self, folder, weights, lock_fd):
        def supervise():
            try:
                self.close()
                with (folder / "worker.log").open("wb") as log:
                    subprocess.run(
                        [sys.executable, "-u", "-m", "studio.job", folder, weights],
                        cwd=Path(__file__).resolve().parents[1],
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        pass_fds=(lock_fd,) if lock_fd is not None else (),
                        check=False,
                    )
            finally:
                try:
                    path = folder / "status.json"
                    job = read(path)
                    if job["stage"] not in ("done", "failed"):
                        job.update(
                            stage="failed",
                            error="任务意外退出，请检查 worker.log",
                            finished=time.time(),
                        )
                        write(path, job)
                finally:
                    self.release()

        threading.Thread(target=supervise, daemon=True).start()
