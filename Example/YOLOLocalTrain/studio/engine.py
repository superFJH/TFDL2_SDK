"""Serialize hardware work. SAM3 is kept warm between requests, released before training."""

import atexit
import multiprocessing
from pathlib import Path
import subprocess
import sys
import threading
import time
import traceback

from werkzeug.exceptions import Conflict, ServiceUnavailable

from .store import read, write


def _segment(pipe):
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
                result = engine.predict(*task)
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


class Hardware:
    def __init__(self):
        self.mutex = threading.Lock()
        self.process = None
        self.busy = None
        atexit.register(self.close)

    def close(self):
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
        if not self.mutex.acquire(False):
            raise Conflict("设备正在执行其他任务，请稍后再试")
        self.busy = name

    def release(self):
        self.busy = None
        self.mutex.release()

    def segment(self, *args):
        self.acquire("sam")
        start = time.perf_counter()
        try:
            if not self.process or not self.process.is_alive():
                self.close()
                ctx = multiprocessing.get_context("spawn")
                self.pipe, child = ctx.Pipe()
                self.process = ctx.Process(target=_segment, args=(child,), daemon=True)
                self.process.start()
                child.close()
            self.pipe.send(args)
            if not self.pipe.poll(150):
                raise TimeoutError("SAM3 推理超时")
            ok, result = self.pipe.recv()
            if not ok:
                raise RuntimeError(result)
            result["request_ms"] = round((time.perf_counter() - start) * 1000, 2)
            return result
        except (RuntimeError, OSError, EOFError) as exc:
            self.close()
            raise ServiceUnavailable(
                "SAM3 运行失败，请检查权重、依赖和设备。" + str(exc)[:350]
            ) from exc
        finally:
            self.release()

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
