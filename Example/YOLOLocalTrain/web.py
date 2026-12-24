"""Serve the local TFDL2 YOLO annotation and training workspace."""

import argparse
import fcntl
from pathlib import Path

from studio.server import create_app, demo_project


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/studio"))
    p.add_argument("--assets", type=Path, default=Path("assets"))
    p.add_argument("--port", type=int, default=7860)
    p.add_argument(
        "--demo", action="store_true", help="Seed an empty workspace with medical-pills samples"
    )
    args = p.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    with (args.root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.demo:
            demo_project(args.root, args.assets)
        app = create_app(args.root, args.assets, lock.fileno())
        app.run(host="127.0.0.1", port=args.port, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
