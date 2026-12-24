"""Fetch verified official example data and selected detection checkpoints."""

import argparse
from hashlib import sha256
from pathlib import Path
import tempfile
import urllib.request
import zipfile

RELEASE = "https://github.com/ultralytics/assets/releases/download"
WEIGHTS = {
    f[:-3]: sha
    for sha, f in (
        line.split() for line in Path(__file__).with_name("weights.sha256").read_text().splitlines()
    )
}
PILLS = "63dea275a4cab59558ce198eacc30aafdf589633e50eb3749c147365d303636c"


def fetch(path, tag, expected):
    if path.exists():
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected hash for {path}. Move it aside before downloading.")
        return
    print(f"Downloading {path.name}", flush=True)
    checksum = sha256()
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        part = Path(temp) / path.name
        with (
            urllib.request.urlopen(f"{RELEASE}/{tag}/{path.name}", timeout=90) as response,
            part.open("wb") as output,
        ):
            for chunk in iter(lambda: response.read(1 << 20), b""):
                checksum.update(chunk)
                output.write(chunk)
        if checksum.hexdigest() != expected:
            raise ValueError(f"Bad SHA-256 for {path.name}")
        part.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=Path("assets"))
    parser.add_argument("--models", nargs="+", choices=sorted(WEIGHTS), default=["yolov8s"])
    parser.add_argument("--weights-only", action="store_true")
    args = parser.parse_args()
    args.assets.mkdir(parents=True, exist_ok=True)
    for name in args.models:
        fetch(args.assets / (name + ".pt"), "v8.4.0", WEIGHTS[name])
    data = args.assets / "medical-pills"
    if not args.weights_only and not data.exists():
        archive = data.with_suffix(".zip")
        fetch(archive, "v0.0.0", PILLS)
        with tempfile.TemporaryDirectory(dir=args.assets) as temp:
            with zipfile.ZipFile(archive) as source:
                source.extractall(temp)
            root = Path(temp)
            if (root / data.name / "images").is_dir():
                root = root / data.name
            if not all(
                (root / folder / split).is_dir()
                for folder in ("images", "labels")
                for split in ("train", "val")
            ):
                raise ValueError("Unexpected medical-pills dataset layout")
            root.rename(data)


if __name__ == "__main__":
    main()
