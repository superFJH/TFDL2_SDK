"""Collect single-class LocateAnything boxes on the local board, train split only."""

import argparse
import base64
import hashlib
import json
from pathlib import Path
import re
from time import perf_counter
import urllib.request

import numpy as np

BOX = re.compile(r"<box><(\d+)><(\d+)><(\d+)><(\d+)></box>")


def parse(text):
    matches = BOX.findall(text)
    if len(matches) != text.count("<box>") or len(matches) != text.count("</box>"):
        raise ValueError("incomplete box or point")
    boxes = []
    for coords in matches:
        x1, y1, x2, y2 = [int(x) / 1000 for x in coords]
        if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
            raise ValueError("box outside image or degenerate")
        boxes.append(((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1))
    return boxes


def query(path, prompt, port, model):
    kind = "jpeg" if path.suffix.lower() == ".jpg" else path.suffix.lower()[1:]
    uri = f"data:image/{kind};base64," + base64.b64encode(path.read_bytes()).decode()
    content = [{"type": "image_url", "image_url": {"url": uri}}, {"type": "text", "text": prompt}]
    body = dict(
        model=model,
        temperature=0,
        max_tokens=512,
        stream=False,
        messages=[dict(role="user", content=content)],
    )
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as response:
        return json.load(response)["choices"][0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--category", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--port", type=int, default=18765)
    p.add_argument("--model", default="LocateAnything-3B")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n", type=int, default=64)
    args = p.parse_args()
    prompt = f"Locate all the instances that matches the following description: {args.category}."
    images = sorted(
        f
        for f in (args.data / "images/train").iterdir()
        if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    )
    if not 0 < args.n <= len(images) or len({f.stem for f in images}) != len(images):
        p.error("need enough train images with distinct stems")
    args.out.mkdir(parents=True, exist_ok=True)
    for j, i in enumerate(np.random.default_rng(args.seed).permutation(len(images))[: args.n]):
        f = images[i]
        record = args.out / (f.stem + ".json")
        target = args.out / (f.stem + ".txt")
        identity = dict(
            image=f.name,
            sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
            model=args.model,
            prompt=prompt,
        )
        if record.exists():
            r = json.loads(record.read_text())
            if any(r[k] != v for k, v in identity.items()):
                raise ValueError(f"mismatched cached request: {record}")
        else:
            if target.exists():
                raise FileExistsError(target)
            start = perf_counter()
            choice = query(f, prompt, args.port, args.model)
            r = dict(
                identity,
                seconds=perf_counter() - start,
                text=choice["message"]["content"],
                reason=choice.get("finish_reason"),
            )
            record.write_text(json.dumps(r, ensure_ascii=False, indent=2))
        try:
            if r["reason"] != "stop":
                raise ValueError(f"finish_reason={r['reason']}")
            boxes = parse(r["text"])
            if not boxes:
                raise ValueError("no boxes, confirm background manually")
        except ValueError as err:
            print("REVIEW", j + 1, f.name, err, repr(r["text"][:120]), flush=True)
            continue
        if not target.exists():
            target.write_text("".join("0 " + " ".join(f"{x:.6f}" for x in b) + "\n" for b in boxes))
        print(j + 1, f.name, len(boxes), round(r["seconds"], 2), r["text"][:100], flush=True)


if __name__ == "__main__":
    main()
