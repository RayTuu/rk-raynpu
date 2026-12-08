#!/usr/bin/env python3
"""Submit a checked JPEG to the board-side runner."""
from __future__ import annotations
import argparse, hashlib, json, shutil, subprocess, sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True)
    ap.add_argument("--deployment", required=True); ap.add_argument("--event", required=True)
    ap.add_argument("--source", type=Path, required=True); ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--sha256", required=True); a = ap.parse_args()
    root = Path(a.root).resolve(); event = root / "events" / a.event
    if event.exists(): raise SystemExit("event already exists")
    data = a.source.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if len(data) != a.size or digest != a.sha256: raise SystemExit("uploaded JPEG identity mismatch")
    event.mkdir(parents=True); image = event / "input.jpg"; image.write_bytes(data)
    (event / "upload.json").write_text(json.dumps({"size_bytes":len(data),"sha256":digest,"path":str(image)}) + "\n")
    script = root / "deployments" / a.deployment / "board_image.py"
    subprocess.Popen([sys.executable, "-B", str(script), "run", a.event],
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, start_new_session=True)
    print(json.dumps({"event":a.event,"path":str(image),"size_bytes":len(data),"sha256":digest}))
    return 0


if __name__ == "__main__": raise SystemExit(main())
