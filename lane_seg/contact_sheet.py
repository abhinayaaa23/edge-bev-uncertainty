#!/usr/bin/env python3
"""Tile the floor band of candidate frames into contact sheets so you can pick frames quickly.

Usage:
  python contact_sheet.py ~/frames_all --out ~/sheets --top 0.65 --stride 1

  --top     crop starts at this fraction of image height (0.65 = bottom 35%)
  --stride  use every Nth candidate (raise it if there are too many sheets)

Open the sheets in an image viewer, note the frame numbers you want
(e.g. frame_00165), then copy them:
  mkdir -p ~/to_label && for n in 00165 00170; do cp ~/frames_all/frame_$n.png ~/to_label/; done
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("frames")
    p.add_argument("--out", default="~/sheets")
    p.add_argument("--top", type=float, default=0.65)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--cols", type=int, default=2)
    p.add_argument("--rows", type=int, default=10)
    a = p.parse_args()

    src = Path(a.frames).expanduser()
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    times = {}
    idx = src / "index.csv"
    if idx.exists():
        with open(idx) as fh:
            times = {r["file"]: float(r["t"]) for r in csv.DictReader(fh)}
    files = sorted(src.glob("frame_*.png"))[:: a.stride]
    if not files:
        raise SystemExit(f"no frame_*.png in {src}")

    per = a.cols * a.rows
    tw = 480
    sheets = 0
    for s in range(0, len(files), per):
        tiles = []
        for f in files[s : s + per]:
            img = cv2.imread(str(f))
            h = img.shape[0]
            band = img[int(h * a.top) :, :]
            th = int(band.shape[0] * tw / band.shape[1])
            band = cv2.resize(band, (tw, th))
            label = f.stem.replace("frame_", "")
            if f.name in times:
                label += f"  t={times[f.name]:.0f}s"
            cv2.rectangle(band, (0, 0), (tw, 18), (0, 0, 0), -1)
            cv2.putText(band, label, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 255, 255), 1, cv2.LINE_AA)
            tiles.append(band)
        th = max(t.shape[0] for t in tiles)
        blank = np.zeros((th, tw, 3), np.uint8)
        tiles = [cv2.copyMakeBorder(t, 0, th - t.shape[0], 0, 0, cv2.BORDER_CONSTANT)
                 for t in tiles]
        tiles += [blank] * (per - len(tiles))
        rows = [np.hstack(tiles[r * a.cols : (r + 1) * a.cols]) for r in range(a.rows)]
        sheet = np.vstack(rows)
        cv2.imwrite(str(out / f"sheet_{sheets:02d}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
        sheets += 1
    print(f"{len(files)} frames -> {sheets} sheets in {out}")


if __name__ == "__main__":
    main()
