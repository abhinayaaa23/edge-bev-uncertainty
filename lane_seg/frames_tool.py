#!/usr/bin/env python3
"""Extract candidate frames from a ROS 2 mcap bag, then pick a time-split subset to label.

Step 1 (extract): every Nth frame -> PNGs + index.csv (time, sharpness, brightness)
Step 2 (select):  split by TIME into train / val / test (with gaps), drop blurry frames,
                  pick evenly spaced frames per split -> data/images/<split>/ + split.csv

Usage:
  python frames_tool.py extract ~/wb_bag --topic /camera/camera/color/image_raw \
        --out ~/frames_all --every 10
  python frames_tool.py select ~/frames_all --out ~/data --train 25 --val 5 --test 10

Install (inside your venv):  pip install mcap mcap-ros2-support opencv-python numpy
"""
import argparse
import csv
import shutil
from pathlib import Path

import cv2
import numpy as np


def decode(m):
    """sensor_msgs/Image or CompressedImage message -> BGR numpy array."""
    if hasattr(m, "format"):  # CompressedImage
        return cv2.imdecode(np.frombuffer(bytes(m.data), np.uint8), cv2.IMREAD_COLOR)
    buf = np.frombuffer(bytes(m.data), np.uint8)
    enc = m.encoding
    if enc in ("rgb8", "bgr8"):
        img = buf.reshape(m.height, m.step)[:, : m.width * 3].reshape(m.height, m.width, 3)
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if enc == "rgb8" else img.copy()
    if enc == "mono8":
        img = buf.reshape(m.height, m.step)[:, : m.width]
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    raise ValueError(f"unsupported image encoding: {enc}")


def cmd_extract(a):
    from mcap_ros2.reader import read_ros2_messages

    bag = Path(a.bag).expanduser()
    files = sorted(bag.glob("*.mcap")) if bag.is_dir() else [bag]
    if not files:
        raise SystemExit(f"no .mcap files found in {bag}")
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    rows, seen = [], 0
    for f in files:
        for msg in read_ros2_messages(str(f), topics=[a.topic]):
            seen += 1
            if (seen - 1) % a.every:
                continue
            img = decode(msg.ros_msg)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            name = f"frame_{len(rows):05d}.png"
            cv2.imwrite(str(out / name), img)
            rows.append(
                dict(
                    file=name,
                    t_ns=msg.log_time_ns,
                    sharp=float(cv2.Laplacian(gray, cv2.CV_64F).var()),
                    bright=float(gray.mean()),
                )
            )
    if not rows:
        raise SystemExit(f"no messages on topic {a.topic}; check with: ros2 bag info {bag}")
    t0 = min(r["t_ns"] for r in rows)
    for r in rows:
        r["t"] = round((r.pop("t_ns") - t0) / 1e9, 3)
    with open(out / "index.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "t", "sharp", "bright"])
        w.writeheader()
        w.writerows(rows)
    print(f"read {seen} messages, saved {len(rows)} frames to {out}")
    print(f"duration {max(r['t'] for r in rows):.1f} s")


def pick_even(rows, k):
    """k evenly spaced rows after dropping the blurriest 20%."""
    if k <= 0 or not rows:
        return []
    cut = np.percentile([r["sharp"] for r in rows], 20)
    keep = [r for r in rows if r["sharp"] >= cut] or rows
    if k >= len(keep):
        return keep
    idx = np.linspace(0, len(keep) - 1, k).round().astype(int)
    return [keep[i] for i in sorted(set(idx))]


def cmd_select(a):
    src = Path(a.frames).expanduser()
    with open(src / "index.csv") as fh:
        rows = [dict(file=r["file"], t=float(r["t"]), sharp=float(r["sharp"]),
                     bright=float(r["bright"])) for r in csv.DictReader(fh)]
    rows.sort(key=lambda r: r["t"])
    dur = rows[-1]["t"]
    g = a.gap
    # time segments: train first 70%, val next 10%, test last 20%, with gaps between
    segs = {
        "train": (0.0, 0.70 * dur - g, a.train),
        "val": (0.70 * dur, 0.80 * dur - g, a.val),
        "test": (0.80 * dur, dur + 1, a.test),
    }
    out = Path(a.out).expanduser()
    chosen = []
    for split, (lo, hi, k) in segs.items():
        pool = [r for r in rows if lo <= r["t"] <= hi]
        pick = pick_even(pool, k)
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        for r in pick:
            shutil.copy(src / r["file"], out / "images" / split / r["file"])
            chosen.append((split, r))
        print(f"{split}: {len(pick)} frames from {lo:.0f}-{min(hi, dur):.0f} s "
              f"(pool {len(pool)})")
    with open(out / "split.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "file", "t", "sharp", "bright"])
        for split, r in chosen:
            w.writerow([split, r["file"], r["t"], round(r["sharp"], 1), round(r["bright"], 1)])
    print(f"wrote {out/'split.csv'} - commit this file; do not change the split later")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("bag")
    e.add_argument("--topic", default="/camera/camera/color/image_raw")
    e.add_argument("--out", default="~/frames_all")
    e.add_argument("--every", type=int, default=10, help="keep every Nth frame")
    e.set_defaults(fn=cmd_extract)
    s = sub.add_parser("select")
    s.add_argument("frames")
    s.add_argument("--out", default="~/data")
    s.add_argument("--train", type=int, default=25)
    s.add_argument("--val", type=int, default=5)
    s.add_argument("--test", type=int, default=10)
    s.add_argument("--gap", type=float, default=3.0, help="seconds left empty between splits")
    s.set_defaults(fn=cmd_select)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
