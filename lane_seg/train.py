#!/usr/bin/env python3
"""Fine-tune SegFormer-B0 to segment road markings in the floor strip.

Expected layout (from the earlier steps):
  ~/data/images/{train,val,test}/frame_XXXXX.png     original frames
  ~/data/masks/{train,val,test}/frame_XXXXX.png      single-channel masks, values:
        0 = floor/other, 1 = white_marking, 2 = yellow_marking, 3 = crossing (painted as one block)
        (size of the 2x floor-strip preview, i.e. 1280x336 for a 640x480 frame;
         other sizes are resized with nearest-neighbour)

Frames without a mask are skipped, so you can start training with a few labelled frames.

Scores: strict IoU per class, and a tolerant F1 where a predicted marking pixel counts as correct if it
is within --tol pixels of a labelled one (and vice versa). Thin hand-painted lines are only accurate to a
few pixels, so the tolerant score is the fairer one; the best checkpoint is chosen by it. Report both.

Usage:
  python train.py --data ~/data --out ~/runs/b0_v1 --steps 400
  python train.py --data ~/data --out ~/runs/b0_v1 --steps 0 --test     # score best checkpoint on test
  python train.py --weights none --steps 5                                # offline smoke test, random init
"""
import argparse
import csv
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from transformers import SegformerConfig, SegformerForSemanticSegmentation

CLASSES = ["floor", "white_marking", "yellow_marking", "crossing"]
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
TOP, SCALE = 0.65, 2  # crop from 65% of the image height down, then upscale 2x (same as the preview step)
COLORS = np.array([[0, 0, 0], [255, 200, 0], [0, 220, 255], [200, 100, 255]], np.uint8)  # BGR overlay colours


def strip(img):
    band = img[int(img.shape[0] * TOP):]
    return cv2.resize(band, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_LINEAR)


def load_split(root, split):
    items = []
    for p in sorted((root / "images" / split).glob("*.png")):
        m = root / "masks" / split / p.name
        if not m.exists():
            continue
        img = strip(cv2.imread(str(p)))
        mask = cv2.imread(str(m), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue
        if mask.shape != img.shape[:2]:
            mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        if mask.max() >= len(CLASSES):
            raise SystemExit(f"{m}: mask has value {mask.max()}, expected 0..{len(CLASSES)-1}")
        items.append((p.name, img, mask))
    return items


def to_tensor(f):  # f: float32 HxWx3 BGR in 0..1
    f = (f[..., ::-1] - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(f.transpose(2, 0, 1)).astype(np.float32))


def augment(img, mask, crop_w):
    w = mask.shape[1]
    x = random.randint(0, max(0, w - crop_w))
    img, mask = img[:, x:x + crop_w], mask[:, x:x + crop_w]
    if random.random() < 0.5:
        img, mask = img[:, ::-1], mask[:, ::-1]
    f = img.astype(np.float32) / 255
    f = np.clip(f, 0, 1) ** random.uniform(0.6, 1.6)  # gamma: lighting change
    f = np.clip(f * random.uniform(0.6, 1.3) + random.uniform(-0.1, 0.1), 0, 1)
    return f, np.ascontiguousarray(mask)


def fmt(v):
    """'white 0.52 yellow 0.40 crossing 0.71' for the marking classes."""
    return " ".join(f"{c.split('_')[0]} {v[i]:.2f}" for i, c in enumerate(CLASSES) if i > 0)


def logits_full(model, x, size):
    out = model(pixel_values=x).logits
    return F.interpolate(out, size=size, mode="bilinear", align_corners=False)


def tol_counts(pred, mask, tol):
    """Per marking class: [pred px within tol of mask, pred total, mask px within tol of pred, mask total]."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))
    out = np.zeros((len(CLASSES), 4))
    for c in range(1, len(CLASSES)):
        p, g = (pred == c).astype(np.uint8), (mask == c).astype(np.uint8)
        pd, gd = cv2.dilate(p, k), cv2.dilate(g, k)
        out[c] = [(p & gd).sum(), p.sum(), (g & pd).sum(), g.sum()]
    return out


@torch.no_grad()
def evaluate(model, items, dev, preview_dir=None, tol=3):
    """Returns (strict IoU per class, mean marking IoU, tolerant F1 per class, mean marking tolerant F1)."""
    model.eval()
    inter, union = np.zeros(len(CLASSES)), np.zeros(len(CLASSES))
    tc = np.zeros((len(CLASSES), 4))
    for name, img, mask in items:
        x = to_tensor(img.astype(np.float32) / 255)[None].to(dev)
        pred = logits_full(model, x, mask.shape).argmax(1)[0].cpu().numpy()
        for c in range(len(CLASSES)):
            p, g = pred == c, mask == c
            inter[c] += (p & g).sum()
            union[c] += (p | g).sum()
        tc += tol_counts(pred, mask, tol)
        if preview_dir is not None:
            overlay = cv2.addWeighted(img, 0.6, COLORS[pred], 0.4, 0)
            cv2.imwrite(str(preview_dir / name), np.vstack([img, overlay]))
    iou = inter / np.maximum(union, 1)
    marks = iou[1:][union[1:] > 0]
    prec = tc[:, 0] / np.maximum(tc[:, 1], 1)
    rec = tc[:, 2] / np.maximum(tc[:, 3], 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    f1_marks = f1[1:][tc[1:, 3] > 0]
    return (iou, float(marks.mean()) if len(marks) else 0.0,
            f1, float(f1_marks.mean()) if len(f1_marks) else 0.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", default="~/data")
    ap.add_argument("--out", default="~/runs/b0_v1")
    ap.add_argument("--weights", default="nvidia/mit-b0", help="HF name, or 'none' for random init (smoke test)")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--crop_w", type=int, default=768)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--class_w", type=float, default=5.0, help="loss weight for marking classes")
    ap.add_argument("--eval_every", type=int, default=40)
    ap.add_argument("--tol", type=int, default=3,
                    help="tolerance in pixels (of the 2x strip) for the tolerant F1 score")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--test", action="store_true", help="after training, score the best checkpoint on val+test")
    a = ap.parse_args()

    root, out = Path(a.data).expanduser(), Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train, val = load_split(root, "train"), load_split(root, "val")
    print(f"device {dev} | labelled frames: train {len(train)}, val {len(val)}")
    if not train and a.steps > 0:
        raise SystemExit("no labelled train frames: need masks/train/<same file name>.png")

    id2label = dict(enumerate(CLASSES))
    if a.weights == "none":
        model = SegformerForSemanticSegmentation(SegformerConfig(num_labels=len(CLASSES)))
    elif a.steps > 0:
        model = SegformerForSemanticSegmentation.from_pretrained(
            a.weights, num_labels=len(CLASSES), id2label=id2label,
            label2id={v: k for k, v in id2label.items()})
    else:
        model = SegformerForSemanticSegmentation.from_pretrained(out / "best")
    model.to(dev)

    best, log = -1.0, []
    if a.steps > 0:
        enc = [p for n, p in model.named_parameters() if n.startswith("segformer.")]
        head = [p for n, p in model.named_parameters() if not n.startswith("segformer.")]
        opt = torch.optim.AdamW([{"params": enc, "lr": a.lr}, {"params": head, "lr": a.lr * 10}],
                                weight_decay=0.01)
        wts = torch.tensor([1.0] + [a.class_w] * (len(CLASSES) - 1), device=dev)
        t0 = time.time()
        for step in range(1, a.steps + 1):
            model.train()
            xs, ys = [], []
            for _ in range(a.bs):
                _, img, mask = random.choice(train)
                f, m = augment(img, mask, a.crop_w)
                xs.append(to_tensor(f)); ys.append(torch.from_numpy(m.astype(np.int64)))
            x, y = torch.stack(xs).to(dev), torch.stack(ys).to(dev)
            loss = F.cross_entropy(logits_full(model, x, y.shape[1:]), y, weight=wts)
            opt.zero_grad(); loss.backward(); opt.step()
            if step % a.eval_every == 0 or step == a.steps:
                if val:
                    iou, iou_m, f1, score = evaluate(model, val, dev, tol=a.tol)
                else:  # no val frames: keep the latest checkpoint
                    iou, iou_m, f1, score = np.zeros(len(CLASSES)), 0.0, np.zeros(len(CLASSES)), -float(loss)
                print(f"step {step:4d} loss {loss.item():.3f} | val IoU {fmt(iou)} "
                      f"| tol-F1 {fmt(f1)} (mean {score:.3f}) | {time.time()-t0:.0f}s")
                log.append([step, round(loss.item(), 4), *np.round(iou, 4), round(iou_m, 4),
                            *np.round(f1, 4), round(score, 4)])
                if score > best:
                    best = score
                    model.save_pretrained(out / "best")
        with open(out / "train_log.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["step", "loss", *[f"iou_{c}" for c in CLASSES], "mean_marking_iou",
                        *[f"tolF1_{c}" for c in CLASSES], "mean_marking_tolF1"])
            w.writerows(log)
        print(f"best val mean marking tolerant F1 {best:.3f}; saved to {out/'best'}")

    if a.test:
        model = SegformerForSemanticSegmentation.from_pretrained(out / "best").to(dev)
        rows = []
        for split in ("val", "test"):
            items = load_split(root, split)
            if not items:
                print(f"{split}: no labelled frames, skipped")
                continue
            pdir = out / "preview" / split
            pdir.mkdir(parents=True, exist_ok=True)
            iou, iou_m, f1, f1_m = evaluate(model, items, dev, pdir, tol=a.tol)
            print(f"{split}: {len(items)} frames | strict IoU {fmt(iou)} (mean {iou_m:.3f}) "
                  f"| tolerant F1 (+-{a.tol}px) {fmt(f1)} (mean {f1_m:.3f})")
            rows.append([split, len(items), *np.round(iou, 4), round(iou_m, 4),
                         *np.round(f1, 4), round(f1_m, 4)])
        with open(out / "metrics.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["split", "n_frames", *[f"iou_{c}" for c in CLASSES], "mean_marking_iou",
                        *[f"tolF1_{c}" for c in CLASSES], "mean_marking_tolF1"])
            w.writerows(rows)
        print(f"wrote {out/'metrics.csv'} and overlay images in {out/'preview'}")


if __name__ == "__main__":
    main()
