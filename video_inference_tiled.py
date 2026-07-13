"""Tiled video inference for HIGH-ALTITUDE footage where the ball is tiny.

Splits every frame into overlapping tiles, runs detection on each tile at
native resolution (no downscaling -> a 6 px ball stays 6 px), merges the
results, rejects player-sized boxes, then applies the same ByteTrack-style
smoothing + gap filling.

Usage:
    python video_inference_tiled.py --weights weights/yolov8s_960.pt \
        --source "drone (2) (5).avi" --output outputs/videos/output_tiled.mp4
"""
import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from utils.backends import detect_backends  # noqa: F401 (autoinstall off)
from ultralytics import YOLO

from utils import get_logger, load_config
from utils.box_smoother import BoxSmoother

log = get_logger("video_tiled")
GREEN, ORANGE, WHITE = (80, 220, 60), (30, 140, 255), (255, 255, 255)


def make_tiles(W, H, tile, overlap):
    """Grid of (x, y) tile origins covering the frame with overlap."""
    step = tile - overlap
    xs = list(range(0, max(W - tile, 0) + 1, step)) or [0]
    ys = list(range(0, max(H - tile, 0) + 1, step)) or [0]
    if xs[-1] + tile < W: xs.append(W - tile)
    if ys[-1] + tile < H: ys.append(H - tile)
    return [(x, y) for y in ys for x in xs]


def detect_ball(model, frame, tiles, tile, imgsz, conf, max_box):
    """Run per-tile detection; return best ball candidate [cx,cy,w,h,conf]."""
    best = None
    batch = [frame[y:y + tile, x:x + tile] for x, y in tiles]
    results = model.predict(batch, imgsz=imgsz, conf=conf, verbose=False)
    for (x0, y0), r in zip(tiles, results):
        if r.boxes is None:
            continue
        for b in r.boxes:
            cx, cy, w, h = b.xywh[0].tolist()
            c = float(b.conf)
            if w > max_box or h > max_box:          # player-sized -> reject
                continue
            if best is None or c > best[4]:
                best = [cx + x0, cy + y0, w, h, c]
    return np.array(best) if best else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--output", default=None)
    ap.add_argument("--tile", type=int, default=960,
                    help="tile size in source pixels (no downscale)")
    ap.add_argument("--overlap", type=int, default=160)
    ap.add_argument("--conf", type=float, default=0.10,
                    help="low threshold; tracker/smoother filters noise")
    ap.add_argument("--max-box", type=float, default=30.0,
                    help="reject boxes larger than this (players)")
    ap.add_argument("--no-trail", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    tr = cfg["tracking"]
    out_dir = Path(cfg["paths"]["outputs"]) / "videos"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.output) if args.output else out_dir / "output_tiled.mp4"
    csv_path = out_path.with_suffix(".csv")

    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {args.source}")
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W, H = int(cap.get(3)), int(cap.get(4))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    tiles = make_tiles(W, H, args.tile, args.overlap)
    log.info("%dx%d video, %d tiles of %d px (ball stays native size)",
             W, H, len(tiles), args.tile)

    writer = cv2.VideoWriter(str(out_path),
                             cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (W, H))
    model = YOLO(args.weights)
    smoother = BoxSmoother(tr["ema_alpha"], max_gap=int(tr["max_gap"]) * 2,
                           trail_length=tr["trail_length"])

    f = open(csv_path, "w", newline="", encoding="utf-8")
    cw = csv.writer(f)
    cw.writerow(["frame", "time_ms", "center_x", "center_y",
                 "width", "height", "confidence", "predicted"])

    idx, t0 = 0, time.perf_counter()
    pbar = tqdm(total=total or None, desc="tiled", unit="f")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        ti = time.perf_counter()
        det = detect_ball(model, frame, tiles, args.tile, args.tile,
                          args.conf, args.max_box)
        infer_ms = (time.perf_counter() - ti) * 1000
        box = smoother.update(det)
        t_ms = idx * 1000.0 / fps_in

        if box is not None:
            cx, cy, w, h, conf, predicted = box
            color = ORANGE if predicted else GREEN
            # draw enlarged box for visibility (ball is tiny on screen)
            r = max(int(max(w, h)), 14)
            cv2.rectangle(frame, (int(cx - r), int(cy - r)),
                          (int(cx + r), int(cy + r)), color, 2)
            cv2.circle(frame, (int(cx), int(cy)), 2, color, -1)
            cv2.putText(frame, f"football {conf:.2f}",
                        (int(cx - r), max(15, int(cy - r) - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
            cw.writerow([idx, f"{t_ms:.1f}", f"{cx:.1f}", f"{cy:.1f}",
                         f"{w:.1f}", f"{h:.1f}", f"{conf:.3f}", int(predicted)])
        else:
            cw.writerow([idx, f"{t_ms:.1f}", "", "", "", "", "", ""])

        if not args.no_trail:
            tl = smoother.trail
            for i in range(1, len(tl)):
                cv2.line(frame, tl[i - 1], tl[i], ORANGE, 1)
        run_fps = (idx + 1) / (time.perf_counter() - t0)
        for i, line in enumerate([f"frame {idx}", f"FPS {run_fps:.1f}",
                                  f"infer {infer_ms:.0f} ms"]):
            cv2.putText(frame, line, (12, 26 + 22 * i),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 2)
        writer.write(frame)
        idx += 1
        pbar.update(1)

    pbar.close(); cap.release(); writer.release(); f.close()
    log.info("Video -> %s | CSV -> %s", out_path, csv_path)


if __name__ == "__main__":
    main()