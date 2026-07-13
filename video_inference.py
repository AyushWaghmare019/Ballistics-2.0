"""Phase 6 — video inference with continuous, stable ball tracking.

Detector (YOLO) + ByteTrack (lightest stable tracker, zero extra network)
+ EMA smoothing + constant-velocity gap filling, so the football keeps a
bounding box even when the detector misses several frames.

Overlay per frame: confidence, class, frame number, FPS, inference time,
box (green=detected, orange=predicted), optional trail, ball center
(cx, cy) and box width/height.

CSV export per frame: frame, time_ms, center_x, center_y, width, height,
confidence (+ predicted flag).

Usage:
    python video_inference.py --weights weights/yolov8n_640.pt \
        --source video.mp4 --output output.mp4
"""
import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm
from ultralytics import YOLO

from utils import get_logger, load_config
from utils.box_smoother import BoxSmoother

log = get_logger("video")

GREEN, ORANGE, WHITE = (80, 220, 60), (30, 140, 255), (255, 255, 255)


def draw_overlay(frame, box, trail, meta):
    h_img = frame.shape[0]
    if box is not None:
        cx, cy, w, h, conf, predicted = box
        color = ORANGE if predicted else GREEN
        x1, y1 = int(cx - w / 2), int(cy - h / 2)
        x2, y2 = int(cx + w / 2), int(cy + h / 2)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.circle(frame, (int(cx), int(cy)), 3, color, -1)
        tag = f"football {conf:.2f}" + (" (pred)" if predicted else "")
        cv2.putText(frame, tag, (x1, max(15, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        cv2.putText(frame,
                    f"cx={cx:.0f} cy={cy:.0f} w={w:.0f} h={h:.0f}",
                    (x1, min(h_img - 8, y2 + 18)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    for i in range(1, len(trail)):
        cv2.line(frame, trail[i - 1], trail[i], ORANGE, 1)

    hud = [f"frame {meta['frame']}", f"FPS {meta['fps']:.1f}",
           f"infer {meta['infer_ms']:.1f} ms"]
    for i, line in enumerate(hud):
        cv2.putText(frame, line, (12, 26 + 22 * i),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 2)
    return frame


def pick_ball(result) -> np.ndarray | None:
    """Highest-confidence detection as [cx, cy, w, h, conf] (single class)."""
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return None
    i = int(boxes.conf.argmax())
    cx, cy, w, h = boxes.xywh[i].tolist()
    return np.array([cx, cy, w, h, float(boxes.conf[i])])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--source", required=True, help="input video.mp4")
    ap.add_argument("--output", default=None, help="output.mp4")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--no-trail", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    tr = cfg["tracking"]
    out_dir = Path(cfg["paths"]["outputs"]) / "videos"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.output) if args.output else out_dir / "output.mp4"
    csv_path = out_path.with_suffix(".csv")

    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {args.source}")
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    writer = cv2.VideoWriter(str(out_path),
                             cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (W, H))

    model = YOLO(args.weights, task="detect")
    smoother = BoxSmoother(tr["ema_alpha"], tr["max_gap"], tr["trail_length"])

    f = open(csv_path, "w", newline="", encoding="utf-8")
    cw = csv.writer(f)
    cw.writerow(["frame", "time_ms", "center_x", "center_y",
                 "width", "height", "confidence", "predicted"])

    frame_idx, t_start = 0, time.perf_counter()
    pbar = tqdm(total=total or None, desc="video", unit="f")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()
        res = model.track(frame, imgsz=args.imgsz, conf=tr["conf"],
                          iou=tr["iou"], tracker=tr["tracker"],
                          persist=True, verbose=False)[0]
        infer_ms = (time.perf_counter() - t0) * 1000

        box = smoother.update(pick_ball(res))
        t_ms = frame_idx * 1000.0 / fps_in          # millisecond timestamp

        if box is not None:
            cx, cy, w, h, conf, predicted = box
            cw.writerow([frame_idx, f"{t_ms:.1f}", f"{cx:.1f}", f"{cy:.1f}",
                         f"{w:.1f}", f"{h:.1f}", f"{conf:.3f}", int(predicted)])
        else:
            cw.writerow([frame_idx, f"{t_ms:.1f}", "", "", "", "", "", ""])

        run_fps = (frame_idx + 1) / (time.perf_counter() - t_start)
        trail = [] if args.no_trail else smoother.trail
        writer.write(draw_overlay(frame, box, trail,
                                  {"frame": frame_idx, "fps": run_fps,
                                   "infer_ms": infer_ms}))
        frame_idx += 1
        pbar.update(1)

    pbar.close(); cap.release(); writer.release(); f.close()
    log.info("Video -> %s", out_path)
    log.info("CSV   -> %s", csv_path)
    log.info("Processed %d frames @ %.1f FPS average", frame_idx,
             frame_idx / (time.perf_counter() - t_start))


if __name__ == "__main__":
    main()
