"""Single-image / folder inference.

Usage:
    python inference.py --weights weights/yolov8n_640.pt --source img.jpg
    python inference.py --weights models/.../*_tflite_int8.tflite --source dir/
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

from utils import get_logger, load_config

log = get_logger("inference")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()

    cfg = load_config()
    out = Path(cfg["paths"]["outputs"]) / "images"
    model = YOLO(args.weights, task="detect")
    results = model.predict(args.source, conf=args.conf, imgsz=args.imgsz,
                            save=True, project=str(out),
                            name=Path(args.weights).stem, exist_ok=True)
    for r in results:
        for b in r.boxes:
            cx, cy, w, h = b.xywh[0].tolist()
            log.info("%s: football conf=%.3f center=(%.1f, %.1f) w=%.1f h=%.1f",
                     Path(r.path).name, float(b.conf), cx, cy, w, h)
    log.info("Saved -> %s", out)


if __name__ == "__main__":
    main()
