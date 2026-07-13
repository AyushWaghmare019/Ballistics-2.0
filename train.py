"""Phase 2 — training loop.

Design decision: quantization (FP16 / INT8) is applied at EXPORT time via
post-training quantization, which is the standard, STM32-compatible flow.
Each architecture is therefore trained ONCE in FP32 (with AMP), then
exported to fp32/fp16/int8 — giving all 9 model×precision combinations
without redundant training runs.

Trains every model in config.models at every image size in
config.image_sizes, with early stopping, cosine LR and the full
drone/small-object augmentation stack.  Best weights are copied to
weights/<model>_<imgsz>.pt.

Usage:
    python train.py                 # full loop from config.yaml
    python train.py --model yolov8n.pt --imgsz 640
"""
import argparse
import shutil
from pathlib import Path

import torch

from utils.backends import detect_backends  # noqa: F401  (sets YOLO_AUTOINSTALL=false)
from ultralytics import YOLO

from utils import get_logger, load_config

log = get_logger("train")


def train_one(model_name: str, imgsz: int, cfg: dict, force: bool = False) -> Path:
    t = cfg["train"]
    run_name = f"{Path(model_name).stem}_{imgsz}"
    dst = Path(cfg["paths"]["weights"]) / f"{run_name}.pt"

    # ---- idempotency: completed run -> skip ----
    if dst.exists() and not force:
        log.info("%s already trained (%s) — skipped", run_name, dst)
        return dst

    # ---- resumability: interrupted run -> continue from last.pt ----
    last = Path(cfg["paths"]["runs"]) / run_name / "weights" / "last.pt"
    source = str(last) if last.exists() else model_name
    if last.exists():
        log.info("Resuming interrupted run %s from %s", run_name, last)

    log.info("=== Training %s @ %d ===", model_name, imgsz)
    model = YOLO(source)
    model.train(
        data=cfg["dataset"]["data_yaml"],
        imgsz=imgsz,
        epochs=t["epochs"],
        patience=t["patience"],
        batch=t["batch"],
        cos_lr=t["cos_lr"],
        optimizer=t["optimizer"],
        lr0=t["lr0"], lrf=t["lrf"],
        warmup_epochs=t["warmup_epochs"],
        close_mosaic=t["close_mosaic"],
        mosaic=t["mosaic"], mixup=t["mixup"], copy_paste=t["copy_paste"],
        hsv_h=t["hsv_h"], hsv_s=t["hsv_s"], hsv_v=t["hsv_v"],
        degrees=t["degrees"], translate=t["translate"], scale=t["scale"],
        shear=t["shear"], perspective=t["perspective"],
        fliplr=t["fliplr"], flipud=t["flipud"], erasing=t["erasing"],
        seed=cfg["seed"],
        amp=True,
        project=cfg["paths"]["runs"],
        name=run_name,
        exist_ok=True,
        plots=True,                       # training curves, PR, confusion matrix
    )

    best = Path(cfg["paths"]["runs"]) / run_name / "weights" / "best.pt"
    shutil.copy2(best, dst)
    log.info("Best weights -> %s", dst)
    return dst


def tune_hyperparameters(model_name: str, imgsz: int, cfg: dict):
    """Optional automatic hyperparameter optimization (genetic search)."""
    t = cfg["tune"]
    log.info("Hyperparameter tuning %s @ %d (%d iters)",
             model_name, imgsz, t["iterations"])
    YOLO(model_name).tune(
        data=cfg["dataset"]["data_yaml"],
        imgsz=imgsz,
        epochs=t["epochs_per_iter"],
        iterations=t["iterations"],
        optimizer="AdamW",
        plots=False, save=False, val=True,
        project=cfg["paths"]["runs"], name=f"tune_{Path(model_name).stem}",
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--imgsz", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config()
    log.info("CUDA available: %s", torch.cuda.is_available())

    models = [args.model] if args.model else list(cfg["models"])
    if not args.model and cfg.get("include_yolo11"):
        models += cfg["yolo11_models"]
    sizes = [args.imgsz] if args.imgsz else cfg["image_sizes"]

    if cfg["tune"]["enabled"]:
        tune_hyperparameters(models[0], sizes[0], cfg)

    for m in models:
        for s in sizes:
            train_one(m, s, cfg)
    log.info("Training loop complete.")


if __name__ == "__main__":
    main()
