"""Phase 3 — evaluation.

For every trained weight (and every exported precision variant) computes:
mAP50, mAP50-95, precision, recall, F1, FPS, latency (ms), model size,
parameters, FLOPs, estimated RAM and a rough power score.  Results are
appended to outputs/benchmarks/results.json (consumed by benchmark.py).

Usage:
    python evaluate.py                          # evaluate everything found
    python evaluate.py --weights weights/yolov8n_640.pt
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from utils.backends import detect_backends  # noqa: F401  (sets YOLO_AUTOINSTALL=false)
from ultralytics import YOLO

from utils import get_logger, load_config

log = get_logger("evaluate")


def _fuse_info(pt_path: str):
    """(params, GFLOPs) from the underlying torch model."""
    m = YOLO(pt_path)
    try:
        n_l, n_p, n_g, flops = m.model.info(detailed=False, verbose=False)
        return int(n_p), float(flops)
    except Exception:
        n_p = sum(p.numel() for p in m.model.parameters())
        return int(n_p), 0.0


def measure_latency(model_path: str, imgsz: int, runs: int, device) -> tuple:
    """Median latency (ms) + FPS on random frames (warmup included)."""
    model = YOLO(model_path, task="detect")
    img = (np.random.rand(imgsz, imgsz, 3) * 255).astype(np.uint8)
    for _ in range(10):
        model.predict(img, imgsz=imgsz, verbose=False, device=device)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        model.predict(img, imgsz=imgsz, verbose=False, device=device)
        times.append((time.perf_counter() - t0) * 1000)
    lat = float(np.median(times))
    return lat, 1000.0 / lat


def evaluate_model(model_path: str, quant: str, imgsz: int, cfg: dict) -> dict:
    e = cfg["eval"]
    log.info("Evaluating %s [%s] @ %d", model_path, quant, imgsz)
    model = YOLO(model_path, task="detect")
    metrics = model.val(
        data=cfg["dataset"]["data_yaml"], imgsz=imgsz, split="test",
        conf=e["conf"], iou=e["iou"], plots=True, verbose=False,
        project=cfg["paths"]["runs"], name=f"val_{Path(model_path).stem}_{quant}",
        exist_ok=True, device=e["device"],
    )
    p, r = float(metrics.box.mp), float(metrics.box.mr)
    f1 = 2 * p * r / (p + r + 1e-9)
    lat, fps = measure_latency(model_path, imgsz, e["latency_runs"], e["device"])
    size_mb = Path(model_path).stat().st_size / 1e6

    pt_source = model_path if model_path.endswith(".pt") else None
    params, flops = _fuse_info(pt_source) if pt_source else (None, None)

    row = {
        "model": Path(model_path).stem.split("_")[0],
        "imgsz": imgsz,
        "quant": quant,
        "path": str(model_path),
        "mAP50": round(float(metrics.box.map50), 4),
        "mAP50_95": round(float(metrics.box.map), 4),
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f1, 4),
        "latency_ms": round(lat, 2),
        "fps": round(fps, 1),
        "size_mb": round(size_mb, 2),
        "params": params,
        "gflops": flops,
        # rough proxies: RAM ~ activations+weights, power ~ GFLOPs*fps
        "ram_est_mb": round(size_mb * 1.4 + (imgsz / 640) ** 2 * 6, 1),
        "power_score": round((flops or 0) * fps / 1000, 2),
        "device": str(e["device"] or ("cuda" if torch.cuda.is_available() else "cpu")),
    }
    log.info("-> mAP50=%.3f mAP50-95=%.3f F1=%.3f  %.1f FPS  %.2f MB",
             row["mAP50"], row["mAP50_95"], row["f1"], row["fps"], row["size_mb"])
    return row


def already_evaluated(path: str, imgsz: int, cfg: dict) -> bool:
    """Idempotency check: skip models already present in results.json."""
    out = Path(cfg["paths"]["benchmarks"]) / "results.json"
    if not out.exists():
        return False
    return any(d["path"] == str(path) and d["imgsz"] == imgsz
               for d in json.loads(out.read_text()))


def append_result(row: dict, cfg: dict):
    out = Path(cfg["paths"]["benchmarks"]) / "results.json"
    data = json.loads(out.read_text()) if out.exists() else []
    data = [d for d in data
            if not (d["path"] == row["path"] and d["imgsz"] == row["imgsz"])]
    data.append(row)
    out.write_text(json.dumps(data, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=None)
    ap.add_argument("--quant", default="fp32")
    ap.add_argument("--imgsz", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config()
    if args.weights:
        imgsz = args.imgsz or int(Path(args.weights).stem.split("_")[-1])
        append_result(evaluate_model(args.weights, args.quant, imgsz, cfg), cfg)
        return

    for pt in sorted(Path(cfg["paths"]["weights"]).glob("*.pt")):
        imgsz = int(pt.stem.split("_")[-1])
        if already_evaluated(str(pt), imgsz, cfg):
            log.info("%s already evaluated — skipped", pt.name)
            continue
        append_result(evaluate_model(str(pt), "fp32", imgsz, cfg), cfg)
    log.info("Evaluation loop complete.")


if __name__ == "__main__":
    main()
