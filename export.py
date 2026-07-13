"""Phase 4 — export loop (robust, idempotent).

Guarantees:
  • Backends detected ONCE up-front; unsupported formats (missing onnx2tf /
    tensorrt) are excluded from the job list — never attempted, never retried.
  • Ultralytics auto-install is disabled (no 'uv' permission loops).
  • Every artifact that already exists on disk is skipped (cache hit).
  • ONNX INT8 is quantized FROM the already-exported ONNX FP32 file —
    no duplicate export, calibration runs at most once per model.

Usage:
    python export.py
    python export.py --weights weights/yolov8n_640.pt --stm32
"""
import argparse
import json
import time
from pathlib import Path

from utils.backends import detect_backends          # sets YOLO_AUTOINSTALL=false
from utils import get_logger, load_config

log = get_logger("export")


def plan_jobs(backends: dict, imgsz: int, data_yaml: str) -> list[tuple[str, dict]]:
    """Job list filtered by available backends (pure function, testable)."""
    simplify = bool(backends.get("onnxslim"))
    jobs = [
        ("onnx_fp32", dict(format="onnx", imgsz=imgsz, simplify=simplify, opset=13)),
        ("onnx_fp16", dict(format="onnx", imgsz=imgsz, simplify=simplify, opset=13, half=True)),
    ]
    if backends.get("onnxruntime"):
        jobs.append(("onnx_int8", None))            # derived from onnx_fp32
    if backends.get("tflite"):
        jobs += [
            ("tflite_fp32", dict(format="tflite", imgsz=imgsz)),
            ("tflite_fp16", dict(format="tflite", imgsz=imgsz, half=True)),
            ("tflite_int8", dict(format="tflite", imgsz=imgsz, int8=True, data=data_yaml)),
        ]
    if backends.get("tensorrt"):
        jobs.append(("tensorrt", dict(format="engine", imgsz=imgsz, half=True)))
    return jobs


def export_all(pt_path: str, cfg: dict, backends: dict, stm32: bool = False) -> dict:
    from ultralytics import YOLO                     # after autoinstall disabled

    stem = Path(pt_path).stem
    imgsz = cfg["stm32_export_size"] if stm32 else int(stem.split("_")[-1])
    tag = f"{stem}_stm32{imgsz}" if stm32 else stem
    dst = Path(cfg["paths"]["exports"]) / tag
    dst.mkdir(parents=True, exist_ok=True)
    man_path = dst / "manifest.json"
    manifest = (json.loads(man_path.read_text()) if man_path.exists()
                else {"source": pt_path, "imgsz": imgsz, "exports": {}})

    ext = {"onnx_fp32": ".onnx", "onnx_fp16": ".onnx", "onnx_int8": ".onnx",
           "tflite_fp32": ".tflite", "tflite_fp16": ".tflite",
           "tflite_int8": ".tflite", "tensorrt": ".engine"}

    for name, kw in plan_jobs(backends, imgsz, cfg["dataset"]["data_yaml"]):
        final = dst / f"{tag}_{name}{ext[name]}"
        if final.exists():                           # ---- cache hit ----
            log.info("%s exists — skipped (cached)", final.name)
            manifest["exports"].setdefault(
                name, {"path": str(final),
                       "size_mb": round(final.stat().st_size / 1e6, 2)})
            continue
        try:
            t0 = time.perf_counter()
            if name == "onnx_int8":                  # derive, don't re-export
                src = manifest["exports"].get("onnx_fp32", {}).get("path")
                if not src or not Path(src).exists():
                    raise RuntimeError("onnx_fp32 artifact missing")
                from quantization.quantize import quantize_onnx_static
                quantize_onnx_static(src, str(final),
                                     cfg["dataset"]["root"], imgsz)
            else:
                out = YOLO(pt_path).export(**kw, verbose=False)
                Path(out).replace(final)
            manifest["exports"][name] = {
                "path": str(final),
                "export_time_s": round(time.perf_counter() - t0, 1),
                "size_mb": round(final.stat().st_size / 1e6, 2),
            }
            log.info("%s -> %s (%.2f MB)", name, final.name,
                     final.stat().st_size / 1e6)
        except Exception as ex:
            log.warning("%s failed: %s", name, str(ex).splitlines()[0])
            manifest["exports"][name] = {"skipped": str(ex).splitlines()[0]}
        man_path.write_text(json.dumps(manifest, indent=2))

    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=None)
    ap.add_argument("--stm32", action="store_true")
    ap.add_argument("--refresh-backends", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    backends = detect_backends(cfg["paths"]["outputs"], args.refresh_backends)
    weights = ([args.weights] if args.weights
               else sorted(str(p) for p in Path(cfg["paths"]["weights"]).glob("*.pt")))
    for w in weights:
        export_all(w, cfg, backends)
        if args.stm32 or "yolov8n" in w:
            export_all(w, cfg, backends, stm32=True)
    log.info("Export loop complete.")


if __name__ == "__main__":
    main()
