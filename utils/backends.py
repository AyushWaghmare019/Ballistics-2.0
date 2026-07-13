"""Export-backend detection.

Probes every optional export dependency EXACTLY ONCE per run (cached to
outputs/backends.json), so unavailable formats are skipped up-front with a
single clean warning instead of failing repeatedly.  Heavy/fragile imports
(tensorflow, onnx2tf) are probed in a SUBPROCESS so a broken installation
(e.g. numpy ABI conflicts) can never crash the pipeline itself.

Also disables Ultralytics auto-install globally (YOLO_AUTOINSTALL=false)
— set BEFORE any ultralytics import, so no more 'uv permission denied'
retry loops.
"""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

# must be set before ultralytics is imported anywhere in the process
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

from .logger import get_logger

log = get_logger("backends")


def _importable(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def _subprocess_import_ok(modules: str) -> bool:
    """Probe fragile packages in an isolated interpreter (broken installs
    raise on import — that must not kill the pipeline)."""
    try:
        r = subprocess.run(
            [sys.executable, "-c", f"import {modules}"],
            capture_output=True, timeout=120,
        )
        return r.returncode == 0
    except Exception:
        return False


def detect_backends(cache_dir: str, refresh: bool = False) -> dict:
    cache = Path(cache_dir) / "backends.json"
    if cache.exists() and not refresh:
        return json.loads(cache.read_text())

    b = {
        "onnx": _importable("onnx"),
        "onnxruntime": _importable("onnxruntime"),
        "onnxslim": _importable("onnxslim"),
        "tensorrt": _importable("tensorrt"),
        # tflite chain: BOTH must import cleanly (real import, isolated)
        "tflite": (_importable("onnx2tf") and _importable("tensorflow")
                   and _subprocess_import_ok("onnx2tf, tensorflow")),
    }
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(b, indent=2))

    for name, dep in (("TFLite", "tflite"), ("TensorRT", "tensorrt")):
        if not b[dep]:
            log.warning("%s backend unavailable — those exports will be "
                        "skipped (this warning appears once).", name)
    if not b["onnxslim"]:
        log.warning("onnxslim unavailable — ONNX exported without "
                    "simplification (functionally identical).")
    log.info("Backends: %s", {k: v for k, v in b.items()})
    return b
