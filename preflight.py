"""Preflight check — run this FIRST on the Jupyter server.

Verifies environment, dataset and trained weights, auto-repairs what it
can (recovers best.pt from interrupted runs), and prints PASS/FAIL with
the exact fix for anything wrong.  Safe to run any number of times.

    python preflight.py
"""
import importlib.util
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ok = True


def check(name, passed, fix=""):
    global ok
    print(f"  [{'PASS' if passed else 'FAIL'}] {name}" + ("" if passed else f"  -> {fix}"))
    ok = ok and passed
    return passed


print("== 1. Environment ==")
pp = os.environ.get("PYTHONPATH", "")
check("PYTHONPATH clean (no ~/pylibs)", "pylibs" not in pp,
      "run: unset PYTHONPATH")
check("no leftover ~/pylibs dir", not (Path.home() / "pylibs").exists(),
      "run: rm -rf ~/pylibs")
for mod in ("torch", "ultralytics", "cv2", "numpy", "pandas",
            "matplotlib", "yaml", "tqdm", "onnxruntime"):
    check(f"import {mod}", importlib.util.find_spec(mod) is not None,
          f"pip install {mod}")

print("== 2. GPU ==")
try:
    import torch
    check("CUDA available", torch.cuda.is_available(),
          "GPU not visible — pipeline will run on CPU (slow but works)")
except Exception as e:
    check("torch imports", False, str(e))

print("== 3. Dataset ==")
IMG = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
for split in ("train", "valid", "test"):
    d = ROOT / "dataset" / split
    n = sum(1 for p in d.rglob("*") if p.suffix.lower() in IMG) if d.exists() else 0
    check(f"dataset/{split}: {n} images", n > 0,
          "place images/labels here (or fix dataset.root in config.yaml)")

print("== 4. Trained weights (auto-repair) ==")
import yaml
cfg = yaml.safe_load(open(ROOT / "config.yaml"))
expected = [f"{Path(m).stem}_{s}" for m in cfg["models"] for s in cfg["image_sizes"]]
for name in expected:
    dst = ROOT / "weights" / f"{name}.pt"
    if not dst.exists():
        src = ROOT / "outputs" / "runs" / name / "weights" / "best.pt"
        if src.exists():
            dst.parent.mkdir(exist_ok=True)
            shutil.copy2(src, dst)
            print(f"  [FIX ] recovered {dst.name} from {src}")
    check(f"weights/{name}.pt", dst.exists(),
          f"will be TRAINED from scratch by the pipeline (fine, just slow)")

print("== 5. Video input ==")
vid = cfg.get("video", {}).get("source")
if vid:
    check(f"video source {vid}", (ROOT / vid).exists() or Path(vid).exists(),
          "fix path or pass --video to run_pipeline.py")
else:
    print("  [INFO] no video configured — pass --video <path> to run_pipeline.py")

print("\n" + ("ALL CHECKS PASSED — run:  python run_pipeline.py --video <your.mp4>"
              if ok else
              "FIX THE ITEMS ABOVE, rerun preflight. (FAILed weights are OK — "
              "they just mean that combo will train.)"))
sys.exit(0 if ok else 1)
