"""ONE-COMMAND PIPELINE — resumable, idempotent, backend-aware.

    python run_pipeline.py                 # runs / resumes everything
    python run_pipeline.py --reset         # forget state, redo all stages
    python run_pipeline.py --fast          # smoke run (yolov8n@640, 5 epochs)
    python run_pipeline.py --video path.mp4  # set/override stage-8 input

Stages (each auto-skips if already completed — state in
outputs/pipeline_state.json, artifacts double-checked on disk):

  1. dataset validation        (merge classes -> football, data.yaml)
  2. training                  (skips trained runs, resumes interrupted ones)
  3. evaluation (fp32)         (skips already-evaluated weights)
  4. export                    (backend-gated, cached artifacts)
  5. quantization eval         (int8/fp16 variants that actually exist)
  6. benchmark                 (tables + plots)
  7. recommendation            (best per category + overall winner)
  8. video inference           (winner model, skipped cleanly if no video)
  9. tracking summary          (continuity stats from the CSV)
 10. final report              (outputs/FINAL_REPORT.md)
"""
import argparse
import csv
import json
import sys
from pathlib import Path

from utils import get_logger, load_config
from utils.backends import detect_backends           # disables YOLO autoinstall
from utils.state import PipelineState

log = get_logger("pipeline")


# ----------------------------------------------------------------- stages
def stage_dataset(cfg, state):
    from utils.dataset_tools import (generate_data_yaml,
                                     merge_labels_to_single_class,
                                     validate_dataset)
    merge_labels_to_single_class(cfg["dataset"]["root"])
    generate_data_yaml(cfg["dataset"]["root"], cfg["dataset"]["data_yaml"],
                       cfg["dataset"]["class_name"])
    if not validate_dataset(cfg["dataset"]["root"]):
        log.error("Dataset invalid/empty — place data in dataset/ first.")
        sys.exit(1)


def stage_train(cfg, state):
    from train import train_one
    for m in cfg["models"]:
        for s in cfg["image_sizes"]:
            train_one(m, s, cfg)                     # itself idempotent/resumable


def stage_eval_fp32(cfg, state):
    from evaluate import already_evaluated, append_result, evaluate_model
    weights = sorted(Path(cfg["paths"]["weights"]).glob("*.pt"))
    if not weights:
        log.error("No trained weights found."); sys.exit(1)
    for pt in weights:
        imgsz = int(pt.stem.split("_")[-1])
        if already_evaluated(str(pt), imgsz, cfg):
            log.info("%s already evaluated — skipped", pt.name); continue
        append_result(evaluate_model(str(pt), "fp32", imgsz, cfg), cfg)


def stage_export(cfg, state):
    from export import export_all
    backends = detect_backends(cfg["paths"]["outputs"])
    for pt in sorted(Path(cfg["paths"]["weights"]).glob("*.pt")):
        export_all(str(pt), cfg, backends)
        if "yolov8n" in pt.stem:
            export_all(str(pt), cfg, backends, stm32=True)


def stage_eval_quant(cfg, state):
    # collect candidates first; import heavy deps only if there is work
    todo = []
    for man_path in Path(cfg["paths"]["exports"]).glob("*/manifest.json"):
        man = json.loads(man_path.read_text())
        if "stm32" in man_path.parent.name:          # tiny-input variant: deploy-only
            continue
        for name, quant in (("tflite_fp16", "fp16"), ("tflite_int8", "int8"),
                            ("onnx_int8", "int8")):
            p = man["exports"].get(name, {}).get("path")
            if p and Path(p).exists():
                todo.append((p, quant, man["imgsz"]))
    if not todo:
        log.info("No quantized artifacts to evaluate — skipped.")
        return
    from evaluate import already_evaluated, append_result, evaluate_model
    for p, quant, imgsz in todo:
        if already_evaluated(p, imgsz, cfg):
            continue
        try:
            append_result(evaluate_model(p, quant, imgsz, cfg), cfg)
        except Exception as ex:
            log.warning("eval %s failed: %s", Path(p).name,
                        str(ex).splitlines()[0])


def stage_benchmark(cfg, state):
    import benchmark
    benchmark.main()


def stage_recommendation(cfg, state):
    rec = Path(cfg["paths"]["benchmarks"]) / "recommendation.md"
    if not rec.exists():
        raise RuntimeError("recommendation.md missing — benchmark stage failed")
    log.info("Recommendation ready -> %s", rec)


def pick_video_weights(cfg) -> str | None:
    """Configured weights > benchmark winner (.pt only) > smallest nano."""
    if cfg["video"].get("weights"):
        return cfg["video"]["weights"]
    res = Path(cfg["paths"]["benchmarks"]) / "results.json"
    if res.exists():
        rows = [r for r in json.loads(res.read_text())
                if r["path"].endswith(".pt")]
        if rows:
            return max(rows, key=lambda r: r.get("mAP50_95", 0))["path"]
    pts = sorted(Path(cfg["paths"]["weights"]).glob("yolov8n_*.pt"))
    return str(pts[0]) if pts else None


def stage_video(cfg, state):
    src = cfg["video"].get("source")
    if not src or not Path(src).exists():
        log.warning("No input video configured/found — stage 8 skipped "
                    "cleanly. Set video.source in config.yaml or pass "
                    "--video path.mp4, then rerun.")
        return False                                # not done: retry next run
    weights = pick_video_weights(cfg)
    if not weights:
        raise RuntimeError("No weights available for video inference")
    out = Path(cfg["_root"]) / cfg["video"]["output"]
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        log.info("%s exists — video stage skipped (cached)", out); return
    import subprocess
    imgsz = int(Path(weights).stem.split("_")[-1]) \
        if Path(weights).stem.split("_")[-1].isdigit() else 640
    subprocess.run([sys.executable, "video_inference.py",
                    "--weights", weights, "--source", src,
                    "--output", str(out), "--imgsz", str(imgsz)],
                   check=True, cwd=cfg["_root"])


def stage_tracking_summary(cfg, state):
    csv_path = (Path(cfg["_root"]) / cfg["video"]["output"]).with_suffix(".csv")
    summary = {"video_processed": csv_path.exists()}
    if csv_path.exists():
        rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
        boxed = [r for r in rows if r["center_x"]]
        pred = [r for r in boxed if r.get("predicted") == "1"]
        summary.update(
            frames=len(rows), frames_with_box=len(boxed),
            coverage_pct=round(100 * len(boxed) / max(len(rows), 1), 1),
            gap_filled_frames=len(pred),
            mean_confidence=round(sum(float(r["confidence"]) for r in boxed)
                                  / max(len(boxed), 1), 3),
        )
        log.info("Tracking: %s%% frame coverage (%s/%s), %s gap-filled",
                 summary["coverage_pct"], len(boxed), len(rows), len(pred))
    out = Path(cfg["paths"]["benchmarks"]) / "tracking_summary.json"
    out.write_text(json.dumps(summary, indent=2))


def stage_final_report(cfg, state):
    b = Path(cfg["paths"]["benchmarks"])
    parts = ["# Football Detector — Final Report\n"]
    for title, f in (("Benchmark Results", "results.md"),
                     ("Highlights & Recommendation", "recommendation.md")):
        p = b / f
        if p.exists():
            parts += [f"\n## {title}\n", p.read_text()]
    ts = b / "tracking_summary.json"
    if ts.exists():
        parts += ["\n## Tracking Summary\n```json\n", ts.read_text(), "\n```\n"]
    parts.append("\n## STM32 Deployment\nSee README.md — artifact: "
                 "models/*_stm32256/*_tflite_int8.tflite (or ONNX INT8 + "
                 "Colab TFLite conversion when the tflite backend is "
                 "unavailable locally).\n")
    report = Path(cfg["_root"]) / "outputs" / "FINAL_REPORT.md"
    report.write_text("".join(parts))
    log.info("FINAL REPORT -> %s", report)


STAGES = [
    ("1_dataset", stage_dataset),
    ("2_train", stage_train),
    ("3_eval_fp32", stage_eval_fp32),
    ("4_export", stage_export),
    ("5_eval_quant", stage_eval_quant),
    ("6_benchmark", stage_benchmark),
    ("7_recommendation", stage_recommendation),
    ("8_video", stage_video),
    ("9_tracking_summary", stage_tracking_summary),
    ("10_final_report", stage_final_report),
]
# stages whose outputs must refresh whenever upstream results change
ALWAYS_RUN = {"6_benchmark", "7_recommendation", "9_tracking_summary",
              "10_final_report"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--reset", action="store_true")
    ap.add_argument("--video", default=None, help="input video for stage 8")
    ap.add_argument("--skip-train", action="store_true",
                    help="(compat) training is auto-skipped when weights exist")
    args = ap.parse_args()

    cfg = load_config()
    if args.fast:
        cfg["models"], cfg["image_sizes"] = ["yolov8n.pt"], [640]
        cfg["train"]["epochs"] = 5
    if args.video:
        cfg["video"]["source"] = args.video

    state = PipelineState(Path(cfg["paths"]["outputs"]) / "pipeline_state.json")
    if args.reset:
        state.reset()
        log.info("State reset — full rerun.")

    for name, fn in STAGES:
        if state.is_done(name) and name not in ALWAYS_RUN:
            log.info("[%s] already completed — skipped", name)
            continue
        log.info("[%s] running…", name)
        if fn(cfg, state) is not False:              # False = retry next run
            state.mark_done(name)
    log.info("PIPELINE COMPLETE ✔  outputs/FINAL_REPORT.md")


if __name__ == "__main__":
    main()
