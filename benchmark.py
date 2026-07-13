"""Phase 5 — benchmark aggregation & final recommendation.

Reads outputs/benchmarks/results.json (written by evaluate.py, which is
also run against the exported/quantized variants by run_pipeline.py) and
produces:

  • results.csv + results.md   — full comparison table
  • plots: mAP vs FPS, size vs mAP, latency bars, per-quant accuracy loss
  • highlights: Best Accuracy / Speed / Size / Power / Overall
  • final deployment recommendation (weighted embedded-AI score)

Usage:
    python benchmark.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from utils import get_logger, load_config

log = get_logger("benchmark")

STM32_COMPAT = {"tflite_int8": "excellent", "int8": "excellent",
                "fp16": "partial", "fp32": "no (too large)"}


def load_results(cfg) -> pd.DataFrame:
    f = Path(cfg["paths"]["benchmarks"]) / "results.json"
    if not f.exists():
        raise SystemExit("No results.json — run evaluate.py first.")
    df = pd.DataFrame(json.loads(f.read_text()))
    df["stm32"] = df["quant"].map(lambda q: STM32_COMPAT.get(q, "partial"))
    return df.sort_values(["model", "imgsz", "quant"]).reset_index(drop=True)


def embedded_score(df: pd.DataFrame) -> pd.Series:
    """Weighted score for the embedded deployment goal (higher = better)."""
    n = lambda s: (s - s.min()) / (s.max() - s.min() + 1e-9)
    base = (0.35 * n(df["mAP50_95"]) +
            0.20 * n(df["fps"]) +
            0.15 * (1 - n(df["size_mb"])) +
            0.15 * (1 - n(df["ram_est_mb"])) +
            0.15 * (1 - n(df["power_score"])))
    # deployment gate: non-deployable precisions are heavily penalized
    compat = df["stm32"].map({"excellent": 1.0, "partial": 0.6}).fillna(0.3)
    return base * compat


def make_plots(df: pd.DataFrame, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    lbl = df["model"] + "_" + df["imgsz"].astype(str) + "_" + df["quant"]

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(df["fps"], df["mAP50_95"], s=df["size_mb"] * 8, alpha=0.7)
    for x, y, t in zip(df["fps"], df["mAP50_95"], lbl):
        ax.annotate(t, (x, y), fontsize=7)
    ax.set_xlabel("FPS"); ax.set_ylabel("mAP50-95")
    ax.set_title("Accuracy vs Speed (bubble = model size)")
    fig.savefig(out / "map_vs_fps.png", dpi=160, bbox_inches="tight"); plt.close(fig)

    for col, fname in (("latency_ms", "latency.png"), ("size_mb", "size.png"),
                       ("mAP50", "map50.png")):
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar(lbl, df[col]); ax.set_ylabel(col)
        plt.xticks(rotation=75, fontsize=7)
        fig.savefig(out / fname, dpi=160, bbox_inches="tight"); plt.close(fig)
    log.info("Plots -> %s", out)


def main():
    cfg = load_config()
    df = load_results(cfg)
    df["embedded_score"] = embedded_score(df).round(4)
    bdir = Path(cfg["paths"]["benchmarks"])

    cols = ["model", "quant", "imgsz", "mAP50", "mAP50_95", "precision",
            "recall", "f1", "fps", "latency_ms", "params", "gflops",
            "size_mb", "ram_est_mb", "power_score", "stm32", "embedded_score"]
    table = df[cols]
    table.to_csv(bdir / "results.csv", index=False)
    (bdir / "results.md").write_text(table.to_markdown(index=False))
    print("\n" + table.to_markdown(index=False) + "\n")

    make_plots(df, bdir / "plots")

    best = {
        "Best Accuracy": df.loc[df["mAP50_95"].idxmax()],
        "Best Speed": df.loc[df["fps"].idxmax()],
        "Best Size": df.loc[df["size_mb"].idxmin()],
        "Best Power": df.loc[df["power_score"].idxmin()],
        "Best Overall": df.loc[df["embedded_score"].idxmax()],
    }
    lines = ["# Benchmark Highlights\n"]
    for k, r in best.items():
        s = f"**{k}** -> {r['model']} {r['quant']} @{r['imgsz']} " \
            f"(mAP50-95={r['mAP50_95']}, {r['fps']} FPS, {r['size_mb']} MB)"
        lines.append(s); log.info(s)

    win = best["Best Overall"]
    rec = (f"\n# Final Recommendation\n\nDeploy **{win['model']} {win['quant']} "
           f"@ {win['imgsz']}**.\n\nIt maximizes the embedded score "
           f"(accuracy 35% / FPS 20% / size 15% / RAM 15% / power 15%): "
           f"mAP50={win['mAP50']}, mAP50-95={win['mAP50_95']}, "
           f"{win['fps']} FPS, {win['latency_ms']} ms, {win['size_mb']} MB, "
           f"STM32 compatibility: {win['stm32']}. INT8 full-integer TFLite is "
           f"the artifact accepted by the STM32AI Model Zoo; the small-input "
           f"STM32 export (see models/*_stm32*) minimizes RAM and power while "
           f"tracking + gap-filling recovers small-object misses at runtime.")
    (bdir / "recommendation.md").write_text("\n".join(lines) + rec)
    log.info("Recommendation -> %s", bdir / "recommendation.md")


if __name__ == "__main__":
    main()
