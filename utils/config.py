from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str | Path = None) -> dict:
    """Load config.yaml and resolve all paths relative to project root."""
    cfg_path = Path(path) if path else ROOT / "config.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    for key, val in cfg["paths"].items():
        p = ROOT / val
        p.mkdir(parents=True, exist_ok=True)
        cfg["paths"][key] = str(p)

    cfg["dataset"]["root"] = str(ROOT / cfg["dataset"]["root"])
    cfg["dataset"]["data_yaml"] = str(ROOT / cfg["dataset"]["data_yaml"])
    cfg["_root"] = str(ROOT)
    return cfg
