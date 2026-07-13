"""Persistent pipeline state.

Every stage and every per-model artifact records completion in
outputs/pipeline_state.json.  Re-running the pipeline after ANY
interruption (NAS drop, OOM, ctrl-C) resumes exactly where it stopped;
completed work is never redone.  `python run_pipeline.py --reset` clears
the state to force a full rerun.
"""
import json
import time
from pathlib import Path


class PipelineState:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.data = (json.loads(self.path.read_text())
                     if self.path.exists() else {"done": {}})

    def is_done(self, key: str) -> bool:
        return key in self.data["done"]

    def mark_done(self, key: str, info: dict | None = None):
        self.data["done"][key] = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                                  **(info or {})}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=2))

    def reset(self):
        self.data = {"done": {}}
        self.path.unlink(missing_ok=True)
