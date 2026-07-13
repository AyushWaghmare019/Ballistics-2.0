# RUN ON JUPYTER — exact commands, in order

Copy-paste these into a JupyterLab **Terminal**. Nothing else is needed.

## 0. One-time cleanup (removes the broken TF experiment)

```bash
rm -rf ~/pylibs
unset PYTHONPATH
```

## 1. Install the zip (keeps your existing weights/dataset/runs)

Upload `football_detector_final.zip` to `nas-data/`, then:

```bash
cd ~/nas-data
unzip -o football_detector_final.zip
cd football_detector
```

`-o` overwrites only the code files; `weights/`, `dataset/`, `outputs/runs/`
are untouched (the zip ships them empty/absent).

## 2. Preflight (verifies + auto-repairs; safe to rerun)

```bash
python preflight.py
```

Read the output:
- It auto-recovers any missing `weights/*.pt` from `outputs/runs/*/weights/best.pt`.
- `FAIL` on a weight just means that combo will train — acceptable.
- `FAIL` on dataset or imports must be fixed before continuing.

## 3. Run the whole pipeline (background, survives tab close)

```bash
nohup python run_pipeline.py --video "../aerial_detector/drone (2).mp4" > run.log 2>&1 &
tail -f run.log
```

(Adjust the video path if yours differs: `ls ../aerial_detector/*.mp4`.)
Press Ctrl+C to stop *watching* the log — the run continues.

**If it was ever interrupted** (NAS drop, kernel restart): run the SAME
command again. State is in `outputs/pipeline_state.json`; completed stages
skip automatically. `--reset` forces a full redo (rarely needed).

## 4. Check progress / results

```bash
tail -20 run.log                                 # live status
cat outputs/benchmarks/recommendation.md         # winner + reasons
cat outputs/FINAL_REPORT.md                      # everything in one file
ls outputs/videos/                               # output.mp4 + output.csv
```

## 5. (Later, optional) TFLite INT8 for STM32 — do on Google Colab

The Jupyter venv cannot host TensorFlow. On Colab, upload
`weights/yolov8n_640.pt` + a zip of `dataset/` + `data.yaml`, then:

```python
!pip install -q ultralytics
from ultralytics import YOLO
YOLO("yolov8n_640.pt").export(format="tflite", int8=True, imgsz=256, data="data.yaml")
```

Download the produced `.tflite` — that is the STM32AI Model Zoo artifact.
Deployment details: README.md, "STM32 AI deployment" section.

## Troubleshooting one-liners

| Symptom | Fix |
|---|---|
| `numpy.dtype size changed` / TF import crash | step 0 wasn't done: `rm -rf ~/pylibs; unset PYTHONPATH` |
| `can't cd` | `find ~ -maxdepth 3 -type d -name football_detector` |
| Errno 5 on NAS during a stage | rerun step 3 — it resumes |
| a stage keeps re-running wrongly | `python run_pipeline.py --reset` then step 3 |
| video stage skipped | pass `--video <correct path>` and rerun step 3 |
