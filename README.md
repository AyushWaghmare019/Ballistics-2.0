# football_detector — YOLO → STM32AI end-to-end pipeline

Single-class football detection (`class 0 = football`) trained on drone
aerial + broadcast footage, benchmarked across YOLOv8n/s/m × FP32/FP16/INT8
× 640/768/960, tracked with ByteTrack + gap filling, and exported for the
[STM32AI Model Zoo](https://github.com/STMicroelectronics/stm32ai-modelzoo).

## Quick start — everything in ONE run

```bash
pip install -r requirements.txt
# 1. drop your Roboflow export into dataset/train, dataset/valid, dataset/test
# 2. run the whole loop:
python run_pipeline.py            # full sweep
python run_pipeline.py --fast     # 5-epoch smoke test first (recommended)
```

The pipeline loops through: label merge → data.yaml → train all models ×
sizes → evaluate → export (ONNX/TFLite, FP32/FP16/INT8) → evaluate the
quantized variants → benchmark tables/plots → final recommendation in
`outputs/benchmarks/recommendation.md`.

Individual phases also run standalone:

```bash
python prepare_dataset.py
python train.py --model yolov8n.pt --imgsz 640
python evaluate.py --weights weights/yolov8n_640.pt
python export.py --weights weights/yolov8n_640.pt --stm32
python benchmark.py
python inference.py --weights weights/yolov8n_640.pt --source img.jpg
python video_inference.py --weights weights/yolov8n_640.pt \
    --source video.mp4 --output output.mp4
```

## Project layout

```
football_detector/
├── dataset/{train,valid,test}/   # you place data here
├── data.yaml                     # auto-generated single-class file
├── config.yaml                   # one config drives the whole loop
├── run_pipeline.py               # single-command orchestrator
├── prepare_dataset.py  train.py  evaluate.py  export.py  benchmark.py
├── inference.py  video_inference.py
├── quantization/quantize.py      # ONNX static INT8 (calibrated)
├── utils/                        # logger, config, dataset tools, smoother
├── models/  weights/  outputs/
```

## Design decisions (why the loop is built this way)

* **Train once per architecture, quantize at export.** FP16/INT8 are
  post-training conversions (TFLite full-integer PTQ with train-set
  calibration; ONNX static QDQ per-channel). This is the exact flow the
  STM32AI toolchain expects and avoids 3× redundant training.
* **Small-object first.** `copy_paste`, strong `scale`, mild rotation and
  perspective simulate drone altitude/yaw; `close_mosaic` stabilizes the
  final epochs; image-size sweep (640/768/960) finds the accuracy/latency
  knee for a tiny ball.
* **Tracking = ByteTrack + gap filling.** Comparison:

| Tracker  | Extra network | CPU cost | ID stability (1 ball) | Verdict |
|----------|---------------|----------|-----------------------|---------|
| SORT     | no            | lowest   | drops on misses       | ok      |
| OC-SORT  | no            | low      | good                  | good    |
| ByteTrack| no            | low      | best (uses low-conf boxes) | **chosen** |
| BoT-SORT | optional ReID | medium   | best, overkill        | heavy   |
| DeepSORT | ReID CNN      | high     | good                  | too heavy for MCU pipeline |

  ByteTrack recovers low-confidence detections (exactly the failure mode of
  a tiny fast-moving ball) with zero additional network. On top of it,
  `utils/box_smoother.py` adds EMA smoothing (no flicker) and
  constant-velocity extrapolation for up to `max_gap` missed frames — the
  ball **always** has a box.

## Recommended public datasets to combine

| Dataset | Source | Why |
|---|---|---|
| Your Roboflow export | Roboflow | base, already labeled |
| SoccerTrack | GitHub / paper "SoccerTrack" | **drone + fisheye aerial** full-pitch footage — closest to your target domain |
| SoccerNet (ball subset) | soccer-net.org | large-scale broadcast, ball annotations |
| DFL Bundesliga Data Shootout | Kaggle | broadcast clips, motion blur, small ball |
| Roboflow Universe "soccer-ball / football-detection" projects | Roboflow Universe | many small ready-to-merge YOLO sets |
| ISSIA-CNR Soccer | CNR | classic multi-camera pitch footage |

Recommended combination: **your Roboflow set + SoccerTrack (aerial) + one
Roboflow Universe soccer-ball set (broadcast)**. Export each from Roboflow
in *YOLOv8 txt* format into the same `dataset/` splits, then run
`prepare_dataset.py` — the merge script remaps every class id to 0, so any
mixture becomes compatible automatically. Verify availability/licenses on
each site before use.

## STM32 AI deployment (Model Zoo)

**Artifact:** `models/yolov8n_640_stm32256/…_tflite_int8.tflite`
(full-integer INT8, input 256×256 — generated automatically).

| Item | Value |
|---|---|
| Input | 256×256×3 (configurable via `stm32_export_size`), uint8/int8 NHWC |
| Normalization | training uses /255; INT8 model embeds scale+zero-point, feed raw uint8 frames |
| Preprocessing | resize (letterbox optional), RGB order |
| Postprocessing | YOLOv8 head decode + NMS on the MCU host side (the Model Zoo `object_detection` scripts provide ST's postprocess for yolov8-style heads) |
| Quantization | full-integer PTQ, per-channel weights, calibrated on train images |
| Supported ops | Conv2D, DepthwiseConv, Add, Concat, Resize, Sigmoid, MaxPool — all in the exported graph are supported by ST Edge AI Core; avoid dynamic shapes |
| Limitations | keep input ≤ 256 for STM32H7/N6 RAM budgets; single-class output keeps the head tiny; FP32/FP16 graphs are for host benchmarking only |

**Conversion / validation commands** (ST Edge AI Core / X-CUBE-AI CLI):

```bash
stedgeai analyze  -m models/yolov8n_640_stm32256/yolov8n_640_stm32256_tflite_int8.tflite --target stm32n6
stedgeai generate -m <same>.tflite --target stm32n6 --st-neural-art
stedgeai validate -m <same>.tflite --target stm32n6
```

**Model Zoo integration:** clone `stm32ai-modelzoo`, use the
`object_detection` use case, point its `user_config.yaml` at the tflite
file, set `class_names: [football]`, `input_size: [256, 256]`, and run its
`deployment` operation for your board (N6/H7 + camera). Confidence 0.20 +
the ByteTrack/gap-fill logic (portable C equivalent: EMA + constant
velocity, ~30 lines) reproduces the stable-box behavior on-device.

## Outputs

* `outputs/runs/<model>_<size>/` — training curves, PR curves, confusion matrix
* `outputs/benchmarks/results.{csv,md}` — full comparison table
  (mAP50, mAP50-95, P, R, F1, FPS, latency, params, GFLOPs, size, RAM est.,
  power score, STM32 compatibility, export time in `models/*/manifest.json`)
* `outputs/benchmarks/plots/` — mAP vs FPS, latency, size charts
* `outputs/benchmarks/recommendation.md` — Best Accuracy / Speed / Size /
  Power / **Overall** + final deployment pick with reasoning
* `outputs/videos/output.mp4` + `.csv` — per-frame
  `frame, time_ms, center_x, center_y, width, height, confidence`

## Expected outcome

On single-ball detection, YOLOv8n INT8 typically loses <1–2 mAP vs FP32
while being ~4× smaller and the only variant that fits STM32 RAM/power —
the benchmark quantifies this on *your* data, and `recommendation.md`
prints the exact winner. Prior expectation: **YOLOv8n INT8 TFLite @ 256**
(≈3 MB → ~1 MB flash, real-time on STM32N6 NPU, stable tracking via
ByteTrack + gap filling).
