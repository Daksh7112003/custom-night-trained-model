# Thermal YOLO — Human + Vehicle Detection System
## Viewpro A10T UAV Thermal Camera

[![Model](https://img.shields.io/badge/Model-YOLO11n_Thermal-blue)](models/thermal_human_yolo.onnx)
[![Input](https://img.shields.io/badge/Input-1ch_Grayscale_Thermal-orange)](configs/yolo11n-thermal.yaml)
[![Classes](https://img.shields.io/badge/Classes-person_bicycle_car-green)](configs/thermal_human_vehicle.yaml)

A complete thermal-only YOLO detection pipeline built on [YOLOv11-RGBT](https://github.com/wandahangFY/YOLOv11-RGBT), targeting human and vehicle detection from the **Viewpro A10T** UAV thermal camera.

---

## Pipeline

```
Viewpro A10T Camera
      ↓ (RTSP thermal stream / video file)
Frame Capture
      ↓
BGR → GRAY (thermal intensity extraction)
      ↓ [optional: 255-gray for black-hot mode]
Resize 640×640
      ↓
Normalize [0,255] → [0.0,1.0]
      ↓
YOLO11n (1-channel, Gray mode)
      ↓
External NMS (IoU=0.45)
      ↓
Human + Vehicle Bounding Boxes
```

---

## Model Architecture

| Property | Value |
|----------|-------|
| **Architecture** | YOLO11n (nano) |
| **Framework** | YOLOv11-RGBT (`use_simotm="Gray"`) |
| **Input channels** | 1 (single-channel grayscale thermal) |
| **Input size** | 640×640 |
| **Input dtype** | float32, normalized [0.0, 1.0] |
| **Classes** | person (0), bicycle (1), car (2) |
| **Parameters** | ~2.59M |
| **GFLOPs** | 6.38 |
| **ONNX opset** | 12 |
| **NMS** | External (not in ONNX graph) |

---

## Files

| File | Purpose |
|------|---------|
| `train_thermal.py` | Train thermal YOLO model |
| `export_onnx.py` | Export trained weights to ONNX |
| `infer_onnx.py` | Validate ONNX model + run inference |
| `a10t_thermal_inference.py` | Real-time camera inference |
| `prepare_dataset.py` | Dataset preparation |
| `models/thermal_human_yolo.onnx` | **Final deployable model** |
| `configs/yolo11n-thermal.yaml` | Model architecture config |
| `configs/thermal_human_vehicle.yaml` | Dataset config |
| `RESULTS.md` | Training metrics |
| `ENVIRONMENT.md` | Environment setup guide |

---

## Quick Start

### 1. Install Dependencies

```bash
# Activate the project venv
cd /home/daksh/yolo11-detection
source venv/bin/activate

# Install if needed
pip install torch torchvision ultralytics onnx onnxruntime timm einops efficientnet_pytorch tqdm
```

### 2. Prepare Dataset

```bash
cd /home/daksh/thermal
PYTHONPATH=/home/daksh/yolo11-detection/YOLOv11-RGBT python3 prepare_dataset.py
```

### 3. Train the Model

```bash
PYTHONPATH=/home/daksh/yolo11-detection/YOLOv11-RGBT python3 train_thermal.py \
    --model /home/daksh/yolo11-detection/YOLOv11-RGBT/ultralytics/cfg/models/11/yolo11-gray.yaml \
    --data configs/thermal_human_vehicle.yaml \
    --epochs 100 --batch 8 --device cpu
```

### 4. Export to ONNX

```bash
PYTHONPATH=/home/daksh/yolo11-detection/YOLOv11-RGBT python3 export_onnx.py \
    --weights runs/thermal/thermal_human_vehicle/weights/best.pt \
    --output models/thermal_human_yolo.onnx
```

### 5. Validate ONNX

```bash
python3 infer_onnx.py \
    --source /home/daksh/Downloads/GENERATE_A_DAY_VIDEO_NOW.mp4 \
    --model models/thermal_human_yolo.onnx \
    --thermal-mode whitehot \
    --save-frames
```

### 6. Run on Test Video

```bash
python3 a10t_thermal_inference.py \
    --source /home/daksh/Downloads/GENERATE_A_DAY_VIDEO_NOW.mp4 \
    --model models/thermal_human_yolo.onnx \
    --thermal-mode whitehot \
    --show \
    --save-video results/detected_output.mp4
```

### 7. Run on A10T Camera

```bash
# Auto-discover camera stream
python3 a10t_thermal_inference.py --discover --camera-ip 192.168.144.119

# Run on discovered stream
python3 a10t_thermal_inference.py \
    --source rtsp://192.168.144.119:554/live/ch0 \
    --model models/thermal_human_yolo.onnx \
    --thermal-mode whitehot
```

---

## Thermal Mode Selection

The A10T camera outputs a **false-color BGR stream** (iron/rainbow palette).

```python
# Extract thermal intensity from false-color frame
gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)

# White-hot: bright pixels = hot objects (human = bright)
# → use gray directly

# Black-hot: dark pixels = hot objects (human = dark)
# → invert: gray = 255 - gray
```

Toggle thermal mode at runtime:
- `--thermal-mode whitehot` (default)
- `--thermal-mode blackhot`
- Press `b` in the live window to toggle

---

## ONNX Inference Specification

```
Input:
  Name:   images
  Shape:  [1, 1, 640, 640]
  Dtype:  float32
  Range:  [0.0, 1.0]

Preprocessing:
  1. bgr_frame = cv2.VideoCapture(...).read()
  2. gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
  3. [if black-hot] gray = 255 - gray
  4. img = cv2.resize(gray, (640, 640))
  5. tensor = img[None, None, :, :].astype(np.float32) / 255.0

Output:
  Name:   output0
  Shape:  [1, 5, 8400]   # 4 bbox + 1 class_score × 8400 anchors
  
  (For 3 classes: [1, 7, 8400])
  
Post-processing:
  preds = output[0].T        # [8400, 5]
  boxes = preds[:, :4]       # cx, cy, w, h normalized
  scores = preds[:, 4:]      # class scores
  # Apply threshold, convert to pixel coords, NMS
```

---

## Hailo-8 Deployment (Future)

The ONNX is designed for Hailo compatibility:
- ✅ No embedded NMS
- ✅ Static input shape
- ✅ Float32 (Hailo quantizes)
- ✅ Standard ops (Conv, BN, ReLU, Upsample, Concat)
- ✅ Opset 12

```bash
# After getting Hailo DFC:
hailomz compile --hw-arch hailo8 \
    --ckpt models/thermal_human_yolo.onnx \
    --calib-path dataset/thermal_human_vehicle/val/images
```

---

## Repository Reference

This project uses [YOLOv11-RGBT](https://github.com/wandahangFY/YOLOv11-RGBT) with:
- `use_simotm="Gray"` — single-channel 8-bit grayscale thermal input
- `channels=1` — 1-channel model input
- `yolo11-gray.yaml` — model config with `ch: 1`

For COCO annotation conversion, use `prepare_dataset.py --coco-json`.

---

## Contact

Camera: Viewpro A10T | IP: 192.168.144.119  
Framework: YOLOv11-RGBT (wandahangFY)  
