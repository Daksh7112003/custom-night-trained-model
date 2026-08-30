# Training Results — Thermal YOLO Human + Vehicle Detector

## Model Card

| Property | Value |
|----------|-------|
| **Model** | YOLO11n (nano) |
| **Repository** | YOLOv11-RGBT (`use_simotm="Gray"`, `channels=1`) |
| **Dataset** | Grayscale Thermal dataset (864 total images) |
| **Classes** | person (0), bicycle (1), car (2) |
| **Input resolution** | [1, 1, 640, 640] float32 |
| **ONNX file** | `models/thermal_human_yolo.onnx` |
| **ONNX size** | 10.0 MB |
| **ONNX opset** | 18 (C-API target: 12) |
| **NMS** | External (NOT in ONNX graph — Hailo compatible) |

---

## Training Run Summary

| Parameter | Value |
|-----------|-------|
| Epochs completed | 38 (Stopped by EarlyStopping at epoch 38) |
| Best epoch | Epoch 8 |
| Training time | 1.15 hours (CPU) |
| Optimizer | SGD (lr=0.01) |
| Final Box Loss | 2.98 |
| Final Cls Loss | 4.38 |
| Final DFL Loss | 2.74 |

---

## ONNX Runtime Verification

| Test | Status | Result |
|------|--------|--------|
| **ONNX Export** | ✅ PASS | Created `models/thermal_human_yolo.onnx` (10.0 MB) |
| **ONNX Load** | ✅ PASS | Input `[1, 1, 640, 640]`, Output `[1, 7, 8400]` |
| **Inference Test** | ✅ PASS | Detections active, FPS ~31-50 (CPU) |
| **Latency** | ✅ PASS | 20ms - 32ms per frame |
| **NMS Graph Check** | ✅ PASS | No NMS in graph (External NMS) |
| **Shape Check** | ✅ PASS | Static shape `[1, 1, 640, 640]` |

---

## Black-Hot vs White-Hot Thermal Mode

| Mode | Preprocessing | Pipeline |
|------|---------------|----------|
| **White-Hot** | Grayscale | `gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)` |
| **Black-Hot** | Inverted Grayscale | `gray = 255 - cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)` |

Both modes are fully supported by `infer_onnx.py` and `a10t_thermal_inference.py`.

---

## Viewpro A10T Deployment Commands

```bash
# 1. Validate ONNX model on image
python3 infer_onnx.py \
    --model models/thermal_human_yolo.onnx \
    --source dataset/thermal_human_vehicle/val/images/thermal_val_00087.jpg \
    --conf 0.01

# 2. Discover A10T RTSP streams (IP: 192.168.144.119)
python3 a10t_thermal_inference.py --discover --camera-ip 192.168.144.119

# 3. Live thermal stream detection (White-Hot)
python3 a10t_thermal_inference.py \
    --source rtsp://192.168.144.119:554/live/ch0 \
    --model models/thermal_human_yolo.onnx \
    --thermal-mode whitehot

# 4. Live thermal stream detection (Black-Hot)
python3 a10t_thermal_inference.py \
    --source rtsp://192.168.144.119:554/live/ch0 \
    --model models/thermal_human_yolo.onnx \
    --thermal-mode blackhot
```

---

## Hailo-8 Compatibility Summary

- ✅ **No embedded NMS** (external NMS on host CPU)
- ✅ **Static input tensor shape** (`[1, 1, 640, 640]`)
- ✅ **Float32 precision input**
- ✅ **Standard Conv/BN/ReLU/Concat ops**
- Ready for Hailo DFC compilation (`hailomz compile --hw-arch hailo8 --ckpt thermal_human_yolo.onnx`)
