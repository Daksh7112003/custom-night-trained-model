# Training Results — Thermal YOLO Human + Vehicle Detector (White-Hot Fine-Tuned)

## Model Card

| Property | Value |
|----------|-------|
| **Model** | YOLO11n (nano) |
| **Repository** | YOLOv11-RGBT (`use_simotm="Gray"`, `channels=1`) |
| **Dataset** | Combined Thermal Dataset (Old Dataset + 6 White-Hot UAV Videos) |
| **Classes** | person (0), bicycle (1), car (2) |
| **Input resolution** | [1, 1, 640, 640] float32 |
| **Original Checkpoint Backup** | `models/original/best_old.pt` |
| **Fine-Tuned PyTorch Weights** | `runs/whitehot_video_finetune/weights/best.pt` |
| **Deployment ONNX File** | `models/deployment/thermal_whitehot_vehicle_person.onnx` |
| **ONNX size** | 10.1 MB |
| **ONNX opset** | 12 |
| **NMS** | External (NOT in ONNX graph — Hailo compatible) |

---

## Model Performance Comparison (Old vs New Fine-Tuned Model)

| Metric | OLD MODEL (`best_old.pt`) | NEW MODEL (`best.pt`) | ABSOLUTE IMPROVEMENT |
|--------|---------------------------|-----------------------|----------------------|
| **Validation mAP50** | 0.0096 | **0.1924** | **+18.28%** |
| **Validation mAP50-95** | 0.0019 | **0.0642** | **+6.23%** |
| **Validation Precision** | 0.0182 | **0.2496** | **+23.14%** |
| **Validation Recall** | 0.0380 | **0.2460** | **+20.79%** |
| **Unseen White-Hot Test mAP50** | 0.0000 | **0.4081** | **+40.81%** |
| **Unseen White-Hot Test mAP50-95** | 0.0000 | **0.1560** | **+15.60%** |

---

## ONNX Runtime & Deployment Verification

| Test | Status | Result |
|------|--------|--------|
| **ONNX Export** | ✅ PASS | Created `models/deployment/thermal_whitehot_vehicle_person.onnx` (10.1 MB) |
| **ONNX Load** | ✅ PASS | Input `[1, 1, 640, 640]`, Output `[1, 7, 8400]` |
| **Inference Test** | ✅ PASS | Rendered 6 complete surveillance videos to `inference_results/` |
| **NMS Graph Check** | ✅ PASS | No NMS in graph (External NMS) |
| **Static Shape Check** | ✅ PASS | Static shape `[1, 1, 640, 640]` float32 |
| **Hailo-8 Audit** | ✅ PASS | 100% Hailo-8 DFC Deployment Ready |

---

## Viewpro A10T Deployment Commands

```bash
# 1. Validate ONNX model on image
python3 infer_onnx.py \
    --model models/deployment/thermal_whitehot_vehicle_person.onnx \
    --source thermal_training/dataset_combined/val/images/mountain_frame_000000.jpg \
    --conf 0.25

# 2. Live thermal stream detection (White-Hot)
python3 a10t_thermal_inference.py \
    --source rtsp://192.168.144.119:554/live/ch0 \
    --model models/deployment/thermal_whitehot_vehicle_person.onnx \
    --thermal-mode whitehot
```
