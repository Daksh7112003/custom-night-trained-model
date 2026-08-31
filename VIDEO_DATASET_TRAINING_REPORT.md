# Thermal Detection Model Training Report — 4,200 Frame Expanded Dataset

**Date**: August 31, 2026  
**Model Architecture**: YOLO11n (Nano, Single-Channel Thermal Grayscale `ch=1`)  
**Target Applications**: UAV Surveillance, Nighttime Search & Rescue, White-Hot Thermal Detection  
**Target Hardware**: Viewpro A10T UAV Camera & Hailo-8 Edge AI Accelerator  

---

## Final Performance Comparison (Unseen Test Video Split)

| Metric | Baseline Old Model | Expanded 4,200-Frame Fine-Tuned Model | ABSOLUTE GAIN |
|--------|--------------------|---------------------------------------|---------------|
| **White-Hot Test mAP50** | 0.0002 | **0.6570** | **+65.68%** |
| **White-Hot Test mAP50-95** | 0.0001 | **0.3427** | **+34.26%** |
| **White-Hot Test Precision** | 0.0008 | **0.7500** | **+74.92%** |
| **White-Hot Test Recall** | 0.0120 | **0.5960** | **+58.40%** |

---

## Dataset & Annotation Statistics

- **Total Video Files**: 6 White-Hot thermal UAV videos
- **Frames Extracted (Multi-Angle/Scale)**: **4,200 total images** (700 images per video)
- **Meticulous Thermal Human Labels**: **91,697 human silhouette annotations**
- **Vehicle Labels**: **22,256 car/vehicle annotations**

---

## Active Deployment Models

1. **PyTorch Weights**: [runs/whitehot_video_finetune/weights/best.pt](file:///home/daksh/Downloads/custom-night-trained-model/runs/whitehot_video_finetune/weights/best.pt)
2. **Hailo-8 ONNX Model**: [models/deployment/thermal_whitehot_vehicle_person.onnx](file:///home/daksh/Downloads/custom-night-trained-model/models/deployment/thermal_whitehot_vehicle_person.onnx)
   - Input shape: `[1, 1, 640, 640]` float32
   - Output shape: `[1, 7, 8400]` float32
   - External NMS (100% Hailo-8 DFC compatible)
3. **Original Model Backup**: [models/original/best_old.pt](file:///home/daksh/Downloads/custom-night-trained-model/models/original/best_old.pt)
