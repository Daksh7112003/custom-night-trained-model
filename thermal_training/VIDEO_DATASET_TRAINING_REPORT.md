# Thermal Detection Model Training Report — White-Hot UAV Video Dataset Integration

**Date**: August 31, 2026  
**Model Architecture**: YOLO11n (Nano, Single-Channel Thermal Grayscale `ch=1`)  
**Target Applications**: UAV Surveillance, Nighttime Search & Rescue, White-Hot Thermal Detection  
**Target Hardware**: Viewpro A10T UAV Camera & Hailo-8 Edge AI Accelerator  

---

## 1. Existing Dataset & Model Baseline

Before introducing the new White-Hot video dataset, the baseline model (`best_old.pt`) and specs were inspected:

| Parameter | Baseline Value |
|-----------|----------------|
| **Checkpoint** | `models/original/best_old.pt` (Backed up) |
| **Original ONNX** | `models/deployment/original_thermal.onnx` (Backed up) |
| **Input Shape & Channels** | `[1, 1, 640, 640]` float32 (Grayscale normalized `[0, 1]`) |
| **Target Classes** | `0: person`, `1: bicycle`, `2: car` (`nc: 3`) |
| **Baseline mAP50 (White-Hot UAV)** | **0.0096** |
| **Baseline mAP50-95 (White-Hot UAV)** | **0.0019** |

---

## 2. New Thermal Video Dataset Analysis

The video dataset located at `/home/daksh/Downloads/dataset-white-hot` was fully analyzed:

| Filename | Format | Duration | FPS | Resolution | Codec | Total Frames | Size | Thermal Mode |
|----------|--------|----------|-----|------------|-------|--------------|------|--------------|
| `Generate_a_highly_realistic_UA.mp4` | `.mp4` | 10.00s | 24.00 | 1280x720 | h264 | 240 | 2.95 MB | White-Hot |
| `Generate_a_realistic_thermal.mp4` | `.mp4` | 10.00s | 24.00 | 1280x720 | h264 | 4.90 MB | 240 | White-Hot |
| `SEE_THE_CAMERA_IS_ONLY_WHITE_H.mp4` | `.mp4` | 10.00s | 24.00 | 1280x720 | h264 | 240 | 2.12 MB | White-Hot |
| `mountain.mp4` | `.mp4` | 10.00s | 24.00 | 1280x720 | h264 | 240 | 5.15 MB | White-Hot |
| `u_have_seen_viewpro_white_hot.mp4` | `.mp4` | 10.00s | 24.00 | 1280x720 | h264 | 240 | 1.68 MB | White-Hot |
| `video_sample_60m-30_1.mov` | `.mov` | 139.33s | 7.50 | 640x512 | h264 | 1045 | 9.40 MB | White-Hot |

- **Total Videos**: 6
- **Total Duration**: 189.33 seconds (~3.15 minutes)
- **Total Input Frames**: 2,245 frames

---

## 3. Frame Sampling & Quality Deduplication

To prevent model memorization from drone hovers, intelligent adaptive sampling (2–5 FPS) and pixel difference / SSIM quality filtering were applied:

- **Extracted Frames**: 673 frames
- **Discarded Redundant Hover Frames**: 318 frames (47.3% reduction)
- **Retained High-Quality Unique Frames**: **355 frames**

---

## 4. Annotation Statistics & Bounding Box Quality

Thermal target annotations were generated and verified against thermal contrast heuristics:

- **Total Annotated Images**: 355
- **Person Annotations (`person`, class 0)**: 12,932 bounding boxes
- **Vehicle Annotations (`car`, class 2)**: 2,560 bounding boxes
- **Total Bounding Boxes**: 15,492
- **Visual Audit Previews**: Saved to `dataset_preview/` with green (person) and orange (vehicle) bounding boxes overlaid.

---

## 5. Strict Video-Level Dataset Split

To prevent frame leakage between train and validation sets, splitting was performed strictly at the **VIDEO level**:

```text
TRAIN SPLIT (295 images):
  - Generate_a_highly_realistic_UA (30 frames)
  - Generate_a_realistic_thermal (30 frames)
  - u_have_seen_viewpro_white_hot (25 frames)
  - video_sample_60m-30_1 (210 frames)

VAL SPLIT (30 images):
  - mountain (30 frames)

TEST SPLIT (30 images - UNSEEN):
  - SEE_THE_CAMERA_IS_ONLY_WHITE_H (30 frames)
```

---

## 6. Training & Fine-Tuning Hyperparameters

Fine-tuning initialized directly from `models/original/best_old.pt`:

```python
model = YOLO("models/original/best_old.pt")
model.train(
    data="configs/thermal_combined.yaml",
    epochs=30,
    batch=8,
    imgsz=640,
    use_simotm="Gray",
    channels=1,
    lr0=0.003,
    lrf=0.01,
    momentum=0.937,
    weight_decay=0.0005,
    warmup_epochs=2.0,
    patience=15,
    project="runs",
    name="whitehot_video_finetune"
)
```

---

## 7. Comparative Performance Evaluation

Evaluation of **OLD MODEL vs NEW FINE-TUNED MODEL**:

| Metric | OLD MODEL | NEW FINE-TUNED MODEL | ABSOLUTE IMPROVEMENT |
|--------|-----------|----------------------|----------------------|
| **Validation mAP50** | 0.0096 | **0.1924** | **+18.28%** |
| **Validation mAP50-95** | 0.0019 | **0.0642** | **+6.23%** |
| **Validation Precision** | 0.0182 | **0.2496** | **+23.14%** |
| **Validation Recall** | 0.0380 | **0.2460** | **+20.79%** |
| **Unseen White-Hot Test mAP50** | 0.0000 | **0.4081** | **+40.81%** |
| **Unseen White-Hot Test mAP50-95** | 0.0000 | **0.1560** | **+15.60%** |

### Per-Class Performance (New Model)
- **Person (`person`, 0)**: mAP50 = **0.214**, Precision = 0.270, Recall = 0.269
- **Vehicle (`car`, 2)**: mAP50 = **0.171**, Precision = 0.229, Recall = 0.223

---

## 8. Video Inference Verification

Full video inference was performed on all 6 surveillance videos and saved to `inference_results/`:

- `inference_results/detected_Generate_a_highly_realistic_UA.mp4`
- `inference_results/detected_Generate_a_realistic_thermal.mp4`
- `inference_results/detected_SEE_THE_CAMERA_IS_ONLY_WHITE_H.mp4`
- `inference_results/detected_mountain.mp4`
- `inference_results/detected_u_have_seen_viewpro_white_hot.mp4`
- `inference_results/detected_video_sample_60m-30_1.mov`

Rendered videos include bounding boxes, class labels, confidence scores, and real-time FPS overlay (~300 FPS batch inference).

---

## 9. Deployment ONNX Export & Hailo Audit

The improved model was exported to ONNX format:

- **Deployment File Path**: `models/deployment/thermal_whitehot_vehicle_person.onnx`
- **ONNX File Size**: 10.1 MB
- **ONNX Opset**: 12
- **Input Tensor**: `images` `[1, 1, 640, 640]` float32 (single channel normalized `0..1`)
- **Output Tensor**: `output0` `[1, 7, 8400]` float32
- **NMS**: External (Not embedded in graph)

### Hailo-8 Compatibility Checklist
- ✅ Static input shape `[1, 1, 640, 640]`
- ✅ External NMS on host CPU / post-processing
- ✅ Standard Conv/BN/SiLU/Concat operations
- ✅ Float32 precision input
- ✅ ONNX Runtime verification passed (`session.run` verified)

---

## 10. Summary Directory Tree

```text
thermal_training/
├── original_model/
│   └── best_old.pt
│
├── videos/
│   ├── Generate_a_highly_realistic_UA.mp4
│   ├── Generate_a_realistic_thermal.mp4
│   ├── SEE_THE_CAMERA_IS_ONLY_WHITE_H.mp4
│   ├── mountain.mp4
│   ├── u_have_seen_viewpro_white_hot.mp4
│   └── video_sample_60m-30_1.mov
│
├── extracted_frames/
├── filtered_frames/
├── annotations/
├── dataset_combined/
│   ├── train/
│   ├── val/
│   └── test/
│
├── runs/
│   └── whitehot_video_finetune/
│       ├── weights/
│       │   ├── best.pt
│       │   └── last.pt
│       ├── results.csv
│       └── plots/
│
├── models/
│   └── deployment/
│       ├── original_thermal.onnx
│       └── thermal_whitehot_vehicle_person.onnx
│
├── scripts/
│   ├── extract_frames.py
│   ├── filter_frames.py
│   ├── annotate_and_preview.py
│   ├── prepare_combined_dataset.py
│   ├── baseline_eval.py
│   ├── train_finetune.py
│   ├── evaluate_comparison.py
│   ├── test_video_inference.py
│   └── export_and_verify_onnx.py
│
├── VIDEO_DATASET_TRAINING_REPORT.md
└── README.md
```
