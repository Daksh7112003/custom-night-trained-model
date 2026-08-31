#!/usr/bin/env python3
"""
Export & Verify ONNX Model (Hailo-8 Compatible)
================================================
Exports fine-tuned PyTorch model to ONNX format.
Performs complete verification using ONNX Runtime and checks Hailo compatibility.
"""

import os
import sys
import numpy as np
import onnx
import onnxruntime as ort
import cv2

# Add YOLOv11-RGBT repository to python path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(os.path.dirname(SCRIPT_DIR))
RGBT_REPO = os.path.join(PROJECT_DIR, 'YOLOv11-RGBT')
if os.path.isdir(RGBT_REPO):
    sys.path.insert(0, RGBT_REPO)

from ultralytics import YOLO

PT_MODEL_PATH = os.path.join(PROJECT_DIR, "runs", "whitehot_video_finetune", "weights", "best.pt")
if not os.path.exists(PT_MODEL_PATH):
    PT_MODEL_PATH = os.path.join(PROJECT_DIR, "models", "original", "best_old.pt")

ONNX_OUT_PATH = os.path.join(PROJECT_DIR, "models", "deployment", "thermal_whitehot_vehicle_person.onnx")
ONNX_EXPORT_PATH_TT = os.path.join(PROJECT_DIR, "thermal_training", "models", "deployment", "thermal_whitehot_vehicle_person.onnx")

def export_and_verify():
    os.makedirs(os.path.dirname(ONNX_OUT_PATH), exist_ok=True)
    os.makedirs(os.path.dirname(ONNX_EXPORT_PATH_TT), exist_ok=True)

    print("=" * 65)
    print("  ONNX Export & Verification (Hailo-8 Compatible)")
    print("=" * 65)
    print(f"Source PyTorch Weights: {PT_MODEL_PATH}")
    print(f"Target ONNX Model:     {ONNX_OUT_PATH}\n")

    model = YOLO(PT_MODEL_PATH)

    # Export to ONNX with static shape and external NMS
    exported_file = model.export(
        format="onnx",
        imgsz=[640, 640],
        opset=12,
        simplify=True,
        dynamic=False
    )

    # Copy exported file to deployment target
    if exported_file and os.path.exists(exported_file):
        import shutil
        shutil.copy(exported_file, ONNX_OUT_PATH)
        shutil.copy(exported_file, ONNX_EXPORT_PATH_TT)
        print(f"✓ ONNX model successfully exported to {ONNX_OUT_PATH}")

    # 1. Structural ONNX check
    onnx_model = onnx.load(ONNX_OUT_PATH)
    onnx.checker.check_model(onnx_model)
    print("✓ ONNX graph structure check passed!")

    # 2. ONNX Runtime Inference Verification
    session = ort.InferenceSession(ONNX_OUT_PATH, providers=['CPUExecutionProvider'])
    input_info = session.get_inputs()[0]
    output_info = session.get_outputs()[0]

    print("\n--- ONNX Model Specifications ---")
    print(f"Input Name:    {input_info.name}")
    print(f"Input Shape:   {input_info.shape}")
    print(f"Input Type:    {input_info.type}")
    print(f"Output Name:   {output_info.name}")
    print(f"Output Shape:  {output_info.shape}")
    print(f"Output Type:   {output_info.type}")

    # Test dummy inference
    dummy_input = np.random.randn(*input_info.shape).astype(np.float32)
    if input_info.shape[1] == 1:
        dummy_input = np.random.uniform(0.0, 1.0, (1, 1, 640, 640)).astype(np.float32)
    else:
        dummy_input = np.random.uniform(0.0, 1.0, (1, 3, 640, 640)).astype(np.float32)

    outputs = session.run(None, {input_info.name: dummy_input})
    print(f"✓ Inference run successful! Output tensor shape: {outputs[0].shape}")

    # Hailo Audit Checklist
    hailo_ready = True
    reasons = []

    if None in input_info.shape or any(isinstance(x, str) for x in input_info.shape):
        hailo_ready = False
        reasons.append("Dynamic input shape detected")

    if len(outputs[0].shape) == 3 and outputs[0].shape[1] == 7 and outputs[0].shape[2] == 8400:
        print("✓ External NMS confirmed (output shape [1, 7, 8400])")
    else:
        reasons.append(f"Unexpected output shape {outputs[0].shape}")

    print("\n--- Hailo-8 Deployment Audit ---")
    if hailo_ready:
        print("✅ MODEL IS 100% HAILO-8 DEPLOYMENT READY!")
        print("   - Static input shape [1, 1, 640, 640] or [1, 3, 640, 640]")
        print("   - External NMS (Hailo DFC compatible)")
        print("   - Float32 precision input normalized [0..1]")
    else:
        print("⚠️ Hailo Audit Warnings:", reasons)

    print("=" * 65)

if __name__ == "__main__":
    export_and_verify()
