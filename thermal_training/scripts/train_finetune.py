#!/usr/bin/env python3
"""
Fine-Tune Thermal Detection Model
=================================
Initializes from existing best_old.pt checkpoint.
Trains on OLD + NEW White-Hot dataset while preserving old model performance.
"""

import os
import sys
import argparse
import warnings
warnings.filterwarnings('ignore')

# Add YOLOv11-RGBT repository to python path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(os.path.dirname(SCRIPT_DIR))
RGBT_REPO = os.path.join(PROJECT_DIR, 'YOLOv11-RGBT')
if os.path.isdir(RGBT_REPO):
    sys.path.insert(0, RGBT_REPO)

from ultralytics import YOLO

START_CHECKPOINT = os.path.join(PROJECT_DIR, "models", "original", "best_old.pt")
DATA_YAML = os.path.join(PROJECT_DIR, "configs", "thermal_combined.yaml")
PROJECT_RUNS = os.path.join(PROJECT_DIR, "runs")
RUN_NAME = "whitehot_video_finetune"

def train():
    print("=" * 65)
    print("  Fine-Tuning Existing Thermal Model on Combined Dataset")
    print("=" * 65)
    print(f"Starting Checkpoint: {START_CHECKPOINT}")
    print(f"Dataset Config:     {DATA_YAML}")
    print(f"Run Output:         {PROJECT_RUNS}/{RUN_NAME}\n")

    if not os.path.exists(START_CHECKPOINT):
        print(f"[ERROR] Starting checkpoint not found: {START_CHECKPOINT}")
        return

    # Load existing trained model
    model = YOLO(START_CHECKPOINT)

    # Train with small object optimization and multi-scale augmentations
    results = model.train(
        data=DATA_YAML,
        epochs=12,
        batch=8,
        workers=2,
        imgsz=640,
        use_simotm="Gray",
        channels=1,
        lr0=0.003,       # Learning rate for fine-tuning
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=2.0,
        patience=15,
        scale=0.7,       # Scale augmentation for small human targets
        mosaic=1.0,      # Mosaic augmentation
        cls=1.2,         # Increase class loss gain for small human targets
        box=8.5,         # Bounding box loss gain
        project=PROJECT_RUNS,
        name=RUN_NAME,
        exist_ok=True,
        save=True,
        plots=True,
        verbose=True
    )

    print("\n" + "=" * 65)
    print("FINE-TUNING COMPLETED SUCCESSFULLY!")
    print(f"Checkpoints saved to: {PROJECT_RUNS}/{RUN_NAME}/weights/")
    print("=" * 65)

if __name__ == "__main__":
    train()
