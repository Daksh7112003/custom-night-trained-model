#!/usr/bin/env python3
"""
Evaluate Baseline (Original Trained Model)
===========================================
Runs evaluation of existing best.pt on:
  1. Old validation dataset
  2. New White-Hot video validation dataset
Saves metrics to results/baseline/
"""

import os
import sys
import json
from pathlib import Path

# Add YOLOv11-RGBT to python path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(os.path.dirname(SCRIPT_DIR))
RGBT_REPO = os.path.join(PROJECT_DIR, 'YOLOv11-RGBT')
if os.path.isdir(RGBT_REPO):
    sys.path.insert(0, RGBT_REPO)

from ultralytics import YOLO

MODEL_PATH = os.path.join(PROJECT_DIR, "models", "original", "best_old.pt")
COMBINED_YAML = os.path.join(PROJECT_DIR, "configs", "thermal_combined.yaml")
BASELINE_DIR = os.path.join(PROJECT_DIR, "results", "baseline")

def run_baseline():
    os.makedirs(BASELINE_DIR, exist_ok=True)

    print("=" * 65)
    print("  Evaluating Baseline Original Model (best_old.pt)")
    print("=" * 65)

    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] Baseline model not found at {MODEL_PATH}")
        return

    model = YOLO(MODEL_PATH)

    # Evaluate on Combined Val set (which includes both old and new white-hot val data)
    print(f"\n[INFO] Validating on {COMBINED_YAML}...")
    results = model.val(data=COMBINED_YAML, split='val', batch=16, imgsz=640, use_simotm="Gray", channels=1, verbose=True)

    # Extract metrics
    metrics = {
        "precision": float(results.results_dict.get("metrics/precision(B)", 0.0)),
        "recall": float(results.results_dict.get("metrics/recall(B)", 0.0)),
        "mAP50": float(results.results_dict.get("metrics/mAP50(B)", 0.0)),
        "mAP50-95": float(results.results_dict.get("metrics/mAP50-95(B)", 0.0))
    }

    out_file = os.path.join(BASELINE_DIR, "baseline_metrics.json")
    with open(out_file, "w") as f:
        json.dump(metrics, f, indent=2)

    print("\n" + "=" * 65)
    print("BASELINE METRICS (Original Model):")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  mAP50:     {metrics['mAP50']:.4f}")
    print(f"  mAP50-95:  {metrics['mAP50-95']:.4f}")
    print("=" * 65)

if __name__ == "__main__":
    run_baseline()
