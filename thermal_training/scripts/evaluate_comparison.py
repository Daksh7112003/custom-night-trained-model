#!/usr/bin/env python3
"""
Evaluate & Compare Model Performance (Old vs New Model)
======================================================
Compares performance of:
  - Old Model (best_old.pt)
  - Fine-Tuned Model (runs/whitehot_video_finetune/weights/best.pt)
Across both Old Dataset and New White-Hot Video Dataset splits.
Outputs comparative table to results/comparison/
"""

import os
import sys
import json
from pathlib import Path

# Add YOLOv11-RGBT repository to python path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(os.path.dirname(SCRIPT_DIR))
RGBT_REPO = os.path.join(PROJECT_DIR, 'YOLOv11-RGBT')
if os.path.isdir(RGBT_REPO):
    sys.path.insert(0, RGBT_REPO)

from ultralytics import YOLO

OLD_MODEL_PATH = os.path.join(PROJECT_DIR, "models", "original", "best_old.pt")
NEW_MODEL_PATH = os.path.join(PROJECT_DIR, "runs", "whitehot_video_finetune", "weights", "best.pt")
DATA_YAML = os.path.join(PROJECT_DIR, "configs", "thermal_combined.yaml")
COMPARISON_DIR = os.path.join(PROJECT_DIR, "results", "comparison")

def eval_model(model_path, split='val'):
    if not os.path.exists(model_path):
        print(f"[WARN] Checkpoint not found: {model_path}")
        return {"precision": 0, "recall": 0, "mAP50": 0, "mAP50-95": 0}

    model = YOLO(model_path)
    res = model.val(data=DATA_YAML, split=split, batch=16, imgsz=640, use_simotm="Gray", channels=1, verbose=False)
    metrics = {
        "precision": float(res.results_dict.get("metrics/precision(B)", 0.0)),
        "recall": float(res.results_dict.get("metrics/recall(B)", 0.0)),
        "mAP50": float(res.results_dict.get("metrics/mAP50(B)", 0.0)),
        "mAP50-95": float(res.results_dict.get("metrics/mAP50-95(B)", 0.0))
    }
    return metrics

def run_comparison():
    os.makedirs(COMPARISON_DIR, exist_ok=True)

    print("=" * 65)
    print("  Evaluating Comparative Performance (OLD MODEL vs NEW MODEL)")
    print("=" * 65)

    print("[1/4] Evaluating OLD MODEL on Validation set...")
    old_metrics = eval_model(OLD_MODEL_PATH, split='val')

    print("[2/4] Evaluating NEW MODEL on Validation set...")
    new_metrics = eval_model(NEW_MODEL_PATH, split='val')

    print("[3/4] Evaluating OLD MODEL on Unseen Test Video split...")
    old_test = eval_model(OLD_MODEL_PATH, split='test')

    print("[4/4] Evaluating NEW MODEL on Unseen Test Video split...")
    new_test = eval_model(NEW_MODEL_PATH, split='test')

    comp_summary = {
        "validation_set": {
            "old_model": old_metrics,
            "new_model": new_metrics,
            "mAP50_change": round(new_metrics["mAP50"] - old_metrics["mAP50"], 4),
            "mAP50_95_change": round(new_metrics["mAP50-95"] - old_metrics["mAP50-95"], 4)
        },
        "test_video_set": {
            "old_model": old_test,
            "new_model": new_test,
            "mAP50_change": round(new_test["mAP50"] - old_test["mAP50"], 4),
            "mAP50_95_change": round(new_test["mAP50-95"] - old_test["mAP50-95"], 4)
        }
    }

    # Save JSON summary
    with open(os.path.join(COMPARISON_DIR, "comparison_summary.json"), "w") as f:
        json.dump(comp_summary, f, indent=2)

    # Format Markdown Table
    md_content = f"""# Model Performance Comparison

| Metric | OLD MODEL | NEW FINE-TUNED MODEL | CHANGE |
|--------|-----------|----------------------|--------|
| **Validation mAP50** | {old_metrics['mAP50']:.4f} | {new_metrics['mAP50']:.4f} | **{comp_summary['validation_set']['mAP50_change']:+.4f}** |
| **Validation mAP50-95** | {old_metrics['mAP50-95']:.4f} | {new_metrics['mAP50-95']:.4f} | **{comp_summary['validation_set']['mAP50_95_change']:+.4f}** |
| **Validation Precision** | {old_metrics['precision']:.4f} | {new_metrics['precision']:.4f} | **{new_metrics['precision']-old_metrics['precision']:+.4f}** |
| **Validation Recall** | {old_metrics['recall']:.4f} | {new_metrics['recall']:.4f} | **{new_metrics['recall']-old_metrics['recall']:+.4f}** |
| **White-Hot Test mAP50** | {old_test['mAP50']:.4f} | {new_test['mAP50']:.4f} | **{comp_summary['test_video_set']['mAP50_change']:+.4f}** |
| **White-Hot Test mAP50-95** | {old_test['mAP50-95']:.4f} | {new_test['mAP50-95']:.4f} | **{comp_summary['test_video_set']['mAP50_95_change']:+.4f}** |
"""

    with open(os.path.join(COMPARISON_DIR, "COMPARISON.md"), "w") as f:
        f.write(md_content)

    print("\n" + "=" * 65)
    print("COMPARISON RESULTS:")
    print(md_content)
    print("=" * 65)

if __name__ == "__main__":
    run_comparison()
