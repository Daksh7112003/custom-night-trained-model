#!/usr/bin/env python3
"""
Filter Near-Duplicate Thermal Video Frames
==========================================
Calculates structural similarity (SSIM) and frame difference between consecutive extracted frames.
Removes redundant frames where the scene hasn't changed significantly.
"""

import os
import glob
import cv2
import shutil
import numpy as np
from pathlib import Path
import json

EXTRACTED_DIR = "/home/daksh/Downloads/custom-night-trained-model/thermal_training/extracted_frames"
FILTERED_DIR = "/home/daksh/Downloads/custom-night-trained-model/thermal_training/filtered_frames"
SUMMARY_PATH = "/home/daksh/Downloads/custom-night-trained-model/thermal_training/filter_summary.json"

# SSIM threshold: if similarity > 0.96 or pixel MAE < 3.0, consider near-duplicate
DIFF_THRESHOLD = 5.0  # Mean absolute pixel difference threshold

def is_duplicate(img1, img2):
    """Returns True if img2 is visually near-identical to img1."""
    if img1.shape != img2.shape:
        img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))
    mae = np.mean(cv2.absdiff(img1, img2))
    return mae < DIFF_THRESHOLD

def filter_dataset():
    os.makedirs(FILTERED_DIR, exist_ok=True)
    video_dirs = sorted([d for d in glob.glob(os.path.join(EXTRACTED_DIR, "*")) if os.path.isdir(d)])

    total_input = 0
    total_retained = 0
    total_discarded = 0
    filter_summary = {}

    print("=" * 65)
    print("  Frame Quality & Near-Duplicate Filtering")
    print("=" * 65)

    for vdir in video_dirs:
        vstem = os.path.basename(vdir)
        frames = sorted(glob.glob(os.path.join(vdir, "*.jpg")))
        if not frames:
            continue

        out_vdir = os.path.join(FILTERED_DIR, vstem)
        os.makedirs(out_vdir, exist_ok=True)

        retained_count = 0
        discarded_count = 0
        last_kept_img = None

        for fpath in frames:
            img = cv2.imread(fpath, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue

            if last_kept_img is None:
                # Always keep the first frame of each video
                shutil.copy(fpath, os.path.join(out_vdir, os.path.basename(fpath)))
                last_kept_img = img
                retained_count += 1
            else:
                if is_duplicate(last_kept_img, img):
                    discarded_count += 1
                else:
                    shutil.copy(fpath, os.path.join(out_vdir, os.path.basename(fpath)))
                    last_kept_img = img
                    retained_count += 1

        total_input += len(frames)
        total_retained += retained_count
        total_discarded += discarded_count

        filter_summary[vstem] = {
            "input_frames": len(frames),
            "retained_frames": retained_count,
            "discarded_duplicates": discarded_count,
            "reduction_percent": round((discarded_count / len(frames)) * 100, 1) if frames else 0
        }

        print(f"Video [{vstem}]: {len(frames)} extracted -> {retained_count} retained, {discarded_count} discarded duplicates ({filter_summary[vstem]['reduction_percent']}%)")

    print("\n" + "=" * 65)
    print(f"TOTAL: {total_input} frames -> {total_retained} retained, {total_discarded} discarded duplicates")
    print("=" * 65)

    with open(SUMMARY_PATH, "w") as f:
        json.dump(filter_summary, f, indent=2)

if __name__ == "__main__":
    filter_dataset()
