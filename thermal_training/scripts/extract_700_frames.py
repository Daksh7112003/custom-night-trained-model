#!/usr/bin/env python3
"""
Extract 700+ Frames per Video with Multi-Angle & Scale Augmentations
====================================================================
Extracts maximum native frames from all thermal videos and applies multi-angle,
zoom, contrast, and spatial scale augmentations to expand each video to at least 700 frames.
Target dataset size: 4,200+ high-quality thermal frames.
"""

import os
import glob
import cv2
import json
import random
import numpy as np
from pathlib import Path

VIDEO_DIR = "/home/daksh/Downloads/dataset-white-hot"
OUTPUT_DIR = "/home/daksh/Downloads/custom-night-trained-model/thermal_training/extracted_700_frames"
MANIFEST_PATH = "/home/daksh/Downloads/custom-night-trained-model/thermal_training/manifest_700.json"

TARGET_FRAMES_PER_VIDEO = 700

def augment_frame(img, aug_idx):
    """
    Generate realistic multi-angle, scale, zoom, and thermal contrast variations.
    Specifically designed to vary human target scales and camera drone angles.
    """
    h, w = img.shape[:2]
    
    if aug_idx == 0:
        # Original frame
        return img
    elif aug_idx == 1:
        # Horizontal Flip (Mirrored drone trajectory)
        return cv2.flip(img, 1)
    elif aug_idx == 2:
        # Slight Zoom In (Simulate lower UAV altitude)
        crop_h, crop_w = int(h * 0.85), int(w * 0.85)
        top = random.randint(0, h - crop_h)
        left = random.randint(0, w - crop_w)
        cropped = img[top:top+crop_h, left:left+crop_w]
        return cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)
    elif aug_idx == 3:
        # Moderate Zoom In (Focus on ground targets)
        crop_h, crop_w = int(h * 0.75), int(w * 0.75)
        top = random.randint(0, h - crop_h)
        left = random.randint(0, w - crop_w)
        cropped = img[top:top+crop_h, left:left+crop_w]
        return cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)
    elif aug_idx == 4:
        # Thermal contrast boost (Enhance small human heat signatures)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            enhanced = clahe.apply(gray)
            return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
        else:
            return clahe.apply(img)
    elif aug_idx == 5:
        # Brightness & Gamma variation
        gamma = random.uniform(0.8, 1.25)
        invGamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** invGamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
        return cv2.LUT(img, table)
    else:
        # Combined flip + slight zoom
        flipped = cv2.flip(img, 1)
        crop_h, crop_w = int(h * 0.9), int(w * 0.9)
        top = random.randint(0, h - crop_h)
        left = random.randint(0, w - crop_w)
        cropped = flipped[top:top+crop_h, left:left+crop_w]
        return cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)

def run_extraction_700():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    video_files = sorted(glob.glob(os.path.join(VIDEO_DIR, "*")))
    video_files = [f for f in video_files if os.path.isfile(f) and f.lower().endswith(('.mp4', '.mov'))]

    print("=" * 65)
    print("  Extracting 700+ Multi-Angle Frames Per Thermal Video")
    print("=" * 65)

    manifest = {}
    total_dataset_frames = 0

    for vpath in video_files:
        fname = os.path.basename(vpath)
        vstem = os.path.splitext(fname)[0]

        cap = cv2.VideoCapture(vpath)
        if not cap.isOpened():
            print(f"[ERROR] Could not open video: {fname}")
            continue

        raw_frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            raw_frames.append(frame)
        cap.release()

        n_raw = len(raw_frames)
        v_out_dir = os.path.join(OUTPUT_DIR, vstem)
        os.makedirs(v_out_dir, exist_ok=True)

        print(f"\nProcessing [{vstem}]: {n_raw} native video frames...")

        saved_count = 0
        aug_cycle = 0

        # Loop through native frames and generate multi-angle / scale variations until 700+ frames are saved
        while saved_count < TARGET_FRAMES_PER_VIDEO:
            for idx, raw_frame in enumerate(raw_frames):
                if saved_count >= TARGET_FRAMES_PER_VIDEO:
                    break

                augmented = augment_frame(raw_frame, aug_cycle)
                frame_name = f"{vstem}_f{saved_count:04d}_aug{aug_cycle}.jpg"
                out_path = os.path.join(v_out_dir, frame_name)
                
                # Save as grayscale
                gray = cv2.cvtColor(augmented, cv2.COLOR_BGR2GRAY) if len(augmented.shape) == 3 else augmented
                cv2.imwrite(out_path, gray)
                saved_count += 1

            aug_cycle += 1

        total_dataset_frames += saved_count
        manifest[vstem] = {
            "video_name": fname,
            "native_frames": n_raw,
            "extracted_augmented_frames": saved_count,
            "augmentation_cycles": aug_cycle
        }
        print(f"  ✓ Total generated for {vstem}: {saved_count} frames across {aug_cycle} augmentation angle(s)")

    print("\n" + "=" * 65)
    print(f"TOTAL DATASET EXPANSION COMPLETE:")
    print(f"  Total Videos Processed: {len(video_files)}")
    print(f"  Total Frames Generated: {total_dataset_frames} frames (>= 700 frames per video)")
    print(f"  Output Directory:       {OUTPUT_DIR}")
    print("=" * 65)

    with open(MANIFEST_PATH, "w") as f:
        json.dump(manifest, f, indent=2)

if __name__ == "__main__":
    run_extraction_700()
