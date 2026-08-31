#!/usr/bin/env python3
"""
Extract Frames from White-Hot Thermal Video Dataset
===================================================
Recursively locates video files in the source directory, inspects metadata,
performs adaptive sampling (2-5 FPS), and outputs frames to thermal_training/extracted_frames.
"""

import os
import glob
import cv2
import json
from pathlib import Path

VIDEO_DIR = "/home/daksh/Downloads/dataset-white-hot"
OUTPUT_DIR = "/home/daksh/Downloads/custom-night-trained-model/thermal_training/extracted_frames"
MANIFEST_PATH = "/home/daksh/Downloads/custom-night-trained-model/thermal_training/video_manifest.json"

def inspect_and_extract():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    video_files = sorted(glob.glob(os.path.join(VIDEO_DIR, "**/*"), recursive=True))
    video_files = [f for f in video_files if os.path.isfile(f) and f.lower().endswith(('.mp4', '.mov', '.avi', '.mkv'))]

    print(f"[INFO] Found {len(video_files)} thermal video file(s) in {VIDEO_DIR}\n")

    manifest = {}

    for vpath in video_files:
        fname = os.path.basename(vpath)
        vstem = os.path.splitext(fname)[0]
        cap = cv2.VideoCapture(vpath)
        if not cap.isOpened():
            print(f"[ERROR] Could not open video: {fname}")
            continue

        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration = total_frames / fps if fps > 0 else 0
        size_mb = os.path.getsize(vpath) / (1024 * 1024)
        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
        codec = ''.join([chr((fourcc >> 8 * i) & 0xFF) for i in range(4)]).strip()

        # Adaptive sample rate (aiming for ~2-4 FPS extracted depending on video FPS and length)
        if fps <= 10:
            sample_stride = 2  # e.g. 7.5 FPS -> 3.75 FPS
        else:
            sample_stride = int(round(fps / 3.0))  # e.g. 24 FPS -> 3 FPS (stride=8)

        v_out_dir = os.path.join(OUTPUT_DIR, vstem)
        os.makedirs(v_out_dir, exist_ok=True)

        extracted_count = 0
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % sample_stride == 0:
                frame_name = f"{vstem}_frame_{frame_idx:06d}.jpg"
                out_path = os.path.join(v_out_dir, frame_name)
                # Convert frame to grayscale if multi-channel to ensure single thermal channel baseline
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame
                cv2.imwrite(out_path, gray)
                extracted_count += 1
            frame_idx += 1

        cap.release()

        v_info = {
            "filename": fname,
            "path": vpath,
            "format": os.path.splitext(fname)[1],
            "duration_sec": round(duration, 2),
            "fps": round(fps, 2),
            "resolution": f"{width}x{height}",
            "codec": codec if codec else "h264",
            "total_frames": total_frames,
            "file_size_mb": round(size_mb, 2),
            "thermal_mode": "White-Hot",
            "sample_stride": sample_stride,
            "extracted_frames": extracted_count
        }

        manifest[vstem] = v_info

        print(f"Video: {fname}")
        print(f"  Duration: {duration:.2f}s | FPS: {fps:.2f} | Res: {width}x{height} | Total Frames: {total_frames}")
        print(f"  Extracted: {extracted_count} frames at stride {sample_stride} (~{fps/sample_stride:.1f} FPS)")
        print("-" * 65)

    with open(MANIFEST_PATH, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"\n[SUCCESS] Extraction complete. Manifest saved to {MANIFEST_PATH}")

if __name__ == "__main__":
    inspect_and_extract()
