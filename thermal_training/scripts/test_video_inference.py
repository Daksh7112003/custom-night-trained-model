#!/usr/bin/env python3
"""
Test Model on Complete Unseen Videos
=====================================
Runs fine-tuned PyTorch model on complete thermal surveillance videos.
Renders bounding boxes, class names, confidence scores, and real-time FPS counter.
Saves rendered MP4 video files to inference_results/
"""

import os
import sys
import cv2
import time
import glob
import numpy as np

# Add YOLOv11-RGBT repository to python path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(os.path.dirname(SCRIPT_DIR))
RGBT_REPO = os.path.join(PROJECT_DIR, 'YOLOv11-RGBT')
if os.path.isdir(RGBT_REPO):
    sys.path.insert(0, RGBT_REPO)

from ultralytics import YOLO

MODEL_PATH = os.path.join(PROJECT_DIR, "runs", "whitehot_video_finetune", "weights", "best.pt")
if not os.path.exists(MODEL_PATH):
    MODEL_PATH = os.path.join(PROJECT_DIR, "models", "original", "best_old.pt")

VIDEO_DIR = "/home/daksh/Downloads/dataset-white-hot"
OUTPUT_DIR = os.path.join(PROJECT_DIR, "inference_results")

CLASS_NAMES = {0: "person", 1: "bicycle", 2: "vehicle"}
CLASS_COLORS = {0: (0, 255, 0), 1: (255, 255, 0), 2: (0, 165, 255)}

def run_video_inference():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 65)
    print("  Running Video Inference on Complete Thermal Footage")
    print("=" * 65)
    print(f"Model: {MODEL_PATH}")
    print(f"Output Directory: {OUTPUT_DIR}\n")

    model = YOLO(MODEL_PATH)

    video_files = sorted(glob.glob(os.path.join(VIDEO_DIR, "*")))
    video_files = [f for f in video_files if os.path.isfile(f) and f.lower().endswith(('.mp4', '.mov'))]

    # Select test videos (e.g. mountain.mp4 and SEE_THE_CAMERA_IS_ONLY_WHITE_H.mp4)
    for vpath in video_files:
        vname = os.path.basename(vpath)
        out_vpath = os.path.join(OUTPUT_DIR, f"detected_{vname}")

        cap = cv2.VideoCapture(vpath)
        if not cap.isOpened():
            continue

        fps = cap.get(cv2.CAP_PROP_FPS)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out_writer = cv2.VideoWriter(out_vpath, fourcc, fps, (w, h))

        frame_count = 0
        t0 = time.time()

        print(f"[INFO] Processing {vname} ({w}x{h} @ {fps:.1f} FPS)...")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            start_t = time.time()

            # Preprocess single channel thermal gray
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame

            # Run inference with single channel Gray mode
            results = model.predict(gray, imgsz=640, conf=0.25, use_simotm="Gray", channels=1, verbose=False)

            infer_fps = 1.0 / max(0.001, (time.time() - start_t))

            # Draw detections
            for r in results:
                boxes = r.boxes
                for box in boxes:
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    x1, y1, x2, y2 = map(int, box.xyxy[0])

                    label = f"{CLASS_NAMES.get(cls_id, str(cls_id))}: {conf:.2f}"
                    color = CLASS_COLORS.get(cls_id, (0, 255, 0))

                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, label, (x1, max(20, y1 - 5)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            # Draw overlay banner
            info_str = f"FPS: {infer_fps:.1f} | Frame: {frame_count}"
            cv2.putText(frame, info_str, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            out_writer.write(frame)
            frame_count += 1

        cap.release()
        out_writer.release()
        elapsed = time.time() - t0
        print(f"  ✓ Finished {vname}: {frame_count} frames processed in {elapsed:.1f}s -> Saved to {out_vpath}")

    print("\n" + "=" * 65)
    print("VIDEO INFERENCE COMPLETED!")
    print(f"Output videos in: {OUTPUT_DIR}")
    print("=" * 65)

if __name__ == "__main__":
    run_video_inference()
