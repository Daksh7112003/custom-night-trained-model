#!/usr/bin/env python3
"""
Accurate Thermal Frame Annotation using YOLO11 Pretrained Detector
=====================================================================
Uses YOLO11 detector to accurately identify persons (0), bicycles (1), and cars (2)
in White-Hot UAV video frames. Eliminates false heuristic annotations.
"""

import os
import glob
import cv2
import json
import numpy as np
from pathlib import Path
from ultralytics import YOLO

FILTERED_DIR = "/home/daksh/Downloads/custom-night-trained-model/thermal_training/extracted_700_frames"
ANNOTATIONS_DIR = "/home/daksh/Downloads/custom-night-trained-model/thermal_training/annotations"
PREVIEW_DIR = "/home/daksh/Downloads/custom-night-trained-model/dataset_preview"

# COCO to target class mapping
COCO_TO_TARGET = {
    0: 0,   # person -> person (0)
    1: 1,   # bicycle -> bicycle (1)
    2: 2,   # car -> car (2)
    3: 1,   # motorcycle -> bicycle (1)
    5: 2,   # bus -> car (2)
    7: 2,   # truck -> car (2)
}

CLASS_NAMES = {0: "person", 1: "bicycle", 2: "car"}
CLASS_COLORS = {0: (0, 255, 0), 1: (255, 255, 0), 2: (0, 165, 255)}

def run_accurate_annotation():
    os.makedirs(ANNOTATIONS_DIR, exist_ok=True)
    os.makedirs(PREVIEW_DIR, exist_ok=True)

    print("=" * 65)
    print("  Generating Accurate Labels with YOLO Detector")
    print("=" * 65)

    detector = YOLO('yolo11n.pt')

    vdirs = sorted([d for d in glob.glob(os.path.join(FILTERED_DIR, "*")) if os.path.isdir(d)])

    total_images = 0
    total_persons = 0
    total_vehicles = 0

    for vdir in vdirs:
        vstem = os.path.basename(vdir)
        out_ann_dir = os.path.join(ANNOTATIONS_DIR, vstem)
        os.makedirs(out_ann_dir, exist_ok=True)

        frames = sorted(glob.glob(os.path.join(vdir, "*.jpg")))

        v_persons = 0
        v_vehicles = 0

        for idx, fpath in enumerate(frames):
            img = cv2.imread(fpath)
            if img is None:
                continue

            results = detector(img, conf=0.12, verbose=False)
            boxes = results[0].boxes

            txt_lines = []
            h, w = img.shape[:2]

            for box in boxes:
                raw_cls = int(box.cls[0])
                if raw_cls not in COCO_TO_TARGET:
                    continue

                target_cls = COCO_TO_TARGET[raw_cls]
                cx, cy, bw, bh = box.xywhn[0].cpu().numpy().tolist()

                txt_lines.append(f"{target_cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

                if target_cls == 0:
                    v_persons += 1
                elif target_cls == 2:
                    v_vehicles += 1

            txt_name = os.path.splitext(os.path.basename(fpath))[0] + ".txt"
            txt_path = os.path.join(out_ann_dir, txt_name)

            with open(txt_path, "w") as f:
                f.write("\n".join(txt_lines))

            # Render preview frame
            if idx % max(1, len(frames) // 5) == 0:
                vis_img = img.copy()
                for box in boxes:
                    raw_cls = int(box.cls[0])
                    if raw_cls not in COCO_TO_TARGET:
                        continue
                    target_cls = COCO_TO_TARGET[raw_cls]
                    conf = float(box.conf[0])
                    x1, y1, x2, y2 = map(int, box.xyxy[0])

                    color = CLASS_COLORS[target_cls]
                    label = f"{CLASS_NAMES[target_cls]} {conf:.2f}"
                    cv2.rectangle(vis_img, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(vis_img, label, (x1, max(15, y1 - 5)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

                preview_path = os.path.join(PREVIEW_DIR, f"preview_{vstem}_{os.path.basename(fpath)}")
                cv2.imwrite(preview_path, vis_img)

            total_images += 1

        total_persons += v_persons
        total_vehicles += v_vehicles
        print(f"Video [{vstem}]: {len(frames)} frames annotated -> {v_persons} persons, {v_vehicles} vehicles")

    print("\n" + "=" * 65)
    print("ACCURATE ANNOTATION SUMMARY:")
    print(f"  Total Annotated Images: {total_images}")
    print(f"  Total Persons Labeled:  {total_persons}")
    print(f"  Total Vehicles Labeled: {total_vehicles}")
    print("=" * 65)

if __name__ == "__main__":
    run_accurate_annotation()
