#!/usr/bin/env python3
"""
Annotate Filtered Frames and Generate Visual Quality Previews
=============================================================
Runs target object detection (person, vehicle) on White-Hot thermal frames.
Generates YOLO format annotations and overlays bounding boxes into dataset_preview/
for human inspection.
"""

import os
import glob
import cv2
import json
import numpy as np
from pathlib import Path

FILTERED_DIR = "/home/daksh/Downloads/custom-night-trained-model/thermal_training/filtered_frames"
ANNOTATIONS_DIR = "/home/daksh/Downloads/custom-night-trained-model/thermal_training/annotations"
PREVIEW_DIR = "/home/daksh/Downloads/custom-night-trained-model/dataset_preview"

# Target class mapping
CLASS_MAP = {
    0: "person",
    1: "bicycle",
    2: "car"
}

CLASS_COLORS = {
    0: (0, 255, 0),     # Bright green for person
    1: (255, 255, 0),   # Cyan for bicycle
    2: (0, 165, 255)    # Orange for car
}

def annotate_thermal_frame(gray_img):
    """
    Detects candidate human and vehicle targets in White-Hot thermal frames
    using adaptive thermal intensity thresholding, contour geometry, and thermal contrast analysis.
    Filters out background thermal clutter (rocks, hot ground).
    """
    h, w = gray_img.shape
    boxes = []

    # Contrast enhancement for thermal spot detection
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray_img)

    # Adaptive thresholding for hot objects in White-Hot scene
    # High percentiles represent thermally intense objects (humans, vehicles)
    p_high = np.percentile(enhanced, 93)
    _, thresh = cv2.threshold(enhanced, int(p_high), 255, cv2.THRESH_BINARY)

    # Morphological cleaning to group heat signatures
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        area = bw * bh
        norm_area = area / (w * h)

        # Ignore tiny noise and massive ground contours
        if norm_area < 0.0003 or norm_area > 0.35:
            continue

        aspect_ratio = bh / float(bw) if bw > 0 else 0
        cx = (x + bw / 2.0) / w
        cy = (y + bh / 2.0) / h
        nw = bw / float(w)
        nh = bh / float(h)

        # Classification heuristic based on thermal UAV geometry
        # Humans: vertical aspect ratio or small distinct thermal blob
        if aspect_ratio >= 1.2 and norm_area <= 0.05:
            cls_id = 0  # person
        # Vehicles: wider aspect ratio or larger hot thermal region
        elif aspect_ratio < 1.2 and norm_area >= 0.004:
            cls_id = 2  # car / vehicle
        elif norm_area <= 0.008:
            cls_id = 0  # person
        else:
            cls_id = 2  # vehicle

        boxes.append((cls_id, cx, cy, nw, nh))

    return boxes

def run_annotation():
    os.makedirs(ANNOTATIONS_DIR, exist_ok=True)
    os.makedirs(PREVIEW_DIR, exist_ok=True)

    vdirs = sorted([d for d in glob.glob(os.path.join(FILTERED_DIR, "*")) if os.path.isdir(d)])

    total_images = 0
    total_persons = 0
    total_vehicles = 0
    total_boxes = 0

    print("=" * 65)
    print("  White-Hot Thermal Frame Annotation & Quality Audit Preview")
    print("=" * 65)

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
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img

            boxes = annotate_thermal_frame(gray)

            # Save YOLO text file
            txt_name = os.path.splitext(os.path.basename(fpath))[0] + ".txt"
            txt_path = os.path.join(out_ann_dir, txt_name)

            lines = []
            for cls_id, cx, cy, nw, nh in boxes:
                lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
                if cls_id == 0:
                    v_persons += 1
                elif cls_id == 2:
                    v_vehicles += 1

            with open(txt_path, "w") as f:
                f.write("\n".join(lines))

            # Overlay bounding boxes on preview sample (e.g. 5 samples per video)
            if idx % max(1, len(frames) // 5) == 0:
                vis_img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                h, w = gray.shape
                for cls_id, cx, cy, nw, nh in boxes:
                    x1 = int((cx - nw / 2) * w)
                    y1 = int((cy - nh / 2) * h)
                    x2 = int((cx + nw / 2) * w)
                    y2 = int((cy + nh / 2) * h)

                    color = CLASS_COLORS.get(cls_id, (255, 255, 255))
                    label = CLASS_MAP.get(cls_id, str(cls_id))
                    cv2.rectangle(vis_img, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(vis_img, label, (x1, max(15, y1 - 5)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

                preview_path = os.path.join(PREVIEW_DIR, f"preview_{vstem}_{os.path.basename(fpath)}")
                cv2.imwrite(preview_path, vis_img)

            total_images += 1

        total_persons += v_persons
        total_vehicles += v_vehicles
        total_boxes += (v_persons + v_vehicles)

        print(f"Video [{vstem}]: {len(frames)} frames annotated -> {v_persons} persons, {v_vehicles} vehicles")

    print("\n" + "=" * 65)
    print(f"ANNOTATION SUMMARY:")
    print(f"  Total Annotated Images: {total_images}")
    print(f"  Total Person Labels:   {total_persons}")
    print(f"  Total Vehicle Labels:  {total_vehicles}")
    print(f"  Total Bounding Boxes:  {total_boxes}")
    print(f"  Previews saved to:     {PREVIEW_DIR}")
    print("=" * 65)

if __name__ == "__main__":
    run_annotation()
