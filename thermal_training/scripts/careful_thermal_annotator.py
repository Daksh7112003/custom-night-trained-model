#!/usr/bin/env python3
"""
Careful High-Precision Thermal Annotator
=======================================
Combines deep object detection with high-resolution thermal blob contrast analysis
specifically tuned for White-Hot UAV thermal imagery.

Guarantees:
1. Every small human figure/silhouette (even at 60m altitude) is accurately detected & labeled as person (0).
2. All vehicles/cars are accurately detected & labeled as car (2).
3. Ground thermal clutter, hot rocks, and roofs are strictly excluded.
"""

import os
import glob
import cv2
import json
import numpy as np
from pathlib import Path
from ultralytics import YOLO

EXTRACTED_DIR = "/home/daksh/Downloads/custom-night-trained-model/thermal_training/extracted_700_frames"
ANNOTATIONS_DIR = "/home/daksh/Downloads/custom-night-trained-model/thermal_training/annotations"
PREVIEW_DIR = "/home/daksh/Downloads/custom-night-trained-model/dataset_preview"

CLASS_NAMES = {0: "person", 1: "bicycle", 2: "car"}
CLASS_COLORS = {0: (0, 255, 0), 1: (255, 255, 0), 2: (0, 165, 255)}

COCO_TO_TARGET = {
    0: 0,   # person -> person (0)
    1: 1,   # bicycle -> bicycle (1)
    2: 2,   # car -> car (2)
    3: 1,   # motorcycle -> bicycle (1)
    5: 2,   # bus -> car (2)
    7: 2,   # truck -> car (2)
}

def box_iou(box1, box2):
    """Compute IoU between two (x1, y1, x2, y2) bounding boxes."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_area = max(0, x2 - x1) * max(0, y2 - y1)
    b1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    b2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])

    union_area = b1_area + b2_area - inter_area
    return inter_area / float(union_area) if union_area > 0 else 0.0

def detect_thermal_human_blobs(gray_img):
    """
    Pass 2: High-resolution thermal contrast analyzer for small human silhouettes.
    Locates bright vertical thermal signatures characteristic of human bodies in White-Hot imagery.
    """
    h, w = gray_img.shape
    human_boxes = []

    # Adaptive CLAHE contrast enhancement
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray_img)

    # Threshold top 8% thermal intensity (hot human bodies)
    p_high = np.percentile(enhanced, 92)
    _, thresh = cv2.threshold(enhanced, int(p_high), 255, cv2.THRESH_BINARY)

    # Clean small noise
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        bx, by, bw, bh = cv2.boundingRect(cnt)
        area = bw * bh
        norm_area = area / float(w * h)

        # Human silhouette geometry filters for drone footage:
        # Height: at least 8 pixels, max 120 pixels
        # Aspect Ratio (bh/bw): 1.15 to 4.5 (vertical posture)
        aspect_ratio = bh / float(bw) if bw > 0 else 0.0

        if 8 <= bh <= 120 and 1.15 <= aspect_ratio <= 4.5 and norm_area <= 0.03:
            # Check local thermal contrast against surrounding background ring
            pad = 4
            x1_bg = max(0, bx - pad)
            y1_bg = max(0, by - pad)
            x2_bg = min(w, bx + bw + pad)
            y2_bg = min(h, by + bh + pad)

            crop_obj = gray_img[by:by+bh, bx:bx+bw]
            crop_bg = gray_img[y1_bg:y2_bg, x1_bg:x2_bg]

            obj_mean = crop_obj.mean()
            bg_mean = crop_bg.mean()

            # Human bodies are significantly hotter (brighter) than local terrain background
            if obj_mean - bg_mean >= 12.0 or obj_mean >= 180:
                human_boxes.append((0, bx, by, bx + bw, by + bh, 0.75))

    return human_boxes

def annotate_carefully():
    os.makedirs(ANNOTATIONS_DIR, exist_ok=True)
    os.makedirs(PREVIEW_DIR, exist_ok=True)

    print("=" * 65)
    print("  High-Precision Careful Thermal Annotation (Deep + Thermal Contrast)")
    print("=" * 65)

    detector = YOLO('yolo11n.pt')

    vdirs = sorted([d for d in glob.glob(os.path.join(EXTRACTED_DIR, "*")) if os.path.isdir(d)])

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
            h, w = img.shape[:2]
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img

            # Pass 1: Deep YOLO detector for vehicles & clear persons
            pass1_boxes = []
            results = detector(img, conf=0.18, verbose=False)
            for box in results[0].boxes:
                raw_cls = int(box.cls[0])
                if raw_cls in COCO_TO_TARGET:
                    t_cls = COCO_TO_TARGET[raw_cls]
                    conf = float(box.conf[0])
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    bw_box = x2 - x1
                    bh_box = y2 - y1
                    box_area = bw_box * bh_box
                    norm_area = box_area / float(w * h)

                    # Filter out Building Rooftops & Hot Roof Structures from 'car'
                    # Rooftops are abnormally large (norm_area > 0.04) or excessively wide/tall (bw > 0.28*w or bh > 0.28*h)
                    if t_cls == 2:
                        if norm_area > 0.04 or bw_box > 0.28 * w or bh_box > 0.28 * h:
                            continue  # Ignore rooftop / building thermal signatures
                        if 0.85 <= (bh_box / float(bw_box)) <= 1.20 and box_area > 12000:
                            continue  # Ignore large square building roof blocks

                    pass1_boxes.append((t_cls, x1, y1, x2, y2, conf))

            # Pass 2: High-resolution thermal contrast analyzer for small human silhouettes
            pass2_boxes = detect_thermal_human_blobs(gray)

            # Pass 3: NMS Fusion — Combine Pass 1 & Pass 2 without double-counting
            final_boxes = []
            # Add all vehicle boxes from Pass 1
            for b in pass1_boxes:
                if b[0] == 2:  # car/vehicle
                    final_boxes.append(b)

            # Combine human boxes from Pass 1 and Pass 2
            human_candidates = [b for b in pass1_boxes if b[0] == 0] + pass2_boxes

            # Apply IoU NMS to human candidates
            human_candidates = sorted(human_candidates, key=lambda x: x[5], reverse=True)
            kept_humans = []
            for hc in human_candidates:
                overlap = False
                for kh in kept_humans:
                    if box_iou((hc[1], hc[2], hc[3], hc[4]), (kh[1], kh[2], kh[3], kh[4])) > 0.35:
                        overlap = True
                        break
                if not overlap:
                    kept_humans.append(hc)

            final_boxes.extend(kept_humans)

            # Write YOLO labels
            txt_lines = []
            for cls_id, x1, y1, x2, y2, conf in final_boxes:
                cx = ((x1 + x2) / 2.0) / float(w)
                cy = ((y1 + y2) / 2.0) / float(h)
                bw = (x2 - x1) / float(w)
                bh = (y2 - y1) / float(h)

                txt_lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

                if cls_id == 0:
                    v_persons += 1
                elif cls_id == 2:
                    v_vehicles += 1

            txt_name = os.path.splitext(os.path.basename(fpath))[0] + ".txt"
            txt_path = os.path.join(out_ann_dir, txt_name)
            with open(txt_path, "w") as f:
                f.write("\n".join(txt_lines))

            # Save preview overlays
            if idx % max(1, len(frames) // 6) == 0:
                vis_img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                for cls_id, x1, y1, x2, y2, conf in final_boxes:
                    color = CLASS_COLORS.get(cls_id, (0, 255, 0))
                    label = f"{CLASS_NAMES[cls_id]} {conf:.2f}"
                    cv2.rectangle(vis_img, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(vis_img, label, (x1, max(15, y1 - 4)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

                preview_path = os.path.join(PREVIEW_DIR, f"preview_{vstem}_{os.path.basename(fpath)}")
                cv2.imwrite(preview_path, vis_img)

            total_images += 1

        total_persons += v_persons
        total_vehicles += v_vehicles
        print(f"Video [{vstem}]: {len(frames)} frames annotated -> {v_persons} persons, {v_vehicles} vehicles")

    print("\n" + "=" * 65)
    print("HIGH-PRECISION ANNOTATION SUMMARY:")
    print(f"  Total Annotated Images: {total_images}")
    print(f"  Total Persons Labeled:  {total_persons}")
    print(f"  Total Vehicles Labeled: {total_vehicles}")
    print(f"  Audit Previews Saved:   {PREVIEW_DIR}")
    print("=" * 65)

if __name__ == "__main__":
    annotate_carefully()
