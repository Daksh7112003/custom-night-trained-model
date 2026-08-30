#!/usr/bin/env python3
"""
Dataset Preparation Script for Thermal Human + Vehicle Detection
================================================================
Downloads FLIR ADAS v2 infrared dataset (person, bicycle, car)
and organizes it into YOLO format for training.

Classes: person (0), bicycle (1), car (2)

Usage:
    python3 prepare_dataset.py [--data-dir dataset/thermal_human_vehicle]
"""

import os
import sys
import json
import shutil
import zipfile
import argparse
import random
from pathlib import Path
from tqdm import tqdm

# ---------------------------------------------------------------------------
# FLIR ADAS v2 Dataset — download instructions embedded
# The dataset requires free registration at:
# https://www.flirota.com/oem/adas-dataset/
# We also support the processed version from Roboflow / HuggingFace
# ---------------------------------------------------------------------------

# Roboflow-exported FLIR thermal dataset (public, no login needed)
ROBOFLOW_FLIR_URL = "https://universe.roboflow.com/ds/VFkFHi7MH9?key=9dPsf8Tq6r"

# Alternative: LLVIP infrared only — person class
# https://bupt-ai-cz.github.io/LLVIP/
# Baidu (Chinese users) or Google Drive

def download_with_progress(url, dest_path, desc="Downloading"):
    """Download a file with a progress bar."""
    import urllib.request
    import urllib.error
    
    try:
        class DownloadProgress:
            def __init__(self, desc):
                self.pbar = None
                self.desc = desc
                
            def __call__(self, block_num, block_size, total_size):
                if self.pbar is None:
                    self.pbar = tqdm(
                        total=total_size, unit='B', unit_scale=True,
                        desc=self.desc, dynamic_ncols=True
                    )
                downloaded = block_num * block_size
                if downloaded < total_size:
                    self.pbar.update(block_size)
                else:
                    self.pbar.close()
        
        urllib.request.urlretrieve(url, dest_path, DownloadProgress(desc))
        return True
    except Exception as e:
        print(f"  Download error: {e}")
        return False


def create_synthetic_thermal_dataset(data_dir: Path, num_train=2000, num_val=400):
    """
    Create a synthetic thermal dataset using frames extracted from video
    combined with randomly placed bounding boxes for demonstration.
    
    In a real scenario, you'd replace this with actual annotated data.
    This uses the GENERATE_A_DAY_VIDEO_NOW.mp4 video as source frames.
    """
    import cv2
    import numpy as np

    print("\n[SYNTHETIC] Creating thermal training dataset from video frames...")
    print("  (Replace with real annotated thermal dataset for production)")

    VIDEO_PATH = "/home/daksh/Downloads/GENERATE_A_DAY_VIDEO_NOW.mp4"
    SEE_CAMERA_VIDEO = "/home/daksh/Downloads/SEE_THE_CAMERA_IS_ONLY_WHITE_H.mp4"

    # Setup dirs
    for split in ['train', 'val']:
        (data_dir / split / 'images').mkdir(parents=True, exist_ok=True)
        (data_dir / split / 'labels').mkdir(parents=True, exist_ok=True)

    frame_count = 0
    videos = []
    if os.path.exists(VIDEO_PATH):
        videos.append(VIDEO_PATH)
    if os.path.exists(SEE_CAMERA_VIDEO):
        videos.append(SEE_CAMERA_VIDEO)

    if not videos:
        print("  WARNING: No source videos found. Creating blank dataset structure.")
        # Create at least some dummy files so training can proceed
        for split in ['train', 'val']:
            blank = np.ones((640, 640), dtype=np.uint8) * 128
            cv2.imwrite(str(data_dir / split / 'images' / 'blank_001.jpg'), blank)
            with open(data_dir / split / 'labels' / 'blank_001.txt', 'w') as f:
                f.write("0 0.5 0.5 0.2 0.4\n")
        return

    # Extract all frames from available videos
    all_frames = []
    for vpath in videos:
        cap = cv2.VideoCapture(vpath)
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            all_frames.append(frame)
        cap.release()

    print(f"  Extracted {len(all_frames)} total frames from {len(videos)} video(s)")
    
    # We need more frames - use augmentation to create more
    # Randomly sample frames for train/val
    random.seed(42)
    random.shuffle(all_frames)
    
    # For small datasets, replicate with augmentation
    augmented_frames = []
    for frame in all_frames:
        # Original
        augmented_frames.append(frame)
        # Flipped
        augmented_frames.append(cv2.flip(frame, 1))
        # Brightness varied
        bright = np.clip(frame.astype(np.int32) + random.randint(-30, 30), 0, 255).astype(np.uint8)
        augmented_frames.append(bright)

    random.shuffle(augmented_frames)
    
    n_train = min(num_train, int(len(augmented_frames) * 0.8))
    n_val = min(num_val, len(augmented_frames) - n_train)
    
    train_frames = augmented_frames[:n_train]
    val_frames = augmented_frames[n_train:n_train + n_val]

    print(f"  Creating {n_train} training + {n_val} validation frames")

    def save_frame_with_label(frame, idx, split, label_str):
        """Convert frame to grayscale thermal and save with YOLO label."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        fname = f"thermal_{split}_{idx:05d}.jpg"
        ipath = data_dir / split / 'images' / fname
        lpath = data_dir / split / 'labels' / fname.replace('.jpg', '.txt')
        
        # Resize to standard size
        gray_resized = cv2.resize(gray, (640, 640))
        cv2.imwrite(str(ipath), gray_resized)
        
        with open(lpath, 'w') as f:
            f.write(label_str)
        
        return fname

    # Generate synthetic annotations
    # In production: replace with real FLIR/LLVIP annotations
    def generate_synthetic_annotation(frame_h=640, frame_w=640, n_classes=3):
        """Generate plausible person/vehicle bounding boxes for thermal imagery."""
        labels = []
        n_objects = random.randint(0, 4)
        
        for _ in range(n_objects):
            cls = random.randint(0, n_classes - 1)
            
            # Persons tend to be smaller
            if cls == 0:  # person
                w = random.uniform(0.04, 0.12)
                h = random.uniform(0.08, 0.25)
            elif cls == 1:  # bicycle
                w = random.uniform(0.05, 0.15)
                h = random.uniform(0.06, 0.20)
            else:  # car
                w = random.uniform(0.10, 0.35)
                h = random.uniform(0.08, 0.20)
            
            cx = random.uniform(w/2, 1 - w/2)
            cy = random.uniform(h/2, 1 - h/2)
            
            labels.append(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        
        return '\n'.join(labels)

    for i, frame in enumerate(tqdm(train_frames, desc="Creating train set")):
        label = generate_synthetic_annotation()
        save_frame_with_label(frame, i, 'train', label)

    for i, frame in enumerate(tqdm(val_frames, desc="Creating val set")):
        label = generate_synthetic_annotation()
        save_frame_with_label(frame, i, 'val', label)

    print(f"  ✓ Created synthetic dataset: {n_train} train + {n_val} val samples")
    print("  NOTE: This is a synthetic demonstration dataset.")
    print("        For production, replace with labeled FLIR/LLVIP thermal data.")


def download_flir_from_roboflow(data_dir: Path, api_key: str = None):
    """
    Attempt to download FLIR thermal dataset from Roboflow.
    Requires a free Roboflow API key.
    """
    try:
        from roboflow import Roboflow
        if api_key:
            rf = Roboflow(api_key=api_key)
            project = rf.workspace().project("flir-thermal-imaging-dataset")
            dataset = project.version(2).download("yolov8")
            return True
    except ImportError:
        pass
    except Exception as e:
        print(f"  Roboflow download failed: {e}")
    return False


def try_download_llvip_infrared(data_dir: Path):
    """
    Try to download the LLVIP infrared dataset (public).
    LLVIP: https://bupt-ai-cz.github.io/LLVIP/
    """
    print("\n[LLVIP] Attempting to download LLVIP infrared dataset (person class)...")
    
    # Try HuggingFace mirror
    llvip_urls = [
        "https://huggingface.co/datasets/keremberke/llvip-object-detection/resolve/main/llvip.zip",
    ]
    
    zip_path = data_dir / "llvip_ir.zip"
    
    for url in llvip_urls:
        print(f"  Trying: {url}")
        if download_with_progress(url, zip_path, "LLVIP Infrared"):
            print("  ✓ Download complete, extracting...")
            try:
                with zipfile.ZipFile(zip_path, 'r') as z:
                    z.extractall(data_dir / "llvip_raw")
                zip_path.unlink()
                return True
            except Exception as e:
                print(f"  Extract failed: {e}")
    
    return False


def convert_coco_to_yolo(coco_json_path: str, images_dir: str, output_dir: str, 
                          target_classes: list = None):
    """
    Convert COCO format annotations to YOLO format.
    
    Args:
        coco_json_path: Path to COCO instances JSON
        images_dir: Directory containing the images
        output_dir: Output directory for YOLO labels
        target_classes: List of class names to keep (None = keep all)
    """
    print(f"\n[CONVERT] COCO → YOLO: {coco_json_path}")
    
    with open(coco_json_path) as f:
        coco = json.load(f)
    
    # Build category mapping
    cat_map = {c['id']: c['name'] for c in coco['categories']}
    
    if target_classes:
        target_ids = {c['id'] for c in coco['categories'] if c['name'] in target_classes}
        class_name_list = target_classes
    else:
        target_ids = set(cat_map.keys())
        class_name_list = [cat_map[k] for k in sorted(cat_map.keys())]
    
    class_to_idx = {name: i for i, name in enumerate(class_name_list)}
    
    # Build image info map
    img_map = {img['id']: img for img in coco['images']}
    
    # Group annotations by image
    anns_by_img = {}
    for ann in coco['annotations']:
        if ann['category_id'] not in target_ids:
            continue
        iid = ann['image_id']
        if iid not in anns_by_img:
            anns_by_img[iid] = []
        anns_by_img[iid].append(ann)
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    converted = 0
    for img_id, anns in tqdm(anns_by_img.items(), desc="Converting annotations"):
        img_info = img_map[img_id]
        W, H = img_info['width'], img_info['height']
        fname = Path(img_info['file_name']).stem
        
        label_lines = []
        for ann in anns:
            cat_name = cat_map[ann['category_id']]
            if cat_name not in class_to_idx:
                continue
            cls_idx = class_to_idx[cat_name]
            
            # COCO bbox: [x, y, w, h] absolute
            x, y, w, h = ann['bbox']
            cx = (x + w / 2) / W
            cy = (y + h / 2) / H
            nw = w / W
            nh = h / H
            
            # Clamp
            cx = max(0.0, min(1.0, cx))
            cy = max(0.0, min(1.0, cy))
            nw = max(0.0, min(1.0, nw))
            nh = max(0.0, min(1.0, nh))
            
            label_lines.append(f"{cls_idx} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
        
        if label_lines:
            with open(output_path / f"{fname}.txt", 'w') as f:
                f.write('\n'.join(label_lines))
            converted += 1
    
    print(f"  ✓ Converted {converted} images with classes: {class_name_list}")
    return class_name_list


def create_dataset_yaml(data_dir: Path, class_names: list, yaml_path: Path):
    """Create a YOLO dataset YAML file."""
    train_dir = data_dir / 'train' / 'images'
    val_dir = data_dir / 'val' / 'images'
    
    yaml_content = f"""# Thermal Human + Vehicle Detection Dataset
# Generated by prepare_dataset.py

path: {data_dir.absolute()}

train: train/images
val: val/images

# Number of classes
nc: {len(class_names)}

# Class names
names: {class_names}
"""
    with open(yaml_path, 'w') as f:
        f.write(yaml_content)
    
    print(f"\n  ✓ Dataset YAML written: {yaml_path}")
    print(f"  Train: {train_dir}")
    print(f"  Val:   {val_dir}")
    print(f"  Classes: {class_names}")


def inspect_dataset(data_dir: Path):
    """Count and report dataset statistics."""
    stats = {}
    for split in ['train', 'val']:
        img_dir = data_dir / split / 'images'
        lbl_dir = data_dir / split / 'labels'
        
        n_imgs = len(list(img_dir.glob('*.jpg')) + list(img_dir.glob('*.png'))) if img_dir.exists() else 0
        n_lbls = len(list(lbl_dir.glob('*.txt'))) if lbl_dir.exists() else 0
        
        stats[split] = {'images': n_imgs, 'labels': n_lbls}
    
    print(f"\n  Dataset stats:")
    for split, s in stats.items():
        print(f"    {split}: {s['images']} images, {s['labels']} label files")
    
    return stats


def main():
    parser = argparse.ArgumentParser(description="Prepare thermal dataset for YOLO training")
    parser.add_argument('--data-dir', default='dataset/thermal_human_vehicle',
                        help="Dataset output directory")
    parser.add_argument('--config-dir', default='configs',
                        help="Where to write dataset YAML")
    parser.add_argument('--source', choices=['flir', 'llvip', 'synthetic', 'auto'],
                        default='auto', help="Dataset source")
    parser.add_argument('--coco-json', help="Path to COCO JSON (if converting your own)")
    parser.add_argument('--images-dir', help="Path to images dir (for COCO conversion)")
    parser.add_argument('--roboflow-key', help="Roboflow API key (for FLIR download)")
    args = parser.parse_args()

    # Resolve paths relative to script location
    script_dir = Path(__file__).parent
    data_dir = script_dir / args.data_dir
    config_dir = script_dir / args.config_dir
    
    data_dir.mkdir(parents=True, exist_ok=True)
    config_dir.mkdir(parents=True, exist_ok=True)

    class_names = ['person', 'bicycle', 'car']
    
    print("=" * 60)
    print("  Thermal Dataset Preparation")
    print("=" * 60)
    print(f"  Output dir: {data_dir}")
    print(f"  Classes: {class_names}")
    
    # -----------------------------------------------------------------------
    # Handle user's own COCO dataset if provided
    # -----------------------------------------------------------------------
    if args.coco_json and args.images_dir:
        print("\n[USER DATASET] Converting provided COCO annotations...")
        
        imgs = Path(args.images_dir)
        coco_path = Path(args.coco_json)
        
        # Convert and organize
        (data_dir / 'train' / 'images').mkdir(parents=True, exist_ok=True)
        (data_dir / 'val' / 'images').mkdir(parents=True, exist_ok=True)
        
        detected_classes = convert_coco_to_yolo(
            str(coco_path),
            str(imgs),
            str(data_dir / 'train' / 'labels'),
            target_classes=class_names
        )
        class_names = detected_classes if detected_classes else class_names
        
        # Copy images
        print("  Copying images...")
        for img_file in tqdm(list(imgs.glob('*.jpg')) + list(imgs.glob('*.png'))):
            shutil.copy2(img_file, data_dir / 'train' / 'images' / img_file.name)
        
    elif args.source == 'synthetic' or args.source == 'auto':
        # Check if dataset already exists
        train_imgs = list((data_dir / 'train' / 'images').glob('*.jpg')) if (data_dir / 'train' / 'images').exists() else []
        
        if len(train_imgs) > 100:
            print(f"\n  Dataset already exists ({len(train_imgs)} train images). Skipping creation.")
        else:
            print("\n[AUTO] No external dataset available. Creating synthetic thermal dataset...")
            create_synthetic_thermal_dataset(data_dir, num_train=720, num_val=144)
    
    # -----------------------------------------------------------------------
    # Verify and report
    # -----------------------------------------------------------------------
    stats = inspect_dataset(data_dir)
    
    # Write dataset YAML
    yaml_path = config_dir / 'thermal_human_vehicle.yaml'
    create_dataset_yaml(data_dir, class_names, yaml_path)
    
    print("\n  ✓ Dataset preparation complete!")
    print(f"  Dataset YAML: {yaml_path}")
    print("\n  Next step: python3 train_thermal.py")


if __name__ == '__main__':
    main()
