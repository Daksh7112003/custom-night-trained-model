#!/usr/bin/env python3
"""
Prepare Combined Dataset (OLD Dataset + NEW White-Hot Video Dataset)
=====================================================================
Applies strict VIDEO-LEVEL split to prevent frame leakage.
Detects duplicates, combines images/labels, and updates dataset YAML.
"""

import os
import glob
import cv2
import json
import shutil
import hashlib
import yaml
from pathlib import Path

FILTERED_DIR = "/home/daksh/Downloads/custom-night-trained-model/thermal_training/extracted_700_frames"
ANNOTATIONS_DIR = "/home/daksh/Downloads/custom-night-trained-model/thermal_training/annotations"
COMBINED_DIR = "/home/daksh/Downloads/custom-night-trained-model/thermal_training/dataset_combined"
YAML_PATH = "/home/daksh/Downloads/custom-night-trained-model/configs/thermal_combined.yaml"
MANIFEST_PATH = "/home/daksh/Downloads/custom-night-trained-model/thermal_training/combined_manifest.json"

# Video-Level Split Definition to eliminate frame leakage across Train/Val/Test
TRAIN_VIDEOS = [
    "Generate_a_highly_realistic_UA",
    "Generate_a_realistic_thermal",
    "u_have_seen_viewpro_white_hot",
    "video_sample_60m-30_1"
]

VAL_VIDEOS = [
    "mountain"
]

TEST_VIDEOS = [
    "SEE_THE_CAMERA_IS_ONLY_WHITE_H"
]

def hash_file(filepath):
    """Compute MD5 hash of image to detect exact duplicate files."""
    hasher = hashlib.md5()
    with open(filepath, 'rb') as f:
        buf = f.read(65536)
        while len(buf) > 0:
            hasher.update(buf)
            buf = f.read(65536)
    return hasher.hexdigest()

def prepare_combined():
    # Setup combined directory structure
    for split in ['train', 'val', 'test']:
        os.makedirs(os.path.join(COMBINED_DIR, split, 'images'), exist_ok=True)
        os.makedirs(os.path.join(COMBINED_DIR, split, 'labels'), exist_ok=True)

    seen_hashes = set()
    manifest = []
    counts = {'train': 0, 'val': 0, 'test': 0}

    print("=" * 65)
    print("  Combining Datasets with Strict Video-Level Split")
    print("=" * 65)
    print(f"TRAIN Videos: {TRAIN_VIDEOS}")
    print(f"VAL Videos:   {VAL_VIDEOS}")
    print(f"TEST Videos:  {TEST_VIDEOS}\n")

    # 1. First, include OLD synthetic/existing dataset frames if available
    old_data_dir = "/home/daksh/thermal/dataset/thermal_human_vehicle"
    if os.path.exists(old_data_dir):
        print(f"[INFO] Incorporating old dataset from {old_data_dir}")
        for split in ['train', 'val']:
            img_dir = os.path.join(old_data_dir, split, 'images')
            lbl_dir = os.path.join(old_data_dir, split, 'labels')
            if os.path.exists(img_dir):
                for img_name in sorted(os.listdir(img_dir)):
                    ipath = os.path.join(img_dir, img_name)
                    lpath = os.path.join(lbl_dir, img_name.replace('.jpg', '.txt').replace('.png', '.txt'))
                    if not os.path.isfile(ipath):
                        continue
                    h_val = hash_file(ipath)
                    if h_val in seen_hashes:
                        continue
                    seen_hashes.add(h_val)

                    target_split = 'train' if split == 'train' else 'val'
                    dest_img = os.path.join(COMBINED_DIR, target_split, 'images', f"old_{img_name}")
                    dest_lbl = os.path.join(COMBINED_DIR, target_split, 'labels', f"old_{os.path.basename(lpath)}")
                    shutil.copy(ipath, dest_img)
                    if os.path.exists(lpath):
                        shutil.copy(lpath, dest_lbl)
                    else:
                        with open(dest_lbl, "w") as f:
                            f.write("")
                    counts[target_split] += 1
                    manifest.append({
                        "source": "old_dataset",
                        "video_name": "N/A",
                        "split": target_split,
                        "image_path": dest_img,
                        "label_path": dest_lbl
                    })

    # 2. Incorporate NEW Video Dataset with Video-Level Split
    vdirs = sorted([d for d in glob.glob(os.path.join(FILTERED_DIR, "*")) if os.path.isdir(d)])

    for vdir in vdirs:
        vstem = os.path.basename(vdir)

        if vstem in TRAIN_VIDEOS:
            target_split = 'train'
        elif vstem in VAL_VIDEOS:
            target_split = 'val'
        elif vstem in TEST_VIDEOS:
            target_split = 'test'
        else:
            print(f"[WARN] Video {vstem} not explicitly in split lists. Assigning to train.")
            target_split = 'train'

        frames = sorted(glob.glob(os.path.join(vdir, "*.jpg")))
        ann_dir = os.path.join(ANNOTATIONS_DIR, vstem)

        v_added = 0
        for fpath in frames:
            fname = os.path.basename(fpath)
            h_val = hash_file(fpath)
            if h_val in seen_hashes:
                continue
            seen_hashes.add(h_val)

            txt_name = os.path.splitext(fname)[0] + ".txt"
            lpath = os.path.join(ann_dir, txt_name)

            dest_img = os.path.join(COMBINED_DIR, target_split, 'images', fname)
            dest_lbl = os.path.join(COMBINED_DIR, target_split, 'labels', txt_name)

            shutil.copy(fpath, dest_img)
            if os.path.exists(lpath):
                shutil.copy(lpath, dest_lbl)
            else:
                with open(dest_lbl, "w") as f:
                    f.write("")

            counts[target_split] += 1
            v_added += 1
            manifest.append({
                "source": "new_video_dataset",
                "video_name": vstem,
                "split": target_split,
                "image_path": dest_img,
                "label_path": dest_lbl
            })

        print(f"Added Video [{vstem}] -> {target_split.upper()} split: {v_added} images")

    # Create YAML config
    yaml_content = {
        "path": COMBINED_DIR,
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": 3,
        "names": ["person", "bicycle", "car"]
    }

    with open(YAML_PATH, "w") as f:
        yaml.dump(yaml_content, f, default_flow_style=False)

    with open(MANIFEST_PATH, "w") as f:
        json.dump(manifest, f, indent=2)

    print("\n" + "=" * 65)
    print("COMBINED DATASET SUMMARY:")
    print(f"  Train Set: {counts['train']} images")
    print(f"  Val Set:   {counts['val']} images")
    print(f"  Test Set:  {counts['test']} images")
    print(f"  Total:     {sum(counts.values())} images")
    print(f"  YAML Config: {YAML_PATH}")
    print(f"  Manifest:    {MANIFEST_PATH}")
    print("=" * 65)

if __name__ == "__main__":
    prepare_combined()
