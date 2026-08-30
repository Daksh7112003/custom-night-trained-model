#!/usr/bin/env python3
"""
Thermal Human + Vehicle Detector — Training Script
====================================================
Trains a YOLO11n model on single-channel (grayscale) thermal imagery
for detecting persons, bicycles, and cars from UAV thermal cameras.

Uses YOLOv11-RGBT repository with:
    use_simotm = "Gray"   (8-bit grayscale thermal images)
    channels   = 1        (single input channel)

Camera target: Viewpro A10T UAV thermal camera
Operational mode: Black-hot and White-hot thermal imagery

Usage:
    python3 train_thermal.py [OPTIONS]

Options:
    --model       Model YAML or pretrained .pt file
    --data        Dataset YAML file
    --epochs      Number of training epochs (default: 100)
    --batch       Batch size (default: 16, reduce if OOM)
    --imgsz       Image size (default: 640)
    --device      Training device (default: auto)
    --workers     DataLoader workers (default: 4)
    --lr          Learning rate (default: 0.01)
    --project     Output project name
    --name        Run name
    --resume      Resume from checkpoint path
"""

import sys
import os
import argparse
import warnings
warnings.filterwarnings('ignore')

# ──────────────────────────────────────────────────────────────
# Paths: Add YOLOv11-RGBT repo to Python path so we use the
# modified ultralytics with thermal (use_simotm) support.
# ──────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RGBT_REPO = os.path.join(os.path.dirname(SCRIPT_DIR), 'yolo11-detection', 'YOLOv11-RGBT')

if os.path.isdir(RGBT_REPO):
    sys.path.insert(0, RGBT_REPO)
    print(f"[INFO] Using YOLOv11-RGBT repo at: {RGBT_REPO}")
else:
    print(f"[WARN] YOLOv11-RGBT not found at {RGBT_REPO}")
    print("[WARN] Using system ultralytics — thermal (Gray) mode may not be supported")

from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train thermal YOLO detector for human + vehicle detection"
    )
    parser.add_argument('--model',
        default='configs/yolo11n-thermal.yaml',
        help="Model YAML (fresh training) or .pt file (fine-tune)")
    parser.add_argument('--data',
        default='configs/thermal_human_vehicle.yaml',
        help="Dataset YAML file")
    parser.add_argument('--epochs', type=int, default=100,
        help="Training epochs")
    parser.add_argument('--batch', type=int, default=16,
        help="Batch size")
    parser.add_argument('--imgsz', type=int, default=640,
        help="Input image size")
    parser.add_argument('--device', default='',
        help="Device: '' (auto), 'cpu', '0', '0,1'")
    parser.add_argument('--workers', type=int, default=4,
        help="DataLoader workers")
    parser.add_argument('--lr', type=float, default=0.01,
        help="Initial learning rate")
    parser.add_argument('--project', default='runs/thermal',
        help="Project output directory")
    parser.add_argument('--name', default='thermal_human_vehicle',
        help="Run name")
    parser.add_argument('--resume', default='',
        help="Resume training from checkpoint")
    parser.add_argument('--patience', type=int, default=30,
        help="Early stopping patience (epochs)")
    parser.add_argument('--amp', action='store_true', default=False,
        help="Use AMP (mixed precision) - requires CUDA")
    return parser.parse_args()


def main():
    args = parse_args()

    # Resolve paths relative to script directory
    model_path = os.path.join(SCRIPT_DIR, args.model) if not os.path.isabs(args.model) else args.model
    data_path = os.path.join(SCRIPT_DIR, args.data) if not os.path.isabs(args.data) else args.data
    project_path = os.path.join(SCRIPT_DIR, args.project) if not os.path.isabs(args.project) else args.project

    print("\n" + "=" * 65)
    print("  Thermal YOLO Training — Human + Vehicle Detection")
    print("=" * 65)
    print(f"  Model:    {model_path}")
    print(f"  Dataset:  {data_path}")
    print(f"  Epochs:   {args.epochs}")
    print(f"  Batch:    {args.batch}")
    print(f"  ImgSz:    {args.imgsz}")
    print(f"  Device:   {args.device if args.device else 'auto'}")
    print(f"  Workers:  {args.workers}")
    print(f"  LR:       {args.lr}")
    print(f"  Input:    1-channel grayscale (thermal)")
    print(f"  Mode:     use_simotm=Gray, channels=1")
    print("=" * 65 + "\n")

    # ──────────────────────────────────────────────────────────
    # Validate inputs
    # ──────────────────────────────────────────────────────────
    if not os.path.exists(data_path):
        print(f"[ERROR] Dataset YAML not found: {data_path}")
        print("  Run: python3 prepare_dataset.py")
        sys.exit(1)

    # ──────────────────────────────────────────────────────────
    # Load model
    # ──────────────────────────────────────────────────────────
    if args.resume:
        resume_path = args.resume if os.path.isabs(args.resume) else os.path.join(SCRIPT_DIR, args.resume)
        print(f"[INFO] Resuming from: {resume_path}")
        model = YOLO(resume_path)
    else:
        print(f"[INFO] Loading model: {model_path}")
        model = YOLO(model_path)

    # ──────────────────────────────────────────────────────────
    # Determine device
    # ──────────────────────────────────────────────────────────
    import torch
    if not args.device:
        device = '0' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device

    if device == 'cpu':
        print("[WARN] Training on CPU — this will be slow!")
        print("[WARN] Consider fixing GPU driver or using smaller batch/epochs")
        # Reduce workers for CPU training
        if args.workers > 2:
            args.workers = 2
            print(f"[INFO] Reduced workers to {args.workers} for CPU")
        # Reduce batch if large
        if args.batch > 8:
            args.batch = 8
            print(f"[INFO] Reduced batch to {args.batch} for CPU")

    print(f"[INFO] Training device: {device}")

    # ──────────────────────────────────────────────────────────
    # Train with thermal-optimized hyperparameters
    # ──────────────────────────────────────────────────────────
    # Thermal augmentation strategy:
    # - No HSV hue shifts (grayscale)
    # - High contrast augmentation (low-contrast thermal)
    # - Mosaic ON (useful for small objects in thermal)
    # - Flipud + Fliplr (UAV view — no gravity cues needed)
    # - Erasing simulation (occlusion in thermal scenes)

    train_kwargs = dict(
        data=data_path,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=device,
        workers=args.workers,
        optimizer='SGD',
        lr0=args.lr,
        lrf=0.001,          # final LR fraction
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3,
        warmup_momentum=0.8,
        project=project_path,
        name=args.name,
        patience=args.patience,
        save=True,
        save_period=-1,     # save best only
        cache=False,        # disable cache on CPU to save RAM
        close_mosaic=10,    # disable mosaic last 10 epochs
        amp=args.amp,

        # ── Thermal-specific augmentation ──────────────────
        # Thermal imagery: grayscale, low contrast, no color
        hsv_h=0.0,          # no hue shift (grayscale)
        hsv_s=0.0,          # no saturation shift
        hsv_v=0.4,          # brightness variation (key for thermal)
        flipud=0.3,          # vertical flip (UAV top-down view)
        fliplr=0.5,          # horizontal flip
        degrees=5.0,         # small rotation (camera gimbal)
        translate=0.15,      # translation
        scale=0.5,           # scale variation (altitude changes)
        shear=2.0,           # slight shear
        perspective=0.0,     # no perspective (thermal is flat)
        mosaic=1.0,          # mosaic (good for small humans)
        mixup=0.0,           # no mixup (confuses thermal intensity)
        copy_paste=0.0,

        # ── Model specifics ────────────────────────────────
        use_simotm='Gray',   # KEY: tells framework to load 1-ch grayscale
        channels=1,          # KEY: single input channel

        verbose=True,
    )

    if args.resume:
        train_kwargs['resume'] = True

    results = model.train(**train_kwargs)

    # ──────────────────────────────────────────────────────────
    # Report results
    # ──────────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  Training Complete!")
    print("=" * 65)

    best_weights = os.path.join(project_path, args.name, 'weights', 'best.pt')
    last_weights = os.path.join(project_path, args.name, 'weights', 'last.pt')

    print(f"  Best weights: {best_weights}")
    print(f"  Last weights: {last_weights}")

    if hasattr(results, 'results_dict'):
        r = results.results_dict
        print(f"\n  Results:")
        for key in ['metrics/precision(B)', 'metrics/recall(B)',
                    'metrics/mAP50(B)', 'metrics/mAP50-95(B)']:
            if key in r:
                print(f"    {key.split('/')[-1].split('(')[0]:15s}: {r[key]:.4f}")

    print(f"\n  Next step: python3 export_onnx.py --weights {best_weights}")


if __name__ == '__main__':
    main()
