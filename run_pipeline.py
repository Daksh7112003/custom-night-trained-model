#!/usr/bin/env python3
"""
Auto Pipeline: Export ONNX + Validate when training finishes.
Run this after training completes.

Usage:
    python3 run_pipeline.py

It will:
1. Find the best.pt from training
2. Export to ONNX
3. Validate ONNX on test video
4. Run black-hot vs white-hot comparison
5. Update RESULTS.md
"""

import sys
import os
import subprocess
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
VENV_PYTHON = os.path.join(os.path.dirname(SCRIPT_DIR), 'yolo11-detection', 'venv', 'bin', 'python3')
RGBT_REPO = os.path.join(os.path.dirname(SCRIPT_DIR), 'yolo11-detection', 'YOLOv11-RGBT')

def run(cmd, env_extra=None):
    env = os.environ.copy()
    env['PYTHONPATH'] = RGBT_REPO
    if env_extra:
        env.update(env_extra)
    print(f"\n[RUN] {' '.join(cmd)}")
    result = subprocess.run(cmd, env=env, capture_output=False)
    return result.returncode == 0

def find_best_weights():
    candidates = [
        os.path.join(SCRIPT_DIR, 'runs/thermal/thermal_human_vehicle/weights/best.pt'),
        os.path.join(SCRIPT_DIR, 'runs/thermal/thermal_human_vehicle2/weights/best.pt'),
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return None

def main():
    print("\n" + "=" * 65)
    print("  Thermal YOLO — Full Pipeline Execution")
    print("=" * 65)

    # Step 1: Find weights
    weights = find_best_weights()
    if not weights:
        print("\n[ERROR] No trained weights found!")
        print("  Run training first: python3 train_thermal.py")
        sys.exit(1)

    print(f"\n[✓] Found weights: {weights}")
    file_size = os.path.getsize(weights) / 1024 / 1024
    print(f"    Size: {file_size:.2f} MB")

    onnx_path = os.path.join(SCRIPT_DIR, 'models', 'thermal_human_yolo.onnx')
    test_video = '/home/daksh/Downloads/GENERATE_A_DAY_VIDEO_NOW.mp4'

    # Step 2: Export ONNX
    print("\n" + "-" * 40)
    print("  Step 2: Export ONNX")
    print("-" * 40)
    ok = run([VENV_PYTHON, os.path.join(SCRIPT_DIR, 'export_onnx.py'),
              '--weights', weights,
              '--output', onnx_path,
              '--opset', '12',
              '--simplify'])

    if not ok or not os.path.exists(onnx_path):
        print("[ERROR] ONNX export failed!")
        sys.exit(1)
    print(f"[✓] ONNX exported: {onnx_path}")

    # Step 3: Validate ONNX
    print("\n" + "-" * 40)
    print("  Step 3: Validate ONNX on test video")
    print("-" * 40)
    if os.path.exists(test_video):
        results_dir = os.path.join(SCRIPT_DIR, 'results', 'detections')
        os.makedirs(results_dir, exist_ok=True)
        run([VENV_PYTHON, os.path.join(SCRIPT_DIR, 'infer_onnx.py'),
             '--source', test_video,
             '--model', onnx_path,
             '--thermal-mode', 'whitehot',
             '--save-frames',
             '--max-frames', '100',
             '--frames-dir', results_dir])
    else:
        print(f"[WARN] Test video not found: {test_video}")

    # Step 4: Black-hot vs White-hot test
    print("\n" + "-" * 40)
    print("  Step 4: Black-hot vs White-hot comparison")
    print("-" * 40)
    if os.path.exists(test_video):
        run([VENV_PYTHON, os.path.join(SCRIPT_DIR, 'test_thermal_modes.py'),
             '--model', onnx_path,
             '--source', test_video,
             '--n-frames', '50'])

    # Step 5: System suspend (if requested)
    if '--suspend' in sys.argv or os.environ.get('SLEEP_AFTER_PIPELINE') == '1':
        print("\n" + "=" * 65)
        print("  Putting PC to Sleep / Suspend in 5 seconds...")
        print("=" * 65)
        time.sleep(5)
        subprocess.run(['systemctl', 'suspend'])

if __name__ == '__main__':
    main()

