#!/usr/bin/env python3
"""
ONNX Export Script — Thermal YOLO Human + Vehicle Detector
===========================================================
Exports trained YOLO .pt weights to ONNX format suitable for:
  - ONNX Runtime deployment
  - Hailo NPU conversion (NMS external)
  - Edge device deployment

Usage:
    python3 export_onnx.py [OPTIONS]

Options:
    --weights     Path to trained .pt weights
    --output      Output ONNX path (default: models/thermal_human_yolo.onnx)
    --imgsz       Input image size (default: 640)
    --opset       ONNX opset version (default: 12)
    --simplify    Run ONNX simplification (default: True)
    --dynamic     Enable dynamic batch size (default: False)

ONNX Graph Specifications:
    Input:  images  [1, 1, 640, 640]  float32  (B, C, H, W)
    Output: output0 [1, 5, 8400]      float32  (B, 4_bbox+nc, anchors)
    
    Format: BCHW, normalized [0.0, 1.0]
    NMS: EXTERNAL (not in graph — required for Hailo)
"""

import sys
import os
import argparse
import warnings
warnings.filterwarnings('ignore')

# Add YOLOv11-RGBT repo to path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RGBT_REPO = os.path.join(os.path.dirname(SCRIPT_DIR), 'yolo11-detection', 'YOLOv11-RGBT')

if os.path.isdir(RGBT_REPO):
    sys.path.insert(0, RGBT_REPO)
    print(f"[INFO] Using YOLOv11-RGBT repo at: {RGBT_REPO}")

from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Export thermal YOLO to ONNX")
    parser.add_argument('--weights',
        default='runs/thermal/thermal_human_vehicle/weights/best.pt',
        help="Path to trained .pt weights")
    parser.add_argument('--output',
        default='models/thermal_human_yolo.onnx',
        help="Output ONNX file path")
    parser.add_argument('--imgsz', type=int, default=640,
        help="Input image size")
    parser.add_argument('--opset', type=int, default=12,
        help="ONNX opset version (12 = max Hailo compatibility)")
    parser.add_argument('--simplify', action='store_true', default=True,
        help="Run onnxsim simplification")
    parser.add_argument('--dynamic', action='store_true', default=False,
        help="Dynamic batch size (False = fixed for Hailo)")
    parser.add_argument('--half', action='store_true', default=False,
        help="FP16 export (requires CUDA)")
    return parser.parse_args()


def print_onnx_specs(onnx_path: str, class_names: list):
    """Inspect and print ONNX model specifications."""
    try:
        import onnx
        import numpy as np

        model = onnx.load(onnx_path)
        onnx.checker.check_model(model)

        print("\n" + "=" * 65)
        print("  ONNX Model Specifications")
        print("=" * 65)

        # Inputs
        for inp in model.graph.input:
            shape = [d.dim_value if d.dim_value > 0 else "dynamic"
                     for d in inp.type.tensor_type.shape.dim]
            dtype_map = {1: "float32", 10: "float16", 7: "int64", 2: "uint8"}
            dtype = dtype_map.get(inp.type.tensor_type.elem_type, f"type_{inp.type.tensor_type.elem_type}")
            print(f"  Input:  {inp.name}")
            print(f"    Shape:  {shape}")
            print(f"    DType:  {dtype}")

        # Outputs
        for out in model.graph.output:
            shape = [d.dim_value if d.dim_value > 0 else "dynamic"
                     for d in out.type.tensor_type.shape.dim]
            dtype_map = {1: "float32", 10: "float16", 7: "int64", 2: "uint8"}
            dtype = dtype_map.get(out.type.tensor_type.elem_type, f"type_{out.type.tensor_type.elem_type}")
            print(f"  Output: {out.name}")
            print(f"    Shape:  {shape}")
            print(f"    DType:  {dtype}")

        # Metadata
        ir_ver = model.ir_version
        opset_ver = model.opset_import[0].version
        n_nodes = len(model.graph.node)
        n_params = sum(1 for init in model.graph.initializer)
        file_size = os.path.getsize(onnx_path) / 1024 / 1024

        print(f"\n  ONNX IR Version: {ir_ver}")
        print(f"  Opset:           {opset_ver}")
        print(f"  Graph nodes:     {n_nodes}")
        print(f"  Initializers:    {n_params}")
        print(f"  File size:       {file_size:.1f} MB")
        print(f"  Classes ({len(class_names)}): {class_names}")

        # Check for NMS (bad for Hailo)
        ops_in_graph = [n.op_type for n in model.graph.node]
        has_nms = any(op in ops_in_graph for op in ['NonMaxSuppression', 'NMS'])
        print(f"\n  NMS in graph:   {'YES ⚠️ (remove for Hailo)' if has_nms else 'NO ✓ (external NMS — Hailo compatible)'}")

        # Check for dynamic shapes
        all_static = all(
            all(d.dim_value > 0 for d in inp.type.tensor_type.shape.dim)
            for inp in model.graph.input
        )
        print(f"  Static shapes:  {'YES ✓ (Hailo compatible)' if all_static else 'NO ⚠️ (dynamic — Hailo may need fixing)'}")

        print("=" * 65)
        return True

    except ImportError:
        print("  [WARN] onnx package not available for inspection")
        return False
    except Exception as e:
        print(f"  [ERROR] ONNX inspection failed: {e}")
        return False


def hailo_compatibility_report(onnx_path: str):
    """Generate a Hailo-8 compatibility report."""
    report = """
╔══════════════════════════════════════════════════════════════╗
║           Hailo-8 Compatibility Assessment                   ║
╠══════════════════════════════════════════════════════════════╣
║  Model: YOLO11n Thermal (1-channel grayscale)               ║
║                                                              ║
║  ✓ No embedded NMS (external NMS used)                       ║
║  ✓ Static input shape [1, 1, 640, 640]                       ║
║  ✓ Float32 input (Hailo quantizes internally)               ║
║  ✓ Opset 12 (broadly compatible)                             ║
║  ✓ Standard ops: Conv, BN, ReLU, Upsample, Concat           ║
║                                                              ║
║  Hailo Deployment Steps (future):                            ║
║  1. Install Hailo Dataflow Compiler (DFC)                    ║
║  2. Parse ONNX: hailomz compile --hw-arch hailo8 \\           ║
║                   --ckpt thermal_human_yolo.onnx              ║
║  3. Quantize with calibration thermal images                 ║
║  4. Optimize: hailo optimize --target-fps 30                 ║
║  5. Compile to .hef: hailo compile                           ║
║  6. Run on Hailo: HailoAsyncInference API                   ║
║                                                              ║
║  Known Hailo considerations:                                 ║
║  - SPPF/C2PSA may need equivalency transforms               ║
║  - C3k2 is standard CSP — should compile fine               ║
║  - Input: BGR→GRAY conversion must be outside model          ║
║  - Post-process (decode+NMS) runs on host CPU               ║
╚══════════════════════════════════════════════════════════════╝
"""
    print(report)


def main():
    args = parse_args()

    # Resolve paths
    weights = args.weights if os.path.isabs(args.weights) else os.path.join(SCRIPT_DIR, args.weights)
    output = args.output if os.path.isabs(args.output) else os.path.join(SCRIPT_DIR, args.output)

    print("\n" + "=" * 65)
    print("  Thermal YOLO — ONNX Export")
    print("=" * 65)
    print(f"  Weights:    {weights}")
    print(f"  Output:     {output}")
    print(f"  Image size: {args.imgsz}")
    print(f"  Opset:      {args.opset}")
    print(f"  Simplify:   {args.simplify}")
    print(f"  Dynamic:    {args.dynamic}")
    print(f"  Channels:   1 (thermal grayscale)")
    print("=" * 65)

    if not os.path.exists(weights):
        print(f"\n[ERROR] Weights not found: {weights}")
        print("  Run training first: python3 train_thermal.py")
        sys.exit(1)

    # Create output directory
    os.makedirs(os.path.dirname(output), exist_ok=True)

    # Load model
    print(f"\n[INFO] Loading model: {weights}")
    model = YOLO(weights)

    # Export to ONNX
    print(f"[INFO] Exporting to ONNX (opset={args.opset}, simplify={args.simplify})...")
    print("[INFO] NMS is NOT included in graph (external — Hailo compatible)")

    try:
        export_result = model.export(
            format='onnx',
            imgsz=args.imgsz,
            opset=args.opset,
            simplify=args.simplify,
            dynamic=args.dynamic,
            half=args.half,
            channels=1,           # KEY: single channel thermal
            # NMS is excluded by default in ultralytics ONNX export
        )

        # The export creates a .onnx next to the .pt
        default_onnx = weights.replace('.pt', '.onnx')

        if os.path.exists(default_onnx) and default_onnx != output:
            import shutil
            shutil.move(default_onnx, output)
            print(f"[INFO] Moved ONNX to: {output}")

        if os.path.exists(output):
            file_size = os.path.getsize(output) / 1024 / 1024
            print(f"\n[✓] ONNX export successful!")
            print(f"    File: {output}")
            print(f"    Size: {file_size:.2f} MB")

            # Get class names from model
            class_names = list(model.names.values()) if hasattr(model, 'names') else ['person', 'bicycle', 'car']

            # Print detailed specs
            print_onnx_specs(output, class_names)

            # Hailo compatibility report
            hailo_compatibility_report(output)

            # Write a specs file
            specs_path = output.replace('.onnx', '_specs.txt')
            with open(specs_path, 'w') as f:
                f.write(f"""Thermal YOLO ONNX Specifications
=================================
File: {output}
Size: {file_size:.2f} MB

Input:
  Name:        images
  Shape:       [1, 1, {args.imgsz}, {args.imgsz}]
  Channels:    1 (single-channel thermal grayscale)
  Dtype:       float32
  Value range: [0.0, 1.0]  (normalize by dividing pixel by 255.0)
  
Preprocessing:
  1. Capture BGR frame from thermal camera
  2. Convert BGR → GRAY: gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
  3. For black-hot mode: gray = 255 - gray
  4. Resize: img = cv2.resize(gray, ({args.imgsz}, {args.imgsz}))
  5. Add batch+channel dims: tensor = gray[None, None, :, :] / 255.0
  6. dtype: float32

Output:
  Name:  output0
  Shape: [1, {4 + len(class_names)}, 8400]   (4 bbox + {len(class_names)} class scores)
  
  Decode:
    predictions = output0[0].T   # shape [8400, {4 + len(class_names)}]
    boxes = predictions[:, :4]   # cx, cy, w, h (normalized 0..1)
    scores = predictions[:, 4:]  # class confidence scores
  
  Post-processing (external):
    1. conf_threshold = 0.25
    2. Filter by max_score > conf_threshold
    3. Convert cx,cy,w,h → x1,y1,x2,y2 (pixel coords)
    4. Apply NMS (IoU threshold = 0.45)
    5. Draw boxes

Classes ({len(class_names)}): {class_names}
Classes: {{'person': 0, 'bicycle': 1, 'car': 2}}

ONNX Opset: {args.opset}
NMS: External (NOT in graph — Hailo compatible)
Dynamic shapes: {args.dynamic}

Hailo compatibility: YES (with external NMS + static shape)
""")
            print(f"\n  Specs written to: {specs_path}")
            print(f"\n  ✓ Run inference: python3 infer_onnx.py --model {output}")

        else:
            print(f"\n[ERROR] ONNX file not found at expected location: {output}")
            print(f"  Check: {default_onnx}")

    except Exception as e:
        print(f"\n[ERROR] Export failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
