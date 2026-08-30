#!/usr/bin/env python3
"""
ONNX Runtime Inference — Thermal Human + Vehicle Detector
==========================================================
Runs thermal YOLO inference using ONNX Runtime.
Processes thermal video or images and detects persons + vehicles.

MANDATORY: This verifies the ONNX export worked correctly.

Usage:
    # Run on test video
    python3 infer_onnx.py --source /home/daksh/Downloads/GENERATE_A_DAY_VIDEO_NOW.mp4

    # Run on a single image
    python3 infer_onnx.py --source /path/to/thermal_image.jpg

    # Run with black-hot inversion
    python3 infer_onnx.py --source video.mp4 --thermal-mode blackhot

    # Save output video
    python3 infer_onnx.py --source video.mp4 --save-video output.mp4

    # Show live window
    python3 infer_onnx.py --source video.mp4 --show

Options:
    --model          ONNX model path (default: models/thermal_human_yolo.onnx)
    --source         Input: video file, image file, or RTSP URL
    --thermal-mode   whitehot | blackhot (default: whitehot)
    --conf           Confidence threshold (default: 0.25)
    --iou            NMS IoU threshold (default: 0.45)
    --imgsz          Model input size (default: 640)
    --save-frames    Save detection frames as PNG
    --save-video     Output video path
    --show           Display live window
    --max-frames     Maximum frames to process (default: all)
"""

import sys
import os
import argparse
import time
import warnings
warnings.filterwarnings('ignore')

import cv2
import numpy as np

# ─────────────────────────────────────────────────────────
# Class definitions
# ─────────────────────────────────────────────────────────
CLASS_NAMES = ['person', 'bicycle', 'car']
CLASS_COLORS = {
    'person':  (0,   255, 128),   # green — humans
    'bicycle': (255, 200,   0),   # yellow — bicycles
    'car':     (0,   140, 255),   # orange — vehicles
}


def parse_args():
    parser = argparse.ArgumentParser(description="ONNX thermal inference validator")
    parser.add_argument('--model', default='models/thermal_human_yolo.onnx')
    parser.add_argument('--source',
        default='/home/daksh/Downloads/GENERATE_A_DAY_VIDEO_NOW.mp4',
        help="Input source (video, image, or RTSP URL)")
    parser.add_argument('--thermal-mode', choices=['whitehot', 'blackhot'],
        default='whitehot', help="Thermal palette mode")
    parser.add_argument('--conf', type=float, default=0.25)
    parser.add_argument('--iou', type=float, default=0.45)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--save-frames', action='store_true', default=False,
        help="Save detection result images")
    parser.add_argument('--save-video', default='',
        help="Path to save output video")
    parser.add_argument('--show', action='store_true', default=False)
    parser.add_argument('--max-frames', type=int, default=0,
        help="Max frames to process (0=all)")
    parser.add_argument('--frames-dir', default='results/detections',
        help="Directory to save result frames")
    return parser.parse_args()


# ─────────────────────────────────────────────────────────
# Preprocessing
# ─────────────────────────────────────────────────────────
def preprocess_thermal_frame(bgr_frame: np.ndarray,
                              thermal_mode: str,
                              imgsz: int = 640):
    """
    Convert BGR camera frame to normalized single-channel thermal tensor.

    Pipeline:
        BGR frame → GRAY → [invert if black-hot] → resize → normalize → BCHW float32

    Args:
        bgr_frame:    Input BGR frame from camera/video
        thermal_mode: 'whitehot' or 'blackhot'
        imgsz:        Model input size

    Returns:
        tensor:    np.ndarray [1, 1, imgsz, imgsz] float32 in [0.0, 1.0]
        gray_vis:  np.ndarray [H, W] uint8 for visualization
    """
    # Step 1: BGR → GRAY (extract thermal luminance)
    gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)

    # Step 2: Black-hot inversion if needed
    # Black-hot: hot objects appear dark → invert so hot = bright (better for detection)
    if thermal_mode == 'blackhot':
        gray = 255 - gray

    gray_vis = gray.copy()  # keep for visualization

    # Step 3: Resize to model input size
    resized = cv2.resize(gray, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR)

    # Step 4: Normalize [0, 255] → [0.0, 1.0]
    normalized = resized.astype(np.float32) / 255.0

    # Step 5: Add batch and channel dimensions [H, W] → [1, 1, H, W]
    tensor = normalized[np.newaxis, np.newaxis, :, :]   # BCHW

    return tensor, gray_vis


# ─────────────────────────────────────────────────────────
# Post-processing
# ─────────────────────────────────────────────────────────
def decode_predictions(output: np.ndarray,
                       conf_threshold: float,
                       iou_threshold: float,
                       orig_h: int, orig_w: int,
                       imgsz: int,
                       class_names: list):
    """
    Decode raw YOLO ONNX output to bounding boxes.

    YOLO11 output format:
        output shape: [1, 4+nc, 8400]
        - output[0, :4, :]  = cx, cy, w, h (normalized 0..1)
        - output[0, 4:, :]  = class scores

    Args:
        output:         Raw ONNX output [1, 4+nc, 8400]
        conf_threshold: Minimum confidence
        iou_threshold:  NMS IoU threshold
        orig_h, orig_w: Original frame size for rescaling
        imgsz:          Model input size
        class_names:    List of class names

    Returns:
        List of dicts: [{'bbox': [x1,y1,x2,y2], 'conf': float, 'cls': int, 'name': str}]
    """
    # Transpose: [1, 5, 8400] → [8400, 5]
    preds = output[0].T   # shape: [8400, 4+nc]

    nc = len(class_names)
    boxes_xywh = preds[:, :4]   # cx, cy, w, h
    scores = preds[:, 4:]        # shape [8400, nc]

    # Get max class score per box
    class_ids = np.argmax(scores, axis=1)          # [8400]
    confidences = np.max(scores, axis=1)           # [8400]

    # Filter by confidence
    mask = confidences > conf_threshold
    if not mask.any():
        return []

    boxes_xywh = boxes_xywh[mask]
    confidences = confidences[mask]
    class_ids = class_ids[mask]

    # Convert cx,cy,w,h (normalized 0..1 relative to imgsz)
    # to pixel coords relative to original frame
    scale_x = orig_w / imgsz
    scale_y = orig_h / imgsz

    cx = boxes_xywh[:, 0] * imgsz * scale_x
    cy = boxes_xywh[:, 1] * imgsz * scale_y
    bw = boxes_xywh[:, 2] * imgsz * scale_x
    bh = boxes_xywh[:, 3] * imgsz * scale_y

    x1 = cx - bw / 2
    y1 = cy - bh / 2
    x2 = cx + bw / 2
    y2 = cy + bh / 2

    # Clamp to frame boundaries
    x1 = np.clip(x1, 0, orig_w)
    y1 = np.clip(y1, 0, orig_h)
    x2 = np.clip(x2, 0, orig_w)
    y2 = np.clip(y2, 0, orig_h)

    # Apply NMS using OpenCV
    boxes_list = []
    conf_list = []
    for i in range(len(x1)):
        boxes_list.append([int(x1[i]), int(y1[i]), int(x2[i]-x1[i]), int(y2[i]-y1[i])])
        conf_list.append(float(confidences[i]))

    # Group by class for per-class NMS
    detections = []
    unique_classes = np.unique(class_ids)

    for cls_id in unique_classes:
        cls_mask = class_ids == cls_id
        cls_boxes = [boxes_list[i] for i in range(len(boxes_list)) if cls_mask[i]]
        cls_confs = [conf_list[i] for i in range(len(conf_list)) if cls_mask[i]]

        if not cls_boxes:
            continue

        indices = cv2.dnn.NMSBoxes(cls_boxes, cls_confs, conf_threshold, iou_threshold)

        if len(indices) > 0:
            for idx in indices.flatten():
                b = cls_boxes[idx]
                detections.append({
                    'bbox': [b[0], b[1], b[0]+b[2], b[1]+b[3]],
                    'conf': cls_confs[idx],
                    'cls': int(cls_id),
                    'name': class_names[int(cls_id)] if int(cls_id) < len(class_names) else f"cls_{cls_id}"
                })

    return detections


# ─────────────────────────────────────────────────────────
# Visualization
# ─────────────────────────────────────────────────────────
def draw_detections(frame: np.ndarray, detections: list,
                    fps: float = 0.0, latency_ms: float = 0.0,
                    thermal_mode: str = 'whitehot') -> np.ndarray:
    """Draw bounding boxes and HUD on frame."""
    vis = frame.copy()

    # Draw detections
    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det['bbox']]
        name = det['name']
        conf = det['conf']
        color = CLASS_COLORS.get(name, (255, 255, 255))

        # Box
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

        # Label background
        label = f"{name} {conf:.2f}"
        (lw, lh), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        label_y = max(y1 - 5, lh + 5)
        cv2.rectangle(vis, (x1, label_y - lh - baseline - 5), (x1 + lw + 4, label_y), color, -1)
        cv2.putText(vis, label, (x1 + 2, label_y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2, cv2.LINE_AA)

    # HUD overlay
    h, w = vis.shape[:2]
    hud_y = 30
    hud_color = (0, 255, 180)

    # Count detections by class
    counts = {}
    for det in detections:
        counts[det['name']] = counts.get(det['name'], 0) + 1

    cv2.putText(vis, f"FPS: {fps:.1f}", (10, hud_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, hud_color, 2, cv2.LINE_AA)
    hud_y += 28
    cv2.putText(vis, f"Latency: {latency_ms:.1f}ms", (10, hud_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, hud_color, 2, cv2.LINE_AA)
    hud_y += 28
    cv2.putText(vis, f"Mode: {thermal_mode}", (10, hud_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, hud_color, 2, cv2.LINE_AA)
    hud_y += 28

    for name, count in sorted(counts.items()):
        color = CLASS_COLORS.get(name, (255, 255, 255))
        cv2.putText(vis, f"{name}: {count}", (10, hud_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
        hud_y += 28

    total = sum(counts.values())
    if total == 0:
        cv2.putText(vis, "No detections", (10, hud_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 100, 255), 2, cv2.LINE_AA)

    # Border for no-detection warning
    if total == 0:
        cv2.rectangle(vis, (0, 0), (w-1, h-1), (0, 50, 255), 3)

    return vis


# ─────────────────────────────────────────────────────────
# Main inference loop
# ─────────────────────────────────────────────────────────
def run_inference(args, ort_session, input_name: str, imgsz: int):
    """Main inference loop over video/image source."""
    source = args.source

    # Detect if source is image or video
    is_image = source.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tiff'))

    if is_image:
        frame = cv2.imread(source)
        if frame is None:
            print(f"[ERROR] Cannot read image: {source}")
            sys.exit(1)
        frames_to_process = [frame]
        total_frames = 1
    else:
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            print(f"[ERROR] Cannot open source: {source}")
            sys.exit(1)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps_src = cap.get(cv2.CAP_PROP_FPS)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"[INFO] Source: {w}×{h} @ {fps_src:.1f}fps, {total_frames} frames")
        frames_to_process = None  # will read in loop

    # Output video writer
    video_writer = None
    if args.save_video and not is_image:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        cap_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        cap_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        video_writer = cv2.VideoWriter(
            args.save_video, fourcc,
            cap.get(cv2.CAP_PROP_FPS) or 24,
            (cap_w, cap_h)
        )
        print(f"[INFO] Writing output video: {args.save_video}")

    # Frame save directory
    if args.save_frames:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        frames_dir = os.path.join(script_dir, args.frames_dir)
        os.makedirs(frames_dir, exist_ok=True)
        print(f"[INFO] Saving detection frames to: {frames_dir}")

    # Stats
    total_detections = {'person': 0, 'bicycle': 0, 'car': 0}
    frame_times = []
    frame_idx = 0
    detection_frames = 0

    print(f"\n[INFO] Starting inference...")
    print(f"[INFO] Thermal mode: {args.thermal_mode}")
    print(f"[INFO] Confidence: {args.conf}")
    print(f"[INFO] IoU threshold: {args.iou}")
    print(f"[INFO] Press 'q' to quit (if --show enabled)\n")

    try:
        while True:
            frame_start = time.perf_counter()

            # Read frame
            if is_image:
                if frame_idx >= len(frames_to_process):
                    break
                bgr_frame = frames_to_process[frame_idx]
            else:
                ret, bgr_frame = cap.read()
                if not ret:
                    break

            if args.max_frames > 0 and frame_idx >= args.max_frames:
                break

            h_orig, w_orig = bgr_frame.shape[:2]

            # Preprocess
            tensor, gray_vis = preprocess_thermal_frame(bgr_frame, args.thermal_mode, imgsz)

            # ONNX inference
            infer_start = time.perf_counter()
            outputs = ort_session.run(None, {input_name: tensor})
            infer_ms = (time.perf_counter() - infer_start) * 1000

            # Decode + NMS
            detections = decode_predictions(
                outputs[0], args.conf, args.iou,
                h_orig, w_orig, imgsz, CLASS_NAMES
            )

            # Stats
            frame_elapsed = (time.perf_counter() - frame_start) * 1000
            frame_times.append(frame_elapsed)
            if len(frame_times) > 30:
                frame_times.pop(0)

            fps = 1000.0 / (sum(frame_times) / len(frame_times))

            for det in detections:
                name = det['name']
                if name in total_detections:
                    total_detections[name] += 1
            if detections:
                detection_frames += 1

            # Draw visualization on original BGR frame
            vis_frame = draw_detections(
                bgr_frame, detections, fps, infer_ms, args.thermal_mode
            )

            # Print progress
            if frame_idx % 30 == 0 or frame_idx < 10:
                n_det = len(detections)
                persons = sum(1 for d in detections if d['name'] == 'person')
                vehicles = sum(1 for d in detections if d['name'] in ('bicycle', 'car'))
                print(f"  Frame {frame_idx:4d}: {fps:5.1f}fps  infer={infer_ms:5.1f}ms  "
                      f"dets={n_det} (persons={persons}, vehicles={vehicles})")

            # Save frames
            if args.save_frames and (frame_idx < 10 or frame_idx % 30 == 0 or detections):
                fname = os.path.join(frames_dir, f"frame_{frame_idx:06d}.png")
                cv2.imwrite(fname, vis_frame)

            # Write video
            if video_writer:
                video_writer.write(vis_frame)

            # Show window
            if args.show:
                cv2.imshow("Thermal YOLO — Human + Vehicle Detection", vis_frame)
                key = cv2.waitKey(1)
                if key == ord('q') or key == 27:
                    print("[INFO] Interrupted by user")
                    break

            frame_idx += 1

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user")
    finally:
        if not is_image:
            cap.release()
        if video_writer:
            video_writer.release()
        if args.show:
            cv2.destroyAllWindows()

    # Final report
    avg_fps = 1000.0 / (sum(frame_times) / len(frame_times)) if frame_times else 0
    avg_infer = sum(frame_times) / len(frame_times) if frame_times else 0

    print("\n" + "=" * 60)
    print("  ONNX Inference — Verification Report")
    print("=" * 60)
    print(f"  Frames processed:    {frame_idx}")
    print(f"  Frames with detects: {detection_frames}")
    print(f"  Detection rate:      {detection_frames/max(frame_idx,1)*100:.1f}%")
    print(f"  Average FPS:         {avg_fps:.1f}")
    print(f"  Average latency:     {avg_infer:.1f}ms")
    print(f"\n  Total detections:")
    for name, count in total_detections.items():
        print(f"    {name:12s}: {count}")
    print(f"\n  ONNX Runtime test:   {'✓ PASS' if frame_idx > 0 else '✗ FAIL — no frames processed'}")
    print(f"  Detection working:   {'✓ PASS' if detection_frames > 0 else '⚠ No detections — check model/threshold'}")
    print("=" * 60)

    return frame_idx > 0 and detection_frames > 0


def main():
    args = parse_args()

    # Resolve paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = args.model if os.path.isabs(args.model) else os.path.join(script_dir, args.model)

    print("\n" + "=" * 60)
    print("  Thermal YOLO — ONNX Runtime Validation")
    print("=" * 60)

    # Load ONNX Runtime
    try:
        import onnxruntime as ort
        print(f"[INFO] ONNX Runtime: {ort.__version__}")
        providers = ort.get_available_providers()
        print(f"[INFO] Available providers: {providers}")
        # Use CUDA if available
        if 'CUDAExecutionProvider' in providers:
            provider = 'CUDAExecutionProvider'
        else:
            provider = 'CPUExecutionProvider'
        print(f"[INFO] Using provider: {provider}")
    except ImportError:
        print("[ERROR] onnxruntime not installed. Run: pip install onnxruntime")
        sys.exit(1)

    # Load ONNX model
    if not os.path.exists(model_path):
        print(f"[ERROR] Model not found: {model_path}")
        print("  Run: python3 export_onnx.py")
        sys.exit(1)

    print(f"[INFO] Loading ONNX model: {model_path}")
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    ort_session = ort.InferenceSession(model_path, sess_options=sess_options, providers=[provider])

    # Get input details
    input_meta = ort_session.get_inputs()[0]
    input_name = input_meta.name
    input_shape = input_meta.shape
    imgsz = input_shape[2] if len(input_shape) >= 3 else args.imgsz

    print(f"[INFO] Input name:  {input_name}")
    print(f"[INFO] Input shape: {input_shape}")
    print(f"[INFO] Input size:  {imgsz}")

    # Get output details
    for out_meta in ort_session.get_outputs():
        print(f"[INFO] Output: {out_meta.name}  shape={out_meta.shape}")

    # Run inference
    success = run_inference(args, ort_session, input_name, imgsz)
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()
