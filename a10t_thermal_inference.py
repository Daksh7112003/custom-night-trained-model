#!/usr/bin/env python3
"""
Viewpro A10T Thermal Camera — Real-Time YOLO Inference
=======================================================
Connects to the Viewpro A10T UAV thermal camera and runs
thermal YOLO detection for humans and vehicles in real-time.

Camera: Viewpro A10T
IP:     192.168.144.119

Stream Protocol Investigation:
  The A10T uses RTSP and/or HTTP video streams.
  Known Viewpro A10T endpoints (tested order):
    1. rtsp://192.168.144.119:554/live/ch0  (thermal, main)
    2. rtsp://192.168.144.119:554/live/ch1  (RGB, secondary)
    3. rtsp://192.168.144.119:554/stream    (primary stream)
    4. http://192.168.144.119:80/video      (HTTP MJPEG fallback)
    5. rtsp://192.168.144.119:8554/thermal  (alternate port)
    
  Use --discover to auto-probe all endpoints.

Usage:
    # Test on local video file
    python3 a10t_thermal_inference.py --source /path/to/video.mp4

    # Connect to A10T (auto-discover stream)
    python3 a10t_thermal_inference.py --source A10T_STREAM_URL

    # Specify exact RTSP URL
    python3 a10t_thermal_inference.py --source rtsp://192.168.144.119:554/live/ch0

    # Black-hot thermal mode
    python3 a10t_thermal_inference.py --source video.mp4 --thermal-mode blackhot

    # White-hot thermal mode (default)
    python3 a10t_thermal_inference.py --source video.mp4 --thermal-mode whitehot

    # Discover A10T streams
    python3 a10t_thermal_inference.py --discover

Options:
    --source        Video source (file path, RTSP URL, or 'A10T_STREAM_URL')
    --model         ONNX model path
    --thermal-mode  whitehot | blackhot (default: whitehot)
    --conf          Detection confidence threshold (default: 0.25)
    --iou           NMS IoU threshold (default: 0.45)
    --imgsz         Model input size (default: 640)
    --show          Show live display window
    --save-video    Save output video
    --discover      Auto-discover A10T stream endpoints
    --camera-ip     Camera IP address (default: 192.168.144.119)
"""

import sys
import os
import argparse
import time
import socket
import warnings
warnings.filterwarnings('ignore')

import cv2
import numpy as np


# ─────────────────────────────────────────────────────────
# Camera Configuration
# ─────────────────────────────────────────────────────────
A10T_DEFAULT_IP = "192.168.144.119"

# Known Viewpro A10T stream endpoints (thermal streams first)
# These are based on Viewpro SDK documentation and common RTSP patterns
A10T_STREAM_CANDIDATES = [
    # Primary RTSP streams (Viewpro standard)
    "rtsp://{ip}:554/live/ch0",        # Thermal, main stream
    "rtsp://{ip}:554/live/ch1",        # RGB or secondary
    "rtsp://{ip}:554/live/main",
    "rtsp://{ip}:554/stream",
    "rtsp://{ip}:8554/thermal",
    "rtsp://{ip}:8554/live",
    # HTTP MJPEG fallbacks
    "http://{ip}:80/video",
    "http://{ip}:8080/video",
    # Some Viewpro models use these
    "rtsp://{ip}:554/ch01/sub",
    "rtsp://{ip}:554/ch01/main",
    "rtsp://{ip}:554/user=admin&password=&channel=1&stream=0.sdp",
]

CLASS_NAMES = ['person', 'bicycle', 'car']
CLASS_COLORS = {
    'person':  (0,   255, 128),
    'bicycle': (255, 200,   0),
    'car':     (0,   140, 255),
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Viewpro A10T thermal camera — real-time YOLO inference"
    )
    parser.add_argument('--source',
        default='/home/daksh/Downloads/GENERATE_A_DAY_VIDEO_NOW.mp4',
        help="Source: file path, RTSP URL, or 'A10T_STREAM_URL' for auto-discovery")
    parser.add_argument('--model',
        default='models/thermal_human_yolo.onnx',
        help="ONNX model path")
    parser.add_argument('--thermal-mode',
        choices=['whitehot', 'blackhot'],
        default='whitehot',
        help="Thermal palette mode")
    parser.add_argument('--conf', type=float, default=0.25)
    parser.add_argument('--iou', type=float, default=0.45)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--show', action='store_true', default=True)
    parser.add_argument('--save-video', default='',
        help="Save output to video file")
    parser.add_argument('--discover', action='store_true', default=False,
        help="Auto-discover A10T stream endpoints")
    parser.add_argument('--camera-ip', default=A10T_DEFAULT_IP)
    parser.add_argument('--max-frames', type=int, default=0)
    return parser.parse_args()


# ─────────────────────────────────────────────────────────
# A10T Stream Discovery
# ─────────────────────────────────────────────────────────
def check_port_open(host: str, port: int, timeout: float = 2.0) -> bool:
    """Check if a TCP port is open on host."""
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(timeout)
        result = sock.connect_ex((host, port))
        sock.close()
        return result == 0
    except Exception:
        return False


def test_rtsp_stream(url: str, timeout_sec: float = 5.0) -> bool:
    """Try to open a video stream and read a frame."""
    try:
        cap = cv2.VideoCapture(url)
        cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, timeout_sec * 1000)
        cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, timeout_sec * 1000)
        
        ret, frame = cap.read()
        cap.release()
        
        return ret and frame is not None
    except Exception:
        return False


def discover_a10t_streams(camera_ip: str) -> list:
    """
    Discover available video streams from Viewpro A10T camera.
    Returns list of working stream URLs.
    """
    print(f"\n[DISCOVER] Scanning Viewpro A10T at {camera_ip}...")

    # First check if camera is reachable
    print(f"  Checking camera connectivity...")
    
    for port in [554, 80, 8554, 8080]:
        if check_port_open(camera_ip, port, timeout=2.0):
            print(f"  ✓ Port {port} open")
        else:
            print(f"  ✗ Port {port} closed/unreachable")

    # Try all stream candidates
    working_streams = []
    print(f"\n  Testing {len(A10T_STREAM_CANDIDATES)} stream endpoints...")

    for template in A10T_STREAM_CANDIDATES:
        url = template.format(ip=camera_ip)
        print(f"  Testing: {url}", end='', flush=True)
        
        if test_rtsp_stream(url, timeout_sec=4.0):
            print(" ✓ WORKING")
            working_streams.append(url)
        else:
            print(" ✗")

    return working_streams


# ─────────────────────────────────────────────────────────
# Preprocessing (same as infer_onnx.py)
# ─────────────────────────────────────────────────────────
def preprocess_thermal_frame(bgr_frame, thermal_mode, imgsz=640):
    gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
    if thermal_mode == 'blackhot':
        gray = 255 - gray
    gray_vis = gray.copy()
    resized = cv2.resize(gray, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR)
    normalized = resized.astype(np.float32) / 255.0
    tensor = normalized[np.newaxis, np.newaxis, :, :]
    return tensor, gray_vis


def decode_predictions(output, conf_threshold, iou_threshold, orig_h, orig_w, imgsz, class_names):
    preds = output[0].T
    nc = len(class_names)
    boxes_xywh = preds[:, :4]
    scores = preds[:, 4:]
    class_ids = np.argmax(scores, axis=1)
    confidences = np.max(scores, axis=1)
    mask = confidences > conf_threshold
    if not mask.any():
        return []
    boxes_xywh = boxes_xywh[mask]
    confidences = confidences[mask]
    class_ids = class_ids[mask]
    scale_x = orig_w / imgsz
    scale_y = orig_h / imgsz
    cx = boxes_xywh[:, 0] * imgsz * scale_x
    cy = boxes_xywh[:, 1] * imgsz * scale_y
    bw = boxes_xywh[:, 2] * imgsz * scale_x
    bh = boxes_xywh[:, 3] * imgsz * scale_y
    x1 = np.clip(cx - bw/2, 0, orig_w)
    y1 = np.clip(cy - bh/2, 0, orig_h)
    x2 = np.clip(cx + bw/2, 0, orig_w)
    y2 = np.clip(cy + bh/2, 0, orig_h)
    boxes_list = [[int(x1[i]), int(y1[i]), int(x2[i]-x1[i]), int(y2[i]-y1[i])] for i in range(len(x1))]
    conf_list = [float(confidences[i]) for i in range(len(confidences))]
    detections = []
    for cls_id in np.unique(class_ids):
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


def draw_detections_a10t(frame, detections, fps, infer_ms, thermal_mode, frame_idx):
    vis = frame.copy()
    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det['bbox']]
        name = det['name']
        conf = det['conf']
        color = CLASS_COLORS.get(name, (255, 255, 255))
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        label = f"{name} {conf:.2f}"
        (lw, lh), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        label_y = max(y1 - 5, lh + 5)
        cv2.rectangle(vis, (x1, label_y - lh - baseline - 5), (x1+lw+4, label_y), color, -1)
        cv2.putText(vis, label, (x1+2, label_y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,0,0), 2, cv2.LINE_AA)

    h, w = vis.shape[:2]
    counts = {}
    for det in detections:
        counts[det['name']] = counts.get(det['name'], 0) + 1

    # HUD
    overlay = vis.copy()
    cv2.rectangle(overlay, (0, 0), (240, 180), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.4, vis, 0.6, 0, vis)

    def put(text, y, color=(0, 255, 180)):
        cv2.putText(vis, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)

    put(f"FPS:     {fps:.1f}", 22)
    put(f"Infer:   {infer_ms:.1f}ms", 48)
    put(f"Mode:    {thermal_mode}", 74)
    put(f"Frame:   {frame_idx}", 100)

    y_start = 126
    for name, count in sorted(counts.items()):
        color = CLASS_COLORS.get(name, (255, 255, 255))
        put(f"{name}: {count}", y_start, color)
        y_start += 26

    if not counts:
        put("No detections", y_start, (100, 100, 255))

    return vis


# ─────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────
def main():
    args = parse_args()
    script_dir = os.path.dirname(os.path.abspath(__file__))

    # Handle stream discovery
    if args.discover:
        streams = discover_a10t_streams(args.camera_ip)
        if streams:
            print(f"\n[SUCCESS] Found {len(streams)} working stream(s):")
            for s in streams:
                print(f"  → {s}")
            print(f"\n  Use: python3 a10t_thermal_inference.py --source {streams[0]}")
        else:
            print("\n[WARN] No working streams found.")
            print("  Possible causes:")
            print("  - Camera not connected to network")
            print("  - Camera IP is different from 192.168.144.119")
            print("  - Camera requires specific network configuration")
            print("  - Camera firmware uses different stream paths")
            print("\n  Connect camera and run: python3 a10t_thermal_inference.py --discover")
        return

    # Resolve source
    source = args.source
    if source == 'A10T_STREAM_URL':
        print(f"[INFO] Auto-discovering A10T stream at {args.camera_ip}...")
        streams = discover_a10t_streams(args.camera_ip)
        if not streams:
            print("[ERROR] No stream found. Camera may not be connected.")
            print("  Falling back to test video...")
            source = '/home/daksh/Downloads/GENERATE_A_DAY_VIDEO_NOW.mp4'
        else:
            source = streams[0]
            print(f"[INFO] Using stream: {source}")

    # Resolve model path
    model_path = args.model if os.path.isabs(args.model) else os.path.join(script_dir, args.model)

    print("\n" + "═" * 65)
    print("  Viewpro A10T — Thermal YOLO Detection")
    print("═" * 65)
    print(f"  Source:   {source}")
    print(f"  Model:    {model_path}")
    print(f"  Mode:     {args.thermal_mode}")
    print(f"  Conf:     {args.conf}")
    print("═" * 65)

    # Load ONNX
    if not os.path.exists(model_path):
        print(f"[ERROR] Model not found: {model_path}")
        print("  Run: python3 export_onnx.py")
        sys.exit(1)

    try:
        import onnxruntime as ort
        providers = ort.get_available_providers()
        provider = 'CUDAExecutionProvider' if 'CUDAExecutionProvider' in providers else 'CPUExecutionProvider'
        ort_session = ort.InferenceSession(model_path, providers=[provider])
        input_name = ort_session.get_inputs()[0].name
        input_shape = ort_session.get_inputs()[0].shape
        imgsz = input_shape[2] if len(input_shape) >= 3 else args.imgsz
        print(f"[INFO] Model loaded. Provider: {provider}  Input: {input_shape}")
    except Exception as e:
        print(f"[ERROR] Failed to load ONNX: {e}")
        sys.exit(1)

    # Open video source
    print(f"[INFO] Opening source: {source}")
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"[ERROR] Cannot open: {source}")
        print("  For camera: ensure A10T is connected and discoverable")
        print("  Run: python3 a10t_thermal_inference.py --discover")
        sys.exit(1)

    # Video writer
    video_writer = None
    if args.save_video:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps_src = cap.get(cv2.CAP_PROP_FPS) or 24
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(args.save_video, fourcc, fps_src, (w, h))
        print(f"[INFO] Saving to: {args.save_video}")

    frame_times = []
    frame_idx = 0
    total_persons = 0
    total_vehicles = 0

    print(f"\n[INFO] Running... Press 'q' to quit, 'b' to toggle black-hot\n")

    thermal_mode = args.thermal_mode

    try:
        while True:
            ret, bgr_frame = cap.read()
            if not ret:
                if frame_idx > 0:
                    print("[INFO] Stream ended.")
                    break
                print("[ERROR] Cannot read frame — stream may have disconnected")
                time.sleep(0.5)
                continue

            if args.max_frames > 0 and frame_idx >= args.max_frames:
                break

            h_orig, w_orig = bgr_frame.shape[:2]
            t_start = time.perf_counter()

            tensor, gray_vis = preprocess_thermal_frame(bgr_frame, thermal_mode, imgsz)

            t_infer = time.perf_counter()
            outputs = ort_session.run(None, {input_name: tensor})
            infer_ms = (time.perf_counter() - t_infer) * 1000

            detections = decode_predictions(
                outputs[0], args.conf, args.iou,
                h_orig, w_orig, imgsz, CLASS_NAMES
            )

            frame_elapsed = (time.perf_counter() - t_start) * 1000
            frame_times.append(frame_elapsed)
            if len(frame_times) > 30:
                frame_times.pop(0)
            fps = 1000.0 / (sum(frame_times) / len(frame_times))

            for det in detections:
                if det['name'] == 'person':
                    total_persons += 1
                else:
                    total_vehicles += 1

            vis_frame = draw_detections_a10t(bgr_frame, detections, fps, infer_ms, thermal_mode, frame_idx)

            if frame_idx % 60 == 0:
                n = len(detections)
                p = sum(1 for d in detections if d['name'] == 'person')
                v = sum(1 for d in detections if d['name'] in ('bicycle', 'car'))
                print(f"  [{frame_idx:5d}] FPS:{fps:5.1f}  Infer:{infer_ms:5.1f}ms  "
                      f"Persons:{p}  Vehicles:{v}")

            if video_writer:
                video_writer.write(vis_frame)

            if args.show:
                cv2.imshow("A10T Thermal — Human + Vehicle Detection", vis_frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:
                    break
                elif key == ord('b'):
                    thermal_mode = 'blackhot' if thermal_mode == 'whitehot' else 'whitehot'
                    print(f"  [INFO] Toggled thermal mode: {thermal_mode}")

            frame_idx += 1

    except KeyboardInterrupt:
        print("\n[INFO] Stopped by user")
    finally:
        cap.release()
        if video_writer:
            video_writer.release()
        if args.show:
            cv2.destroyAllWindows()

    avg_fps = 1000.0 / (sum(frame_times) / len(frame_times)) if frame_times else 0

    print("\n" + "═" * 60)
    print("  A10T Session Summary")
    print("═" * 60)
    print(f"  Frames:         {frame_idx}")
    print(f"  Avg FPS:        {avg_fps:.1f}")
    print(f"  Total persons:  {total_persons}")
    print(f"  Total vehicles: {total_vehicles}")
    print(f"  Thermal mode:   {thermal_mode}")
    print("═" * 60)

    print("\n  A10T Stream URLs to try:")
    for tmpl in A10T_STREAM_CANDIDATES[:5]:
        print(f"    {tmpl.format(ip=A10T_DEFAULT_IP)}")
    print(f"\n  Discover: python3 a10t_thermal_inference.py --discover --camera-ip {A10T_DEFAULT_IP}")


if __name__ == '__main__':
    main()
