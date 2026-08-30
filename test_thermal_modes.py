#!/usr/bin/env python3
"""
Black-Hot vs White-Hot Thermal Mode Comparison Tool
====================================================
Tests detection performance in both thermal modes and
recommends the best mode for the A10T camera.

Usage:
    python3 test_thermal_modes.py \
        --model models/thermal_human_yolo.onnx \
        --source /home/daksh/Downloads/GENERATE_A_DAY_VIDEO_NOW.mp4

Saves comparison images to results/mode_comparison/
"""

import sys
import os
import argparse
import warnings
warnings.filterwarnings('ignore')

import cv2
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def parse_args():
    parser = argparse.ArgumentParser(description="Compare black-hot vs white-hot detection")
    parser.add_argument('--model', default='models/thermal_human_yolo.onnx')
    parser.add_argument('--source',
        default='/home/daksh/Downloads/GENERATE_A_DAY_VIDEO_NOW.mp4')
    parser.add_argument('--conf', type=float, default=0.20)
    parser.add_argument('--iou', type=float, default=0.45)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--n-frames', type=int, default=50,
        help="Number of frames to sample for comparison")
    parser.add_argument('--output-dir', default='results/mode_comparison')
    return parser.parse_args()


def preprocess(bgr_frame, mode, imgsz):
    gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
    if mode == 'blackhot':
        gray = 255 - gray
    resized = cv2.resize(gray, (imgsz, imgsz))
    tensor = resized.astype(np.float32) / 255.0
    return tensor[np.newaxis, np.newaxis, :, :], gray


def decode(output, conf_thresh, iou_thresh, h, w, imgsz, nc=3):
    preds = output[0].T
    class_ids = np.argmax(preds[:, 4:], axis=1)
    confidences = np.max(preds[:, 4:], axis=1)
    mask = confidences > conf_thresh
    if not mask.any():
        return []
    boxes_xywh = preds[mask, :4]
    confs = confidences[mask]
    cls_ids = class_ids[mask]
    scale_x, scale_y = w / imgsz, h / imgsz
    x1 = np.clip((boxes_xywh[:, 0] - boxes_xywh[:, 2]/2) * imgsz * scale_x, 0, w)
    y1 = np.clip((boxes_xywh[:, 1] - boxes_xywh[:, 3]/2) * imgsz * scale_y, 0, h)
    x2 = np.clip((boxes_xywh[:, 0] + boxes_xywh[:, 2]/2) * imgsz * scale_x, 0, w)
    y2 = np.clip((boxes_xywh[:, 1] + boxes_xywh[:, 3]/2) * imgsz * scale_y, 0, h)
    boxes_list = [[int(x1[i]), int(y1[i]), int(x2[i]-x1[i]), int(y2[i]-y1[i])] for i in range(len(x1))]
    conf_list = [float(confs[i]) for i in range(len(confs))]
    dets = []
    for cls_id in np.unique(cls_ids):
        m = cls_ids == cls_id
        cb = [boxes_list[i] for i in range(len(boxes_list)) if m[i]]
        cc = [conf_list[i] for i in range(len(conf_list)) if m[i]]
        indices = cv2.dnn.NMSBoxes(cb, cc, conf_thresh, iou_thresh)
        if len(indices):
            for idx in indices.flatten():
                b = cb[idx]
                dets.append({'bbox': [b[0], b[1], b[0]+b[2], b[1]+b[3]], 'conf': cc[idx], 'cls': int(cls_id)})
    return dets


def draw_comparison(frame, dets_wh, dets_bh, gray_wh, gray_bh):
    """Create a side-by-side comparison image."""
    h, w = frame.shape[:2]
    
    # Left: white-hot grayscale
    left = cv2.cvtColor(gray_wh, cv2.COLOR_GRAY2BGR)
    left = cv2.resize(left, (w, h))
    
    # Right: black-hot grayscale
    right = cv2.cvtColor(gray_bh, cv2.COLOR_GRAY2BGR)
    right = cv2.resize(right, (w, h))
    
    CLASS_NAMES = ['person', 'bicycle', 'car']
    
    def draw_boxes(img, dets, label):
        colors = {'person': (0,255,128), 'bicycle': (255,200,0), 'car': (0,140,255)}
        for det in dets:
            x1, y1, x2, y2 = [int(v) for v in det['bbox']]
            cls = CLASS_NAMES[det['cls']] if det['cls'] < len(CLASS_NAMES) else 'obj'
            c = colors.get(cls, (200,200,200))
            cv2.rectangle(img, (x1, y1), (x2, y2), c, 2)
            cv2.putText(img, f"{cls} {det['conf']:.2f}", (x1, max(y1-5, 15)),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 2)
        n = len(dets)
        cv2.putText(img, f"{label}: {n} dets", (5, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,180), 2)
        return img
    
    left = draw_boxes(left, dets_wh, "WHITE-HOT")
    right = draw_boxes(right, dets_bh, "BLACK-HOT")
    
    # Separator
    sep = np.ones((h, 4, 3), dtype=np.uint8) * 255
    comparison = np.hstack([left, sep, right])
    
    return comparison


def main():
    args = parse_args()
    
    model_path = args.model if os.path.isabs(args.model) else os.path.join(SCRIPT_DIR, args.model)
    output_dir = args.output_dir if os.path.isabs(args.output_dir) else os.path.join(SCRIPT_DIR, args.output_dir)
    
    os.makedirs(output_dir, exist_ok=True)
    
    print("\n" + "=" * 60)
    print("  Black-Hot vs White-Hot — Mode Comparison")
    print("=" * 60)
    
    if not os.path.exists(model_path):
        print(f"[ERROR] Model not found: {model_path}")
        sys.exit(1)
    
    try:
        import onnxruntime as ort
        providers = ort.get_available_providers()
        provider = 'CUDAExecutionProvider' if 'CUDAExecutionProvider' in providers else 'CPUExecutionProvider'
        session = ort.InferenceSession(model_path, providers=[provider])
        input_name = session.get_inputs()[0].name
        input_shape = session.get_inputs()[0].shape
        imgsz = input_shape[2] if len(input_shape) >= 3 else args.imgsz
    except Exception as e:
        print(f"[ERROR] Cannot load ONNX: {e}")
        sys.exit(1)
    
    cap = cv2.VideoCapture(args.source)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Sample frames evenly
    step = max(1, total // args.n_frames)
    
    wh_count = 0
    bh_count = 0
    wh_conf_sum = 0
    bh_conf_sum = 0
    saved = 0
    
    frame_idx = 0
    sample_idx = 0
    
    while True:
        ret, bgr = cap.read()
        if not ret:
            break
        
        if frame_idx % step == 0:
            h, w = bgr.shape[:2]
            
            # White-hot
            tensor_wh, gray_wh = preprocess(bgr, 'whitehot', imgsz)
            out_wh = session.run(None, {input_name: tensor_wh})
            dets_wh = decode(out_wh[0], args.conf, args.iou, h, w, imgsz)
            
            # Black-hot
            tensor_bh, gray_bh = preprocess(bgr, 'blackhot', imgsz)
            out_bh = session.run(None, {input_name: tensor_bh})
            dets_bh = decode(out_bh[0], args.conf, args.iou, h, w, imgsz)
            
            wh_count += len(dets_wh)
            bh_count += len(dets_bh)
            wh_conf_sum += sum(d['conf'] for d in dets_wh)
            bh_conf_sum += sum(d['conf'] for d in dets_bh)
            
            if saved < 10:
                comp = draw_comparison(bgr, dets_wh, dets_bh, gray_wh, gray_bh)
                cv2.imwrite(os.path.join(output_dir, f"comparison_{sample_idx:04d}.png"), comp)
                saved += 1
            
            sample_idx += 1
        
        frame_idx += 1
    
    cap.release()
    
    print(f"\n  Samples tested: {sample_idx}")
    print(f"\n  WHITE-HOT mode:")
    print(f"    Total detections: {wh_count}")
    print(f"    Avg conf (when detected): {wh_conf_sum/max(wh_count,1):.3f}")
    print(f"\n  BLACK-HOT mode:")
    print(f"    Total detections: {bh_count}")
    print(f"    Avg conf (when detected): {bh_conf_sum/max(bh_count,1):.3f}")
    
    if wh_count >= bh_count:
        winner = 'whitehot'
        print(f"\n  ✓ Recommendation: --thermal-mode WHITEHOT")
    else:
        winner = 'blackhot'
        print(f"\n  ✓ Recommendation: --thermal-mode BLACKHOT")
    
    print(f"\n  Comparison images saved to: {output_dir}")
    print(f"\n  Use: python3 infer_onnx.py --thermal-mode {winner}")


if __name__ == '__main__':
    main()
