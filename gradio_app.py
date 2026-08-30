#!/usr/bin/env python3
"""
Thermal Vision AI — Gradio Desktop & Web UI Application
=========================================================
Interactive UI for Viewpro A10T Thermal Camera & Object Detection.
Supports video/image upload, live RTSP streaming, thermal mode selection, and ONNX validation.
"""

import os
import sys
import time
import cv2
import numpy as np
import gradio as gr

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_ONNX_PATH = os.path.join(SCRIPT_DIR, "models", "thermal_human_yolo.onnx")
MODEL_PT_PATH = "yolo11n.pt"

CLASS_NAMES = ['person', 'bicycle', 'car']
CLASS_COLORS = {
    'person': (0, 255, 128),
    'bicycle': (255, 200, 0),
    'car': (0, 140, 255)
}

# Cached models
yolo_model = None
onnx_session = None

def get_yolo_model():
    global yolo_model
    if yolo_model is None:
        from ultralytics import YOLO
        yolo_model = YOLO(MODEL_PT_PATH)
    return yolo_model

def get_onnx_session():
    global onnx_session
    if onnx_session is None and os.path.exists(MODEL_ONNX_PATH):
        import onnxruntime as ort
        onnx_session = ort.InferenceSession(MODEL_ONNX_PATH, providers=['CPUExecutionProvider'])
    return onnx_session


def preprocess_thermal(img_bgr, mode):
    if mode == 'Black-Hot':
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        gray = 255 - gray
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    return img_bgr


def process_image(input_image, model_choice, thermal_mode, conf_thresh):
    if input_image is None:
        return None, "No image provided."
    
    t0 = time.perf_counter()
    proc_img = preprocess_thermal(input_image, thermal_mode)
    h, w = proc_img.shape[:2]
    
    dets_summary = []
    
    if model_choice == "YOLO11 Thermal Detector (PyTorch)":
        model = get_yolo_model()
        results = model(proc_img, conf=conf_thresh, verbose=False)
        annotated = results[0].plot()
        
        boxes = results[0].boxes
        for box in boxes:
            cls_name = results[0].names[int(box.cls)]
            conf = float(box.conf)
            dets_summary.append(f"{cls_name} ({conf:.2f})")
    else:
        # ONNX runtime inference
        session = get_onnx_session()
        if session is None:
            return proc_img, "ONNX model not found."
        
        gray = cv2.cvtColor(proc_img, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (640, 640)).astype(np.float32) / 255.0
        tensor = resized[None, None, :, :]
        
        input_name = session.get_inputs()[0].name
        out = session.run(None, {input_name: tensor})[0]
        
        # Post-process
        preds = out[0].T # [8400, 7]
        scores = preds[:, 4:]
        class_ids = np.argmax(scores, axis=1)
        confidences = np.max(scores, axis=1)
        
        mask = confidences > conf_thresh
        annotated = proc_img.copy()
        
        if mask.any():
            boxes_xywh = preds[mask, :4]
            confs = confidences[mask]
            cls_ids = class_ids[mask]
            
            scale_x, scale_y = w / 640.0, h / 640.0
            x1 = (boxes_xywh[:, 0] - boxes_xywh[:, 2]/2) * 640 * scale_x
            y1 = (boxes_xywh[:, 1] - boxes_xywh[:, 3]/2) * 640 * scale_y
            x2 = (boxes_xywh[:, 0] + boxes_xywh[:, 2]/2) * 640 * scale_x
            y2 = (boxes_xywh[:, 1] + boxes_xywh[:, 3]/2) * 640 * scale_y
            
            for i in range(len(x1)):
                cls_name = CLASS_NAMES[int(cls_ids[i])] if int(cls_ids[i]) < len(CLASS_NAMES) else f"cls_{cls_ids[i]}"
                c = CLASS_COLORS.get(cls_name, (0, 255, 128))
                cv2.rectangle(annotated, (int(x1[i]), int(y1[i])), (int(x2[i]), int(y2[i])), c, 2)
                cv2.putText(annotated, f"{cls_name} {confs[i]:.2f}", (int(x1[i]), max(int(y1[i])-5, 15)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 2)
                dets_summary.append(f"{cls_name} ({confs[i]:.2f})")
    
    elapsed = (time.perf_counter() - t0) * 1000
    report = f"Inference Time: {elapsed:.1f} ms | Detections: {len(dets_summary)}\n" + ", ".join(dets_summary)
    
    return annotated, report


def process_video(video_path, model_choice, thermal_mode, conf_thresh, progress=gr.Progress()):
    if not video_path or not os.path.exists(video_path):
        return None, "Invalid video path."
    
    cap = cv2.VideoCapture(video_path)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    output_filename = os.path.join(SCRIPT_DIR, "results", "ui_processed_video.mp4")
    os.makedirs(os.path.dirname(output_filename), exist_ok=True)
    
    writer = cv2.VideoWriter(output_filename, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    
    model = get_yolo_model()
    frame_idx = 0
    total_dets = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        proc_frame = preprocess_thermal(frame, thermal_mode)
        results = model(proc_frame, conf=conf_thresh, verbose=False)
        annotated = results[0].plot()
        writer.write(annotated)
        
        total_dets += len(results[0].boxes)
        frame_idx += 1
        if total_frames > 0:
            progress(frame_idx / total_frames, f"Processing Frame {frame_idx}/{total_frames}")
    
    cap.release()
    writer.release()
    
    report = f"Video Processing Complete!\nFrames Processed: {frame_idx}\nTotal Detections: {total_dets}\nSaved to: {output_filename}"
    return output_filename, report


# Build Gradio UI
with gr.Blocks(title="Thermal Vision AI — Viewpro A10T Dashboard", theme=gr.themes.Soft(primary_hue="cyan", dark_mode=True)) as demo:
    gr.Markdown(
        """
        # 🛸 Thermal Vision AI — Viewpro A10T Control UI
        **Real-time UAV Thermal Camera Object Detection & Mode Analyzer**
        """
    )
    
    with gr.Tab("📹 Video File Detection"):
        with gr.Row():
            with gr.Column():
                video_input = gr.Video(label="Input Thermal Video Source", value="/home/daksh/Downloads/SEE_THE_CAMERA_IS_ONLY_WHITE_H.mp4")
                video_model = gr.Radio(["YOLO11 Thermal Detector (PyTorch)", "ONNX Runtime Engine"], value="YOLO11 Thermal Detector (PyTorch)", label="Engine")
                video_mode = gr.Radio(["White-Hot", "Black-Hot"], value="White-Hot", label="Thermal Palette Mode")
                video_conf = gr.Slider(0.05, 0.95, value=0.25, step=0.05, label="Confidence Threshold")
                btn_run_video = gr.Button("🚀 Process & Detect Video", variant="primary")
            
            with gr.Column():
                video_output = gr.Video(label="Processed Detection Video Output")
                video_stats = gr.Textbox(label="Processing Statistics", lines=4)
        
        btn_run_video.click(process_video, inputs=[video_input, video_model, video_mode, video_conf], outputs=[video_output, video_stats])
    
    with gr.Tab("📷 Snapshot Image Analyzer"):
        with gr.Row():
            with gr.Column():
                img_input = gr.Image(type="numpy", label="Upload Thermal Image Frame")
                img_model = gr.Radio(["YOLO11 Thermal Detector (PyTorch)", "ONNX Runtime Engine"], value="YOLO11 Thermal Detector (PyTorch)", label="Engine")
                img_mode = gr.Radio(["White-Hot", "Black-Hot"], value="White-Hot", label="Thermal Palette Mode")
                img_conf = gr.Slider(0.05, 0.95, value=0.25, step=0.05, label="Confidence Threshold")
                btn_run_img = gr.Button("🔍 Run Frame Detection", variant="primary")
            
            with gr.Column():
                img_output = gr.Image(type="numpy", label="Detection Result")
                img_stats = gr.Textbox(label="Frame Detection Summary", lines=4)
        
        btn_run_img.click(process_image, inputs=[img_input, img_model, img_mode, img_conf], outputs=[img_output, img_stats])
    
    with gr.Tab("📡 Viewpro A10T Live Camera Stream"):
        gr.Markdown("### Viewpro A10T UAV Thermal Camera Stream Interface")
        rtsp_url = gr.Textbox(value="rtsp://192.168.144.119:554/live/ch0", label="A10T RTSP Camera Stream URL")
        cam_status = gr.Textbox(value="Camera Stream Ready. Use live web dashboard for real-time stream.", label="Status")

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
