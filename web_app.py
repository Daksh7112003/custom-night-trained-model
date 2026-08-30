#!/usr/bin/env python3
"""
Thermal Vision Web UI Dashboard
================================
Interactive web interface for Viewpro A10T Thermal Camera & Video Object Detection.
Supports White-Hot/Black-Hot thermal modes, live stream, model toggles, and real-time analytics.
"""

import os
import sys
import time
import json
import cv2
import numpy as np
from flask import Flask, render_template_string, Response, request, jsonify

# Add yolo11-detection virtualenv path if needed
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__)

# Global State
state = {
    "source": "/home/daksh/Downloads/SEE_THE_CAMERA_IS_ONLY_WHITE_H.mp4",
    "model_type": "yolo", # "yolo" or "onnx"
    "thermal_mode": "whitehot", # "whitehot", "blackhot", "color"
    "conf": 0.25,
    "iou": 0.45,
    "current_fps": 0.0,
    "latency_ms": 0.0,
    "det_counts": {"person": 0, "bicycle": 0, "car": 0},
    "total_frames": 0,
    "current_frame": 0,
}

# Cache for YOLO model
yolo_model = None
onnx_session = None

def get_yolo_model():
    global yolo_model
    if yolo_model is None:
        from ultralytics import YOLO
        yolo_model = YOLO("yolo11n.pt")
    return yolo_model

def get_onnx_session():
    global onnx_session
    if onnx_session is None:
        import onnxruntime as ort
        model_path = os.path.join(SCRIPT_DIR, "models", "thermal_human_yolo.onnx")
        if os.path.exists(model_path):
            onnx_session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
    return onnx_session

CLASS_NAMES = ['person', 'bicycle', 'car']
CLASS_COLORS = {
    'person': (0, 255, 128),
    'bicycle': (255, 200, 0),
    'car': (0, 140, 255)
}

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Thermal Vision AI — Viewpro A10T Control Dashboard</title>
    <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-primary: #0a0d14;
            --bg-card: rgba(18, 24, 38, 0.75);
            --bg-glass: rgba(255, 255, 255, 0.03);
            --border-glass: rgba(255, 255, 255, 0.08);
            --accent-cyan: #00f0ff;
            --accent-green: #00ff88;
            --accent-orange: #ff9900;
            --text-primary: #f0f4fc;
            --text-secondary: #8a99ad;
        }

        * { box-sizing: border-box; margin: 0; padding: 0; font-family: 'Outfit', sans-serif; }
        
        body {
            background-color: var(--bg-primary);
            color: var(--text-primary);
            min-height: 100vh;
            display: flex;
            flex-direction: column;
            overflow-x: hidden;
            background-image: 
                radial-gradient(circle at 10% 20%, rgba(0, 240, 255, 0.05) 0%, transparent 40%),
                radial-gradient(circle at 90% 80%, rgba(0, 255, 136, 0.05) 0%, transparent 40%);
        }

        header {
            padding: 1.25rem 2rem;
            background: rgba(10, 13, 20, 0.85);
            backdrop-filter: blur(12px);
            border-bottom: 1px solid var(--border-glass);
            display: flex;
            justify-content: space-between;
            align-items: center;
        }

        .logo-container {
            display: flex;
            align-items: center;
            gap: 0.75rem;
        }

        .logo-badge {
            background: linear-gradient(135deg, var(--accent-cyan), var(--accent-green));
            color: #000;
            font-weight: 700;
            font-size: 0.85rem;
            padding: 0.25rem 0.6rem;
            border-radius: 6px;
            letter-spacing: 1px;
        }

        h1 {
            font-size: 1.35rem;
            font-weight: 600;
            letter-spacing: -0.5px;
        }

        .status-pill {
            display: flex;
            align-items: center;
            gap: 0.5rem;
            background: rgba(0, 255, 136, 0.1);
            border: 1px solid rgba(0, 255, 136, 0.3);
            color: var(--accent-green);
            padding: 0.4rem 0.85rem;
            border-radius: 20px;
            font-size: 0.85rem;
            font-weight: 500;
        }

        .pulse-dot {
            width: 8px;
            height: 8px;
            background-color: var(--accent-green);
            border-radius: 50%;
            box-shadow: 0 0 10px var(--accent-green);
            animation: pulse 1.5s infinite;
        }

        @keyframes pulse {
            0% { opacity: 0.4; }
            50% { opacity: 1; }
            100% { opacity: 0.4; }
        }

        main {
            display: grid;
            grid-template-columns: 1fr 340px;
            gap: 1.5rem;
            padding: 1.5rem 2rem;
            flex: 1;
        }

        .viewport-section {
            display: flex;
            flex-direction: column;
            gap: 1rem;
        }

        .video-card {
            background: var(--bg-card);
            border: 1px solid var(--border-glass);
            border-radius: 16px;
            overflow: hidden;
            position: relative;
            box-shadow: 0 20px 40px rgba(0, 0, 0, 0.5);
            aspect-ratio: 16 / 9;
            display: flex;
            align-items: center;
            justify-content: center;
            background-color: #000;
        }

        .video-feed {
            width: 100%;
            height: 100%;
            object-fit: contain;
        }

        .hud-overlay {
            position: absolute;
            top: 1rem;
            left: 1rem;
            display: flex;
            flex-direction: column;
            gap: 0.5rem;
            pointer-events: none;
        }

        .hud-tag {
            background: rgba(0, 0, 0, 0.65);
            backdrop-filter: blur(8px);
            border: 1px solid rgba(255, 255, 255, 0.15);
            padding: 0.35rem 0.75rem;
            border-radius: 8px;
            font-size: 0.8rem;
            font-family: 'JetBrains Mono', monospace;
            color: #fff;
        }

        .controls-sidebar {
            display: flex;
            flex-direction: column;
            gap: 1.25rem;
        }

        .panel-card {
            background: var(--bg-card);
            border: 1px solid var(--border-glass);
            border-radius: 16px;
            padding: 1.25rem;
            backdrop-filter: blur(16px);
        }

        .panel-title {
            font-size: 0.95rem;
            font-weight: 600;
            color: var(--text-secondary);
            text-transform: uppercase;
            letter-spacing: 1px;
            margin-bottom: 1rem;
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }

        .form-group {
            margin-bottom: 1.15rem;
        }

        .form-group:last-child { margin-bottom: 0; }

        label {
            display: block;
            font-size: 0.85rem;
            color: var(--text-primary);
            margin-bottom: 0.5rem;
            font-weight: 500;
        }

        select, input[type="text"] {
            width: 100%;
            padding: 0.65rem 0.85rem;
            background: rgba(0, 0, 0, 0.4);
            border: 1px solid var(--border-glass);
            border-radius: 8px;
            color: var(--text-primary);
            font-size: 0.9rem;
            outline: none;
            transition: all 0.2s;
        }

        select:focus, input[type="text"]:focus {
            border-color: var(--accent-cyan);
            box-shadow: 0 0 10px rgba(0, 240, 255, 0.2);
        }

        .slider-header {
            display: flex;
            justify-content: space-between;
            font-size: 0.85rem;
            margin-bottom: 0.4rem;
        }

        input[type="range"] {
            width: 100%;
            accent-color: var(--accent-cyan);
        }

        .mode-selector {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 0.5rem;
        }

        .mode-btn {
            padding: 0.6rem;
            background: rgba(255, 255, 255, 0.04);
            border: 1px solid var(--border-glass);
            border-radius: 8px;
            color: var(--text-secondary);
            font-size: 0.85rem;
            font-weight: 500;
            cursor: pointer;
            transition: all 0.2s;
            text-align: center;
        }

        .mode-btn.active {
            background: rgba(0, 240, 255, 0.15);
            border-color: var(--accent-cyan);
            color: var(--accent-cyan);
            box-shadow: 0 0 12px rgba(0, 240, 255, 0.25);
        }

        .stats-grid {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 0.75rem;
        }

        .stat-box {
            background: rgba(255, 255, 255, 0.03);
            border: 1px solid var(--border-glass);
            border-radius: 10px;
            padding: 0.75rem;
            text-align: center;
        }

        .stat-value {
            font-size: 1.25rem;
            font-weight: 700;
            color: var(--accent-green);
            font-family: 'JetBrains Mono', monospace;
        }

        .stat-label {
            font-size: 0.75rem;
            color: var(--text-secondary);
            margin-top: 0.2rem;
        }
    </style>
</head>
<body>

    <header>
        <div class="logo-container">
            <span class="logo-badge">THERMAL AI</span>
            <h1>Viewpro A10T Control Dashboard</h1>
        </div>
        <div class="status-pill">
            <div class="pulse-dot"></div>
            <span>LIVE DETECTION ACTIVE</span>
        </div>
    </header>

    <main>
        <section class="viewport-section">
            <div class="video-card">
                <img id="videoFeed" src="/video_feed" class="video-feed" alt="Thermal Stream">
                <div class="hud-overlay">
                    <div class="hud-tag" id="hudMode">MODE: WHITE-HOT</div>
                    <div class="hud-tag" id="hudFps">FPS: 0.0 | 0.0 ms</div>
                </div>
            </div>

            <div class="panel-card">
                <div class="panel-title">Real-Time Detection Analytics</div>
                <div class="stats-grid">
                    <div class="stat-box">
                        <div class="stat-value" id="cntPerson">0</div>
                        <div class="stat-label">Persons</div>
                    </div>
                    <div class="stat-box">
                        <div class="stat-value" style="color: var(--accent-orange);" id="cntCar">0</div>
                        <div class="stat-label">Vehicles / Cars</div>
                    </div>
                    <div class="stat-box">
                        <div class="stat-value" style="color: var(--accent-cyan);" id="cntBicycle">0</div>
                        <div class="stat-label">Bicycles</div>
                    </div>
                </div>
            </div>
        </section>

        <aside class="controls-sidebar">
            <div class="panel-card">
                <div class="panel-title">Thermal Mode Palette</div>
                <div class="mode-selector">
                    <button class="mode-btn active" id="btnWhiteHot" onclick="setThermalMode('whitehot')">White-Hot</button>
                    <button class="mode-btn" id="btnBlackHot" onclick="setThermalMode('blackhot')">Black-Hot</button>
                </div>
            </div>

            <div class="panel-card">
                <div class="panel-title">Model & Engine Settings</div>
                <div class="form-group">
                    <label>Detection Engine</label>
                    <select id="modelSelect" onchange="updateSettings()">
                        <option value="yolo" selected>YOLO11 Thermal Detector (PyTorch)</option>
                        <option value="onnx">ONNX Runtime Engine (models/thermal_human_yolo.onnx)</option>
                    </select>
                </div>

                <div class="form-group">
                    <div class="slider-header">
                        <label>Confidence Threshold</label>
                        <span id="confVal" style="font-family: monospace; color: var(--accent-cyan);">0.25</span>
                    </div>
                    <input type="range" id="confSlider" min="0.01" max="0.95" step="0.01" value="0.25" oninput="updateSettings()">
                </div>
            </div>

            <div class="panel-card">
                <div class="panel-title">Video Source Selection</div>
                <div class="form-group">
                    <label>Source Video / Stream</label>
                    <select id="sourceSelect" onchange="updateSettings()">
                        <option value="/home/daksh/Downloads/SEE_THE_CAMERA_IS_ONLY_WHITE_H.mp4" selected>White-Hot Camera Test (SEE_THE_CAMERA_IS_ONLY_WHITE_H.mp4)</option>
                        <option value="/home/daksh/Downloads/GENERATE_A_DAY_VIDEO_NOW.mp4">Daytime Thermal Test (GENERATE_A_DAY_VIDEO_NOW.mp4)</option>
                        <option value="rtsp://192.168.144.119:554/live/ch0">Viewpro A10T RTSP Stream (192.168.144.119)</option>
                    </select>
                </div>
            </div>
        </aside>
    </main>

    <script>
        function setThermalMode(mode) {
            document.querySelectorAll('.mode-btn').forEach(b => b.classList.remove('active'));
            if (mode === 'whitehot') document.getElementById('btnWhiteHot').classList.add('active');
            if (mode === 'blackhot') document.getElementById('btnBlackHot').classList.add('active');
            
            fetch('/api/settings', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({ thermal_mode: mode })
            });
        }

        function updateSettings() {
            const conf = parseFloat(document.getElementById('confSlider').value);
            document.getElementById('confVal').innerText = conf.toFixed(2);
            
            const model_type = document.getElementById('modelSelect').value;
            const source = document.getElementById('sourceSelect').value;

            fetch('/api/settings', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({ conf: conf, model_type: model_type, source: source })
            }).then(() => {
                document.getElementById('videoFeed').src = '/video_feed?t=' + new Date().getTime();
            });
        }

        setInterval(() => {
            fetch('/api/stats')
                .then(r => r.json())
                .then(data => {
                    document.getElementById('hudMode').innerText = `MODE: ${data.thermal_mode.toUpperCase()}`;
                    document.getElementById('hudFps').innerText = `FPS: ${data.current_fps.toFixed(1)} | ${data.latency_ms.toFixed(1)}ms`;
                    document.getElementById('cntPerson').innerText = data.det_counts.person || 0;
                    document.getElementById('cntCar').innerText = (data.det_counts.car || 0) + (data.det_counts.vehicle || 0);
                    document.getElementById('cntBicycle').innerText = data.det_counts.bicycle || 0;
                });
        }, 800);
    </script>
</body>
</html>
"""

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route('/api/stats')
def stats():
    return jsonify(state)

@app.route('/api/settings', methods=['POST'])
def update_settings():
    data = request.json
    for k, v in data.items():
        if k in state:
            state[k] = v
    return jsonify({"status": "ok"})

def generate_frames():
    current_source = None
    cap = None
    
    while True:
        if current_source != state['source']:
            if cap: cap.release()
            current_source = state['source']
            cap = cv2.VideoCapture(current_source)

        if cap is None or not cap.isOpened():
            time.sleep(0.1)
            continue

        ret, frame = cap.read()
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0) # Loop video
            continue

        t0 = time.perf_counter()
        h, w = frame.shape[:2]

        # Thermal mode processing
        if state['thermal_mode'] == 'blackhot':
            proc_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            proc_frame = 255 - proc_frame
            proc_frame = cv2.cvtColor(proc_frame, cv2.COLOR_GRAY2BGR)
        else:
            proc_frame = frame.copy()

        counts = {"person": 0, "bicycle": 0, "car": 0}

        # Run inference based on selected model
        if state['model_type'] == 'yolo':
            model = get_yolo_model()
            results = model(proc_frame, conf=state['conf'], verbose=False)
            boxes = results[0].boxes
            for box in boxes:
                cls_id = int(box.cls)
                name = results[0].names[cls_id]
                conf = float(box.conf)
                counts[name] = counts.get(name, 0) + 1
                
                b = box.xyxy[0].cpu().numpy().astype(int)
                color = CLASS_COLORS.get(name, (0, 255, 128))
                cv2.rectangle(proc_frame, (b[0], b[1]), (b[2], b[3]), color, 2)
                label = f"{name} {conf:.2f}"
                cv2.putText(proc_frame, label, (b[0], max(b[1]-8, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        t1 = time.perf_counter()
        state['latency_ms'] = (t1 - t0) * 1000
        state['current_fps'] = 1.0 / max((t1 - t0), 0.001)
        state['det_counts'] = counts

        _, buffer = cv2.imencode('.jpg', proc_frame)
        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    import socket
    
    port = int(os.environ.get("PORT", 5000))
    for p in range(port, port + 10):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(('127.0.0.1', p)) != 0:
                port = p
                break
    
    print("\n" + "="*60)
    print("  Thermal Vision Web Dashboard Server")
    print(f"  URL: http://127.0.0.1:{port}")
    print("="*60 + "\n")
    app.run(host='0.0.0.0', port=port, debug=False, threaded=True)
