#!/usr/bin/env python3
"""
Thermal Vision AI — Viewpro A10T Control Center
==================================================
Native PyQt6 GUI application for Viewpro A10T Thermal Camera & Offline Video Processing.
Supports live RTSP camera stream (192.168.144.119), low-latency detection,
White-Hot/Black-Hot thermal mode toggling, confidence tuning, and live analytics.
"""

import sys
import os
import time
import cv2
import numpy as np

from PyQt6.QtCore import Qt, QThread, pyqtSignal, pyqtSlot
from PyQt6.QtGui import QImage, QPixmap, QFont, QIcon, QColor
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton,
    QVBoxLayout, QHBoxLayout, QGridLayout, QComboBox, QSlider,
    QFileDialog, QGroupBox, QFrame, QLineEdit
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RGBT_REPO = os.path.join(SCRIPT_DIR, 'YOLOv11-RGBT')
if os.path.isdir(RGBT_REPO):
    sys.path.insert(0, RGBT_REPO)

MODEL_ONNX_PATH = os.path.join(SCRIPT_DIR, "models", "deployment", "thermal_whitehot_vehicle_person.onnx")
MODEL_PT_PATH = os.path.join(SCRIPT_DIR, "runs", "whitehot_video_finetune", "weights", "best.pt")

CLASS_NAMES = ['person', 'bicycle', 'car']
CLASS_COLORS = {
    'person': (0, 255, 128),
    'bicycle': (255, 200, 0),
    'car': (0, 140, 255)
}

# Set environment options for low-latency TCP RTSP streaming
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay"


class VideoThread(QThread):
    change_pixmap_signal = pyqtSignal(QImage, str, dict)
    
    def __init__(self):
        super().__init__()
        self._run_flag = True
        self.source = "rtsp://192.168.144.119:554/live/ch0"
        self.thermal_mode = "whitehot"
        self.model_type = "yolo"
        self.conf_thresh = 0.25
        self.is_paused = False
        self.reconnect_requested = False
        
        self.yolo_model = None

    def set_source(self, src):
        self.source = src
        self.reconnect_requested = True
        
    def set_thermal_mode(self, mode):
        self.thermal_mode = mode

    def set_conf(self, conf):
        self.conf_thresh = conf

    def set_model_type(self, mtype):
        self.model_type = mtype

    def toggle_pause(self):
        self.is_paused = not self.is_paused

    def stop(self):
        self._run_flag = False
        self.wait()

    def run(self):
        cap = None

        def open_cap(src):
            c = cv2.VideoCapture(src, cv2.CAP_FFMPEG)
            if c.isOpened():
                c.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return c

        cap = open_cap(self.source)
        
        while self._run_flag:
            if self.reconnect_requested:
                if cap:
                    cap.release()
                cap = open_cap(self.source)
                self.reconnect_requested = False

            if self.is_paused:
                time.sleep(0.05)
                continue

            if cap is None or not cap.isOpened():
                # Stream attempting reconnection
                dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(dummy_frame, f"Connecting to RTSP Stream...", (100, 240),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 240, 255), 2)
                
                rgb_img = cv2.cvtColor(dummy_frame, cv2.COLOR_BGR2RGB)
                q_img = QImage(rgb_img.data, 640, 480, 640 * 3, QImage.Format.Format_RGB888)
                self.change_pixmap_signal.emit(q_img, f"Connecting to {self.source}...", {"person": 0, "bicycle": 0, "car": 0})
                time.sleep(1.0)
                cap = open_cap(self.source)
                continue

            ret, frame = cap.read()
            if not ret:
                if "rtsp://" in str(self.source).lower():
                    # RTSP frame drop or disconnect -> retry
                    time.sleep(0.1)
                    continue
                else:
                    # Video file finished -> loop
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue

            t0 = time.perf_counter()
            h, w = frame.shape[:2]

            # Thermal Mode Processing
            if self.thermal_mode == 'blackhot':
                proc_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame
                proc_frame = 255 - proc_frame
                proc_frame = cv2.cvtColor(proc_frame, cv2.COLOR_GRAY2BGR)
            else:
                proc_frame = frame.copy()

            counts = {"person": 0, "bicycle": 0, "car": 0}

            # Detection Inference
            if self.model_type == 'yolo':
                if self.yolo_model is None:
                    from ultralytics import YOLO
                    self.yolo_model = YOLO(MODEL_PT_PATH)
                
                try:
                    gray_input = cv2.cvtColor(proc_frame, cv2.COLOR_BGR2GRAY) if len(proc_frame.shape) == 3 else proc_frame
                    results = self.yolo_model(gray_input, conf=self.conf_thresh, use_simotm="Gray", channels=1, verbose=False)
                    boxes = results[0].boxes
                    for box in boxes:
                        c_val = box.cls.item() if hasattr(box.cls, 'item') else box.cls[0]
                        cls_id = int(c_val)
                        name = results[0].names[cls_id]
                        cnf_val = box.conf.item() if hasattr(box.conf, 'item') else box.conf[0]
                        conf = float(cnf_val)
                        counts[name] = counts.get(name, 0) + 1
                        
                        b_arr = box.xyxy.cpu().numpy().reshape(-1)
                        b = b_arr.astype(int)
                        color = CLASS_COLORS.get(name, (0, 255, 128))
                        cv2.rectangle(proc_frame, (b[0], b[1]), (b[2], b[3]), color, 2)
                        label = f"{name} {conf:.2f}"
                        cv2.putText(proc_frame, label, (b[0], max(b[1]-8, 20)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
                except Exception as e:
                    print("Inference step error:", e)

            t1 = time.perf_counter()
            elapsed_ms = (t1 - t0) * 1000
            fps = 1000.0 / max(elapsed_ms, 1.0)

            # Convert BGR to QImage
            rgb_img = cv2.cvtColor(proc_frame, cv2.COLOR_BGR2RGB)
            h_img, w_img, ch = rgb_img.shape
            bytes_per_line = ch * w_img
            q_img = QImage(rgb_img.data, w_img, h_img, bytes_per_line, QImage.Format.Format_RGB888)
            
            src_name = "A10T LIVE RTSP" if "rtsp://" in str(self.source).lower() else "FILE"
            stats_text = f"FPS: {fps:.1f} | Latency: {elapsed_ms:.1f}ms | Mode: {self.thermal_mode.upper()} | Source: {src_name}"
            self.change_pixmap_signal.emit(q_img, stats_text, counts)
            
            time.sleep(0.005)

        if cap:
            cap.release()


class ThermalApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Thermal Vision AI — Viewpro A10T Control Center")
        self.resize(1280, 820)
        self.setStyleSheet(self.get_dark_qss())
        
        self.thread = VideoThread()
        self.thread.change_pixmap_signal.connect(self.update_image)
        
        self.init_ui()
        self.thread.start()

    def get_dark_qss(self):
        return """
        QMainWindow { background-color: #0b0e14; }
        QWidget { background-color: #0b0e14; color: #f0f4fc; font-family: 'Segoe UI', Arial, sans-serif; }
        QGroupBox {
            background-color: rgba(22, 30, 46, 0.7);
            border: 1px solid rgba(255, 255, 255, 0.1);
            border-radius: 12px;
            margin-top: 12px;
            font-weight: bold;
            font-size: 13px;
            color: #8a99ad;
        }
        QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; }
        QPushButton {
            background-color: rgba(255, 255, 255, 0.05);
            border: 1px solid rgba(255, 255, 255, 0.15);
            border-radius: 8px;
            padding: 8px 16px;
            color: #f0f4fc;
            font-weight: 600;
        }
        QPushButton:hover { background-color: rgba(0, 240, 255, 0.15); border-color: #00f0ff; color: #00f0ff; }
        QPushButton:pressed { background-color: rgba(0, 240, 255, 0.3); }
        QComboBox, QLineEdit {
            background-color: rgba(0, 0, 0, 0.6);
            border: 1px solid rgba(255, 255, 255, 0.15);
            border-radius: 6px;
            padding: 6px 12px;
            color: #00f0ff;
            font-size: 13px;
        }
        QSlider::groove:horizontal { height: 6px; background: rgba(255, 255, 255, 0.1); border-radius: 3px; }
        QSlider::handle:horizontal { background: #00f0ff; width: 16px; margin: -5px 0; border-radius: 8px; }
        QLabel { color: #f0f4fc; }
        """

    def init_ui(self):
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        
        main_layout = QHBoxLayout(main_widget)
        main_layout.setContentsMargins(16, 16, 16, 16)
        main_layout.setSpacing(16)

        # Left Column: Video Viewport & Stats
        left_layout = QVBoxLayout()
        
        # Header title
        header_lbl = QLabel("🛸 Thermal Vision AI — Viewpro A10T Live Control Center")
        header_lbl.setFont(QFont("Segoe UI", 16, QFont.Weight.Bold))
        header_lbl.setStyleSheet("color: #00f0ff; margin-bottom: 5px;")
        left_layout.addWidget(header_lbl)

        # Video Viewport
        self.image_label = QLabel()
        self.image_label.setMinimumSize(850, 480)
        self.image_label.setStyleSheet("background-color: #000; border: 1px solid rgba(255,255,255,0.1); border-radius: 12px;")
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        left_layout.addWidget(self.image_label, stretch=1)

        # HUD Status bar
        self.hud_label = QLabel("FPS: 0.0 | Latency: 0.0ms | Mode: WHITEHOT | Source: A10T LIVE RTSP")
        self.hud_label.setFont(QFont("Monospace", 10))
        self.hud_label.setStyleSheet("background-color: rgba(0,0,0,0.6); padding: 8px; border-radius: 6px; color: #00ff88;")
        left_layout.addWidget(self.hud_label)

        # Analytics Bar
        analytics_group = QGroupBox("Real-Time Detection Analytics")
        analytics_layout = QHBoxLayout(analytics_group)
        
        self.lbl_persons = QLabel("Persons: 0")
        self.lbl_persons.setStyleSheet("font-size: 15px; font-weight: bold; color: #00ff88;")
        self.lbl_cars = QLabel("Vehicles / Cars: 0")
        self.lbl_cars.setStyleSheet("font-size: 15px; font-weight: bold; color: #ff9900;")
        self.lbl_bikes = QLabel("Bicycles: 0")
        self.lbl_bikes.setStyleSheet("font-size: 15px; font-weight: bold; color: #00f0ff;")
        
        analytics_layout.addWidget(self.lbl_persons)
        analytics_layout.addWidget(self.lbl_cars)
        analytics_layout.addWidget(self.lbl_bikes)
        left_layout.addWidget(analytics_group)

        main_layout.addLayout(left_layout, stretch=3)

        # Right Column: Controls Panel
        right_layout = QVBoxLayout()

        # Camera & Source Selection Group
        source_group = QGroupBox("Viewpro A10T Camera & Input")
        source_layout = QVBoxLayout(source_group)
        
        source_layout.addWidget(QLabel("Preset Inputs:"))
        self.source_combo = QComboBox()
        self.source_combo.addItem("A10T Live Camera (192.168.144.119)", "rtsp://192.168.144.119:554/live/ch0")
        self.source_combo.addItem("White-Hot Sample Video", "/home/daksh/Downloads/dataset-white-hot/SEE_THE_CAMERA_IS_ONLY_WHITE_H.mp4")
        self.source_combo.currentIndexChanged.connect(self.on_source_changed)
        source_layout.addWidget(self.source_combo)

        source_layout.addWidget(QLabel("Custom RTSP Camera URL:"))
        self.rtsp_input = QLineEdit("rtsp://192.168.144.119:554/live/ch0")
        source_layout.addWidget(self.rtsp_input)

        btn_connect_rtsp = QPushButton("📡 Connect RTSP Stream")
        btn_connect_rtsp.clicked.connect(self.connect_custom_rtsp)
        source_layout.addWidget(btn_connect_rtsp)

        btn_browse = QPushButton("📁 Open Local Video File...")
        btn_browse.clicked.connect(self.browse_file)
        source_layout.addWidget(btn_browse)
        right_layout.addWidget(source_group)

        # Thermal Mode Group
        mode_group = QGroupBox("Thermal Palette Mode")
        mode_layout = QHBoxLayout(mode_group)
        btn_whitehot = QPushButton("White-Hot")
        btn_blackhot = QPushButton("Black-Hot")
        btn_whitehot.clicked.connect(lambda: self.thread.set_thermal_mode("whitehot"))
        btn_blackhot.clicked.connect(lambda: self.thread.set_thermal_mode("blackhot"))
        mode_layout.addWidget(btn_whitehot)
        mode_layout.addWidget(btn_blackhot)
        right_layout.addWidget(mode_group)

        # Model & Confidence Settings
        model_group = QGroupBox("Engine & Thresholds")
        model_layout = QVBoxLayout(model_group)

        conf_title_layout = QHBoxLayout()
        conf_title_layout.addWidget(QLabel("Confidence Threshold:"))
        self.conf_val_lbl = QLabel("0.25")
        self.conf_val_lbl.setStyleSheet("color: #00f0ff; font-weight: bold;")
        conf_title_layout.addWidget(self.conf_val_lbl)
        model_layout.addLayout(conf_title_layout)

        self.conf_slider = QSlider(Qt.Orientation.Horizontal)
        self.conf_slider.setRange(1, 95)
        self.conf_slider.setValue(25)
        self.conf_slider.valueChanged.connect(self.on_conf_changed)
        model_layout.addWidget(self.conf_slider)
        right_layout.addWidget(model_group)

        # Playback Controls
        play_group = QGroupBox("Stream Controls")
        play_layout = QHBoxLayout(play_group)
        self.btn_play = QPushButton("Pause / Play")
        self.btn_play.clicked.connect(lambda: self.thread.toggle_pause())
        play_layout.addWidget(self.btn_play)
        right_layout.addWidget(play_group)

        right_layout.addStretch()
        main_layout.addLayout(right_layout, stretch=1)

    def on_source_changed(self, idx):
        src = self.source_combo.currentData()
        self.rtsp_input.setText(str(src))
        self.thread.set_source(src)

    def connect_custom_rtsp(self):
        url = self.rtsp_input.text().strip()
        if url:
            self.thread.set_source(url)

    def browse_file(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Open Video File", "/home/daksh", "Video Files (*.mp4 *.avi *.mkv *.mov)")
        if file_path:
            self.rtsp_input.setText(file_path)
            self.thread.set_source(file_path)

    def on_conf_changed(self, val):
        conf = val / 100.0
        self.conf_val_lbl.setText(f"{conf:.2f}")
        self.thread.set_conf(conf)

    @pyqtSlot(QImage, str, dict)
    def update_image(self, q_img, stats_text, counts):
        pixmap = QPixmap.fromImage(q_img)
        scaled_pixmap = pixmap.scaled(self.image_label.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        self.image_label.setPixmap(scaled_pixmap)
        
        self.hud_label.setText(stats_text)
        self.lbl_persons.setText(f"Persons: {counts.get('person', 0)}")
        self.lbl_cars.setText(f"Vehicles / Cars: {counts.get('car', 0)}")
        self.lbl_bikes.setText(f"Bicycles: {counts.get('bicycle', 0)}")

    def closeEvent(self, event):
        self.thread.stop()
        event.accept()


if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = ThermalApp()
    window.show()
    sys.exit(app.exec())
