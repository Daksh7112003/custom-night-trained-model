# Thermal YOLO — Environment Setup Guide

## System Requirements

| Component | Required | Recommended |
|-----------|----------|-------------|
| OS | Linux (Ubuntu 20.04+) | Ubuntu 22.04 |
| Python | 3.9+ | 3.12 |
| RAM | 8GB | 16GB |
| Disk | 10GB | 20GB |
| GPU | Optional (CPU works) | NVIDIA RTX 3050+ |
| CUDA | Optional | 12.1+ |

## Current Environment

```
System: Ubuntu Linux (x86_64)
Python: 3.12.3
PyTorch: 2.13.0+cpu
Ultralytics: 8.4.135 (YOLOv11-RGBT fork)
ONNX Runtime: 1.29.0
OpenCV: 5.0.0.93
NumPy: 2.5.2
GPU: NVIDIA RTX 3050 6GB (driver issue — training on CPU)
```

## Quick Setup

### 1. Clone the YOLOv11-RGBT Repository

```bash
git clone https://github.com/wandahangFY/YOLOv11-RGBT.git
cd YOLOv11-RGBT
```

### 2. Create Virtual Environment

```bash
cd /path/to/your/project
python3 -m venv venv
source venv/bin/activate
```

### 3. Install PyTorch

**CPU only:**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

**CUDA 12.1 (recommended):**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### 4. Install YOLOv11-RGBT dependencies

```bash
cd YOLOv11-RGBT
pip install -r requirements.txt
pip install timm einops efficientnet_pytorch
```

### 5. Install thermal pipeline dependencies

```bash
pip install onnx onnxruntime onnxsim tqdm Pillow
```

### 6. Verify Installation

```bash
PYTHONPATH=/path/to/YOLOv11-RGBT python3 -c "
from ultralytics import YOLO
import onnxruntime as ort
import cv2
print('All imports OK')
print('ONNX providers:', ort.get_available_providers())
"
```

## GPU Driver Fix (NVIDIA RTX 3050)

The RTX 3050 6GB is detected (`lspci`) but `nvidia-smi` fails.

```bash
# Check current driver
dpkg -l | grep nvidia

# Remove broken drivers
sudo apt remove --purge nvidia-*

# Install recommended driver
sudo ubuntu-drivers autoinstall

# Or specific version
sudo apt install nvidia-driver-535

# Reboot (required)
sudo reboot

# Verify
nvidia-smi
```

After driver fix, training will be ~10-20x faster on GPU.

## Camera Setup (Viewpro A10T)

### Network Configuration
- Camera IP: `192.168.144.119`
- Connect camera via Ethernet or WiFi
- Set your PC IP to same subnet: `192.168.144.xxx`

### Stream Discovery
```bash
python3 a10t_thermal_inference.py --discover --camera-ip 192.168.144.119
```

### Known RTSP Endpoints (try in order)
```
rtsp://192.168.144.119:554/live/ch0    # thermal (main)
rtsp://192.168.144.119:554/live/ch1    # RGB (secondary)
rtsp://192.168.144.119:554/stream
rtsp://192.168.144.119:8554/thermal
```

## File Structure

```
thermal/
├── configs/
│   ├── yolo11n-thermal.yaml         # Model architecture (ch:1, nc:3)
│   └── thermal_human_vehicle.yaml   # Dataset configuration
│
├── dataset/
│   └── thermal_human_vehicle/       # Training data
│       ├── train/
│       │   ├── images/              # Grayscale thermal frames (.jpg)
│       │   └── labels/              # YOLO format (.txt)
│       └── val/
│           ├── images/
│           └── labels/
│
├── models/
│   └── thermal_human_yolo.onnx      # Final ONNX model
│
├── runs/
│   └── thermal/
│       └── thermal_human_vehicle/
│           └── weights/
│               ├── best.pt          # Best checkpoint
│               └── last.pt          # Last checkpoint
│
├── logs/
│   └── training.log                 # Training output
│
├── results/
│   └── detections/                  # Saved detection frames
│
├── prepare_dataset.py    # Dataset preparation
├── train_thermal.py      # Training script
├── export_onnx.py        # ONNX export
├── infer_onnx.py         # ONNX validation/inference
├── a10t_thermal_inference.py  # Camera inference app
├── requirements.txt
├── README.md
├── RESULTS.md
└── ENVIRONMENT.md        # This file
```

## Thermal Input Processing

### White-Hot Mode (default)
```
Thermal scene → Camera A10T → BGR false-color frame
→ cv2.cvtColor(BGR, COLOR_BGR2GRAY)
→ resize to 640×640
→ / 255.0  (normalize to [0,1])
→ [1,1,640,640] float32 tensor
→ YOLO11n (1ch) inference
```

### Black-Hot Mode
Same as above but after grayscale conversion:
```python
gray = 255 - gray  # invert intensity
```

Use `--thermal-mode blackhot` in all inference scripts.
