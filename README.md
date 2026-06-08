# GPU-Accelerated Real-Time Object Detection for Visually Impaired Assistance

## Project Overview

This project implements a real-time object detection system using YOLOv8 and OpenCV. The application captures live webcam video, detects objects, and provides audio feedback using Text-to-Speech (TTS). It supports over 600 object classes through the Open Images V7 dataset and can run on either an NVIDIA GPU or CPU.

The system uses CUDA and FP16 inference on supported NVIDIA GPUs to improve performance and maintain real-time frame rates.

---

## System Requirements

### Software

* Windows 10 or Windows 11
* Python 3.12
* NVIDIA CUDA-compatible GPU (recommended)

### Hardware

* NVIDIA GPU (RTX 3050 or equivalent recommended)
* Integrated or USB webcam

---

## Installation

### Navigate to Project Directory

```bash
cd path\to\GPU_PROJECT
```

### Install Python 3.12

```bash
py install 3.12
```

### Install PyTorch with CUDA Support

```bash
py -3.12 -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### Install Project Dependencies

```bash
py -3.12 -m pip install ultralytics opencv-python pyttsx3 lap
```

---

## Running the Application

Run the program using:

```bash
py -3.12 gpu_object_detection.py
```

On first launch, the required YOLO model weights will be downloaded automatically.

---

## Controls

| Key | Function                             |
| --- | ------------------------------------ |
| `q` | Exit application                     |
| `t` | Toggle object tracking               |
| `m` | Switch between available YOLO models |
| `c` | Switch to CPU mode                   |
| `g` | Switch to GPU mode                   |

---

## Features

* Real-time object detection using YOLOv8
* Open Images V7 support (601 classes)
* ByteTrack object tracking
* CUDA acceleration with FP16 inference
* Text-to-Speech object announcements
* Automatic webcam backend fallback
* CPU fallback mode

---

## Technical Implementation

### GPU Acceleration

The application uses PyTorch CUDA support to perform neural network inference on NVIDIA GPUs.

```python
device = torch.device("cuda")
model.to(device)
```

### FP16 Inference

Half-precision inference reduces memory usage and improves inference speed on supported GPUs.

```python
half=True
```

### Model Loading

The YOLO model is loaded into GPU memory during initialization to minimize inference latency.

```python
model = YOLO("yolov8m-oiv7.pt")
model.to(device)
```

### Object Tracking

ByteTrack is used to assign persistent IDs to detected objects across consecutive frames.

### Audio Feedback

A dedicated background thread handles Text-to-Speech announcements to prevent blocking the detection pipeline.

---

## Expected Performance

| Mode           | Approximate Inference Time |
| -------------- | -------------------------- |
| GPU (RTX 3050) | 10–20 ms/frame             |
| CPU            | 200–400 ms/frame           |

Actual performance depends on hardware configuration, model size, and camera resolution.

---

## Dataset

The project uses the Open Images V7 YOLO model variants, supporting approximately 601 object categories.

Available models:

* yolov8n-oiv7.pt
* yolov8s-oiv7.pt
* yolov8m-oiv7.pt

The medium model is the default configuration and provides a balance between accuracy and performance.
