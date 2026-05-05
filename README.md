# GPU-Accelerated Real-Time Object Detection for Visually Impaired Assistance

## Project Overview
This project implements a highly optimized, real-time computer vision system using the YOLOv8 neural network. It is designed to capture live webcam feeds, identify over 600 unique objects (including human hands, faces, and everyday items), and provide auditory feedback via Text-to-Speech (TTS) for visually impaired users. 

To achieve real-time performance (~30 FPS), the system interfaces directly with the NVIDIA Compute Unified Device Architecture (CUDA) API, offloading millions of matrix multiplications to the GPU's tensor cores using FP16 half-precision.

---

## 🛠️ System Requirements

* **Operating System:** Windows 10 / 11
* **Python Version:** **Python 3.12** strictly required (PyTorch CUDA builds do not yet support Python 3.14).
* **Hardware:** NVIDIA GPU (e.g., RTX 3050) highly recommended. CPU fallback is supported but will result in significantly lower frame rates.
* **Camera:** Standard integrated or USB Webcam.

---

## ⚙️ Installation & Environment Setup

Follow these steps exactly to configure the local environment with GPU support.

### Step 1: Open Terminal
Open **Command Prompt** or **PowerShell**, and navigate to the directory where you extracted this project:
```bash
cd path\to\GPU PROJECT
```

### Step 2: Install Python 3.12
If you do not have Python 3.12 installed on your system, you can install it via the Python Launcher:
```bash
py install 3.12
```

### Step 3: Install GPU-Accelerated PyTorch
To allow Python to communicate with the NVIDIA GPU, install the specific CUDA 11.8 PyTorch wheels. *(Note: This download is approximately 2.5 GB).*
```bash
py -3.12 -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### Step 4: Install Project Dependencies
Install the YOLOv8 engine, OpenCV (for graphics), ByteTrack (for object tracking), and the audio engine:
```bash
py -3.12 -m pip install ultralytics opencv-python pyttsx3 lap
```

---

## 🚀 How to Run the Application

Once your environment is set up, running the application is simple.

1. Ensure your webcam is not being used by another application (like Zoom or Teams).
2. Open your terminal inside the project folder.
3. Execute the following command:

```bash
py -3.12 gpu_object_detection.py
```

*Note: The first time you run the script, it will automatically download the `yolov8m-oiv7.pt` neural network weights (~50MB) to your machine.*

---

## 🎮 Interactive Controls

While the webcam window is active, you can press the following keys to interact with the system in real-time:

| Key | Action | Description |
| :---: | :--- | :--- |
| **`q`** | **Quit** | Gracefully shuts down the camera and exits the program. |
| **`t`** | **Toggle Tracking** | Turns ByteTrack ON/OFF. When ON, objects are assigned persistent ID numbers. |
| **`m`** | **Cycle Model** | Dynamically switches between Nano, Small, and Medium models on the fly. |
| **`c`** | **Force CPU** | Shifts the workload from the GPU to the CPU (useful for benchmarking). |
| **`g`** | **Force GPU** | Shifts the workload back to the NVIDIA GPU using FP16 precision. |

---

## 🧠 Technical Highlights
* **OpenImages V7 Dataset:** Upgraded from the standard 80-class COCO dataset to a 601-class model for much higher contextual awareness.
* **Asynchronous Audio:** The `pyttsx3` text-to-speech engine runs on a dedicated background thread using a queue system, ensuring the video feed never stutters or freezes while the computer is speaking.
* **Auto-Recovery:** Built-in safeguards that automatically switch between MSMF and DirectShow drivers if the webcam fails to initialize properly.

---

## ⚡ How GPU & CUDA Power This Project

If you are demonstrating this project, here is exactly how the system utilizes the GPU to achieve real-time speed:

### 1. The Core Problem: Matrix Math
AI object detection requires processing millions of calculations per second. A standard CPU has a few very fast cores (e.g., 8) designed for sequential tasks. The NVIDIA RTX 3050 GPU, however, has **2,048 CUDA cores** designed to do thousands of mathematical operations simultaneously. 

### 2. CUDA (Compute Unified Device Architecture)
CUDA is NVIDIA's parallel computing platform. This project uses the `torch.device("cuda")` API to bypass the CPU entirely. Instead of analyzing a video frame pixel-by-pixel sequentially, CUDA allows the network to process the entire image matrix in parallel across the GPU cores.

### 3. VRAM Weight Transfer
When the script starts, it physically moves the 25-million parameter YOLOv8 model from your computer's standard RAM directly into the GPU's dedicated **Video RAM (VRAM)** using the `model.to(device)` command. This ensures the GPU cores have instant, high-bandwidth access to the AI model's "brain" without waiting for the motherboard.

### 4. FP16 Half-Precision Acceleration
By default, AI math is done using 32-bit floating-point numbers. This project instructs the GPU to use **FP16 Half-Precision**. This cuts the memory footprint in half, allowing the RTX 3050's specialized **Tensor Cores** to calculate predictions twice as fast with virtually zero loss in detection accuracy.

### 5. The Result
By shifting the workload to the GPU, inference time (the time it takes the AI to "think" about a single frame) drops from **~300 milliseconds (CPU)** to roughly **~15 milliseconds (GPU)**, allowing the webcam feed to remain smooth and real-time.
