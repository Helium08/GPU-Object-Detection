"""
============================================================
GPU-Accelerated Real-Time Object Detection
for Visually Impaired Assistance  —  ENHANCED v2
============================================================
Author  : Generated for Academic / Viva Demonstration
Model   : YOLOv8m (medium — 3× more accurate than nano)
Backend : PyTorch + CUDA FP16 (GPU) / CPU fallback
Tracking: ByteTrack (built into Ultralytics)
Audio   : pyttsx3 text-to-speech
============================================================

SETUP – run these once in your terminal:
    pip install ultralytics opencv-python torch torchvision pyttsx3

For GPU support (NVIDIA RTX):
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
"""

import cv2
import time
import threading
import torch
import pyttsx3
import colorsys
import numpy as np
from ultralytics import YOLO
from collections import defaultdict


# ─────────────────────────────────────────────
# 1. CONFIGURATION
# ─────────────────────────────────────────────
class Config:
    # ── Model ──────────────────────────────────────────────────
    # yolov8n  = nano   (fastest, least accurate)
    # yolov8n-oiv7.pt = nano (601 classes)
    # yolov8s-oiv7.pt = small (601 classes)
    # yolov8m-oiv7.pt = medium (601 classes) ← best for catching hands and small objects
    MODEL_SIZE       = "yolov8m-oiv7.pt"

    # ── Detection ─────────────────────────────────────────────
    CONF_THRESHOLD   = 0.20           # drastically lowered for OIv7 (600 classes spread probability)
    IOU_THRESHOLD    = 0.45           # NMS overlap threshold
    MAX_DETECTIONS   = 50             # cap detections per frame

    # ── Tracking ──────────────────────────────────────────────
    ENABLE_TRACKING  = True           # ByteTrack — smooth persistent IDs
    TRACK_PERSIST    = True           # keep tracks across frames

    # ── Voice ─────────────────────────────────────────────────
    VOICE_COOLDOWN   = 4.0            # seconds before re-announcing same object

    # ── Camera ────────────────────────────────────────────────
    WEBCAM_INDEX     = 0
    FRAME_WIDTH      = 1280
    FRAME_HEIGHT     = 720
    MIRROR_CAMERA    = True           # Flip horizontally (like a mirror)

    # ── GPU ───────────────────────────────────────────────────
    FORCE_CPU        = False
    USE_HALF         = True           # FP16 on GPU — same speed, bigger model fits


# ─────────────────────────────────────────────
# 2. COLOUR PALETTE  (one unique colour per class)
# ─────────────────────────────────────────────
def _make_palette(n: int = 80) -> list[tuple[int, int, int]]:
    """Generate N visually distinct BGR colours using HSL spacing."""
    palette = []
    for i in range(n):
        h = i / n
        r, g, b = colorsys.hsv_to_rgb(h, 0.85, 0.95)
        palette.append((int(b * 255), int(g * 255), int(r * 255)))  # BGR
    return palette

CLASS_PALETTE = _make_palette(601)


# ─────────────────────────────────────────────
# 3. DEVICE SELECTION
# ─────────────────────────────────────────────
def select_device(force_cpu: bool = False) -> torch.device:
    if not force_cpu and torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb  = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"\n✅  GPU detected  : {gpu_name}  ({vram_gb:.1f} GB VRAM)")
        print(   "    FP16 half-precision ON — running YOLOv8m at full GPU speed.\n")
    else:
        device = torch.device("cpu")
        reason = "forced by user" if force_cpu else "CUDA not found"
        print(f"\n⚠️  Using CPU ({reason}) — switching to yolov8n-oiv7 for speed.\n")
        Config.MODEL_SIZE = "yolov8n-oiv7.pt"   # smaller model for CPU
        Config.USE_HALF   = False
    return device


# ─────────────────────────────────────────────
# 4. MODEL LOADER  (with FP16 + tracking)
# ─────────────────────────────────────────────
def load_model(device: torch.device) -> YOLO:
    print(f"📦  Loading {Config.MODEL_SIZE} …")
    model = YOLO(Config.MODEL_SIZE)
    model.to(device)
    # NOTE: FP16 is passed via half=True in predict/track calls.
    # Do NOT call model.model.half() manually — it causes dtype mismatches.
    if Config.USE_HALF and device.type == "cuda":
        print("⚡  FP16 half-precision will be used during inference.\n")
    print(f"✅  Model ready on: {device}\n")
    return model


# ─────────────────────────────────────────────
# 5. TEXT-TO-SPEECH  (queue-based, single worker thread)
# ─────────────────────────────────────────────
import queue as _queue

class VoiceAnnouncer:
    """
    Single persistent background thread owns the pyttsx3 engine.
    All announcements go through a queue — no thread-safety issues.
    """
    def __init__(self):
        self._q: _queue.Queue = _queue.Queue(maxsize=3)
        self._last_spoken: dict[str, float] = defaultdict(float)
        self._lock = threading.Lock()
        self._worker = threading.Thread(target=self._run, daemon=True)
        self._worker.start()

    def announce(self, label: str):
        now = time.time()
        with self._lock:
            if now - self._last_spoken[label] < Config.VOICE_COOLDOWN:
                return
            self._last_spoken[label] = now
        try:
            self._q.put_nowait(label)
        except _queue.Full:
            pass   # drop if queue is full (keeps detection lag-free)

    def _run(self):
        """Runs in its own thread — owns the engine exclusively."""
        engine = pyttsx3.init()
        engine.setProperty("rate", 160)
        engine.setProperty("volume", 0.95)
        while True:
            label = self._q.get()
            engine.say(f"{label} detected")
            engine.runAndWait()


# ─────────────────────────────────────────────
# 6. ANNOTATOR  (colour-coded, tracked IDs)
# ─────────────────────────────────────────────
def annotate_frame(frame, results, device: torch.device,
                   fps: float, inference_ms: float,
                   voice: VoiceAnnouncer, use_tracking: bool):
    """
    Draw:
      • Colour-coded bounding boxes (unique colour per class)
      • Bold label chip with class name, confidence, and track ID
      • Filled semi-transparent overlay under the chip for readability
      • HUD panel (top-left) with FPS / inference / device / object count
    """
    detected_labels: list[str] = []
    h, w = frame.shape[:2]

    boxes_data = results[0].boxes
    if boxes_data is None or len(boxes_data) == 0:
        _draw_hud(frame, fps, inference_ms, device, 0)
        return frame

    # ── overlay layer for semi-transparent fills ──
    overlay = frame.copy()

    for box in boxes_data:
        conf   = float(box.conf[0])
        if conf < Config.CONF_THRESHOLD:
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
        cls_id = int(box.cls[0].cpu())
        label  = results[0].names[cls_id]
        color  = CLASS_PALETTE[cls_id % len(CLASS_PALETTE)]

        # Track ID (if available)
        track_id = None
        if use_tracking and box.id is not None:
            track_id = int(box.id[0].cpu())

        detected_labels.append(label)

        # ── box thickness scales with box size ──
        box_area = (x2 - x1) * (y2 - y1)
        thickness = max(2, min(4, int(box_area / (w * h / 10))))

        # ── bounding box ──
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

        # ── corner accents (makes box look premium) ──
        corner_len = max(12, (x2 - x1) // 8)
        corners = [
            ((x1, y1), (x1 + corner_len, y1), (x1, y1 + corner_len)),
            ((x2, y1), (x2 - corner_len, y1), (x2, y1 + corner_len)),
            ((x1, y2), (x1 + corner_len, y2), (x1, y2 - corner_len)),
            ((x2, y2), (x2 - corner_len, y2), (x2, y2 - corner_len)),
        ]
        for c, h1, v1 in corners:
            cv2.line(frame, c, h1, color, thickness + 1)
            cv2.line(frame, c, v1, color, thickness + 1)

        # ── label chip ──
        id_str  = f" #{track_id}" if track_id is not None else ""
        tag     = f" {label}{id_str}  {conf:.0%} "
        font    = cv2.FONT_HERSHEY_SIMPLEX
        scale   = 0.65
        thick   = 2
        (tw, th), baseline = cv2.getTextSize(tag, font, scale, thick)
        chip_y  = max(y1 - 4, th + baseline + 4)
        chip_x1 = x1
        chip_x2 = x1 + tw
        chip_y1 = chip_y - th - baseline - 4
        chip_y2 = chip_y + 2

        # Semi-transparent chip background on overlay
        cv2.rectangle(overlay, (chip_x1, chip_y1), (chip_x2, chip_y2), color, -1)
        # Text on the main frame
        cv2.putText(frame, tag, (x1, chip_y - baseline),
                    font, scale, (255, 255, 255), thick, cv2.LINE_AA)

    # Blend overlay (transparency ~60% for chip backgrounds)
    alpha = 0.55
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

    # Re-draw text on top (so it isn't faded)
    for box in boxes_data:
        conf   = float(box.conf[0])
        if conf < Config.CONF_THRESHOLD:
            continue
        x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
        cls_id = int(box.cls[0].cpu())
        label  = results[0].names[cls_id]
        track_id = None
        if use_tracking and box.id is not None:
            track_id = int(box.id[0].cpu())
        id_str = f" #{track_id}" if track_id is not None else ""
        tag    = f" {label}{id_str}  {conf:.0%} "
        font   = cv2.FONT_HERSHEY_SIMPLEX
        (_, th), baseline = cv2.getTextSize(tag, font, 0.65, 2)
        chip_y = max(y1 - 4, th + baseline + 4)
        cv2.putText(frame, tag, (x1, chip_y - baseline),
                    font, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

    # ── voice announcements ──
    for lbl in set(detected_labels):
        voice.announce(lbl)

    # ── HUD ──
    _draw_hud(frame, fps, inference_ms, device, len(detected_labels))
    return frame


def _draw_hud(frame, fps: float, inference_ms: float,
              device: torch.device, n_objects: int):
    """Draw a sleek semi-transparent HUD panel in the top-left corner."""
    h, w = frame.shape[:2]
    is_gpu = device.type == "cuda"

    lines = [
        (f"FPS: {fps:5.1f}",           (0, 255, 120)  if fps > 20 else (0, 120, 255)),
        (f"Inference: {inference_ms:.1f} ms", (0, 255, 255)),
        (f"Device: {'GPU - RTX 3050' if is_gpu else 'CPU'}",
                                        (0, 220, 255) if is_gpu else (200, 200, 200)),
        (f"Model: {Config.MODEL_SIZE}", (200, 200, 200)),
        (f"Objects: {n_objects}",       (255, 220, 50)),
    ]

    font   = cv2.FONT_HERSHEY_SIMPLEX
    scale  = 0.65
    thick  = 2
    pad    = 10
    line_h = 26

    # Measure panel width
    max_w = max(cv2.getTextSize(t, font, scale, thick)[0][0] for t, _ in lines)
    panel_w = max_w + pad * 2
    panel_h = len(lines) * line_h + pad * 2

    # Semi-transparent dark background
    overlay = frame.copy()
    cv2.rectangle(overlay, (8, 8), (8 + panel_w, 8 + panel_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    # Panel border
    cv2.rectangle(frame, (8, 8), (8 + panel_w, 8 + panel_h), (80, 80, 80), 1)

    # Text lines
    for i, (text, color) in enumerate(lines):
        y = 8 + pad + (i + 1) * line_h - 6
        cv2.putText(frame, text, (8 + pad, y),
                    font, scale, color, thick, cv2.LINE_AA)

    # Tracking indicator
    track_label = "TRACKING: ON" if Config.ENABLE_TRACKING else "TRACKING: OFF"
    track_color = (0, 255, 120) if Config.ENABLE_TRACKING else (0, 80, 200)
    cv2.putText(frame, track_label, (8 + pad, 8 + panel_h + 22),
                font, 0.55, track_color, 1, cv2.LINE_AA)


# ─────────────────────────────────────────────
# 7. MAIN LOOP
# ─────────────────────────────────────────────
def run_detection(force_cpu: bool = False):
    """
    Opens webcam, runs YOLOv8m inference (+ ByteTrack) on every frame.

    Keys:
      'q'  → quit
      'g'  → GPU
      'c'  → CPU
      't'  → toggle tracking on/off
      'm'  → cycle model size  n → s → m → l → x → n …
    """
    device = select_device(force_cpu)
    model  = load_model(device)
    voice  = VoiceAnnouncer()

    # ── robust camera open: try MSMF first, fall back to DirectShow ──
    def open_camera(index: int) -> cv2.VideoCapture:
        print(f"📷  Opening camera {index} …")
        for backend, name in [(cv2.CAP_MSMF, "MSMF"), (cv2.CAP_DSHOW, "DirectShow")]:
            c = cv2.VideoCapture(index, backend)
            if not c.isOpened():
                c.release()
                continue
            c.set(cv2.CAP_PROP_FRAME_WIDTH,  Config.FRAME_WIDTH)
            c.set(cv2.CAP_PROP_FRAME_HEIGHT, Config.FRAME_HEIGHT)
            c.set(cv2.CAP_PROP_BUFFERSIZE, 1)     # reduce latency
            time.sleep(1.5)                        # warm-up: let driver initialise
            ok, _ = c.read()
            if ok:
                print(f"✅  Camera opened via {name}.\n")
                return c
            print(f"⚠️  {name} opened but no frame — trying next backend …")
            c.release()
            time.sleep(1.0)
        raise RuntimeError("❌  Cannot grab a frame from any camera backend. "
                           "Check that no other app is using the webcam.")

    cap = open_camera(Config.WEBCAM_INDEX)

    print("🎥  Webcam started — Enhanced YOLOv8m mode.")
    print("    Keys: 'q' quit | 'g' GPU | 'c' CPU | 't' toggle tracking | 'm' cycle model\n")

    fps         = 0.0
    frame_count = 0
    t_fps_start = time.time()
    MODEL_CYCLE = ["yolov8n-oiv7.pt", "yolov8s-oiv7.pt", "yolov8m-oiv7.pt"]

    while True:
        ret, frame = cap.read()
        if not ret:
            print("⚠️  Frame grab failed — retrying …")
            time.sleep(0.05)
            continue

        # ── mirror camera ──
        if getattr(Config, "MIRROR_CAMERA", False):
            frame = cv2.flip(frame, 1)

        # ── inference ──
        t0 = time.perf_counter()
        if Config.ENABLE_TRACKING:
            results = model.track(
                frame,
                device=device,
                verbose=False,
                conf=Config.CONF_THRESHOLD,
                iou=Config.IOU_THRESHOLD,
                max_det=Config.MAX_DETECTIONS,
                persist=Config.TRACK_PERSIST,
                tracker="bytetrack.yaml",
                half=Config.USE_HALF and device.type == "cuda",
            )
        else:
            results = model.predict(
                frame,
                device=device,
                verbose=False,
                conf=Config.CONF_THRESHOLD,
                iou=Config.IOU_THRESHOLD,
                max_det=Config.MAX_DETECTIONS,
                half=Config.USE_HALF and device.type == "cuda",
            )
        t1 = time.perf_counter()
        inference_ms = (t1 - t0) * 1000

        # ── FPS ──
        frame_count += 1
        if frame_count % 10 == 0:
            fps = 10.0 / (time.time() - t_fps_start)
            t_fps_start = time.time()
            print(f"  FPS: {fps:5.1f}  |  Inference: {inference_ms:6.1f} ms  "
                  f"|  Device: {device.type.upper()}  |  Model: {Config.MODEL_SIZE}")

        # ── draw ──
        annotated = annotate_frame(frame, results, device,
                                   fps, inference_ms, voice,
                                   Config.ENABLE_TRACKING)
        cv2.imshow("GPU Object Detection — Enhanced v2 (RTX 3050)", annotated)

        # ── key controls ──
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("\n👋  Quit.")
            break
        elif key == ord('g') and torch.cuda.is_available():
            device = torch.device("cuda")
            model.to(device)
            Config.USE_HALF = True
            print("⚡  Switched to GPU + FP16")
        elif key == ord('c'):
            device = torch.device("cpu")
            model.to(device)
            Config.USE_HALF = False
            print("🖥  Switched to CPU")
        elif key == ord('t'):
            Config.ENABLE_TRACKING = not Config.ENABLE_TRACKING
            state = "ON" if Config.ENABLE_TRACKING else "OFF"
            print(f"🎯  Tracking {state}")
        elif key == ord('m'):
            cur_idx = MODEL_CYCLE.index(Config.MODEL_SIZE) if Config.MODEL_SIZE in MODEL_CYCLE else 2
            Config.MODEL_SIZE = MODEL_CYCLE[(cur_idx + 1) % len(MODEL_CYCLE)]
            print(f"📦  Switching to {Config.MODEL_SIZE} …")
            model = load_model(device)
            print(f"✅  Model switched to {Config.MODEL_SIZE}")

    cap.release()
    cv2.destroyAllWindows()


# ─────────────────────────────────────────────
# 8. ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Enhanced GPU Object Detection (YOLOv8m)")
    parser.add_argument("--cpu",   action="store_true", help="Force CPU mode")
    parser.add_argument("--model", default=None,
                        help="Override model (yolov8n/s/m/l/x)")
    args = parser.parse_args()

    if args.model:
        Config.MODEL_SIZE = args.model if args.model.endswith(".pt") else f"{args.model}.pt"

    run_detection(force_cpu=args.cpu)
