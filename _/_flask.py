from __future__ import annotations
import os
import cv2
import time
import queue
import threading
import itertools
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict

import torch
from flask import Flask, Response, render_template_string, request
from ultralytics import YOLO

# =============================
# ==== Configuration ==========
# =============================
MODEL_PATH = r"C:\\Users\\Nico Marvels\\belajar\\data windu\\frame - Original\\yolo_dataset\\runs\\detect\\my_yolo_training\\weights\\best.pt"
VIDEO_SOURCES = [
    # Replace these with your 4 sources (file paths, RTSP/HTTP URLs, or camera indices like 0)
    r"C:\\Users\\Nico Marvels\\belajar\\data windu\\video2\\video1.mp4",
    r"C:\\Users\\Nico Marvels\\belajar\\data windu\\video2\\video2.mp4",
    r"C:\\Users\\Nico Marvels\\belajar\\data windu\\video2\\video3.mp4",
    r"C:\\Users\\Nico Marvels\\belajar\\data windu\\video2\\video4.mp4",
]

SAVE_VIOLATION_FRAMES_DIR = r"C:\\Users\\Nico Marvels\\belajar\\data windu\\video2\\pelanggaran_frames"
os.makedirs(SAVE_VIOLATION_FRAMES_DIR, exist_ok=True)

# Class labels as provided
CLASS_NAMES = [
    "car", "driver_buckled", "driver_unbuckled", "driver_unknown", "kaca",
    "motor_1_helmet", "motor_1_nohelmet", "motor_2_helmet", "motor_2_nohelmet",
    "motor_more_2", "passanger_buckled", "passanger_unbuckled",
    "passanger_unknown", "plat_nomor"
]

VIOLATION_MOTOR = {"motor_1_nohelmet", "motor_2_nohelmet", "motor_more_2"}
VIOLATION_CAR = {"driver_unbuckled", "passanger_unbuckled"}
VIOLATION_LABELS = VIOLATION_MOTOR | VIOLATION_CAR

# Output frame size for display
DISPLAY_SIZE = (1024, 800)  # (width, height)

# =============================
# ==== Device & Model =========
# =============================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", DEVICE)
if DEVICE == "cuda":
    try:
        print("GPU:", torch.cuda.get_device_name(0))
        print(
            "GPU Mem:", round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2), "GB"
        )
    except Exception:
        pass

print("Loading YOLO model ...")
MODEL = YOLO(MODEL_PATH)
MODEL.to(DEVICE)
print("Model loaded.")

# =============================
# ==== Utility ================
# =============================
@dataclass
class Counts:
    cars: int = 0
    motors: int = 0
    car_viol: int = 0
    motor_viol: int = 0


def annotate_and_count(frame, results, video_name: str, frame_idx: int) -> Tuple[any, Counts]:
    annotated = frame.copy()
    cnt = Counts()

    # Ultralytics results can be a list; iterate robustly
    for r in results:
        boxes = getattr(r, 'boxes', None)
        if boxes is None:
            continue
        for box in boxes:
            cls_id = int(box.cls[0]) if hasattr(box, 'cls') else 0
            conf = float(box.conf[0]) if hasattr(box, 'conf') else 0.0
            label = CLASS_NAMES[cls_id] if 0 <= cls_id < len(CLASS_NAMES) else str(cls_id)

            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            is_violation = label in VIOLATION_LABELS
            color = (0, 0, 255) if is_violation else (0, 255, 0)

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                annotated, f"{label} {conf:.2f}", (x1, max(y1 - 8, 20)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
            )

            # Counts
            if label == "car":
                cnt.cars += 1
            elif label.startswith("motor_"):
                cnt.motors += 1

            if label in VIOLATION_CAR:
                cnt.car_viol += 1
            if label in VIOLATION_MOTOR:
                cnt.motor_viol += 1

            # Save frame if violation
            if is_violation:
                fname = f"{os.path.splitext(os.path.basename(video_name))[0]}_frame{frame_idx}.jpg"
                cv2.imwrite(os.path.join(SAVE_VIOLATION_FRAMES_DIR, fname), annotated)

    # Overlay counters (big, readable)
    cv2.putText(
        annotated, f"Mobil: {cnt.cars} | Pelanggaran: {cnt.car_viol}",
        (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (255, 255, 255), 6
    )
    cv2.putText(
        annotated, f"Motor: {cnt.motors} | Pelanggaran: {cnt.motor_viol}",
        (10, 140), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (255, 255, 255), 6
    )

    # Resize for dashboard
    annotated = cv2.resize(annotated, DISPLAY_SIZE)
    return annotated, cnt


# =============================
# ==== Video Worker ===========
# =============================
class StreamWorker:
    def __init__(self, source: any, name: str):
        self.source = source
        self.name = name
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            print(f"[WARN] Cannot open source: {source}")
        self.q: "queue.Queue[bytes]" = queue.Queue(maxsize=2)
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.fps = max(1.0, self.cap.get(cv2.CAP_PROP_FPS) or 25.0)
        self.frame_idx = 0

    def start(self):
        self.thread.start()

    def _run(self):
        while not self.stop_event.is_set():
            ok, frame = self.cap.read()
            if not ok:
                # Try to reconnect/reopen for files/streams
                self.cap.release()
                time.sleep(0.5)
                self.cap = cv2.VideoCapture(self.source)
                continue

            # YOLO inference
            try:
                results = MODEL.predict(frame, conf=0.5, verbose=False, device=DEVICE)
            except Exception as e:
                print(f"[ERROR] Inference failed on {self.name}: {e}")
                continue

            annotated, _ = annotate_and_count(frame, results, str(self.source), self.frame_idx)
            self.frame_idx += 1

            # Encode JPEG for MJPEG streaming
            ok, jpg = cv2.imencode('.jpg', annotated)
            if not ok:
                continue
            buf = jpg.tobytes()

            # Drop oldest if queue full to keep it real-time
            if self.q.full():
                try:
                    self.q.get_nowait()
                except queue.Empty:
                    pass
            self.q.put(buf)

            # Pace roughly to source fps
            time.sleep(max(0, (1.0 / self.fps) * 0.9))

        self.cap.release()

    def get_frame(self) -> Optional[bytes]:
        try:
            return self.q.get(timeout=2.0)
        except queue.Empty:
            return None

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=2)
        if self.cap and self.cap.isOpened():
            self.cap.release()


# Create 4 workers
workers: List[StreamWorker] = []
for i, src in enumerate(VIDEO_SOURCES):
    workers.append(StreamWorker(src, f"stream{i+1}"))

# Start them
for w in workers:
    w.start()

# =============================
# ==== Flask App ==============
# =============================
app = Flask(__name__)

INDEX_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Dashboard - 4 Video Streams</title>
  <style>
    body { margin:0; background:#0b0b0b; color:#eaeaea; font-family: system-ui, -apple-system, Segoe UI, Roboto, Ubuntu, Cantarell, 'Helvetica Neue', Arial; }
    header { padding:16px 24px; font-weight:700; font-size:20px; background:#111; border-bottom:1px solid #222; }
    .grid { display:grid; grid-template-columns: repeat(2, 1fr); gap:8px; padding:8px; }
    .card { background:#111; border:1px solid #222; border-radius:12px; overflow:hidden; }
    .card h3 { margin:0; padding:10px 12px; font-size:14px; border-bottom:1px solid #222; background:#0f0f0f; }
    .frame { width:100%; aspect-ratio: 1280/1000; background:#000; display:block; }
    footer { text-align:center; padding:12px; font-size:12px; color:#999; }
    @media (max-width: 900px) { .grid { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
  <header>🚦 Pelanggaran Lalu Lintas — Dashboard 4 Kamera</header>
  <div class="grid">
    <div class="card">
      <h3>Stream 1</h3>
      <img class="frame" src="{{ url_for('video_feed', idx=0) }}" alt="stream 1" />
    </div>
    <div class="card">
      <h3>Stream 2</h3>
      <img class="frame" src="{{ url_for('video_feed', idx=1) }}" alt="stream 2" />
    </div>
    <div class="card">
      <h3>Stream 3</h3>
      <img class="frame" src="{{ url_for('video_feed', idx=2) }}" alt="stream 3" />
    </div>
    <div class="card">
      <h3>Stream 4</h3>
      <img class="frame" src="{{ url_for('video_feed', idx=3) }}" alt="stream 4" />
    </div>
  </div>
  <footer>Model: {{ model_name }} | Device: {{ device }} | Refreshing via MJPEG</footer>
</body>
</html>
"""

@app.route("/")
def index():
    model_name = os.path.basename(MODEL_PATH)
    return render_template_string(INDEX_HTML, model_name=model_name, device=DEVICE)


def mjpeg_generator(worker: StreamWorker):
    boundary = b"--frame"
    while True:
        frame = worker.get_frame()
        if frame is None:
            # keep connection open with a tiny blank frame if needed
            time.sleep(0.05)
            continue
        yield b"--frame\r\n" b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"


@app.route("/stream/<int:idx>")
def video_feed(idx: int):
    if idx < 0 or idx >= len(workers):
        return "Invalid stream index", 404
    return Response(mjpeg_generator(workers[idx]), mimetype="multipart/x-mixed-replace; boundary=frame")


# For <img src=...>, a friendlier alias
@app.route("/video_feed")
def video_feed_alias():
    idx = int(request.args.get("idx", 0))
    return video_feed(idx)


# Graceful shutdown
def _shutdown():
    for w in workers:
        try:
            w.stop()
        except Exception:
            pass


if __name__ == "__main__":
    try:
        app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
    finally:
        _shutdown()
