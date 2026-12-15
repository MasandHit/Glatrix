"""MediaPipe wrapper: webcam frame -> feature vector (see features.py).

Uses the MediaPipe *Tasks* API. It needs two small model files; run once:
    python -m glatrix.tracker --download
(NOTE: this file could not be tested end-to-end in the authoring environment
because model download was blocked there. Test it first on your own machine
with:  python -m glatrix.tracker --preview )
"""
from __future__ import annotations
import argparse
import urllib.request
from pathlib import Path
import numpy as np
from .features import frame_features

MODEL_DIR = Path(__file__).resolve().parent.parent / "models_mp"
HAND_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
            "hand_landmarker/float16/latest/hand_landmarker.task")
POSE_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
            "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task")
HAND_PATH = MODEL_DIR / "hand_landmarker.task"
POSE_PATH = MODEL_DIR / "pose_landmarker_lite.task"


def download_models():
    MODEL_DIR.mkdir(exist_ok=True)
    for url, path in ((HAND_URL, HAND_PATH), (POSE_URL, POSE_PATH)):
        if not path.exists():
            print(f"downloading {path.name} ...")
            urllib.request.urlretrieve(url, path)
    print("models ready in", MODEL_DIR)


def open_camera(index: int = 0):
    """Open a webcam, or exit with a clear message instead of a silent blank window."""
    import cv2
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise SystemExit(
            f"Camera {index} could not be opened. On Mac: System Settings > Privacy & "
            "Security > Camera, enable the app you launched Python from (Terminal or "
            "VS Code), then fully quit and reopen it. If an iPhone is nearby, Continuity "
            "Camera may have taken index 0; try --camera 1.")
    return cap


class Tracker:
    """Call .process(bgr_frame) -> (features or None, raw dict for drawing)."""

    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision
        if not (HAND_PATH.exists() and POSE_PATH.exists()):
            raise FileNotFoundError("Run:  python -m glatrix.tracker --download")
        self.mp = mp
        self.hands = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=mpt.BaseOptions(model_asset_path=str(HAND_PATH)),
                running_mode=vision.RunningMode.VIDEO, num_hands=2))
        self.pose = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=mpt.BaseOptions(model_asset_path=str(POSE_PATH)),
                running_mode=vision.RunningMode.VIDEO, num_poses=1))
        self._t_ms = 0

    def process(self, bgr, dt_ms: int = 33):
        import cv2
        self._t_ms += dt_ms
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        hres = self.hands.detect_for_video(img, self._t_ms)
        pres = self.pose.detect_for_video(img, self._t_ms)

        pose = None
        if pres.pose_landmarks:
            pose = np.array([[p.x, p.y, p.z] for p in pres.pose_landmarks[0]], np.float32)

        slots = [None, None]   # slot 0 / slot 1 chosen by MediaPipe's handedness label
        for lm, cat in zip(hres.hand_landmarks, hres.handedness):
            arr = np.array([[p.x, p.y, p.z] for p in lm], np.float32)
            slot = 0 if cat[0].category_name == "Left" else 1
            if slots[slot] is None:
                slots[slot] = arr
        feats = frame_features(pose, slots)
        return feats, {"pose": pose, "hands": slots}


def draw(frame, raw):
    import cv2
    h, w = frame.shape[:2]
    for slot, color in zip(raw["hands"], ((0, 255, 0), (255, 128, 0))):
        if slot is not None:
            for x, y, _ in slot:
                cv2.circle(frame, (int(x * w), int(y * h)), 3, color, -1)
    if raw["pose"] is not None:
        for i in (0, 11, 12, 13, 14, 15, 16):
            x, y, _ = raw["pose"][i]
            cv2.circle(frame, (int(x * w), int(y * h)), 5, (0, 0, 255), -1)
    return frame


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--preview", action="store_true", help="show webcam with landmarks")
    ap.add_argument("--camera", type=int, default=0, help="camera index (try 1 if the iPhone camera opens)")
    a = ap.parse_args()
    if a.download:
        download_models()
    if a.preview:
        import cv2
        cap = open_camera(a.camera)
        tr = Tracker()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            f, raw = tr.process(frame)
            cv2.putText(frame, "tracking OK" if f is not None else "no body found",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.imshow("glatrix preview (q to quit)", cv2.flip(draw(frame, raw), 1))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
