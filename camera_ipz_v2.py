import os
import threading
import time
from typing import List, Tuple

import cv2
import numpy as np
import requests

# TODO: dokumentacja na bookstack z formatem wysylanych danych i parametrami, wrzucenie do dockera

# Zrodlo obrazu i komunikacja ze sterownikiem
CAMERA_MODE = os.getenv("CAMERA_MODE", "webcam")  # webcam | video | stream | picamera2
CAMERA_SOURCE = os.getenv("CAMERA_SOURCE", "0")   # 0, sciezka do .mp4 lub URL strumienia
CONTROLLER_URL = os.getenv("CONTROLLER_URL", "http://localhost:8002/frames")
SHOW_PREVIEW = os.getenv("SHOW_PREVIEW", "1") == "1"

# Parametry wyjsciowe zdjec i serii (burst)
OUTPUT_SIZE = int(os.getenv("OUTPUT_SIZE", "224"))        # 224 -> 224x224 px (0 = oryginalny rozmiar)
JPEG_QUALITY = int(os.getenv("JPEG_QUALITY", "85"))
BURST_COUNT = max(1, int(os.getenv("BURST_COUNT", "1")))  # ile zdjec wyslac po jednym wykryciu
BURST_INTERVAL = float(os.getenv("BURST_INTERVAL", "0.15"))

# Strefa detekcji (ROI) jako ulamek kadru (0.0 - 1.0)
ROI_X = float(os.getenv("ROI_X", "0.20"))
ROI_Y = float(os.getenv("ROI_Y", "0.20"))
ROI_W = float(os.getenv("ROI_W", "0.60"))
ROI_H = float(os.getenv("ROI_H", "0.60"))

# Parametry detekcji ruchu i cykli
PIXEL_DIFF_THRESHOLD = int(os.getenv("PIXEL_DIFF_THRESHOLD", "28"))
CHANGE_THRESHOLD_PCT = float(os.getenv("CHANGE_THRESHOLD_PCT", "4.0"))
TRIGGER_FRAMES = int(os.getenv("TRIGGER_FRAMES", "3"))
SETTLE_DELAY = float(os.getenv("SETTLE_DELAY", "0.6"))
COOLDOWN_SEC = float(os.getenv("COOLDOWN_SEC", "1.5"))


class CameraStream:
    def __init__(self, mode: str, source: str):
        self.mode = mode
        self.source = source
        self.cap = None
        self.picam2 = None

        if mode == "picamera2":
            from picamera2 import Picamera2  # type: ignore

            self.picam2 = Picamera2()
            # Format RGB888 w picamera2 zwraca tablice w kolejnosci BGR (gotowa dla OpenCV)
            config = self.picam2.create_video_configuration(
                main={"size": (1296, 972), "format": "RGB888"}
            )
            self.picam2.configure(config)
            self.picam2.start()

        elif mode in ("webcam", "video", "stream"):
            src = int(source) if mode == "webcam" and source.isdigit() else source
            self.cap = cv2.VideoCapture(src)
            if not self.cap.isOpened():
                raise RuntimeError(f"Nie mozna otworzyc zrodla ({mode}): {source}")

            if mode == "webcam":
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        else:
            raise ValueError(f"Nieznany CAMERA_MODE: {mode}")

    def read(self):
        if self.mode == "picamera2":
            try:
                frame = self.picam2.capture_array()
                return True, frame
            except Exception:
                return False, None

        ret, frame = self.cap.read()
        if not ret and self.mode == "video":
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            return False, None
        return ret, frame

    def release(self):
        if self.picam2 is not None:
            self.picam2.stop()
        elif self.cap is not None:
            self.cap.release()


def get_roi_coords(frame: np.ndarray) -> Tuple[int, int, int, int]:
    h, w = frame.shape[:2]
    x1 = max(0, min(w - 1, int(w * ROI_X)))
    y1 = max(0, min(h - 1, int(h * ROI_Y)))
    x2 = max(x1 + 1, min(w, int(w * (ROI_X + ROI_W))))
    y2 = max(y1 + 1, min(h, int(h * (ROI_Y + ROI_H))))
    return x1, y1, x2, y2


def preprocess_roi(frame: np.ndarray, coords: Tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = coords
    roi = frame[y1:y2, x1:x2]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray, (21, 21), 0)


def encode_frame_jpeg(frame: np.ndarray) -> bytes:
    img = frame
    if OUTPUT_SIZE > 0:
        img = cv2.resize(frame, (OUTPUT_SIZE, OUTPUT_SIZE), interpolation=cv2.INTER_AREA)

    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
    if not ok:
        raise RuntimeError("Nie udalo sie zakodowac klatki do JPEG")
    return buf.tobytes()


def send_frames_to_controller(frames_jpg: List[bytes], change_pct: float):
    if not CONTROLLER_URL or not frames_jpg:
        return

    frames_copy = list(frames_jpg)  # niezalezna kopia dla watku w tle

    def _send():
        files = [
            ("images", (f"frame_{idx}.jpg", jpg_bytes, "image/jpeg"))
            for idx, jpg_bytes in enumerate(frames_copy)
        ]
        data = {
            "event": "object_detected",
            "count": str(len(frames_copy)),
            "change_pct": str(round(change_pct, 2)),
            "timestamp": str(time.time()),
        }
        try:
            resp = requests.post(CONTROLLER_URL, files=files, data=data, timeout=5)
            print(
                f"[CAMERA -> STEROWNIK] Wyslano {len(frames_copy)} zdj. (status {resp.status_code})",
                flush=True,
            )
        except requests.exceptions.RequestException:
            print(
                f"[CAMERA] Wykryto obiekt, przygotowano {len(frames_copy)} zdj. "
                f"(brak odpowiedzi pod {CONTROLLER_URL})",
                flush=True,
            )

    threading.Thread(target=_send, daemon=True).start()


def main():
    stream = CameraStream(CAMERA_MODE, CAMERA_SOURCE)

    print(
        f"[CAMERA] Start | tryb={CAMERA_MODE} | zrodlo={CAMERA_SOURCE} | "
        f"seria={BURST_COUNT}x{OUTPUT_SIZE}px | podglad={SHOW_PREVIEW}",
        flush=True,
    )
    print(f"[CAMERA] Adres docelowy sterownika: {CONTROLLER_URL}", flush=True)

    baseline = None
    roi_coords = None
    for _ in range(20):
        ret, frame = stream.read()
        if ret and frame is not None:
            roi_coords = get_roi_coords(frame)
            baseline = preprocess_roi(frame, roi_coords).astype("float32")
        time.sleep(0.04)

    if baseline is None:
        stream.release()
        raise RuntimeError("Kamera nie zwraca obrazu")

    state = "IDLE"  # IDLE -> SETTLING -> CAPTURING -> COOLDOWN
    state_until = 0.0
    next_capture_at = 0.0
    motion_streak = 0
    captured_frames: List[bytes] = []

    try:
        while True:
            ret, frame = stream.read()
            if not ret or frame is None:
                if CAMERA_MODE == "video":
                    baseline = None
                    state = "IDLE"
                    motion_streak = 0
                    captured_frames.clear()
                else:
                    time.sleep(0.2)
                continue

            if roi_coords is None:
                roi_coords = get_roi_coords(frame)
            gray_roi = preprocess_roi(frame, roi_coords)

            if baseline is None:
                baseline = gray_roi.astype("float32")
                continue

            diff = cv2.absdiff(cv2.convertScaleAbs(baseline), gray_roi)
            _, thresh = cv2.threshold(diff, PIXEL_DIFF_THRESHOLD, 255, cv2.THRESH_BINARY)
            change_pct = (np.count_nonzero(thresh) / thresh.size) * 100.0
            now = time.time()

            if state == "IDLE":
                if change_pct >= CHANGE_THRESHOLD_PCT:
                    motion_streak += 1
                    if motion_streak >= TRIGGER_FRAMES:
                        state = "SETTLING"
                        state_until = now + SETTLE_DELAY
                        print(f"[CAMERA] Ruch w strefie ({change_pct:.1f}%) - stabilizacja...", flush=True)
                else:
                    motion_streak = 0
                    if change_pct < CHANGE_THRESHOLD_PCT * 0.5:
                        cv2.accumulateWeighted(gray_roi, baseline, 0.02)

            elif state == "SETTLING":
                if now >= state_until:
                    captured_frames = [encode_frame_jpeg(frame)]
                    if len(captured_frames) >= BURST_COUNT:
                        send_frames_to_controller(captured_frames, change_pct)
                        captured_frames = []
                        state = "COOLDOWN"
                        state_until = now + COOLDOWN_SEC
                        motion_streak = 0
                    else:
                        state = "CAPTURING"
                        next_capture_at = now + BURST_INTERVAL

            elif state == "CAPTURING":
                if now >= next_capture_at:
                    captured_frames.append(encode_frame_jpeg(frame))
                    if len(captured_frames) >= BURST_COUNT:
                        send_frames_to_controller(captured_frames, change_pct)
                        captured_frames = []
                        state = "COOLDOWN"
                        state_until = now + COOLDOWN_SEC
                        motion_streak = 0
                    else:
                        next_capture_at = now + BURST_INTERVAL

            elif state == "COOLDOWN":
                if now >= state_until:
                    baseline = gray_roi.astype("float32")
                    state = "IDLE"
                    print("[CAMERA] Powrot do obserwacji strefy.", flush=True)

            if SHOW_PREVIEW:
                preview = frame.copy()
                x1, y1, x2, y2 = roi_coords
                box_color = (0, 220, 0) if state == "IDLE" else (0, 140, 255)
                cv2.rectangle(preview, (x1, y1), (x2, y2), box_color, 2)

                status_label = state
                if state == "CAPTURING":
                    status_label = f"CAPTURING ({len(captured_frames)}/{BURST_COUNT})"

                cv2.putText(
                    preview,
                    f"{status_label} | Strefa: {change_pct:.1f}% (prog {CHANGE_THRESHOLD_PCT}%)",
                    (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    box_color,
                    2,
                )
                cv2.imshow("AutoBin Camera (q = wyjscie, r = reset tla)", preview)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("r"):
                    baseline = gray_roi.astype("float32")
                    state = "IDLE"
                    motion_streak = 0
                    captured_frames.clear()
            else:
                time.sleep(0.05)

    except KeyboardInterrupt:
        print("\n[CAMERA] Zatrzymano recznie.", flush=True)
    finally:
        stream.release()
        if SHOW_PREVIEW:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()