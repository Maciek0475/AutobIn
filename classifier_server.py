import io
import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from PIL import Image

MODEL_PATH = os.getenv(
    "MODEL_PATH",
    "klasyfikator/autobinv0_15-11-2026_13-37-48-best.keras",
)
SERVER_IP = os.getenv("SERVER_TAILSCALE_IP", "100.x.y.z")
SERVO_URL = os.getenv("SERVO_URL", "http://servo:8002")

CLASS_NAMES = ["glass", "paper", "plastic"]
IMG_SIZE = (224, 224)

print(f"[CLASSIFIER] Ladowanie modelu: {MODEL_PATH}...", flush=True)
model = tf.keras.models.load_model(MODEL_PATH, compile=False)
print("[CLASSIFIER] Model zaladowany i gotowy do pracy.", flush=True)


def predict_image(image_bytes: bytes) -> dict:
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize(IMG_SIZE)
    x = np.expand_dims(tf.keras.utils.img_to_array(img), axis=0)

    probs = model.predict(x, verbose=0)[0]
    best_idx = int(np.argmax(probs))

    return {
        "prediction": CLASS_NAMES[best_idx],
        "confidence": round(float(probs[best_idx]), 4),
        "probabilities": {
            name: round(float(p), 4) for name, p in zip(CLASS_NAMES, probs)
        },
    }


class ClassifierHandler(BaseHTTPRequestHandler):
    def _send_json(self, status_code: int, payload: dict):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send_json(
            200,
            {
                "status": "ready",
                "model": MODEL_PATH,
                "classes": CLASS_NAMES,
                "servo_url": SERVO_URL,
                "server_tailscale_ip": SERVER_IP,
            },
        )

    def do_POST(self):
        if self.path != "/predict":
            self._send_json(404, {"error": "Uzyj endpointu POST /predict"})
            return

        content_length = int(self.headers.get("Content-Length", 0))
        if content_length == 0:
            self._send_json(400, {"error": "Brak danych zdjecia w zapytaniu"})
            return

        image_bytes = self.rfile.read(content_length)
        try:
            result = predict_image(image_bytes)
            self._send_json(200, result)
        except Exception as e:
            self._send_json(400, {"error": f"Blad przetwarzania obrazu: {e}"})


if __name__ == "__main__":
    print("[CLASSIFIER] Nasluchuje na porcie 8001...", flush=True)
    HTTPServer(("0.0.0.0", 8001), ClassifierHandler).serve_forever()