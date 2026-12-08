from fastapi import FastAPI, File, UploadFile, HTTPException
from ai_edge_litert.interpreter import Interpreter
import threading
import io
import numpy as np
from PIL import Image

MODEL_PATH = "autobin_v0.tflite"


app = FastAPI()
interpreter = Interpreter(model_path=MODEL_PATH, num_threads=4)
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()[0]
output_details = interpreter.get_output_details()[0]
_, HEIGHT, WIDTH, _ = input_details["shape"]
lock = threading.Lock()


def classify_image(data: bytes) -> tuple[int, float]:
    img = Image.open(io.BytesIO(data)).convert("RGB").resize((WIDTH, HEIGHT), Image.BILINEAR)
    x = np.asarray(img, dtype=np.float32)[None]

    with lock:
        interpreter.set_tensor(input_details["index"], x)
        interpreter.invoke()
        probs = interpreter.get_tensor(output_details["index"])[0]

    label = int(probs.argmax())
    return label, float(probs[label])


@app.post("/classify")
async def classify(file: UploadFile = File(...)):

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="This is not a image")

    data = file.file.read()
    try:
        label, confidence = classify_image(data)
    except Exception:
        raise HTTPException(status_code=400, detail="Something wrong")
    return {"class": label, "confidence": confidence}



if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)