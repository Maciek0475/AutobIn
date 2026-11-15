import numpy as np
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt

IMAGE_PATH = "data/test/paper/paper (117).jpg"
MODEL_PATH = "models/autobinv0_15-11-2026_13-37-48-best.keras"
CLASS_NAMES = ["glass", "paper", "plastic"]
IMG_SIZE = (224, 224)

model = keras.models.load_model(MODEL_PATH)

img = keras.utils.load_img(IMAGE_PATH, target_size=IMG_SIZE)
x = np.expand_dims(keras.utils.img_to_array(img), axis=0)

probs = model.predict(x, verbose=0)[0]
best = int(np.argmax(probs))

for name, p in zip(CLASS_NAMES, probs):
    print(f"{name:8s} {p * 100:6.2f}%")
print(f"\nPredykcja: {CLASS_NAMES[best]} ({probs[best] * 100:.2f}%)")

# plt.imshow(img)
# plt.title(f"{CLASS_NAMES[best]} ({probs[best] * 100:.1f}%)")
# plt.axis("off")
# plt.show()