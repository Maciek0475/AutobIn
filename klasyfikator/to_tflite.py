import numpy as np
import tensorflow as tf
from tensorflow import keras

IMG_SIZE = (224, 224)
KERAS_PATH = "autobinv0_15-11-2026_13-37-48-best.keras"
TFLITE_PATH = "autobin_v0.tflite"

keras.mixed_precision.set_global_policy("float32")


src = keras.models.load_model(KERAS_PATH, compile=False)
src.summary()

src_base = src.get_layer("MobilenetV3large")
src_dense = src.get_layer("dense")
num_classes = src_dense.units
print("wag w bazie:", len(src_base.get_weights()), "(oczekiwane 262)")
base = keras.applications.MobileNetV3Large(
    input_shape=IMG_SIZE + (3,),
    include_top=False,
    weights=None,
    include_preprocessing=True,
)
base.set_weights(src_base.get_weights())

inputs = keras.Input(shape=IMG_SIZE + (3,))
x = base(inputs, training=False)
x = keras.layers.GlobalAveragePooling2D()(x)
outputs = keras.layers.Dense(num_classes, activation="softmax")(x)
model = keras.Model(inputs, outputs)
model.layers[-1].set_weights(src_dense.get_weights())

test = np.random.rand(1, 224, 224, 3).astype("float32") * 255
diff = np.abs(src.predict(test) - model.predict(test)).max()
print("max różnica src vs nowy model:", diff)

model.export("saved_model_autobin")
converter = tf.lite.TFLiteConverter.from_saved_model("saved_model_autobin")
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()

with open(TFLITE_PATH, "wb") as f:
    f.write(tflite_model)
print("Zapisano:", TFLITE_PATH, f"{len(tflite_model)/1e6:.1f} MB")

interp = tf.lite.Interpreter(model_path=TFLITE_PATH)
interp.allocate_tensors()
inp = interp.get_input_details()[0]
out = interp.get_output_details()[0]
interp.set_tensor(inp["index"], test)
interp.invoke()
print("TFLite:", interp.get_tensor(out["index"]))
print("Keras :", model.predict(test))