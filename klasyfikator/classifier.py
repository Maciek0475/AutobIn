from tensorflow import keras

def download_mobilenet():
    model = keras.applications.MobileNetV3Large(
        input_shape=(244, 244, 3),
        include_top = False,
        weights = "imagenet",
        pooling = "avg"
    )

    model.trainable = False
    model.summary()

def main():
    download_mobilenet()


if __name__ == "__main__":
    main()