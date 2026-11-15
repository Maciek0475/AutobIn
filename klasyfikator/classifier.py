from tensorflow import keras
import tensorflow as tf
from tensorflow.keras import layers
import numpy as np
from datetime import datetime
import os
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report, confusion_matrix, ConfusionMatrixDisplay,
    accuracy_score, balanced_accuracy_score, cohen_kappa_score,
    matthews_corrcoef, precision_recall_fscore_support,
)

IMG_SIZE = (224, 224)
BATCH = 32
DATA_PATH = "data"

def download_mobilenet():
    model = keras.applications.MobileNetV3Large(
        input_shape= IMG_SIZE + (3,),
        include_top = False,
        weights = "imagenet",
        include_preprocessing = True
    )

    model.trainable = False
    model.summary()
    return model

def model_preparation(base):

    # Loading data
    train_dataset = keras.utils.image_dataset_from_directory(
        f'{DATA_PATH}/train', image_size = IMG_SIZE, batch_size = BATCH,
        label_mode = 'categorical', shuffle = True, seed = 42
    )

    validation_dataset = keras.utils.image_dataset_from_directory(
        f'{DATA_PATH}/validation', image_size = IMG_SIZE, batch_size = BATCH,
        label_mode = 'categorical', shuffle = False
    )

    class_names = train_dataset.class_names
    num_classes = len(class_names)
    print(class_names)

    # faster loading
    AUTOTUNE = tf.data.AUTOTUNE
    train_dataset = train_dataset.prefetch(AUTOTUNE)
    validation_dataset = validation_dataset.prefetch(AUTOTUNE)

    #Augumentation
    augument = keras.Sequential(
        [
            layers.RandomFlip("horizontal_and_vertical"),
            layers.RandomRotation(0.1),
            layers.RandomZoom(0.15),
            layers.RandomContrast(0.15)
        ],
        name='augument'
    )

    # model
    inputs = keras.Input(shape=IMG_SIZE + (3,))
    x = augument(inputs)
    x = base(x, training = False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    model = keras.Model(inputs, outputs)

    # class weights
    labels = np.concatenate([np.argmax(y, axis=1) for _, y in train_dataset])
    counts = np.bincount(labels)
    class_weight = {i: len(labels) / (num_classes * c) for i, c in enumerate(counts)}

    #callbacks
    checkpoint_path_best = datetime.now().strftime("autobinv0_%d-%m-%Y_%H-%M-%S-best.keras")
    checkpoint_path_last = datetime.now().strftime("autobinv0_%d-%m-%Y_%H-%M-%S-last.keras")

    checkpoint_best = tf.keras.callbacks.ModelCheckpoint(
        filepath=checkpoint_path_best,
        save_best_only=True,
        monitor="val_loss"
    )

    checkpoint_last = tf.keras.callbacks.ModelCheckpoint(
        filepath=checkpoint_path_last,
        save_best_only=False,
        save_freq='epoch'
    )

    reducelr = tf.keras.callbacks.ReduceLROnPlateau(
        factor=0.3,
        patience=2,
        min_lr=1e-7
    )

    early_stopping = tf.keras.callbacks.EarlyStopping(
        patience=6,
        restore_best_weights=True,
        monitor='val_loss'
    )

    log_filename = datetime.now().strftime("training_log_%d-%m-%Y_%H-%M-%S.csv")
    log_path = os.path.join("logs", log_filename)

    os.makedirs("logs", exist_ok=True)
    csv_logger =  tf.keras.callbacks.CSVLogger(log_path, append=True)
    callbacks_list = [checkpoint_best, checkpoint_last, reducelr, early_stopping, csv_logger]
    # HEAD TRAIN
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss = keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
        metrics=["accuracy"]
    )

    history = model.fit(
        train_dataset,
        validation_data=validation_dataset,
        class_weight=class_weight,
        epochs=15,
        callbacks=callbacks_list
    )

    # FINE-TUNING
    base.trainable = True
    for layer in base.layers[:-40]:
        layer.trainable = False

    for layer in base.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=keras.optimizers.Adam(1e-5),
        loss = keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
        metrics=["accuracy"]
    )

    initial = len(history.history["loss"])
    model.fit(
        train_dataset,
        validation_data=validation_dataset,
        epochs=initial + 30,
        initial_epoch = initial,
        class_weight=class_weight,
        callbacks=callbacks_list
    )

def evaluate_model(model_path):

    model = keras.models.load_model(model_path)

    test_dataset = keras.utils.image_dataset_from_directory(
        f'{DATA_PATH}/test', image_size = IMG_SIZE, batch_size = BATCH,
        label_mode = 'categorical', shuffle = False
    )

    class_names = test_dataset.class_names
    test_dataset = test_dataset.prefetch(tf.data.AUTOTUNE)

    loss, _ = model.evaluate(test_dataset, verbose = 0)

    y_true = np.concatenate([np.argmax(y, axis=1) for _, y in test_dataset])
    y_prob = model.predict(test_dataset, verbose=0)
    y_pred = np.argmax(y_prob, axis=1)

    print(f"Loss:               {loss:.4f}")
    print(f"Accuracy:           {accuracy_score(y_true, y_pred):.4f}")
    print(f"Balanced accuracy:  {balanced_accuracy_score(y_true, y_pred):.4f}")
    print(f"Cohen's kappa:      {cohen_kappa_score(y_true, y_pred):.4f}")
    print(f"MCC:                {matthews_corrcoef(y_true, y_pred):.4f}")

    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(
            y_true, y_pred, average=avg, zero_division=0
        )
        print(f"{avg:>8} -> precision {p:.4f} | recall {r:.4f} | F1 {f:.4f}")

    print("\n", classification_report(y_true, y_pred, target_names=class_names, digits=4, zero_division=0))

    cm = confusion_matrix(y_true, y_pred)
    print("Confusion matrix:\n", cm)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(
        ax=axes[0], cmap="Blues", colorbar=False
    )
    axes[0].set_title("Liczby")
    ConfusionMatrixDisplay(
        confusion_matrix(y_true, y_pred, normalize="true"),
        display_labels=class_names).plot(
        ax=axes[1], cmap="Blues", colorbar=False, values_format=".2f"
    )
    axes[1].set_title("Znormalizowana (po wierszach = recall)")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    plt.show()

def main():
    model = download_mobilenet()
    model_preparation(model)


if __name__ == "__main__":
    main()