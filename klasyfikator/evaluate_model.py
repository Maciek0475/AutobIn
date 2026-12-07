import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report, confusion_matrix, ConfusionMatrixDisplay,
    accuracy_score, balanced_accuracy_score, cohen_kappa_score,
    matthews_corrcoef, precision_recall_fscore_support,
)

import numpy as np
import tensorflow as tf
from tensorflow import keras

IMG_SIZE = (224, 224)
BATCH = 64
DATA_PATH = "data"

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
    plt.close()

if __name__ == '__main__':
    evaluate_model('models/autobinv0_15-11-2026_13-37-48-best.keras')