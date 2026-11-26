"""Train and evaluate a facial-expression CNN."""
import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import (
    DATA_DIR, DEFAULT_MODEL_PATH, CLASS_NAMES_PATH, MODEL_DIR, REPORT_DIR,
    IMAGE_SIZE, BATCH_SIZE, DEFAULT_EPOCHS, SEED
)
from .data import build_datasets
from .model import build_model

def train(data_dir=DATA_DIR, epochs=DEFAULT_EPOCHS, batch_size=BATCH_SIZE,
          model_path=DEFAULT_MODEL_PATH):
    tf.keras.utils.set_random_seed(SEED)
    datasets, class_names, counts = build_datasets(data_dir, IMAGE_SIZE, batch_size, SEED)
    model = build_model(len(class_names), IMAGE_SIZE)
    model.summary()

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    CLASS_NAMES_PATH.parent.mkdir(parents=True, exist_ok=True)

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(model_path), monitor="val_loss",
            save_best_only=True, mode="min", verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=6, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1
        ),
    ]

    history = model.fit(
        datasets["train"],
        validation_data=datasets["val"],
        epochs=epochs,
        callbacks=callbacks,
    )

    # Evaluate the best weights retained by EarlyStopping.
    test_loss, test_accuracy = model.evaluate(datasets["test"], verbose=1)
    y_true = np.concatenate([labels.numpy() for _, labels in datasets["test"]])
    probabilities = model.predict(datasets["test"], verbose=1)
    y_pred = probabilities.argmax(axis=1)

    report = classification_report(
        y_true, y_pred, labels=list(range(len(class_names))),
        target_names=class_names, output_dict=True, zero_division=0
    )
    matrix = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))

    metrics = {
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "class_names": class_names,
        "image_counts": counts,
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "epochs_requested": int(epochs),
        "epochs_completed": len(history.history.get("loss", [])),
    }
    (REPORT_DIR / "evaluation_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    CLASS_NAMES_PATH.write_text(json.dumps(class_names, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(max(7, len(class_names)), max(6, len(class_names) * 0.8)))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set(
        title="Facial Expression Recognition — Test Confusion Matrix",
        xlabel="Predicted label", ylabel="True label",
        xticks=range(len(class_names)), yticks=range(len(class_names))
    )
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            ax.text(col, row, str(matrix[row, col]), ha="center", va="center")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    print(f"Test accuracy: {test_accuracy:.4f}")
    print(f"Saved model: {model_path}")
    print(f"Saved metrics: {REPORT_DIR / 'evaluation_metrics.json'}")
    return model, metrics

def main():
    parser = argparse.ArgumentParser(description="Train facial-expression classifier.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive.")
    train(args.data_dir, args.epochs, args.batch_size, args.model_path)

if __name__ == "__main__":
    main()
