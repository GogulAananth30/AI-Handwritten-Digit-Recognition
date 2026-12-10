"""Evaluate a saved MNIST CNN and write metrics and visualizations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.models import load_model

from src.cnn_model import NUMBER_OF_CLASSES
from src.mnist_data import load_mnist, preprocess_images
from src.train_model import HISTORY_PATH, MODEL_PATH

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports"


def plot_training_history(history: dict[str, list[float]]) -> None:
    """Save separate accuracy and loss plots for training and validation."""
    required_metrics = ("accuracy", "val_accuracy", "loss", "val_loss")
    missing_metrics = [metric for metric in required_metrics if not history.get(metric)]
    if missing_metrics:
        raise ValueError(f"Training history is missing metrics: {missing_metrics}.")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history["accuracy"]) + 1)
    plots = (
        ("accuracy", "Accuracy", "accuracy", "val_accuracy"),
        ("loss", "Loss", "loss", "val_loss"),
    )

    for filename, title, train_metric, validation_metric in plots:
        figure, axis = plt.subplots(figsize=(8, 5))
        axis.plot(epochs, history[train_metric], marker="o", label="Training")
        axis.plot(
            epochs,
            history[validation_metric],
            marker="o",
            label="Validation",
        )
        axis.set_title(f"MNIST {title}")
        axis.set_xlabel("Epoch")
        axis.set_ylabel(title)
        axis.grid(True, alpha=0.3)
        axis.legend()
        figure.tight_layout()
        figure.savefig(REPORTS_DIR / f"{filename}.png", dpi=150)
        plt.close(figure)


def save_confusion_matrix(matrix: np.ndarray) -> None:
    """Save an annotated confusion matrix image."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(8, 7))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis)
    digits = np.arange(NUMBER_OF_CLASSES)
    axis.set(
        xticks=digits,
        yticks=digits,
        xticklabels=digits,
        yticklabels=digits,
        xlabel="Predicted label",
        ylabel="True label",
        title="MNIST Confusion Matrix",
    )
    threshold = matrix.max() / 2
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(
                column,
                row,
                f"{matrix[row, column]}",
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
            )
    figure.tight_layout()
    figure.savefig(REPORTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close(figure)


def evaluate_saved_model() -> dict[str, Any]:
    """Evaluate the saved model on MNIST's held-out test set."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Trained model not found at {MODEL_PATH}. Run src.train_model first."
        )
    if not HISTORY_PATH.is_file():
        raise FileNotFoundError(
            f"Training history not found at {HISTORY_PATH}. Run src.train_model first."
        )

    with HISTORY_PATH.open(encoding="utf-8") as history_file:
        saved_history = json.load(history_file)

    (_, _), (x_test, y_test) = load_mnist()
    x_test = preprocess_images(x_test)
    model = load_model(MODEL_PATH)
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    probabilities = model.predict(x_test, verbose=0)
    predictions = np.argmax(probabilities, axis=1)
    digit_names = [str(digit) for digit in range(NUMBER_OF_CLASSES)]
    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=np.arange(NUMBER_OF_CLASSES),
    )
    report = classification_report(
        y_test,
        predictions,
        labels=np.arange(NUMBER_OF_CLASSES),
        target_names=digit_names,
        zero_division=0,
    )

    plot_training_history(saved_history["history"])
    save_confusion_matrix(matrix)
    report_path = REPORTS_DIR / "classification_report.txt"
    with report_path.open("w", encoding="utf-8") as report_file:
        report_file.write(f"Test loss: {test_loss:.6f}\n")
        report_file.write(f"Test accuracy: {test_accuracy:.6f}\n\n")
        report_file.write(report)

    print(f"Test loss: {test_loss:.6f}")
    print(f"Test accuracy: {test_accuracy:.6f}")
    print("Confusion matrix:")
    print(matrix)
    print("Classification report:")
    print(report)
    print(f"Evaluation plots and report saved under: {REPORTS_DIR}")

    return {
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "confusion_matrix": matrix,
        "classification_report": report,
        "training_duration_seconds": float(saved_history["duration_seconds"]),
        "epochs_completed": int(saved_history["epochs_completed"]),
    }


def main() -> None:
    evaluate_saved_model()


if __name__ == "__main__":
    main()
