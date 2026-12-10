"""Train the MNIST CNN and save the best model and training history."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.models import Model

from src.cnn_model import create_cnn_model
from src.mnist_data import load_mnist, preprocess_images

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "mnist_cnn.keras"
HISTORY_PATH = PROJECT_ROOT / "models" / "training_history.json"
MAX_EPOCHS = 10
BATCH_SIZE = 128
VALIDATION_SPLIT = 0.1
EARLY_STOPPING_PATIENCE = 2


@dataclass
class TrainingResult:
    """Model and metrics captured during a training run."""

    model: Model
    history: dict[str, list[float]]
    duration_seconds: float
    epochs_completed: int


def train_mnist_model(
    epochs: int = MAX_EPOCHS,
    batch_size: int = BATCH_SIZE,
    validation_split: float = VALIDATION_SPLIT,
    patience: int = EARLY_STOPPING_PATIENCE,
) -> TrainingResult:
    """Train the CNN on normalized MNIST data using the CPU."""
    if epochs <= 0:
        raise ValueError("epochs must be greater than zero.")
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero.")
    if not 0 < validation_split < 1:
        raise ValueError("validation_split must be between zero and one.")
    if patience < 0:
        raise ValueError("patience cannot be negative.")

    (x_train, y_train), _ = load_mnist()
    x_train = preprocess_images(x_train)
    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=patience,
        restore_best_weights=True,
    )

    start_time = time.perf_counter()
    with tf.device("/CPU:0"):
        model = create_cnn_model()
        model.summary()
        fit_history = model.fit(
            x_train,
            y_train,
            batch_size=batch_size,
            epochs=epochs,
            validation_split=validation_split,
            callbacks=[early_stopping],
            verbose=2,
        )
    duration_seconds = time.perf_counter() - start_time

    history = {
        metric: [float(value) for value in values]
        for metric, values in fit_history.history.items()
    }
    return TrainingResult(
        model=model,
        history=history,
        duration_seconds=duration_seconds,
        epochs_completed=len(fit_history.epoch),
    )


def save_training_result(result: TrainingResult) -> None:
    """Save the trained model and its history for later evaluation."""
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    result.model.save(MODEL_PATH)
    history_data = {
        "epochs_completed": result.epochs_completed,
        "duration_seconds": result.duration_seconds,
        "history": result.history,
    }
    with HISTORY_PATH.open("w", encoding="utf-8") as history_file:
        json.dump(history_data, history_file, indent=2)


def main() -> None:
    result = train_mnist_model()
    save_training_result(result)

    best_epoch = int(np.argmin(result.history["val_loss"]))
    print(f"Training completed in {result.duration_seconds:.2f} seconds.")
    print(f"Epochs completed: {result.epochs_completed}")
    print(f"Best checkpoint epoch: {best_epoch + 1}")
    print(f"Training accuracy at best checkpoint: {result.history['accuracy'][best_epoch]:.4f}")
    print(
        "Validation accuracy at best checkpoint: "
        f"{result.history['val_accuracy'][best_epoch]:.4f}"
    )
    print(f"Saved model: {MODEL_PATH}")
    print(f"Saved training history: {HISTORY_PATH}")


if __name__ == "__main__":
    main()
