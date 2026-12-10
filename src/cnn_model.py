"""CNN architecture and compilation for MNIST digit classification."""

from __future__ import annotations

from tensorflow import keras
from tensorflow.keras import layers

INPUT_SHAPE = (28, 28, 1)
NUMBER_OF_CLASSES = 10


def create_cnn_model() -> keras.Model:
    """Create and compile the MNIST convolutional neural network."""
    model = keras.Sequential(
        [
            keras.Input(shape=INPUT_SHAPE),
            layers.Conv2D(32, kernel_size=(3, 3), activation="relu"),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Conv2D(64, kernel_size=(3, 3), activation="relu"),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.5),
            layers.Dense(NUMBER_OF_CLASSES, activation="softmax"),
        ],
        name="mnist_cnn",
    )
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
