"""MNIST loading, preprocessing, label summaries, and sample visualization."""

from __future__ import annotations

import math
import zipfile
from typing import Final

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from tensorflow.keras.datasets import mnist

IMAGE_SHAPE: Final = (28, 28)
NUMBER_OF_CLASSES: Final = 10
PIXEL_MAX_VALUE: Final = 255.0


def load_mnist() -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Load MNIST, downloading it automatically through Keras when needed."""
    try:
        return mnist.load_data()
    except (OSError, EOFError, ValueError, RuntimeError, zipfile.BadZipFile) as error:
        raise RuntimeError(
            "Could not load MNIST. Check the dataset download/cache and try again."
        ) from error


def preprocess_images(images: np.ndarray) -> np.ndarray:
    """Normalize grayscale MNIST images and add a single CNN channel dimension."""
    if not isinstance(images, np.ndarray):
        raise TypeError("images must be a NumPy array.")
    if images.ndim != 3 or images.shape[1:] != IMAGE_SHAPE:
        raise ValueError(
            f"Expected images with shape (samples, 28, 28); got {images.shape}."
        )
    if images.shape[0] == 0:
        raise ValueError("Expected at least one image.")
    if not np.issubdtype(images.dtype, np.number):
        raise TypeError(f"Expected numeric pixel values; got {images.dtype}.")
    if not np.isfinite(images).all():
        raise ValueError("Image pixels must be finite numbers.")
    if np.any(images < 0) or np.any(images > PIXEL_MAX_VALUE):
        raise ValueError("Expected image pixel values in the range 0 to 255.")

    normalized = images.astype(np.float32) / PIXEL_MAX_VALUE
    return normalized[..., np.newaxis]


def count_labels(labels: np.ndarray) -> dict[int, int]:
    """Count occurrences of each MNIST digit label from 0 through 9."""
    if not isinstance(labels, np.ndarray):
        raise TypeError("labels must be a NumPy array.")
    if labels.ndim != 1:
        raise ValueError(f"Expected one-dimensional labels; got shape {labels.shape}.")
    if not np.issubdtype(labels.dtype, np.integer):
        raise TypeError(f"Expected integer labels; got {labels.dtype}.")
    if np.any(labels < 0) or np.any(labels >= NUMBER_OF_CLASSES):
        raise ValueError("Labels must be integers from 0 through 9.")

    counts = np.bincount(labels, minlength=NUMBER_OF_CLASSES)
    return {digit: int(count) for digit, count in enumerate(counts)}


def plot_sample_images(
    images: np.ndarray, labels: np.ndarray, sample_count: int = 10
) -> Figure:
    """Create a Matplotlib grid of labeled sample images."""
    if not isinstance(images, np.ndarray):
        raise TypeError("images must be a NumPy array.")
    if not isinstance(labels, np.ndarray):
        raise TypeError("labels must be a NumPy array.")
    if images.ndim != 3 or images.shape[1:] != IMAGE_SHAPE:
        raise ValueError(
            f"Expected images with shape (samples, 28, 28); got {images.shape}."
        )
    if labels.ndim != 1 or len(images) != len(labels):
        raise ValueError("Images and one-dimensional labels must have matching lengths.")
    if len(images) == 0:
        raise ValueError("Expected at least one image to plot.")
    count_labels(labels)
    if sample_count <= 0:
        raise ValueError("sample_count must be greater than zero.")

    count = min(sample_count, len(images))
    columns = min(5, count)
    rows = math.ceil(count / columns)
    figure, axes = plt.subplots(rows, columns, figsize=(columns * 2, rows * 2))

    for index, axis in enumerate(np.asarray(axes).reshape(-1)):
        if index < count:
            axis.imshow(images[index], cmap="gray", vmin=0, vmax=255)
            axis.set_title(f"Label: {int(labels[index])}")
        axis.axis("off")

    figure.tight_layout()
    return figure
