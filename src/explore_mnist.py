"""Print MNIST dataset facts and create a grid of sample handwritten digits."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.mnist_data import count_labels, load_mnist, plot_sample_images, preprocess_images


def _print_dataset_summary(
    split_name: str, images: np.ndarray, labels: np.ndarray
) -> None:
    if images.shape[0] != labels.shape[0]:
        raise ValueError(
            f"{split_name} image and label counts do not match: "
            f"{images.shape[0]} images, {labels.shape[0]} labels."
        )
    print(f"{split_name} images: shape={images.shape}, dtype={images.dtype}")
    print(f"{split_name} labels: shape={labels.shape}, dtype={labels.dtype}")
    print(
        f"{split_name} pixel range: {int(images.min())} to {int(images.max())}"
    )
    print(f"{split_name} label counts: {count_labels(labels)}")


def main() -> None:
    (x_train, y_train), (x_test, y_test) = load_mnist()

    _print_dataset_summary("Training", x_train, y_train)
    _print_dataset_summary("Testing", x_test, y_test)
    print("Each image is a 28 x 28 grayscale array (784 pixels).")
    print("Original pixel values are integers from 0 (black) to 255 (white).")

    x_train_prepared = preprocess_images(x_train)
    x_test_prepared = preprocess_images(x_test)
    print(
        "CNN-ready training images: "
        f"shape={x_train_prepared.shape}, dtype={x_train_prepared.dtype}, "
        f"range={x_train_prepared.min():.1f} to {x_train_prepared.max():.1f}"
    )
    print(
        "CNN-ready testing images: "
        f"shape={x_test_prepared.shape}, dtype={x_test_prepared.dtype}, "
        f"range={x_test_prepared.min():.1f} to {x_test_prepared.max():.1f}"
    )
    print("Labels are unchanged integer digit IDs from 0 through 9.")

    figure = plot_sample_images(x_train, y_train)
    output_path = Path(__file__).resolve().parent.parent / "data" / "mnist_samples.png"
    figure.savefig(output_path, dpi=150)
    print(f"Sample image grid saved to: {output_path}")
    if plt.get_backend().lower() != "agg":
        plt.show()
    plt.close(figure)


if __name__ == "__main__":
    main()
