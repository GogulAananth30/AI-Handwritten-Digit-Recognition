"""Tests for MNIST loading, image preprocessing, and label summaries."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from src.mnist_data import count_labels, load_mnist, plot_sample_images, preprocess_images


class MnistDataTests(unittest.TestCase):
    def setUp(self) -> None:
        self.images = np.zeros((3, 28, 28), dtype=np.uint8)
        self.images[1, 10, 10] = 128
        self.images[2, 20, 20] = 255
        self.labels = np.array([0, 3, 3], dtype=np.uint8)
        self.dataset = (
            (self.images, self.labels),
            (self.images[:1], self.labels[:1]),
        )

    def test_load_mnist_returns_keras_dataset(self) -> None:
        with patch("src.mnist_data.mnist.load_data", return_value=self.dataset) as loader:
            result = load_mnist()

        loader.assert_called_once_with()
        self.assertIs(result, self.dataset)

    def test_load_mnist_reports_dataset_loading_errors(self) -> None:
        with patch(
            "src.mnist_data.mnist.load_data", side_effect=OSError("network unavailable")
        ):
            with self.assertRaisesRegex(RuntimeError, "Could not load MNIST") as context:
                load_mnist()

        self.assertIsInstance(context.exception.__cause__, OSError)

    def test_preprocess_images_normalizes_and_adds_channel(self) -> None:
        result = preprocess_images(self.images)

        self.assertEqual(result.shape, (3, 28, 28, 1))
        self.assertEqual(result.dtype, np.float32)
        self.assertEqual(result[0, 0, 0, 0], 0.0)
        self.assertAlmostEqual(float(result[1, 10, 10, 0]), 128 / 255)
        self.assertEqual(result[2, 20, 20, 0], 1.0)
        self.assertGreaterEqual(float(result.min()), 0.0)
        self.assertLessEqual(float(result.max()), 1.0)

    def test_preprocess_images_rejects_wrong_dimensions_and_pixel_range(self) -> None:
        with self.assertRaisesRegex(ValueError, "shape"):
            preprocess_images(np.zeros((2, 28, 28, 1), dtype=np.uint8))
        with self.assertRaisesRegex(ValueError, "0 to 255"):
            preprocess_images(np.full((1, 28, 28), 256, dtype=np.uint16))
        with self.assertRaisesRegex(TypeError, "NumPy array"):
            preprocess_images([[0] * 28] * 28)  # type: ignore[arg-type]

    def test_count_labels_includes_all_digits(self) -> None:
        counts = count_labels(self.labels)

        self.assertEqual(counts[0], 1)
        self.assertEqual(counts[3], 2)
        self.assertEqual(len(counts), 10)
        self.assertEqual(sum(counts.values()), len(self.labels))

    def test_count_labels_rejects_labels_outside_digit_range(self) -> None:
        with self.assertRaisesRegex(ValueError, "0 through 9"):
            count_labels(np.array([10], dtype=np.uint8))

    def test_plot_sample_images_returns_a_figure_with_digit_labels(self) -> None:
        figure = plot_sample_images(self.images, self.labels, sample_count=3)
        try:
            self.assertEqual(len(figure.axes), 3)
            self.assertEqual(
                [axis.get_title() for axis in figure.axes],
                ["Label: 0", "Label: 3", "Label: 3"],
            )
        finally:
            import matplotlib.pyplot as plt

            plt.close(figure)


if __name__ == "__main__":
    unittest.main()
