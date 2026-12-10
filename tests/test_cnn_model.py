"""Tests for CNN architecture, predictions, and Keras model serialization."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from tensorflow import keras

from src.cnn_model import create_cnn_model


class CnnModelTests(unittest.TestCase):
    def test_model_has_expected_architecture_and_output_shape(self) -> None:
        model = create_cnn_model()

        self.assertEqual(model.input_shape, (None, 28, 28, 1))
        self.assertEqual(model.output_shape, (None, 10))
        self.assertEqual(model.loss, "sparse_categorical_crossentropy")
        self.assertEqual(model.optimizer.__class__.__name__.lower(), "adam")
        self.assertEqual(model.layers[0].filters, 32)
        self.assertEqual(model.layers[2].filters, 64)
        self.assertEqual(model.layers[-1].units, 10)
        self.assertEqual(model.count_params(), 225034)

    def test_model_predictions_are_class_probabilities(self) -> None:
        model = create_cnn_model()
        images = np.zeros((2, 28, 28, 1), dtype=np.float32)

        probabilities = model.predict(images, verbose=0)

        self.assertEqual(probabilities.shape, (2, 10))
        np.testing.assert_allclose(
            probabilities.sum(axis=1),
            np.ones(2),
            rtol=1e-5,
            atol=1e-5,
        )

    def test_saved_model_can_be_loaded_and_used(self) -> None:
        model = create_cnn_model()
        images = np.zeros((1, 28, 28, 1), dtype=np.float32)
        model.train_on_batch(images, np.array([0], dtype=np.uint8))

        with tempfile.TemporaryDirectory() as temporary_directory:
            model_path = Path(temporary_directory) / "mnist_cnn.keras"
            model.save(model_path)
            loaded_model = keras.models.load_model(model_path)

        predictions = loaded_model.predict(images, verbose=0)
        self.assertEqual(loaded_model.input_shape, (None, 28, 28, 1))
        self.assertEqual(predictions.shape, (1, 10))
        self.assertAlmostEqual(float(predictions.sum()), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
