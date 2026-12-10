"""Tests for canvas preprocessing and prediction helpers."""

from __future__ import annotations

import unittest

import numpy as np
from PIL import Image

from src.digit_recognition import (
    calculate_center_of_mass,
    canvas_has_drawing,
    canvas_to_grayscale,
    estimate_background,
    isolate_foreground_components,
    predict_digit,
    preprocess_canvas_image,
)


class FakeModel:
    def __init__(self, probabilities: np.ndarray) -> None:
        self.probabilities = probabilities
        self.received_shape: tuple[int, ...] | None = None

    def predict(self, images: np.ndarray, verbose: int = 0) -> np.ndarray:
        self.received_shape = images.shape
        return self.probabilities


def make_canvas(
    width: int = 160,
    height: int = 100,
    digit_bounds: tuple[int, int, int, int] = (70, 25, 90, 75),
) -> np.ndarray:
    canvas = np.full((height, width, 4), 255, dtype=np.uint8)
    left, top, right, bottom = digit_bounds
    canvas[top:bottom, left:right, :3] = 0
    return canvas


class DigitRecognitionTests(unittest.TestCase):
    def test_center_of_mass_uses_pixel_intensities(self) -> None:
        image = np.zeros((3, 3), dtype=np.float32)
        image[0, 0] = 1
        image[2, 2] = 3

        center = calculate_center_of_mass(image)

        self.assertIsNotNone(center)
        assert center is not None
        self.assertAlmostEqual(center[0], 1.5)
        self.assertAlmostEqual(center[1], 1.5)

    def test_center_of_mass_returns_none_for_zero_mass(self) -> None:
        self.assertIsNone(calculate_center_of_mass(np.zeros((4, 4), dtype=np.float32)))

    def test_center_of_mass_rejects_unusual_inputs(self) -> None:
        with self.assertRaisesRegex(ValueError, "two-dimensional"):
            calculate_center_of_mass(np.zeros((2, 2, 1), dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "non-negative"):
            calculate_center_of_mass(np.array([[1.0, -1.0]], dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "finite"):
            calculate_center_of_mass(np.array([[np.inf]], dtype=np.float32))

    def test_canvas_color_data_is_converted_to_grayscale(self) -> None:
        canvas = np.full((2, 2, 4), 255, dtype=np.uint8)
        canvas[0, 0] = [255, 0, 0, 255]

        grayscale = canvas_to_grayscale(canvas)

        self.assertEqual(grayscale.shape, (2, 2))
        self.assertEqual(int(grayscale[0, 0]), 76)
        self.assertEqual(int(grayscale[1, 1]), 255)

    def test_empty_canvas_returns_no_model_input(self) -> None:
        empty_canvas = np.full((100, 160, 4), 255, dtype=np.uint8)

        self.assertIsNone(preprocess_canvas_image(empty_canvas))

    def test_canvas_drawing_detection_checks_fabric_objects(self) -> None:
        self.assertFalse(canvas_has_drawing(None))
        self.assertFalse(canvas_has_drawing({"objects": []}))
        self.assertTrue(canvas_has_drawing({"objects": [{"type": "path"}]}))

    def test_preprocessing_inverts_digit_and_normalizes_output(self) -> None:
        model_input = preprocess_canvas_image(make_canvas())

        self.assertIsNotNone(model_input)
        assert model_input is not None
        self.assertEqual(model_input.shape, (1, 28, 28, 1))
        self.assertEqual(model_input.dtype, np.float32)
        self.assertGreater(float(model_input.max()), 0.9)
        self.assertEqual(float(model_input[0, 0, 0, 0]), 0.0)
        self.assertGreaterEqual(float(model_input.min()), 0.0)
        self.assertLessEqual(float(model_input.max()), 1.0)

    def test_resizing_preserves_digit_aspect_ratio(self) -> None:
        canvas = make_canvas(digit_bounds=(65, 10, 95, 90))
        model_input = preprocess_canvas_image(canvas)
        self.assertIsNotNone(model_input)
        assert model_input is not None

        rows, columns = np.where(model_input[0, :, :, 0] > 0.1)
        resized_width = int(columns.max() - columns.min() + 1)
        resized_height = int(rows.max() - rows.min() + 1)
        self.assertAlmostEqual(resized_width / resized_height, 30 / 80, delta=0.1)
        self.assertLessEqual(resized_width, 20)
        self.assertLessEqual(resized_height, 20)

    def test_center_of_mass_alignment_handles_all_canvas_edges(self) -> None:
        for left, top in ((2, 40), (138, 40), (70, 2), (70, 78)):
            canvas = make_canvas(
                digit_bounds=(left, top, left + 20, top + 20),
            )
            # Remove the lower-right corner so the intensity center differs
            # from the geometric center of the bounding box.
            canvas[top + 10 : top + 20, left + 10 : left + 20, :3] = 255

            model_input = preprocess_canvas_image(canvas)

            self.assertIsNotNone(model_input)
            assert model_input is not None
            self.assertEqual(model_input.shape, (1, 28, 28, 1))
            self.assertEqual(model_input.dtype, np.float32)
            self.assertGreaterEqual(float(model_input.min()), 0.0)
            self.assertLessEqual(float(model_input.max()), 1.0)
            center = calculate_center_of_mass(model_input[0, :, :, 0])
            self.assertIsNotNone(center)
            assert center is not None
            self.assertAlmostEqual(center[0], 13.5, delta=1.0)
            self.assertAlmostEqual(center[1], 13.5, delta=1.0)

    def test_zero_mass_canvas_returns_no_model_input(self) -> None:
        empty_canvas = np.full((20, 20), 255, dtype=np.uint8)

        self.assertIsNone(preprocess_canvas_image(empty_canvas))

    def test_prediction_returns_digit_and_probabilities(self) -> None:
        probabilities = np.array(
            [[0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.63, 0.01]],
            dtype=np.float32,
        )
        model = FakeModel(probabilities)
        model_input = np.zeros((1, 28, 28, 1), dtype=np.float32)

        digit, result_probabilities = predict_digit(model, model_input)

        self.assertEqual(digit, 8)
        self.assertEqual(model.received_shape, (1, 28, 28, 1))
        self.assertEqual(result_probabilities.shape, (10,))
        self.assertAlmostEqual(float(result_probabilities.sum()), 1.0, places=6)

    def test_prediction_rejects_malformed_probability_output(self) -> None:
        model = FakeModel(np.ones((1, 9), dtype=np.float32) / 9)

        with self.assertRaisesRegex(ValueError, "shape"):
            predict_digit(model, np.zeros((1, 28, 28, 1), dtype=np.float32))

    def test_pillow_image_input_is_supported(self) -> None:
        canvas = Image.fromarray(make_canvas(), mode="RGBA")

        model_input = preprocess_canvas_image(canvas)

        self.assertIsNotNone(model_input)
        assert model_input is not None
        self.assertEqual(model_input.shape, (1, 28, 28, 1))

    def test_pillow_grayscale_image_input_is_supported(self) -> None:
        canvas = np.full((100, 160), 255, dtype=np.uint8)
        canvas[25:75, 70:90] = 0

        model_input = preprocess_canvas_image(Image.fromarray(canvas, mode="L"))

        self.assertIsNotNone(model_input)
        assert model_input is not None
        self.assertEqual(model_input.shape, (1, 28, 28, 1))

    def test_pillow_rgb_image_input_is_supported(self) -> None:
        canvas = make_canvas()[:, :, :3]

        model_input = preprocess_canvas_image(Image.fromarray(canvas, mode="RGB"))

        self.assertIsNotNone(model_input)
        assert model_input is not None
        self.assertEqual(model_input.shape, (1, 28, 28, 1))

    def test_blank_pillow_image_returns_no_model_input(self) -> None:
        blank_image = Image.new("RGB", (160, 100), "white")

        self.assertIsNone(preprocess_canvas_image(blank_image))

    def test_fully_transparent_png_is_treated_as_blank(self) -> None:
        transparent_image = Image.new("RGBA", (160, 100), (0, 0, 0, 0))

        self.assertIsNone(preprocess_canvas_image(transparent_image))

    def test_component_isolation_removes_distant_watermark(self) -> None:
        ink = np.zeros((100, 160), dtype=np.float32)
        ink[30:70, 70:90] = 255
        ink[5:15, 5:35] = 255

        isolated = isolate_foreground_components(ink)

        self.assertIsNotNone(isolated)
        assert isolated is not None
        self.assertEqual(float(isolated[10, 10]), 0.0)
        self.assertEqual(float(isolated[40, 80]), 255.0)

    def test_component_isolation_removes_small_noise_pixels(self) -> None:
        ink = np.zeros((100, 160), dtype=np.float32)
        ink[30:70, 70:90] = 255
        ink[5, 5] = 255
        ink[90, 150] = 255

        isolated = isolate_foreground_components(ink, min_component_area=4)

        self.assertIsNotNone(isolated)
        assert isolated is not None
        self.assertEqual(float(isolated[5, 5]), 0.0)
        self.assertEqual(float(isolated[90, 150]), 0.0)

    def test_component_isolation_preserves_nearby_disconnected_stroke(self) -> None:
        ink = np.zeros((100, 160), dtype=np.float32)
        ink[30:60, 70:90] = 255
        ink[62:75, 70:90] = 255

        isolated = isolate_foreground_components(ink)

        self.assertIsNotNone(isolated)
        assert isolated is not None
        self.assertEqual(float(isolated[40, 80]), 255.0)
        self.assertEqual(float(isolated[68, 80]), 255.0)

    def test_component_isolation_preserves_digit_near_image_edge(self) -> None:
        ink = np.zeros((100, 160), dtype=np.float32)
        ink[2:35, 1:20] = 255
        ink[80:90, 130:145] = 255

        isolated = isolate_foreground_components(ink)

        self.assertIsNotNone(isolated)
        assert isolated is not None
        self.assertEqual(float(isolated[10, 10]), 255.0)
        self.assertEqual(float(isolated[85, 135]), 0.0)

    def test_component_isolation_returns_none_for_only_tiny_components(self) -> None:
        ink = np.zeros((30, 30), dtype=np.float32)
        ink[2, 2] = 255
        ink[20, 20] = 255

        self.assertIsNone(isolate_foreground_components(ink, min_component_area=4))

    def test_isolated_preprocessing_preserves_output_contract(self) -> None:
        canvas = make_canvas()

        model_input = preprocess_canvas_image(canvas, isolate_components=True)

        self.assertIsNotNone(model_input)
        assert model_input is not None
        self.assertEqual(model_input.shape, (1, 28, 28, 1))
        self.assertEqual(model_input.dtype, np.float32)
        self.assertGreaterEqual(float(model_input.min()), 0.0)
        self.assertLessEqual(float(model_input.max()), 1.0)

    def test_default_canvas_preprocessing_remains_unchanged(self) -> None:
        canvas = make_canvas()

        default_result = preprocess_canvas_image(canvas)
        explicit_canvas_result = preprocess_canvas_image(canvas, isolate_components=False)

        self.assertIsNotNone(default_result)
        assert default_result is not None
        np.testing.assert_array_equal(default_result, explicit_canvas_result)

    def test_background_estimation_handles_grey_background(self) -> None:
        grayscale = np.full((80, 120), 180, dtype=np.uint8)
        grayscale[25:55, 55:65] = 120

        background = estimate_background(grayscale)

        self.assertEqual(background.shape, grayscale.shape)
        self.assertAlmostEqual(float(background[10, 10]), 180.0, delta=2.0)
        self.assertGreater(float(background[40, 60]), float(grayscale[40, 60]))

    def test_uploaded_preprocessing_handles_uneven_background(self) -> None:
        rows = np.arange(100, dtype=np.float32)[:, None]
        columns = np.arange(160, dtype=np.float32)[None, :]
        background = 170 + rows * 0.45 + columns * 0.2
        grayscale = np.clip(background, 0, 255).astype(np.uint8)
        grayscale[30:70, 72:88] -= 35

        model_input = preprocess_canvas_image(
            grayscale,
            isolate_components=True,
            background_normalization=True,
            adaptive_threshold=True,
            morphological_opening=True,
        )

        self.assertIsNotNone(model_input)
        assert model_input is not None
        self.assertEqual(model_input.shape, (1, 28, 28, 1))
        self.assertGreater(float(model_input.max()), 0.05)

    def test_uploaded_preprocessing_keeps_light_pencil_handwriting(self) -> None:
        grayscale = np.full((100, 160), 245, dtype=np.uint8)
        grayscale[30:70, 75:85] = 220

        model_input = preprocess_canvas_image(
            grayscale,
            isolate_components=True,
            background_normalization=True,
            adaptive_threshold=True,
            morphological_opening=True,
        )

        self.assertIsNotNone(model_input)
        assert model_input is not None
        self.assertGreater(float(model_input.max()), 0.05)

    def test_morphological_opening_removes_small_noise(self) -> None:
        grayscale = np.full((100, 160), 220, dtype=np.uint8)
        grayscale[30:70, 75:85] = 150
        grayscale[10, 10] = 100
        grayscale[85, 140] = 100

        model_input = preprocess_canvas_image(
            grayscale,
            isolate_components=True,
            background_normalization=True,
            adaptive_threshold=True,
            morphological_opening=True,
        )

        self.assertIsNotNone(model_input)
        assert model_input is not None
        self.assertGreater(float(model_input.max()), 0.1)

    def test_morphological_opening_preserves_thin_stroke(self) -> None:
        grayscale = np.full((100, 160), 240, dtype=np.uint8)
        grayscale[25:75, 80] = 205

        model_input = preprocess_canvas_image(
            grayscale,
            isolate_components=True,
            background_normalization=True,
            adaptive_threshold=True,
            morphological_opening=True,
        )

        self.assertIsNotNone(model_input)
        assert model_input is not None
        self.assertGreater(float(model_input.max()), 0.05)

    def test_advanced_preprocessing_blank_image_returns_none(self) -> None:
        blank = np.full((100, 160), 205, dtype=np.uint8)

        self.assertIsNone(
            preprocess_canvas_image(
                blank,
                isolate_components=True,
                background_normalization=True,
                adaptive_threshold=True,
                morphological_opening=True,
            )
        )


if __name__ == "__main__":
    unittest.main()
