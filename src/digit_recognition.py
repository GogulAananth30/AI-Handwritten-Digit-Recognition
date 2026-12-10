"""Canvas image preparation and prediction helpers for digit recognition."""

from __future__ import annotations

from typing import Protocol

import numpy as np
from PIL import Image

CANVAS_SIZE = (28, 28)
DIGIT_SIZE = (20, 20)
NUMBER_OF_CLASSES = 10
PIXEL_MAX_VALUE = 255.0
INK_THRESHOLD = 10


def canvas_has_drawing(canvas_data: object) -> bool:
    """Return whether the canvas component reports any drawn objects."""
    if not isinstance(canvas_data, dict):
        return False
    objects = canvas_data.get("objects")
    return isinstance(objects, list) and bool(objects)


class DigitClassifier(Protocol):
    """Minimal prediction interface required by the inference helper."""

    def predict(self, images: np.ndarray, verbose: int = 0) -> np.ndarray: ...


def canvas_to_grayscale(canvas_image: np.ndarray | Image.Image) -> np.ndarray:
    """Convert canvas pixels to an 8-bit grayscale image on a white background."""
    if isinstance(canvas_image, Image.Image):
        image = canvas_image.copy()
    elif isinstance(canvas_image, np.ndarray):
        if canvas_image.ndim not in (2, 3):
            raise ValueError("Canvas data must be a 2D grayscale or 3D color image.")
        if canvas_image.ndim == 3 and canvas_image.shape[2] not in (1, 3, 4):
            raise ValueError("Canvas color data must have 1, 3, or 4 channels.")
        if not np.issubdtype(canvas_image.dtype, np.number):
            raise TypeError("Canvas pixels must be numeric.")
        if not np.isfinite(canvas_image).all():
            raise ValueError("Canvas pixels must be finite numbers.")
        if np.any(canvas_image < 0) or np.any(canvas_image > PIXEL_MAX_VALUE):
            raise ValueError("Canvas pixel values must be in the range 0 to 255.")
        pixels = canvas_image.astype(np.uint8)
        if pixels.ndim == 3 and pixels.shape[2] == 1:
            pixels = pixels[:, :, 0]
        image = Image.fromarray(pixels)
    else:
        raise TypeError("Canvas data must be a NumPy array or Pillow image.")

    if image.width == 0 or image.height == 0:
        raise ValueError("Canvas image must not be empty.")
    if image.mode in ("RGBA", "LA") or "transparency" in image.info:
        rgba_image = image.convert("RGBA")
        white_background = Image.new("RGBA", rgba_image.size, (255, 255, 255, 255))
        image = Image.alpha_composite(white_background, rgba_image)

    return np.asarray(image.convert("L"), dtype=np.uint8)


def preprocess_canvas_image(
    canvas_image: np.ndarray | Image.Image,
) -> np.ndarray | None:
    """Crop and center a canvas digit in a normalized 28x28 model input.

    The canvas is expected to have a white background and dark ink. Empty
    canvases return ``None`` so the UI can ask the user to draw first.
    """
    grayscale = canvas_to_grayscale(canvas_image)
    ink = 255 - grayscale
    active_pixels = ink > INK_THRESHOLD
    if not np.any(active_pixels):
        return None

    rows, columns = np.nonzero(active_pixels)
    top, bottom = int(rows.min()), int(rows.max()) + 1
    left, right = int(columns.min()), int(columns.max()) + 1
    cropped = Image.fromarray(ink[top:bottom, left:right])

    crop_width, crop_height = cropped.size
    scale = min(DIGIT_SIZE[0] / crop_width, DIGIT_SIZE[1] / crop_height)
    resized_width = min(DIGIT_SIZE[0], max(1, round(crop_width * scale)))
    resized_height = min(DIGIT_SIZE[1], max(1, round(crop_height * scale)))
    resized = cropped.resize(
        (resized_width, resized_height),
        resample=Image.Resampling.LANCZOS,
    )

    padded = Image.new("L", CANVAS_SIZE, color=0)
    offset = (
        (CANVAS_SIZE[0] - resized_width) // 2,
        (CANVAS_SIZE[1] - resized_height) // 2,
    )
    padded.paste(resized, offset)

    normalized = np.asarray(padded, dtype=np.float32) / PIXEL_MAX_VALUE
    return normalized[np.newaxis, ..., np.newaxis]


def predict_digit(
    model: DigitClassifier, model_input: np.ndarray
) -> tuple[int, np.ndarray]:
    """Run inference and return the most likely digit and its probabilities."""
    expected_shape = (1, CANVAS_SIZE[0], CANVAS_SIZE[1], 1)
    if model_input.shape != expected_shape:
        raise ValueError(
            f"Expected model input with shape {expected_shape}; got {model_input.shape}."
        )
    if not np.isfinite(model_input).all():
        raise ValueError("Model input must contain only finite pixel values.")
    if np.any(model_input < 0) or np.any(model_input > 1):
        raise ValueError("Model input pixels must be normalized to the range 0 to 1.")

    probabilities = np.asarray(model.predict(model_input, verbose=0), dtype=np.float32)
    if probabilities.shape != (1, NUMBER_OF_CLASSES):
        raise ValueError(
            "The model must return one probability for each digit 0 through 9; "
            f"got shape {probabilities.shape}."
        )
    if not np.isfinite(probabilities).all() or np.any(probabilities < 0):
        raise ValueError("Model predictions must be finite non-negative probabilities.")
    if not np.isclose(probabilities.sum(), 1.0, atol=1e-4):
        raise ValueError("Model prediction probabilities must sum to one.")

    digit_probabilities = probabilities[0]
    return int(np.argmax(digit_probabilities)), digit_probabilities
