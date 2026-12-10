"""Canvas image preparation and prediction helpers for digit recognition."""

from __future__ import annotations

from typing import Protocol

import numpy as np
from PIL import Image, ImageFilter

CANVAS_SIZE = (28, 28)
DIGIT_SIZE = (20, 20)
NUMBER_OF_CLASSES = 10
PIXEL_MAX_VALUE = 255.0
INK_THRESHOLD = 10
DEFAULT_MIN_COMPONENT_AREA = 8
DEFAULT_BACKGROUND_KERNEL_SIZE = 31
DEFAULT_OPENING_KERNEL_SIZE = 3


def canvas_has_drawing(canvas_data: object) -> bool:
    """Return whether the canvas component reports any drawn objects."""
    if not isinstance(canvas_data, dict):
        return False
    objects = canvas_data.get("objects")
    return isinstance(objects, list) and bool(objects)


class DigitClassifier(Protocol):
    """Minimal prediction interface required by the inference helper."""

    def predict(self, images: np.ndarray, verbose: int = 0) -> np.ndarray: ...


def calculate_center_of_mass(
    image: np.ndarray,
) -> tuple[float, float] | None:
    """Return the intensity-weighted ``(row, column)`` center of an image.

    ``None`` is returned for an image with no positive mass. Inputs must be a
    finite, non-negative, two-dimensional numeric array.
    """
    if not isinstance(image, np.ndarray):
        raise TypeError("Image must be a NumPy array.")
    if image.ndim != 2:
        raise ValueError(f"Expected a two-dimensional image; got shape {image.shape}.")
    if not np.issubdtype(image.dtype, np.number):
        raise TypeError(f"Image pixels must be numeric; got {image.dtype}.")
    if not np.isfinite(image).all():
        raise ValueError("Image pixels must be finite numbers.")
    if np.any(image < 0):
        raise ValueError("Image pixels must be non-negative.")

    mass = float(image.sum(dtype=np.float64))
    if mass <= 0:
        return None

    rows, columns = np.indices(image.shape, dtype=np.float64)
    return (
        float(np.sum(rows * image, dtype=np.float64) / mass),
        float(np.sum(columns * image, dtype=np.float64) / mass),
    )


def _translate_without_clipping(image: np.ndarray, shift: tuple[int, int]) -> np.ndarray:
    """Translate an image within its canvas, discarding no source pixels."""
    if image.ndim != 2:
        raise ValueError(f"Expected a two-dimensional image; got shape {image.shape}.")

    active_pixels = image > 0
    if not np.any(active_pixels):
        return image.copy()

    rows, columns = np.nonzero(active_pixels)
    row_shift, column_shift = shift
    row_shift = int(
        np.clip(row_shift, -int(rows.min()), image.shape[0] - 1 - int(rows.max()))
    )
    column_shift = int(
        np.clip(
            column_shift,
            -int(columns.min()),
            image.shape[1] - 1 - int(columns.max()),
        )
    )

    translated = np.zeros_like(image)
    source_row_start = max(0, -row_shift)
    source_row_end = min(image.shape[0], image.shape[0] - row_shift)
    source_column_start = max(0, -column_shift)
    source_column_end = min(image.shape[1], image.shape[1] - column_shift)
    translated[
        source_row_start + row_shift : source_row_end + row_shift,
        source_column_start + column_shift : source_column_end + column_shift,
    ] = image[source_row_start:source_row_end, source_column_start:source_column_end]
    return translated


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


def estimate_background(
    grayscale: np.ndarray,
    kernel_size: int = DEFAULT_BACKGROUND_KERNEL_SIZE,
) -> np.ndarray:
    """Estimate a smooth grayscale background without changing image size.

    A Gaussian blur is used so broad grey, beige, and illumination gradients
    are retained while narrow handwriting strokes contribute only minimally
    to the estimate. The result is float32 in the same 0-to-255 range.
    """
    if not isinstance(grayscale, np.ndarray):
        raise TypeError("Grayscale image must be a NumPy array.")
    if grayscale.ndim != 2:
        raise ValueError(
            f"Expected a two-dimensional grayscale image; got shape {grayscale.shape}."
        )
    if not np.issubdtype(grayscale.dtype, np.number):
        raise TypeError(f"Grayscale pixels must be numeric; got {grayscale.dtype}.")
    if not np.isfinite(grayscale).all():
        raise ValueError("Grayscale pixels must be finite numbers.")
    if np.any(grayscale < 0) or np.any(grayscale > PIXEL_MAX_VALUE):
        raise ValueError("Grayscale pixel values must be in the range 0 to 255.")
    if not isinstance(kernel_size, int) or kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError("Background kernel size must be an odd integer of at least 3.")
    if grayscale.shape[0] == 0 or grayscale.shape[1] == 0:
        raise ValueError("Grayscale image must not be empty.")

    image = Image.fromarray(grayscale.astype(np.uint8), mode="L")
    # GaussianBlur's radius is continuous; this maps the configurable window
    # to a broad enough blur while keeping small images safe.
    radius = max(1.0, kernel_size / 6.0)
    return np.asarray(image.filter(ImageFilter.GaussianBlur(radius)), dtype=np.float32)


def _otsu_threshold(values: np.ndarray) -> float:
    """Return an Otsu threshold for non-negative 8-bit-like values."""
    histogram = np.bincount(
        np.clip(values, 0, 255).astype(np.uint8).ravel(),
        minlength=256,
    ).astype(np.float64)
    total = histogram.sum()
    if total <= 0:
        return 0.0

    levels = np.arange(256, dtype=np.float64)
    cumulative_weight = np.cumsum(histogram)
    cumulative_sum = np.cumsum(histogram * levels)
    total_sum = cumulative_sum[-1]
    denominator = cumulative_weight * (total - cumulative_weight)
    between_class_variance = np.zeros_like(denominator)
    valid = denominator > 0
    between_class_variance[valid] = (
        (total_sum * cumulative_weight[valid] - cumulative_sum[valid]) ** 2
        / denominator[valid]
    )
    return float(np.argmax(between_class_variance))


def _morphological_opening(mask: np.ndarray, kernel_size: int) -> np.ndarray:
    """Apply binary erosion followed by dilation using a square kernel."""
    if not isinstance(kernel_size, int) or kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError("Opening kernel size must be an odd integer of at least 3.")
    radius = kernel_size // 2
    padded = np.pad(mask, radius, mode="constant", constant_values=False)
    eroded = np.ones_like(mask, dtype=bool)
    for row_offset in range(kernel_size):
        for column_offset in range(kernel_size):
            eroded &= padded[
                row_offset : row_offset + mask.shape[0],
                column_offset : column_offset + mask.shape[1],
            ]

    padded = np.pad(eroded, radius, mode="constant", constant_values=False)
    opened = np.zeros_like(mask, dtype=bool)
    for row_offset in range(kernel_size):
        for column_offset in range(kernel_size):
            opened |= padded[
                row_offset : row_offset + mask.shape[0],
                column_offset : column_offset + mask.shape[1],
            ]
    return opened


def _restore_substantial_components(
    original: np.ndarray,
    opened: np.ndarray,
    minimum_area: int,
) -> np.ndarray:
    """Restore large components erased by opening, protecting thin strokes."""
    restored = opened.copy()
    visited = np.zeros_like(original, dtype=bool)
    height, width = original.shape
    offsets = (
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1), (0, 1),
        (1, -1), (1, 0), (1, 1),
    )
    preserve_area = max(minimum_area * 2, 16)

    for start_row, start_column in zip(*np.nonzero(original)):
        if visited[start_row, start_column]:
            continue
        stack = [(int(start_row), int(start_column))]
        visited[start_row, start_column] = True
        pixels: list[tuple[int, int]] = []
        while stack:
            row, column = stack.pop()
            pixels.append((row, column))
            for row_offset, column_offset in offsets:
                next_row = row + row_offset
                next_column = column + column_offset
                if (
                    0 <= next_row < height
                    and 0 <= next_column < width
                    and original[next_row, next_column]
                    and not visited[next_row, next_column]
                ):
                    visited[next_row, next_column] = True
                    stack.append((next_row, next_column))

        if len(pixels) >= preserve_area:
            rows, columns = zip(*pixels)
            opened_area = int(opened[rows, columns].sum())
            if opened_area < max(1, len(pixels) // 4):
                restored[rows, columns] = True
    return restored


def isolate_foreground_components(
    ink: np.ndarray,
    min_component_area: int = DEFAULT_MIN_COMPONENT_AREA,
) -> np.ndarray | None:
    """Keep the likely digit component and nearby disconnected strokes.

    Components use 8-connectivity. Small components are treated as noise. The
    main component is selected using area, a mild image-position preference,
    and a compactness score. Components close to it are retained because a
    handwritten digit can contain disconnected strokes. If the best
    component is not clearly preferable to a similarly sized distant one, the
    original foreground is returned as a conservative fallback.
    """
    if not isinstance(ink, np.ndarray):
        raise TypeError("Ink must be a NumPy array.")
    if ink.ndim != 2:
        raise ValueError(f"Expected a two-dimensional ink image; got shape {ink.shape}.")
    if not np.issubdtype(ink.dtype, np.number):
        raise TypeError(f"Ink pixels must be numeric; got {ink.dtype}.")
    if not np.isfinite(ink).all():
        raise ValueError("Ink pixels must be finite numbers.")
    if np.any(ink < 0):
        raise ValueError("Ink pixels must be non-negative.")
    if not isinstance(min_component_area, int) or min_component_area < 1:
        raise ValueError("Minimum component area must be a positive integer.")

    foreground = ink > INK_THRESHOLD
    if not np.any(foreground):
        return None

    height, width = foreground.shape
    visited = np.zeros_like(foreground, dtype=bool)
    components: list[dict[str, object]] = []
    neighbor_offsets = (
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1),
    )

    for start_row, start_column in zip(*np.nonzero(foreground)):
        if visited[start_row, start_column]:
            continue

        stack = [(int(start_row), int(start_column))]
        visited[start_row, start_column] = True
        pixels: list[tuple[int, int]] = []
        while stack:
            row, column = stack.pop()
            pixels.append((row, column))
            for row_offset, column_offset in neighbor_offsets:
                next_row = row + row_offset
                next_column = column + column_offset
                if (
                    0 <= next_row < height
                    and 0 <= next_column < width
                    and foreground[next_row, next_column]
                    and not visited[next_row, next_column]
                ):
                    visited[next_row, next_column] = True
                    stack.append((next_row, next_column))

        area = len(pixels)
        if area < min_component_area:
            continue
        rows = np.asarray([pixel[0] for pixel in pixels], dtype=np.float32)
        columns = np.asarray([pixel[1] for pixel in pixels], dtype=np.float32)
        top, bottom = int(rows.min()), int(rows.max()) + 1
        left, right = int(columns.min()), int(columns.max()) + 1
        component_width = right - left
        component_height = bottom - top
        bbox_area = component_width * component_height
        components.append(
            {
                "pixels": pixels,
                "area": area,
                "top": top,
                "bottom": bottom,
                "left": left,
                "right": right,
                "center_row": float(rows.mean()),
                "center_column": float(columns.mean()),
                "fill": area / bbox_area,
            }
        )

    if not components:
        return None

    image_center_row = (height - 1) / 2
    image_center_column = (width - 1) / 2
    image_diagonal = max(1.0, float(np.hypot(height, width)))
    for component in components:
        center_distance = float(
            np.hypot(
                float(component["center_row"]) - image_center_row,
                float(component["center_column"]) - image_center_column,
            )
        )
        position_score = max(0.0, 1.0 - center_distance / image_diagonal)
        fill_score = min(1.0, float(component["fill"]) * 2.0)
        component["score"] = (
            np.sqrt(float(component["area"]))
            * (0.9 + 0.1 * position_score)
            * (0.9 + 0.1 * fill_score)
        )

    components.sort(key=lambda component: float(component["score"]), reverse=True)
    main_component = components[0]

    # If similarly strong components are far apart, retaining all foreground
    # is safer than guessing which one is the digit.
    if len(components) > 1:
        second_component = components[1]
        score_ratio = float(main_component["score"]) / float(second_component["score"])
        main_gap = _component_gap(main_component, second_component)
        main_span = max(
            int(main_component["right"]) - int(main_component["left"]),
            int(main_component["bottom"]) - int(main_component["top"]),
        )
        if score_ratio < 1.05 and main_gap > max(3, round(main_span * 0.2)):
            return ink.copy()

    main_span = max(
        int(main_component["right"]) - int(main_component["left"]),
        int(main_component["bottom"]) - int(main_component["top"]),
    )
    nearby_gap = max(3, round(main_span * 0.2))
    selected_pixels = list(main_component["pixels"])
    for component in components[1:]:
        if _component_gap(main_component, component) <= nearby_gap:
            selected_pixels.extend(component["pixels"])

    selected = np.zeros_like(foreground, dtype=bool)
    selected_rows, selected_columns = zip(*selected_pixels)
    selected[selected_rows, selected_columns] = True
    return np.where(selected, ink, 0)


def _component_gap(first: dict[str, object], second: dict[str, object]) -> int:
    """Return the Chebyshev gap between two component bounding boxes."""
    row_gap = max(
        int(first["top"]) - int(second["bottom"]),
        int(second["top"]) - int(first["bottom"]),
        0,
    )
    column_gap = max(
        int(first["left"]) - int(second["right"]),
        int(second["left"]) - int(first["right"]),
        0,
    )
    return max(row_gap, column_gap)


def preprocess_canvas_image(
    canvas_image: np.ndarray | Image.Image,
    isolate_components: bool = False,
    min_component_area: int = DEFAULT_MIN_COMPONENT_AREA,
    background_normalization: bool = False,
    adaptive_threshold: bool = False,
    morphological_opening: bool = False,
    background_kernel_size: int = DEFAULT_BACKGROUND_KERNEL_SIZE,
    opening_kernel_size: int = DEFAULT_OPENING_KERNEL_SIZE,
) -> np.ndarray | None:
    """Crop and center a canvas digit in a normalized 28x28 model input.

    The canvas is expected to have a white background and dark ink. Empty
    canvases return ``None`` so the UI can ask the user to draw first.
    """
    grayscale = canvas_to_grayscale(canvas_image)
    ink = 255 - grayscale

    if background_normalization or adaptive_threshold or morphological_opening:
        background = estimate_background(
            grayscale,
            kernel_size=background_kernel_size,
        )
        normalized_ink = np.clip(background - grayscale, 0, PIXEL_MAX_VALUE)
        if adaptive_threshold:
            # Keep a small contrast floor so Otsu does not turn tiny sensor
            # variations into foreground when most of the image is uniform.
            # The upper-quartile cap avoids selecting the narrow edge residual
            # of a light stroke as the threshold for the stroke interior.
            positive_residuals = normalized_ink[normalized_ink > 0]
            otsu_threshold = _otsu_threshold(normalized_ink)
            if positive_residuals.size:
                otsu_threshold = min(
                    otsu_threshold,
                    float(np.percentile(positive_residuals, 75)),
                    float(positive_residuals.max()) * 0.75,
                )
            threshold = max(float(INK_THRESHOLD), otsu_threshold)
        else:
            threshold = float(INK_THRESHOLD)
        active_pixels = normalized_ink > threshold
        if morphological_opening:
            opened_pixels = _morphological_opening(
                active_pixels,
                kernel_size=opening_kernel_size,
            )
            active_pixels = _restore_substantial_components(
                active_pixels,
                opened_pixels,
                minimum_area=min_component_area,
            )
        ink = np.where(active_pixels, normalized_ink, 0).astype(np.float32)

    if isolate_components:
        isolated_ink = isolate_foreground_components(
            ink,
            min_component_area=min_component_area,
        )
        if isolated_ink is None:
            return None
        ink = isolated_ink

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

    padded_array = np.asarray(padded, dtype=np.float32)
    center_of_mass = calculate_center_of_mass(padded_array)
    if center_of_mass is not None:
        target_center = (CANVAS_SIZE[0] - 1) / 2, (CANVAS_SIZE[1] - 1) / 2
        shift = tuple(
            int(round(target - actual))
            for target, actual in zip(target_center, center_of_mass)
        )
        padded_array = _translate_without_clipping(padded_array, shift)

    normalized = padded_array / PIXEL_MAX_VALUE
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
