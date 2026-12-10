"""Tests for Streamlit preprocessing configuration."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from PIL import Image

from app import preprocess_uploaded_image


class AppConfigurationTests(unittest.TestCase):
    def test_uploaded_images_use_phase_one_preprocessing_only(self) -> None:
        uploaded_image = Image.new("L", (28, 28), color=255)

        with patch("app.preprocess_canvas_image", return_value=None) as preprocess:
            preprocess_uploaded_image(uploaded_image)

        preprocess.assert_called_once_with(uploaded_image, isolate_components=True)
        keyword_arguments = preprocess.call_args.kwargs
        self.assertNotIn("background_normalization", keyword_arguments)
        self.assertNotIn("adaptive_threshold", keyword_arguments)
        self.assertNotIn("morphological_opening", keyword_arguments)


if __name__ == "__main__":
    unittest.main()
