"""Streamlit interface for recognizing handwritten digits."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import streamlit as st
from streamlit_drawable_canvas import st_canvas
from tensorflow import keras

from src.digit_recognition import (
    canvas_has_drawing,
    predict_digit,
    preprocess_canvas_image,
)

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "mnist_cnn.keras"


@st.cache_resource
def load_trained_model() -> keras.Model:
    """Load the trained model once and reuse it across Streamlit reruns."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Trained model not found at {MODEL_PATH}. Complete model training first."
        )
    return keras.models.load_model(MODEL_PATH)


def main() -> None:
    st.set_page_config(
        page_title="AI Handwritten Digit Recognition",
        page_icon="✍️",
        layout="centered",
    )
    st.title("AI Handwritten Digit Recognition")
    st.write(
        "Draw a digit from **0 to 9** and the trained CNN will predict what you wrote."
    )
    st.caption(
        "This project uses a convolutional neural network trained on the MNIST dataset."
    )

    try:
        model = load_trained_model()
    except FileNotFoundError as error:
        st.error(str(error))
        st.stop()

    st.subheader("Draw your digit")
    st.write("Use your mouse or touchscreen to draw one large digit in the white area.")
    if "canvas_revision" not in st.session_state:
        st.session_state.canvas_revision = 0

    canvas_result = st_canvas(
        fill_color="#000000",
        stroke_width=20,
        stroke_color="#000000",
        background_color="#FFFFFF",
        update_streamlit=True,
        height=400,
        width=600,
        drawing_mode="freedraw",
        display_toolbar=True,
        key=f"digit_canvas_{st.session_state.canvas_revision}",
    )

    clear_column, predict_column = st.columns(2)
    clear_clicked = clear_column.button("Clear", use_container_width=True)
    predict_clicked = predict_column.button(
        "Predict digit",
        type="primary",
        use_container_width=True,
    )

    if clear_clicked:
        st.session_state.canvas_revision += 1
        st.session_state.pop("digit_prediction", None)
        st.rerun()

    if predict_clicked:
        canvas_image = getattr(canvas_result, "image_data", None)
        canvas_data = getattr(canvas_result, "json_data", None)
        if not canvas_has_drawing(canvas_data):
            st.session_state.pop("digit_prediction", None)
            st.warning("The canvas is empty. Draw a digit before predicting.")
        else:
            if canvas_image is None:
                st.error("Could not read the drawing. Please draw the digit again.")
            else:
                model_input = preprocess_canvas_image(canvas_image)
                if model_input is None:
                    st.session_state.pop("digit_prediction", None)
                    st.warning("The canvas is empty. Draw a digit before predicting.")
                else:
                    digit, probabilities = predict_digit(model, model_input)
                    st.session_state.digit_prediction = {
                        "digit": digit,
                        "probabilities": probabilities.tolist(),
                    }

    prediction = st.session_state.get("digit_prediction")
    if prediction is not None:
        digit = prediction["digit"]
        probabilities = np.asarray(prediction["probabilities"], dtype=np.float32)
        confidence = float(probabilities[digit])

        st.divider()
        st.subheader("Prediction")
        result_column, confidence_column = st.columns(2)
        result_column.metric("Predicted digit", str(digit))
        confidence_column.metric("Confidence", f"{confidence:.2%}")
        st.write("Probability for each digit")
        st.bar_chart(
            {
                "Digit": list(range(10)),
                "Probability": probabilities,
            },
            x="Digit",
            y="Probability",
            x_label="Digit",
            y_label="Probability",
            height=300,
        )


if __name__ == "__main__":
    main()
