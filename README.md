# AI Handwritten Digit Recognition

A beginner-friendly application that lets you draw a handwritten digit and uses a convolutional neural network (CNN), trained on MNIST, to predict the digit from 0 to 9.

## Technology

- Python 3.11.18
- TensorFlow / Keras CNN
- MNIST dataset
- NumPy and Pillow for image processing
- Streamlit and `streamlit-drawable-canvas` for the web application
- Matplotlib and scikit-learn for model evaluation

## Project structure

- `app.py` — Streamlit drawing and prediction interface.
- `src/digit_recognition.py` — canvas conversion, preprocessing, and model inference helpers.
- `src/mnist_data.py` — MNIST loading and shared image preprocessing.
- `src/cnn_model.py` — CNN architecture.
- `src/train_model.py` — model training workflow.
- `src/evaluate_model.py` — test-set evaluation and report generation.
- `models/mnist_cnn.keras` — trained CNN loaded by the application.
- `reports/` — training plots, confusion matrix, and classification report.
- `tests/` — automated tests.

## Run the application

Open PowerShell in the project directory and activate the existing environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Then launch Streamlit:

```powershell
python -m streamlit run app.py
```

Alternatively, run without activating the environment:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The application loads `models/mnist_cnn.keras` once using Streamlit's resource cache. Draw one large digit on the white canvas, then select **Predict digit**. **Clear** resets the drawing. The prediction view shows the most likely digit, its confidence, and probabilities for digits 0 through 9.

Canvas processing converts the input to grayscale, inverts the dark strokes to MNIST's white-on-black style, crops the digit, resizes it proportionally into a 20×20 region, centers it on a black 28×28 image, and normalizes it to `[0, 1]` with shape `(1, 28, 28, 1)`.

## Run tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
