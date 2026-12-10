# AI Handwritten Digit Recognition

A web application that recognizes handwritten digits (0--9) using a
Convolutional Neural Network (CNN) trained on the MNIST dataset.

Users can either draw a digit on an interactive canvas or upload an
image containing a handwritten digit. The application predicts the digit
and displays its confidence score and probability distribution across
all ten classes.

## Features

-   **Draw digits:** Draw a single handwritten digit from 0 to 9 using
    the interactive canvas.
-   **Upload images:** Upload PNG, JPG, or JPEG images containing a
    handwritten digit.
-   **CNN-based prediction:** Use a trained Keras CNN to classify the
    input as one of ten digits.
-   **Prediction confidence:** Display the model's confidence score for
    the predicted class.
-   **Probability distribution:** View the predicted probabilities for
    digits 0 through 9.
-   **Image preprocessing:** Convert images into the 28 × 28 grayscale
    format expected by the model.
-   **Upload image isolation:** Use connected-component analysis on
    uploaded images to reduce small noise and distant, unrelated
    components.
-   **Canvas controls:** Clear the canvas and draw another digit.

## Model Performance

  Item               Details
  ------------------ ------------------------------------
  Dataset            MNIST handwritten digits
  Training samples   60,000
  Test samples       10,000
  Model              Convolutional Neural Network (CNN)
  Test accuracy      **98.97%**

The 98.97% result is the model's accuracy on the MNIST test set. It is
not a guarantee of the same accuracy on photographs, scans, or
user-drawn digits. Real-world results can vary with handwriting style,
image quality, lighting, background, and image positioning.

## Technology Stack

-   **Python 3.11**
-   **TensorFlow / Keras** --- CNN model training and inference
-   **NumPy** --- numerical operations and image processing
-   **Pillow (PIL)** --- image loading and manipulation
-   **Streamlit** --- web application
-   **streamlit-drawable-canvas** --- interactive drawing canvas
-   **Matplotlib** --- plots and visualizations
-   **scikit-learn** --- model evaluation utilities

## Project Structure

``` text
AI Handwritten/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   └── mnist_samples.png
├── models/
│   ├── mnist_cnn.keras
│   └── training_history.json
├── reports/
│   ├── accuracy.png
│   ├── classification_report.txt
│   ├── confusion_matrix.png
│   └── loss.png
├── src/
│   ├── __init__.py
│   ├── cnn_model.py
│   ├── digit_recognition.py
│   ├── evaluate_model.py
│   ├── explore_mnist.py
│   ├── mnist_data.py
│   └── train_model.py
└── tests/
    ├── test_app_configuration.py
    ├── test_cnn_model.py
    ├── test_digit_recognition.py
    └── test_mnist_data.py
```

## Installation and Setup (Windows PowerShell)

### 1. Clone the repository

``` powershell
git clone https://github.com/GogulAananth30/AI-Handwritten-Digit-Recognition.git
```

### 2. Open the project directory

``` powershell
cd AI-Handwritten-Digit-Recognition
```

### 3. Create a virtual environment

Using Python's built-in `venv`:

``` powershell
python -m venv .venv
```

Alternatively, if you use `uv`:

``` powershell
uv venv --python 3.11
```

### 4. Activate the virtual environment

``` powershell
.venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution for the current terminal session,
run:

``` powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
```

Then activate the environment again.

### 5. Install dependencies

``` powershell
python -m pip install -r requirements.txt
```

If you created the environment with `uv`, you can install dependencies
with:

``` powershell
uv pip install -r requirements.txt
```

## Run the Application

From the project directory, with the virtual environment activated, run:

``` powershell
python -m streamlit run app.py
```

Alternatively, run it without activating the environment:

``` powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Streamlit displays a local address in the terminal. The default address
is:

``` text
http://localhost:8501
```

## How to Use

### Draw a digit

1.  Open the **Draw Digit** section in the application.
2.  Draw one digit (0--9) on the canvas.
3.  Select the prediction control.
4.  View the predicted digit, confidence score, and probability
    distribution.
5.  Clear the canvas to draw another digit.

### Upload an image

1.  Open the **Upload Image** section.
2.  Select a PNG, JPG, or JPEG image containing one handwritten digit.
3.  View the uploaded image in the application.
4.  Select the prediction control.
5.  View the predicted digit, confidence score, and probability
    distribution.

For best results, use an image containing one clearly visible digit.
Avoid images with multiple digits, large watermarks, or substantial
background content.

## Image Preprocessing

The CNN expects a single-channel image with dimensions of 28 × 28 and
normalized pixel values in the range `[0, 1]`.

The preprocessing code is in `src/digit_recognition.py`.

### Common preprocessing steps

1.  **Grayscale conversion:** Convert the input image to grayscale.
2.  **Inversion:** Convert dark handwriting on a light background into
    bright handwriting on a dark background, matching the MNIST image
    convention.
3.  **Blank-image handling:** Detect inputs with no usable foreground
    content.
4.  **Bounding-box crop:** Crop the image around the detected
    handwriting.
5.  **Resize:** Resize the digit to fit within a 20 × 20 area while
    preserving its aspect ratio.
6.  **Center padding:** Place the resized digit on a 28 × 28 background.
7.  **Center-of-mass alignment:** Shift the digit toward the center
    based on its pixel intensity.
8.  **Normalization:** Scale pixel values to the range `[0, 1]`.
9.  **Model input formatting:** Prepare the image with the shape
    `(1, 28, 28, 1)`.

### Additional processing for uploaded images

The upload path also uses connected-component isolation. It identifies
connected foreground regions, removes small noise components, and
attempts to retain the main digit and nearby disconnected strokes while
excluding distant unrelated components.

Background normalization, adaptive thresholding, and morphological
opening are available as optional preprocessing functionality in the
source code. They are **not enabled by default** in the upload path.

The drawing canvas retains its existing preprocessing behaviour.

## Run Tests

Run the complete automated test suite from the project directory:

``` powershell
python -m unittest discover -s tests -v
```

The current test suite contains **41 tests**. It covers:

-   CNN architecture, output shape, predictions, and saved-model
    loading.
-   Image conversion and preprocessing for supported image modes.
-   Blank-image handling and input validation.
-   Center-of-mass alignment.
-   Connected-component isolation, including noise removal and
    preservation of nearby strokes.
-   Upload preprocessing configuration.
-   MNIST data loading, preprocessing, and label utilities.

A successful run ends with `OK` and reports that all 41 tests passed.

## Limitations

-   **Real-world handwriting:** The model was trained on MNIST data.
    Handwriting in uploaded photographs or user drawings may differ from
    the training data, so predictions can be incorrect.
-   **Confidence score:** Confidence represents the model's output for a
    class. It does not guarantee that the prediction is correct.
-   **Image quality:** Poor lighting, shadows, low contrast, multiple
    digits, or overlapping marks can affect predictions.
-   **Component isolation:** Connected-component processing cannot
    always separate a digit from a watermark or background object that
    touches or overlaps it.

## Author

**Gogul Aananth Y**

GitHub: [GogulAananth30](https://github.com/GogulAananth30)
