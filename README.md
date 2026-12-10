# AI Handwritten Digit Recognition

A beginner-friendly web application that allows users to draw handwritten digits (0–9) and predicts the digit using a Convolutional Neural Network (CNN) trained on the MNIST dataset.

## Features

- Draw handwritten digits using an interactive canvas.
- Predict digits from 0 to 9 using a trained CNN model.
- Display prediction confidence.
- Show probability scores for all ten digits.
- Preprocess drawings into MNIST-compatible 28×28 images.
- Clear the canvas and draw again.

## Model Performance

- Dataset: MNIST
- Training samples: 60,000
- Testing samples: 10,000
- Model: Convolutional Neural Network (CNN)
- Test accuracy: **98.97%**

*Note: Accuracy on user-drawn digits may vary depending on handwriting style and drawing quality.*

## Technology Stack

- Python 3.11.18
- TensorFlow / Keras
- Convolutional Neural Network (CNN)
- MNIST dataset
- NumPy and Pillow
- Streamlit
- streamlit-drawable-canvas
- Matplotlib
- scikit-learn

## Project Structure

```text
AI Handwritten/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   └── mnist_samples.png
│
├── models/
│   ├── mnist_cnn.keras
│   └── training_history.json
│
├── reports/
│   ├── accuracy.png
│   ├── loss.png
│   ├── confusion_matrix.png
│   └── classification_report.txt
│
├── src/
│   ├── __init__.py
│   ├── cnn_model.py
│   ├── digit_recognition.py
│   ├── mnist_data.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   └── explore_mnist.py
│
└── tests/
    ├── test_cnn_model.py
    ├── test_digit_recognition.py
    └── test_mnist_data.py
```

## Installation and Setup

### 1. Clone the repository

```powershell
git clone https://github.com/GogulAananth30/AI-Handwritten-Digit-Recognition.git
```

### 2. Navigate to the project directory

```powershell
cd AI-Handwritten-Digit-Recognition
```

### 3. Create a virtual environment

```powershell
uv venv --python 3.11
```

### 4. Activate the environment

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```powershell
uv pip install -r requirements.txt
```

## Run the Application

Start the Streamlit application:

```powershell
python -m streamlit run app.py
```

Alternatively, without activating the environment:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL displayed in the terminal, usually:

```text
http://localhost:8501
```

## How It Works

1. The user draws a handwritten digit on the Streamlit canvas.
2. The application converts the drawing into a grayscale image.
3. The image is inverted to match the MNIST format (white digit on a black background).
4. The digit is cropped and resized proportionally into a 20×20 region.
5. The digit is centered on a black 28×28 image.
6. Pixel values are normalized between 0 and 1.
7. The trained CNN model predicts the digit.
8. The application displays the predicted digit, confidence, and probability distribution.

## Run Tests

Execute the automated test suite:

```powershell
python -m unittest discover -s tests -v
```

## Future Improvements

- Improve prediction accuracy on different handwriting styles.
- Support uploading handwritten digit images.
- Add prediction history.
- Improve the user interface and visualization.

## Author

**Gogul Aananth Y**

GitHub: [GogulAananth30](https://github.com/GogulAananth30)
