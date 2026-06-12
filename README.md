# Cats vs Dogs Image Classification using Support Vector Machine (SVM)

[![Python Version](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Streamlit App](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg)](https://streamlit.io/)

A complete, professional machine learning project that implements an image classification pipeline to distinguish between cats and dogs using a **Support Vector Machine (SVM)** classifier in Python. This repository is structured modularly for training, evaluation, inference, and interactive deployment.

---

## 📌 Project Overview

Image classification is a fundamental computer vision task. This project uses **Support Vector Machines (SVMs)**—a robust class of supervised learning algorithms—to classify images as either **Cats (Class 0)** or **Dogs (Class 1)**. 

While Deep Learning (CNNs) is the modern standard for vision tasks, SVMs serve as a powerful baseline, demonstrating how feature engineering, dimensional preprocessing, and kernel tricks (such as RBF) resolve binary separations on structural pixel features.

### Key Features
* **Modular Pipeline:** Separate scripts for preprocessing, synthetic data generation, model training, and single-image prediction.
* **Kernel Comparison:** Experiments with both **Linear** and **RBF** (Radial Basis Function) kernels.
* **Synthetic Dataset Generator:** An out-of-the-box script to programmatically create clean, noisy shape representations of cats/dogs for testing without downloading massive files.
* **Streamlit Web Application:** A premium, fully responsive, and styled dashboard for uploading images and viewing real-time classification probability scores.
* **Jupyter Notebook:** A complete walkthrough notebook containing Exploratory Data Analysis (EDA) and pipeline explanations.

---

## 📁 Repository Structure

```
Cats vs Dogs Classifier using SVM/
│
├── dataset/                    # Dataset directory (gitignored except structure)
│   ├── train/
│   │   ├── cats/               # Cat training images (Label 0)
│   │   └── dogs/               # Dog training images (Label 1)
│   └── test/
│       ├── cats/               # Cat testing images
│       └── dogs/               # Dog testing images
│
├── models/                     # Saved binary files and metadata
│   └── svm_cat_dog_model.pkl   # Serialized best model package
│
├── notebooks/                  # Interactive exploration
│   └── Cat_Dog_Classification.ipynb
│
├── src/                        # Modular source code
│   ├── preprocess.py           # Image loading, resizing, and normalization
│   ├── train_model.py          # Model training, evaluation, and serialization
│   ├── predict.py              # CLI utility for individual image predictions
│   ├── utils.py                # Logging setup, metrics, and matplotlib plotting
│   └── generate_dummy_data.py  # Script to generate synthetic test/train data
│
├── screenshots/                # Generated visualization and UI screenshots
│   ├── confusion_matrix.png    # Heatmap of the confusion matrix
│   └── prediction_results.png  # Visual prediction grid
│
├── app.py                      # Streamlit interactive web application
├── requirements.txt            # Python package dependencies
├── README.md                   # Project documentation
└── .gitignore                  # Git exclusion rules
```

---

## 🛠️ Installation and Setup

### 1. Clone the Repository
```bash
git clone https://github.com/yourusername/Cats-vs-Dogs-Classifier-using-SVM.git
cd "Cats vs Dogs Classifier using SVM"
```

### 2. Create a Virtual Environment
It is highly recommended to isolate dependencies using a virtual environment:
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
Install the required packages listed in `requirements.txt`:
```bash
pip install -r requirements.txt
```

---

## 📊 Dataset Guidelines

This project supports two dataset layouts:
1. **Subfolder Layout (Recommended):** Organizes images into `cats/` and `dogs/` folders within `train/` and `test/` (e.g. `dataset/train/cats/`).
2. **Flat Layout:** Organizes images directly in `train/` and `test/` where filenames indicate the class (e.g. `cat.4001.jpg`, `dog.12.jpg`).

### Downloading the Real Kaggle Dataset
To train the model on the full, real-world Kaggle Dogs vs Cats dataset:
1. Download the dataset from [Kaggle Dogs vs Cats](https://www.kaggle.com/c/dogs-vs-cats/data).
2. Extract the `train.zip` and `test1.zip`.
3. Distribute the images into the `dataset/train/` and `dataset/test/` folders. You can place cats in `dataset/train/cats` and dogs in `dataset/train/dogs` to match the standard subfolder structure, or leave them in a flat folder.

### Quick Run: Generate a Synthetic Dataset
If you do not want to download the 800MB Kaggle dataset immediately, you can run our synthetic generator. It creates BGR images containing abstract geometrical representations of cats (circles with triangular ears) and dogs (squares with floppy ears) overlayed with Gaussian noise.

Run the generator using:
```bash
python src/generate_dummy_data.py
```
This will generate 160 training images and 40 testing images under the `dataset/` directory, allowing the training pipeline to run instantly.

---

## 🚀 Execution Guide

### Step 1: Train the SVM Model
To preprocess the images, train the SVM models, run comparisons, and save the best classifier:
```bash
python src/train_model.py
```
This script will:
* Load the images from the `dataset/` directory.
* Run resizing (`64x64`), grayscale conversion, normalization, and flattening.
* Train SVM with a **Linear** kernel.
* Train SVM with an **RBF** kernel.
* Choose the best-performing kernel based on testing F1-score.
* Output accuracy, precision, recall, and F1 metrics.
* Save the best model alongside metadata (image size, color space) to `models/svm_cat_dog_model.pkl`.
* Save evaluation plots under `screenshots/`.

### Step 2: Test Command-Line Prediction
To classify a single custom image using the command-line interface:
```bash
python src/predict.py --image dataset/test/cats/cat_0.png
```
Output:
```
========================================
Prediction: Cat
Confidence: 91.45%
========================================
```

### Step 3: Launch the Streamlit Web Application
To run the web app for interactive drag-and-drop image predictions:
```bash
streamlit run app.py
```
This launches a local web server (usually at `http://localhost:8501`) with a premium UI allowing you to upload `.png`, `.jpg`, or `.jpeg` files and view model confidence breakdowns immediately.

---

## 📈 Results & Evaluation

The training script generates plots analyzing the classifier's performance:

### 1. Confusion Matrix
The confusion matrix shows the accuracy of predictions for cats and dogs, tracking true positives, true negatives, false positives, and false negatives:

![Confusion Matrix](screenshots/confusion_matrix.png) *(Note: Will appear here after running `train_model.py`)*

### 2. Predictions Grid
Visual evaluation grid highlighting correct predictions in **green** and incorrect predictions in **red**:

![Prediction Grid](screenshots/prediction_results.png) *(Note: Will appear here after running `train_model.py`)*

---

## 🛠️ Technology Stack
* **Language:** Python
* **Image Processing:** OpenCV (`opencv-python`)
* **Numerical Operations:** NumPy, Pandas
* **Data Visualization:** Matplotlib, Seaborn
* **Machine Learning:** Scikit-learn
* **Model Serialization:** Joblib
* **Web UI Dashboard:** Streamlit

---

## 🔮 Future Improvements
1. **Feature Extraction:** Incorporate Histogram of Oriented Gradients (HOG) or Scale-Invariant Feature Transform (SIFT) descriptors before passing to SVM, rather than raw pixel vectors.
2. **Hyperparameter Tuning:** Conduct `GridSearchCV` to find optimal `C` and `gamma` parameters for RBF kernel.
3. **Deep Learning Transfer Learning:** Integrate pre-trained CNN structures (like ResNet or MobileNet) to extract high-level feature vectors, using the SVM strictly as the final classification head.
