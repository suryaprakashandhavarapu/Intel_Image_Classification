# Intel Scene Image Classification using CNN

## Overview

This project implements a Convolutional Neural Network (CNN) using TensorFlow and Keras to classify natural scene images into six categories:

* Buildings
* Forest
* Glacier
* Mountain
* Sea
* Street

The model is trained on the Intel Image Classification Dataset and can predict the class of unseen images along with confidence scores.

---

## Dataset

Intel Natural Scenes Dataset

Classes:

* Buildings
* Forest
* Glacier
* Mountain
* Sea
* Street

Training Images: 14,034

---

## Technologies Used

* Python
* TensorFlow
* Keras
* NumPy
* Matplotlib
* Scikit-Learn
* Seaborn
* Pillow

---

## Project Structure

```text
Intel-Image-Classification/

dataset/
models/
results/

train.py
predict.py
evaluate.py

requirements.txt
README.md
```

---

## Features

* CNN-based image classification
* Batch Normalization
* Dropout Regularization
* Early Stopping
* Model Saving
* Single Image Prediction
* Confidence Score Prediction
* Top-3 Predictions
* Confusion Matrix
* Classification Report
* Accuracy and Loss Visualization

---

## How To Run

Install Dependencies

```bash
pip install -r requirements.txt
```

Train Model

```bash
python train.py
```

Predict Image

```bash
python predict.py
```

Evaluate Model

```bash
python evaluate.py
```

---

## Future Enhancements

* Data Augmentation
* Transfer Learning using MobileNetV2
* Streamlit Deployment
* Model Explainability

---

## Author

Andhavarapu Surya Prakash
B.Tech Artificial Intelligence and Data Science
Koneru Lakshmaiah University

```
```
