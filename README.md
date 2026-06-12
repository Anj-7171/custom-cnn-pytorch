# Custom CNN in PyTorch

A custom Convolutional Neural Network (CNN) implementation built using PyTorch for image classification tasks. This project demonstrates the complete deep learning pipeline, including data preprocessing, model design, training, evaluation, and prediction.

## Overview

Convolutional Neural Networks (CNNs) are one of the most effective architectures for computer vision tasks. This project implements a custom CNN architecture from scratch using PyTorch and trains it on an image dataset for classification.

The objective of this project is to understand the internal workings of CNNs rather than relying solely on pre-trained models.

---

## Features

- Custom CNN architecture built from scratch
- Image preprocessing and augmentation
- Training and validation pipeline
- Performance evaluation
- GPU support using PyTorch
- Model checkpoint saving and loading
- Prediction on unseen images

---

## Project Structure

```text
custom-cnn-pytorch/
│
├── data/                   # Dataset
├── models/                 # CNN architecture
├── outputs/                # Results and predictions
├── checkpoints/            # Saved model weights
├── notebooks/              # Jupyter notebooks
├── train.py                # Training script
├── test.py                 # Evaluation script
├── predict.py              # Inference script
├── requirements.txt
└── README.md
```

---

## CNN Architecture

The network consists of:

1. Convolution Layers
2. ReLU Activation Functions
3. Max Pooling Layers
4. Fully Connected Layers
5. Softmax Output Layer

### Architecture Flow

```text
Input Image
      ↓
Convolution Layer
      ↓
ReLU
      ↓
Max Pooling
      ↓
Convolution Layer
      ↓
ReLU
      ↓
Max Pooling
      ↓
Flatten
      ↓
Fully Connected Layer
      ↓
Output Classes
```

---

## Dataset

The model can be trained on any image classification dataset such as:

- CIFAR-10
- MNIST
- Fashion-MNIST
- Custom datasets

Dataset images are automatically preprocessed before training.

---

## Installation

Clone the repository:

```bash
git clone https://github.com/Anj-7171/custom-cnn-pytorch.git
cd custom-cnn-pytorch
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Training

Run the training script:

```bash
python train.py
```

During training:

- Training loss is monitored
- Validation accuracy is calculated
- Best model weights are saved

---

## Evaluation

Evaluate the trained model:

```bash
python test.py
```

Metrics reported include:

- Accuracy
- Loss
- Confusion Matrix
- Classification Report

---

## Inference

Predict on a new image:

```bash
python predict.py --image sample.jpg
```

Example output:

```text
Predicted Class: Cat
Confidence: 98.4%
```

---

## Hyperparameters

| Parameter | Value |
|------------|---------|
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Batch Size | 32 |
| Epochs | 20 |
| Loss Function | CrossEntropyLoss |

---

## Results

| Metric | Score |
|----------|----------|
| Training Accuracy | XX% |
| Validation Accuracy | XX% |
| Test Accuracy | XX% |

Replace the values above with your experimental results.

---

## Applications

- Object Recognition
- Medical Image Classification
- Face Recognition
- Vehicle Detection
- Agricultural Disease Detection
- General Image Classification

---

## Future Improvements

- Add Batch Normalization
- Add Residual Connections
- Implement Transfer Learning
- Hyperparameter Optimization
- Deploy as a Web Application

---

## Technologies Used

- Python
- PyTorch
- NumPy
- Matplotlib
- Scikit-learn

---

## Learning Outcomes

Through this project, the following concepts were explored:

- Convolution Operations
- Feature Extraction
- Pooling Techniques
- Backpropagation
- Optimization Algorithms
- Deep Learning Model Training

---

## Author

**Anjana Nair**

GitHub: :contentReference[oaicite:0]{index=0}

---

## License

This project is intended for educational and research purposes.
