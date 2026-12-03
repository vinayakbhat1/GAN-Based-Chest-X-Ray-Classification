# GAN-Based Chest X-Ray Classification using Conditional DCGAN and CNN

## Project Overview

This project investigates the use of Generative Adversarial Networks (GANs) for addressing class imbalance in medical image classification. It focuses on generating synthetic NORMAL chest X-ray images using a Conditional Deep Convolutional GAN (DCGAN) and evaluating whether these synthetic images can improve the classification performance of a Convolutional Neural Network (CNN).

The project uses the PneumoniaMNIST dataset to classify chest X-ray images into two categories: NORMAL and PNEUMONIA.

Two classification approaches are compared:

- **Method A – Real Data Only:** CNN trained using original training images.
- **Method B – Real + GAN Augmentation:** CNN trained using original images supplemented with GAN-generated NORMAL images.

Both approaches are evaluated using the same real validation and test datasets across six random seeds. An interactive Streamlit dashboard is also developed to visualize GAN-generated images, training performance, and classification results.

## Problem Statement

Medical image datasets often suffer from class imbalance, where one category has significantly fewer training samples than another. This can cause classification models to favor the majority class and perform poorly when identifying minority-class samples.

This project explores whether generating synthetic NORMAL chest X-ray images through a Conditional DCGAN can improve minority-class representation and enhance CNN classification performance.

## Project Objectives

- Implement a Conditional DCGAN to generate synthetic NORMAL chest X-ray images.
- Address class imbalance through GAN-based synthetic data augmentation.
- Develop a CNN model for binary chest X-ray classification.
- Compare classification performance with and without GAN-generated images.
- Evaluate models using accuracy, balanced accuracy, and class-wise recall.
- Develop an interactive Streamlit dashboard for experimental result visualization.

## Dataset

**Dataset:** PneumoniaMNIST (MedMNIST)

| Attribute | Description |
|---|---|
| Image resolution | 64 × 64 pixels |
| Image format | Grayscale |
| Classification type | Binary classification |
| Class 0 | NORMAL |
| Class 1 | PNEUMONIA |
| Training data | Stratified 10% of official training split |
| Validation data | Complete official validation split |
| Test data | 624 real chest X-ray images |

Synthetic images are used only during classifier training. Validation and testing are performed using real images to maintain a consistent evaluation process.

## Methodology

### 1. Data Preprocessing
- Loaded the PneumoniaMNIST dataset.
- Normalized and converted images into tensors.
- Prepared stratified training, validation, and test datasets.

### 2. Conditional DCGAN Implementation

Implemented a Conditional Deep Convolutional GAN consisting of two neural networks:

**Generator**
- Takes a 100-dimensional random noise vector and class label as input.
- Uses transposed convolutional layers, Batch Normalization, and ReLU activation.
- Generates synthetic 64 × 64 grayscale chest X-ray images.

**Discriminator**
- Receives real or generated images along with their class labels.
- Uses convolutional layers and LeakyReLU activation.
- Learns to distinguish real images from generated images.

### 3. Synthetic Image Generation

The trained Generator produces additional NORMAL chest X-ray images to supplement the minority class in the original training dataset.

### 4. CNN Classification

A CNN architecture with three convolutional layers containing 32, 64, and 128 filters is implemented.

The architecture also incorporates:
- Max Pooling
- Adaptive Average Pooling
- Dropout
- Final classification layer
- Weighted Cross-Entropy Loss

### 5. Experimental Comparison

Two approaches are evaluated:

- **Method A:** CNN trained using real images only.
- **Method B:** CNN trained using real images and GAN-generated NORMAL images.

Both approaches are evaluated across six random seeds (0–5), with results reported as mean and standard deviation.

## Experimental Results

The following results are obtained from the final experiments documented in the project report.

| Evaluation Metric | Method A (Real Only) | Method B (Real + GAN) |
|---|---:|---:|
| Accuracy | 86.0% ± 1.3% | 87.8% ± 0.9% |
| Balanced Accuracy | 82.3% ± 1.8% | 84.7% ± 1.4% |
| NORMAL Recall | 67.5% ± 3.9% | 72.2% ± 3.4% |
| PNEUMONIA Recall | 97.1% ± 0.6% | 97.1% ± 0.7% |

### Key Findings

- GAN augmentation achieved a mean accuracy improvement of **1.79 percentage points** over the real-only baseline, as reported in the experiments.
- Balanced accuracy improved from 82.3% to 84.7%.
- NORMAL class recall increased from 67.5% to 72.2%.
- PNEUMONIA recall remained approximately unchanged at 97.1%.

These findings suggest that GAN-generated synthetic images can improve minority-class recognition under the selected experimental conditions.

## Streamlit Dashboard

An interactive Streamlit dashboard was developed to visualize the experimental workflow and results.

The dashboard contains six sections:

1. Project Overview
2. Methodology
3. Generated Images
4. GAN Training Analysis
5. Model Comparison
6. Final Conclusions

The dashboard loads saved experimental outputs, including result CSV files, GAN training losses, and generated image samples, without retraining the models.

## Technologies Used

- **Programming Language:** Python
- **Deep Learning Framework:** PyTorch
- **Generative Models:** Conditional DCGAN
- **Classification Model:** Convolutional Neural Network (CNN)
- **Data Processing:** NumPy, Pandas
- **Machine Learning:** Scikit-learn
- **Visualization:** Matplotlib, Plotly
- **Dashboard:** Streamlit
- **Dataset:** PneumoniaMNIST (MedMNIST)

## Project Structure

```text
GAN-Based-Chest-X-Ray-Classification/
│
├── GAN_Chest_Xray_Artifacts/
│   ├── Saved experimental results
│   ├── GAN training outputs
│   └── Generated image samples
│
├── app.py
├── GAN Project.ipynb
├── pneumonia_mnist_64.npz
├── requirements.txt
└── README.md
```

## Installation and Execution

### 1. Clone the Repository

```bash
git clone https://github.com/vinayakbhat1/GAN-Based-Chest-X-Ray-Classification.git
```

### 2. Navigate to the Project Directory

```bash
cd GAN-Based-Chest-X-Ray-Classification
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Dashboard

```bash
streamlit run app.py
```

The dashboard will open in your browser.

**Note:** The dashboard uses saved experimental artifacts generated during the Google Colab experiments. Running the Jupyter notebook separately may produce different experimental results because of variations in training and random initialization.

## Limitations

- Only 10% of the official training dataset was used.
- Images have a relatively low resolution of 64 × 64 pixels.
- Classification is limited to NORMAL and PNEUMONIA categories.
- GAN-generated images may contain visual artifacts.
- Evaluation uses a single official test split.
- The system is experimental and has not been clinically validated.

## Future Scope

- Experiment with larger medical imaging datasets.
- Generate higher-resolution synthetic images.
- Explore advanced GAN architectures.
- Compare additional CNN architectures.
- Evaluate synthetic image quality using dedicated metrics.
- Test model generalization on independent datasets.
- Extend dashboard functionality with additional analytical features.

## Disclaimer

This project is developed for academic and experimental purposes only. It is not a clinically validated diagnostic system and should not be used for medical diagnosis or treatment decisions.

## Author

**Vinayak Bhat**

B.Tech – Computer Engineering (Data Science)

J.C. Bose University of Science and Technology, YMCA, Faridabad

**GitHub:** https://github.com/vinayakbhat1
