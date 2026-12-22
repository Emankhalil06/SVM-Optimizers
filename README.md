# Assignment 4 – Support Vector Machine (SVM) with Five Optimizers

## 1. Project Overview

This project implements a Support Vector Machine (SVM) for multiclass classification using the Dry Bean Dataset.

The main objective is to compare the performance of five different optimization algorithms when training an SVM model.

The five optimizers are:
1. Gradient Descent (GD)
2. Stochastic Gradient Descent (SGD)
3. Mini-Batch Gradient Descent
4. RMSProp
5. Adam

## 2. Dataset Description

**Dataset:** Dry Bean Dataset

- Total Records: 13,611
- Number of Features: 16
- Number of Classes: 7
- Target Column: `Class`

### Target Classes

- BARBUNYA
- BOMBAY
- CALI
- DERMASON
- HOROZ
- SEKER
- SIRA

## 3. Data Preprocessing

The following preprocessing steps were applied:

- Loaded the dataset using Pandas.
- Separated input features (X) from the target variable (y).
- Applied Label Encoding to convert class names into numerical labels.
- Split the dataset into 80% training data and 20% testing data.
- Used stratified splitting to preserve class proportions.
- Applied StandardScaler to standardize numerical features.
- Fitted the scaler on training data only to prevent data leakage.

## 4. SVM Implementation

### Multiclass Classification

Since SVM is naturally a binary classifier, the **One-vs-Rest (OVR)** strategy was used to handle the seven classes.

This approach trains seven binary classifiers. Each classifier distinguishes one class from all the remaining classes.

The final prediction is selected based on the highest decision score.

### RBF Kernel

The project uses the Radial Basis Function (RBF) Kernel to capture nonlinear relationships between data points.

Kernel formula:

K(x, z) = exp(-gamma * ||x - z||²)

- Gamma: 0.05

### Kernel Approximation

To reduce computational cost, 2,000 landmark points were used to approximate the RBF kernel representation.

The resulting matrices were:

- K_train: (10888, 2000)
- K_test: (2723, 2000)

## 5. Loss Function and Regularization

The SVM implementation uses the Hinge Loss function:

L = max(0, 1 - y * f(x))

Regularization was also applied to control model complexity and reduce overfitting.

The regularization parameter is:

- Lambda: 0.001

## 6. Optimization Algorithms

### 1. Gradient Descent (GD)

Uses the entire training dataset to calculate the gradient and update the model parameters.

### 2. Stochastic Gradient Descent (SGD)

Updates the model parameters using one training example at a time.

### 3. Mini-Batch Gradient Descent

Updates the model parameters using small batches of training examples.

### 4. RMSProp

Uses an exponentially weighted average of squared gradients to adapt the learning rate for each parameter.

### 5. Adam

Combines momentum-based gradient estimation with adaptive learning rates.

## 7. Model Evaluation

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- Classification Report
- Confusion Matrix
- Training Loss Curves

Weighted averaging was used for Precision, Recall, and F1-Score.

## 8. Experimental Results

| Optimizer | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| GD | 89.17% | 90.41% | 89.17% | 89.30% |
| SGD | 91.77% | 92.00% | 91.77% | 91.81% |
| Mini-Batch GD | 90.82% | 90.90% | 90.82% | 90.83% |
| RMSProp | 89.61% | 90.40% | 89.61% | 89.73% |
| Adam | 12.56% | 31.98% | 12.56% | 15.85% |

### Best Result

SGD achieved the highest accuracy of **91.77%** and the highest F1-Score of **91.81%** among the recorded experiments.

Adam showed significantly lower performance under the implementation and hyperparameter settings used in this experiment.

## 9. Project Structure

The project contains five Jupyter Notebooks:

1. `01_SVM_GD.ipynb`
2. `02_SVM_SGD.ipynb`
3. `03_SVM_MiniBatch.ipynb`
4. `04_SVM_RMSProp.ipynb`
5. `05_SVM_Adam.ipynb`

Each notebook includes:
- Data preprocessing
- RBF Kernel implementation
- SVM training
- Predictions
- Evaluation metrics
- Training loss visualization
- Confusion Matrix

## 10. Technologies Used

- Python
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Jupyter Notebook

## 11. Conclusion

This project demonstrates the implementation of SVM for multiclass classification using the RBF Kernel and One-vs-Rest strategy.

Five optimization algorithms were implemented and compared.

The results show that SGD achieved the best performance in this experiment, while Adam struggled to achieve comparable results under the selected implementation settings.

The project highlights how optimization algorithms can affect the training process and classification performance of an SVM model.
