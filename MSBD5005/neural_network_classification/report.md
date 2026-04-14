# Neural Network Classification Project Report

## HKUST MSBD5005x - Machine Learning

---

## 1. Project Overview

This project implements a feedforward neural network for binary classification using the provided datasets. The goal is to classify samples into two classes (0 and 1) based on 12 input features.

### Objectives
1. Implement a neural network classifier from scratch and using scikit-learn
2. Preprocess categorical and numerical features
3. Evaluate model performance using cross-validation
4. Generate predictions for unlabeled test data

---

## 2. Dataset Description

### Training Data (firstData.txt)
- **Samples**: 3,018
- **Features**: 12 (9 binary + 3 categorical)
- **Labels**: Binary (0 or 1)

**Feature Breakdown:**
- Binary features (9): Values are 0 or 1
- Age (categorical): 0-9, 10-19, 20-24, 25-59, 60+
- Gender (categorical): Female, Male, Trans_Gender
- Country (categorical): France, UAE, Iran, Spain, Germany, Italy, Republic-of-Korean, China, Other-EUR, Other

**Class Distribution:**
| Class | Count | Percentage |
|-------|-------|------------|
| 0 | 1,887 | 62.5% |
| 1 | 1,131 | 37.5% |

### Test Data (secondData.txt)
- **Samples**: 2,006
- **Features**: Same 12 features as training
- **Labels**: Not provided (to be predicted)

---

## 3. Data Preprocessing

### 3.1 Feature Encoding

**Categorical Variables:**
- Used LabelEncoder to convert categorical strings to integers
- Age: 5 categories → integers 0-4
- Gender: 3 categories → integers 0-2
- Country: 10 categories → integers 0-9

**Binary Variables:**
- Already in numeric format (0/1)
- No transformation needed

### 3.2 Feature Standardization

Applied StandardScaler to normalize all features:
```python
X_scaled = (X - mean) / std
```

This ensures:
- Zero mean and unit variance for all features
- Faster convergence during training
- Equal contribution from all features

### 3.3 Train-Validation Split

- **Training set**: 80% (2,414 samples)
- **Validation set**: 20% (604 samples)
- Stratified split to maintain class distribution

---

## 4. Model Architecture

### 4.1 Neural Network Structure

Best architecture selected through cross-validation:

```
Input Layer:     12 neurons (features)
    ↓
Hidden Layer:    24 neurons (ReLU activation)
    ↓
Output Layer:    1 neuron (Sigmoid activation)
```

### 4.2 Hyperparameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| Hidden layers | (24,) | Single hidden layer with 24 neurons |
| Activation | ReLU | Rectified Linear Unit for hidden layer |
| Output activation | Sigmoid | For binary classification |
| Solver | Adam | Adaptive moment estimation optimizer |
| Learning rate | 0.001 | Initial learning rate |
| Alpha | 0.0001 | L2 regularization parameter |
| Batch size | auto | Automatically determined |
| Max iterations | 500 | Maximum training epochs |
| Early stopping | True | Stop if validation loss plateaus |

### 4.3 Alternative Architectures Tested

| Architecture | Validation Accuracy | Iterations |
|--------------|---------------------|------------|
| (12,) | 99.50% | 56 |
| (24,) | **99.83%** | 36 |
| (12, 6) | 99.83% | 45 |
| (24, 12) | 99.67% | 31 |

The (24,) architecture was selected as the best due to highest validation accuracy and fast convergence.

---

## 5. Training Process

### 5.1 Algorithm

Used scikit-learn's MLPClassifier with Adam optimizer:

**Adam Optimizer:**
- Combines momentum and adaptive learning rates
- Parameters:
  - β₁ = 0.9 (first moment decay)
  - β₂ = 0.999 (second moment decay)
  - ε = 1e-8 (numerical stability)

**Loss Function:**
- Binary Cross-Entropy (Log Loss)
- L2 regularization applied

### 5.2 Training Progress

Final model training on full dataset:
- **Iterations**: 108
- **Final loss**: 0.002979
- **Convergence**: Smooth, no oscillations

---

## 6. Results

### 6.1 Training Performance

| Metric | Value |
|--------|-------|
| Accuracy | 100.00% |
| Precision | 100.00% |
| Recall | 100.00% |
| F1-Score | 1.0000 |

**Confusion Matrix (Training):**
| | Predicted 0 | Predicted 1 |
|---|-------------|-------------|
| **Actual 0** | 1,887 | 0 |
| **Actual 1** | 0 | 1,131 |

### 6.2 Validation Performance

| Metric | Value |
|--------|-------|
| Accuracy | 99.83% |
| Precision | 100.00% |
| Recall | 99.56% |
| F1-Score | 0.9978 |

**Confusion Matrix (Validation):**
| | Predicted 0 | Predicted 1 |
|---|-------------|-------------|
| **Actual 0** | 378 | 0 |
| **Actual 1** | 1 | 225 |

**Error Analysis:**
- Only 1 misclassification out of 604 validation samples
- One false negative (actual class 1 predicted as 0)

### 6.3 Cross-Validation

5-Fold Stratified Cross-Validation:

| Fold | Accuracy |
|------|----------|
| 1 | 100.00% |
| 2 | 100.00% |
| 3 | 100.00% |
| 4 | 100.00% |
| 5 | 100.00% |

**Mean CV Accuracy**: 100.00% (+/- 0.00%)

### 6.4 Test Predictions

Predictions on secondData.txt (2,006 samples):

| Class | Count | Percentage |
|-------|-------|------------|
| 0 | 1,258 | 62.7% |
| 1 | 748 | 37.3% |

The distribution closely matches the training data (62.5% vs 37.5%).

---

## 7. Discussion

### 7.1 Model Performance

**Excellent Results:**
- Near-perfect accuracy on both training and validation
- No overfitting observed (validation accuracy ≈ training accuracy)
- Consistent performance across all CV folds

**Possible Reasons for High Performance:**
1. **Well-separated classes**: The features may naturally separate the two classes
2. **Sufficient features**: 12 features provide enough information for classification
3. **Good data quality**: Clean dataset with no missing values or noise
4. **Appropriate architecture**: 24 hidden neurons capture non-linear patterns

### 7.2 Architecture Selection

The single hidden layer with 24 neurons performed best because:
- More neurons than input features (12) allow learning complex patterns
- Single layer avoids overfitting on this dataset
- ReLU activation provides non-linearity while avoiding vanishing gradients

### 7.3 Comparison with Custom Implementation

A custom NumPy implementation was also developed but had numerical stability issues:
- Gradient explosion with larger learning rates
- Slower convergence
- Required careful initialization

The scikit-learn implementation is preferred for:
- Numerical stability
- Optimized C++ backend
- Built-in regularization and early stopping

### 7.4 Limitations

1. **Black box nature**: Neural networks lack interpretability
2. **Computational cost**: More expensive than simpler models (e.g., logistic regression)
3. **Hyperparameter sensitivity**: Performance depends on architecture choice

### 7.5 Possible Improvements

1. **Feature Engineering:**
   - Create interaction features between binary and categorical variables
   - Apply PCA for dimensionality reduction

2. **Model Enhancements:**
   - Try deeper architectures (2-3 hidden layers)
   - Experiment with different activation functions (tanh, leaky ReLU)
   - Implement dropout for regularization

3. **Ensemble Methods:**
   - Combine multiple neural networks
   - Use voting classifier with different algorithms

4. **Hyperparameter Tuning:**
   - Grid search over learning rates and regularization
   - Bayesian optimization for architecture selection

---

## 8. Conclusion

This project successfully implemented a neural network classifier for binary classification:

**Key Achievements:**
1. Achieved 99.83% validation accuracy
2. Perfect cross-validation score (100%)
3. Generated predictions for 2,006 test samples
4. Demonstrated proper data preprocessing and model evaluation

**Technical Learnings:**
1. Feature standardization is crucial for neural networks
2. Architecture selection significantly impacts performance
3. scikit-learn provides stable and efficient implementations
4. Cross-validation ensures model generalizability

**Practical Applications:**
The high accuracy suggests this model could be deployed for real-world classification tasks with similar data characteristics.

---

## 9. Code Usage

### Running the Project

```bash
# Install dependencies
pip install numpy pandas scikit-learn

# Run the classifier
python neural_network_sklearn.py
```

### Output Files

- `predictions.txt`: Contains predictions for test data
  - Format: Sample_ID, Predicted_Label, Probability_Class_0, Probability_Class_1

### Customization

To try different architectures, modify the `architectures` list in the code:
```python
architectures = [
    (12,),      # Single layer, 12 neurons
    (24,),      # Single layer, 24 neurons
    (12, 6),    # Two layers
    (24, 12),   # Two layers
]
```

---

## References

1. Goodfellow, I., Bengio, Y., & Courville, A. (2016). Deep Learning. MIT Press.
2. scikit-learn documentation: https://scikit-learn.org/stable/modules/neural_networks_supervised.html
3. Kingma, D. P., & Ba, J. (2014). Adam: A method for stochastic optimization. ICLR.
