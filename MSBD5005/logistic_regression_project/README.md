# Logistic Regression with Gradient Descent

Implementation of logistic regression using gradient descent with backtracking line search for MNIST binary classification (digits 3 vs 8).

## Files

| File | Description |
|------|-------------|
| `logistic_regression.py` | Main implementation with GD, backtracking line search, and cross-validation |
| `demo.py` | Demo script using synthetic data (no MNIST required) |
| `report.md` | Detailed project report with algorithm description and analysis |
| `requirements.txt` | Python dependencies |

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run Demo (Synthetic Data)

To verify the implementation without downloading MNIST:

```bash
python demo.py
```

### 3. Run on MNIST Dataset

1. Download the MNIST dataset from [Kaggle](https://www.kaggle.com/datasets/oddrationale/mnist-in-csv)
2. Place `mnist_train.csv` and `mnist_test.csv` in the same directory
3. Run:

```bash
python logistic_regression.py
```

## Algorithm Components

### Gradient Descent with Backtracking Line Search

- **Gradient Computation**: Analytical gradient of regularized logistic loss
- **Step Size Selection**: Backtracking line search with Armijo-Goldstein condition
- **Convergence**: Stops when weight change < 1e-6 or max iterations reached

### Cross-Validation

- Uses 5-fold cross-validation as an efficient approximation to LOOCV
- Tests λ values: [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0]
- Selects λ with minimum cross-validation error

### Data Preprocessing

- Normalizes pixel values to [0, 1]
- Adds bias term (column of ones)
- Relabels: digit 3 → -1, digit 8 → +1

## Expected Output

The script will output:
- Cross-validation results for each λ
- Best λ selected
- Training progress (loss at each iteration)
- Final test accuracy (success rate)
- Confusion matrix
- Precision, Recall, F1-score

## Implementation Details

### Key Functions

| Function | Description |
|----------|-------------|
| `sigmoid(z)` | Numerically stable sigmoid function |
| `compute_loss(X, y, w, λ)` | Regularized logistic loss |
| `compute_gradient(X, y, w, λ)` | Gradient of loss function |
| `backtracking_line_search(...)` | Finds step size satisfying Armijo condition |
| `gradient_descent(...)` | Main optimization loop |
| `approximate_loocv(...)` | k-fold CV for hyperparameter selection |

### Hyperparameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| λ | CV-selected | L2 regularization parameter |
| α₀ | 1.0 | Initial step size |
| ρ | 0.5 | Backtracking reduction factor |
| c | 1e-4 | Armijo condition constant |
| max_iter | 1000 | Maximum GD iterations |
| tol | 1e-6 | Convergence tolerance |

## Mathematical Formulation

### Objective Function

```
f(w) = (1/n) Σ log(1 + exp(-yᵢ wᵀxᵢ)) + (λ/2)||w||²
```

### Gradient

```
∇f(w) = -(1/n) Xᵀ(y ⊙ σ(-y ⊙ (Xw))) + λw
```

where σ(z) = 1/(1 + exp(-z)) is the sigmoid function.

### Armijo-Goldstein Condition

```
f(w - t·∇f(w)) ≤ f(w) - c·t·||∇f(w)||²
```

## Results

After running on MNIST, you should expect:
- **Test Accuracy**: ~95-98% (typical for this task)
- **Training Time**: A few minutes depending on hardware
- **Convergence**: Usually within 200-500 iterations

## Notes

- The implementation uses full gradient descent (not stochastic)
- Cross-validation can be slow; consider using fewer λ values for faster experimentation
- For production use, consider L-BFGS or SGD for faster convergence
