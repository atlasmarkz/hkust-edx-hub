"""
Logistic Regression with Gradient Descent and Backtracking Line Search
for MNIST Binary Classification (Digits 3 vs 8)
"""

import numpy as np
import pandas as pd
from typing import Tuple, List, Dict
import time


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Sigmoid function with numerical stability."""
    # Clip z to prevent overflow
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))


def compute_loss(X: np.ndarray, y: np.ndarray, w: np.ndarray, lambda_reg: float) -> float:
    """
    Compute the regularized logistic loss function.
    f(w) = (1/n) * sum(log(1 + exp(-y_i * w^T x_i))) + (lambda/2) * ||w||^2
    """
    n = X.shape[0]
    z = y * (X @ w)
    # Numerically stable computation
    loss = np.mean(np.log(1 + np.exp(-z)))
    reg_term = (lambda_reg / 2) * np.sum(w ** 2)
    return loss + reg_term


def compute_gradient(X: np.ndarray, y: np.ndarray, w: np.ndarray, lambda_reg: float) -> np.ndarray:
    """
    Compute the gradient of the regularized logistic loss.
    grad_f(w) = -(1/n) * sum(y_i * x_i / (1 + exp(y_i * w^T x_i))) + lambda * w
    """
    n = X.shape[0]
    z = y * (X @ w)
    # Compute sigmoid of -z
    sigma = sigmoid(-z)
    # Gradient computation
    grad = -(1/n) * (X.T @ (y * sigma)) + lambda_reg * w
    return grad


def backtracking_line_search(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    grad: np.ndarray,
    lambda_reg: float,
    alpha: float = 1.0,
    rho: float = 0.5,
    c: float = 1e-4
) -> float:
    """
    Backtracking line search with Armijo-Goldstein condition.
    Find step size t such that:
    f(w - t*grad) <= f(w) - c*t*||grad||^2
    """
    f_w = compute_loss(X, y, w, lambda_reg)
    grad_norm_sq = np.sum(grad ** 2)

    t = alpha
    while True:
        w_new = w - t * grad
        f_new = compute_loss(X, y, w_new, lambda_reg)

        # Armijo-Goldstein condition
        if f_new <= f_w - c * t * grad_norm_sq:
            break

        t *= rho

        # Prevent infinite loop
        if t < 1e-10:
            break

    return t


def gradient_descent(
    X: np.ndarray,
    y: np.ndarray,
    lambda_reg: float,
    max_iter: int = 1000,
    tol: float = 1e-6,
    verbose: bool = False
) -> Tuple[np.ndarray, List[float]]:
    """
    Gradient descent with backtracking line search.
    Returns: (optimal weights, loss history)
    """
    n, d = X.shape
    w = np.zeros(d)
    loss_history = []

    for iteration in range(max_iter):
        # Compute gradient
        grad = compute_gradient(X, y, w, lambda_reg)

        # Backtracking line search for step size
        step_size = backtracking_line_search(X, y, w, grad, lambda_reg)

        # Update weights
        w_new = w - step_size * grad

        # Compute loss
        loss = compute_loss(X, y, w_new, lambda_reg)
        loss_history.append(loss)

        # Check convergence
        if np.linalg.norm(w_new - w) < tol:
            if verbose:
                print(f"Converged at iteration {iteration}")
            break

        w = w_new

        if verbose and iteration % 100 == 0:
            print(f"Iteration {iteration}: Loss = {loss:.6f}, Step size = {step_size:.6f}")

    return w, loss_history


def predict(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Predict labels using the trained model."""
    return np.sign(X @ w)


def compute_accuracy(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    """Compute classification accuracy."""
    predictions = predict(X, w)
    return np.mean(predictions == y)


def leave_one_out_cv(
    X: np.ndarray,
    y: np.ndarray,
    lambda_values: List[float],
    max_iter: int = 500,
    verbose: bool = False
) -> Tuple[float, Dict[float, float]]:
    """
    Leave-One-Out Cross-Validation for selecting optimal lambda.
    Returns: (best_lambda, cv_scores)
    """
    n = X.shape[0]
    cv_scores = {}

    for lambda_reg in lambda_values:
        if verbose:
            print(f"Testing lambda = {lambda_reg:.6f}")

        errors = 0

        for i in range(n):
            # Leave out the i-th sample
            X_train = np.delete(X, i, axis=0)
            y_train = np.delete(y, i, axis=0)
            X_val = X[i:i+1]
            y_val = y[i]

            # Train on n-1 samples
            w, _ = gradient_descent(X_train, y_train, lambda_reg, max_iter=max_iter, verbose=False)

            # Predict on left-out sample
            prediction = predict(X_val, w)[0]
            if prediction != y_val:
                errors += 1

        cv_error = errors / n
        cv_scores[lambda_reg] = cv_error

        if verbose:
            print(f"  CV Error: {cv_error:.4f}")

    # Find best lambda (minimum CV error)
    best_lambda = min(cv_scores, key=cv_scores.get)

    return best_lambda, cv_scores


def load_mnist_data(train_path: str, test_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load MNIST data and filter for digits 3 and 8.
    Labels: 3 -> -1, 8 -> +1
    """
    # Load training data
    train_df = pd.read_csv(train_path)

    # Filter for digits 3 and 8
    train_3 = train_df[train_df['label'] == 3]
    train_8 = train_df[train_df['label'] == 8]

    # Sample 1000 from each class
    train_3 = train_3.sample(n=1000, random_state=42)
    train_8 = train_8.sample(n=1000, random_state=42)

    # Combine and shuffle
    train_data = pd.concat([train_3, train_8]).sample(frac=1, random_state=42)

    # Extract features and labels
    X_train = train_data.drop('label', axis=1).values
    y_train = train_data['label'].values

    # Convert labels: 3 -> -1, 8 -> +1
    y_train = np.where(y_train == 3, -1, 1)

    # Normalize features to [0, 1]
    X_train = X_train / 255.0

    # Add bias term
    X_train = np.column_stack([np.ones(X_train.shape[0]), X_train])

    # Load test data
    test_df = pd.read_csv(test_path)

    # Filter for digits 3 and 8
    test_3 = test_df[test_df['label'] == 3]
    test_8 = test_df[test_df['label'] == 8]

    # Combine
    test_data = pd.concat([test_3, test_8]).sample(frac=1, random_state=42)

    # Extract features and labels
    X_test = test_data.drop('label', axis=1).values
    y_test = test_data['label'].values

    # Convert labels: 3 -> -1, 8 -> +1
    y_test = np.where(y_test == 3, -1, 1)

    # Normalize features
    X_test = X_test / 255.0

    # Add bias term
    X_test = np.column_stack([np.ones(X_test.shape[0]), X_test])

    return X_train, y_train, X_test, y_test


def approximate_loocv(
    X: np.ndarray,
    y: np.ndarray,
    lambda_values: List[float],
    n_folds: int = 5,
    max_iter: int = 500,
    verbose: bool = False
) -> Tuple[float, Dict[float, float]]:
    """
    Approximate LOOCV using k-fold cross-validation (faster alternative).
    """
    from sklearn.model_selection import KFold

    cv_scores = {}
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)

    for lambda_reg in lambda_values:
        if verbose:
            print(f"Testing lambda = {lambda_reg:.6f}")

        fold_errors = []

        for train_idx, val_idx in kf.split(X):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            # Train on k-1 folds
            w, _ = gradient_descent(X_train, y_train, lambda_reg, max_iter=max_iter, verbose=False)

            # Validate on remaining fold
            predictions = predict(X_val, w)
            error = np.mean(predictions != y_val)
            fold_errors.append(error)

        cv_error = np.mean(fold_errors)
        cv_scores[lambda_reg] = cv_error

        if verbose:
            print(f"  CV Error: {cv_error:.4f}")

    best_lambda = min(cv_scores, key=cv_scores.get)
    return best_lambda, cv_scores


def main():
    """Main execution function."""
    print("=" * 60)
    print("Logistic Regression with Gradient Descent")
    print("MNIST Binary Classification: Digits 3 vs 8")
    print("=" * 60)

    # File paths (adjust as needed)
    train_path = "mnist_train.csv"
    test_path = "mnist_test.csv"

    print("\n1. Loading MNIST dataset...")
    try:
        X_train, y_train, X_test, y_test = load_mnist_data(train_path, test_path)
        print(f"   Training set: {X_train.shape[0]} samples, {X_train.shape[1]} features")
        print(f"   Test set: {X_test.shape[0]} samples")
        print(f"   Class distribution in training: {-1}: {np.sum(y_train == -1)}, {1}: {np.sum(y_train == 1)}")
    except FileNotFoundError:
        print(f"   Error: Could not find data files.")
        print(f"   Please ensure '{train_path}' and '{test_path}' are in the current directory.")
        return

    print("\n2. Hyperparameter Tuning using Cross-Validation...")
    # Test different lambda values (logarithmic scale)
    lambda_values = [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0]

    # Use approximate LOOCV with 5-fold CV for efficiency
    print("   Using 5-fold cross-validation (approximation of LOOCV)...")
    start_time = time.time()
    best_lambda, cv_scores = approximate_loocv(
        X_train, y_train, lambda_values,
        n_folds=5, max_iter=500, verbose=True
    )
    cv_time = time.time() - start_time

    print(f"\n   Cross-validation completed in {cv_time:.2f} seconds")
    print(f"   Best lambda: {best_lambda}")
    print("   CV Scores:")
    for lam, score in sorted(cv_scores.items()):
        marker = " <-- best" if lam == best_lambda else ""
        print(f"     lambda={lam:.4f}: CV error = {score:.4f}{marker}")

    print("\n3. Training final model with best lambda...")
    start_time = time.time()
    w_optimal, loss_history = gradient_descent(
        X_train, y_train, best_lambda,
        max_iter=1000, tol=1e-6, verbose=True
    )
    train_time = time.time() - start_time

    print(f"\n   Training completed in {train_time:.2f} seconds")
    print(f"   Final training loss: {loss_history[-1]:.6f}")
    print(f"   Number of iterations: {len(loss_history)}")

    # Training accuracy
    train_accuracy = compute_accuracy(X_train, y_train, w_optimal)
    print(f"   Training accuracy: {train_accuracy:.4f}")

    print("\n4. Evaluating on test set...")
    test_accuracy = compute_accuracy(X_test, y_test, w_optimal)
    test_predictions = predict(X_test, w_optimal)

    # Confusion matrix
    tp = np.sum((test_predictions == 1) & (y_test == 1))  # True positive (8 correctly classified)
    tn = np.sum((test_predictions == -1) & (y_test == -1))  # True negative (3 correctly classified)
    fp = np.sum((test_predictions == 1) & (y_test == -1))  # False positive
    fn = np.sum((test_predictions == -1) & (y_test == 1))  # False negative

    print(f"\n   Test Results:")
    print(f"   Total test samples: {len(y_test)}")
    print(f"   Correct predictions: {int(test_accuracy * len(y_test))}")
    print(f"   Test accuracy (success rate): {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
    print(f"\n   Confusion Matrix:")
    print(f"                    Predicted")
    print(f"                  -1      +1")
    print(f"   Actual  -1     {tn:4d}    {fp:4d}")
    print(f"           +1     {fn:4d}    {tp:4d}")

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1_score = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    print(f"\n   Precision: {precision:.4f}")
    print(f"   Recall: {recall:.4f}")
    print(f"   F1-Score: {f1_score:.4f}")

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Best regularization parameter (lambda): {best_lambda}")
    print(f"Test accuracy (success rate): {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
    print(f"Training iterations: {len(loss_history)}")
    print(f"Final training loss: {loss_history[-1]:.6f}")

    return {
        'best_lambda': best_lambda,
        'cv_scores': cv_scores,
        'test_accuracy': test_accuracy,
        'train_accuracy': train_accuracy,
        'loss_history': loss_history,
        'weights': w_optimal,
        'confusion_matrix': {'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn}
    }


if __name__ == "__main__":
    results = main()
