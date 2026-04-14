"""
Demo script with synthetic data to verify the logistic regression implementation.
This can be run without the MNIST dataset.
"""

import numpy as np
import matplotlib.pyplot as plt
from logistic_regression import (
    gradient_descent, compute_accuracy, predict,
    approximate_loocv, compute_loss, sigmoid
)


def generate_synthetic_data(n_samples=1000, n_features=20, random_state=42):
    """Generate synthetic binary classification data."""
    np.random.seed(random_state)

    # Generate true weights (smaller values for numerical stability)
    true_w = np.random.randn(n_features + 1) * 0.5  # +1 for bias
    true_w[0] = 0.0  # bias term

    # Generate features (smaller variance)
    X = np.random.randn(n_samples, n_features) * 0.5

    # Add bias column
    X = np.column_stack([np.ones(n_samples), X])

    # Generate labels with some noise
    logits = X @ true_w
    # Clip logits to prevent overflow
    logits = np.clip(logits, -50, 50)
    probs = sigmoid(logits)
    y = np.where(probs > 0.5, 1, -1)

    # Add some label noise
    noise_idx = np.random.choice(n_samples, size=int(0.1 * n_samples), replace=False)
    y[noise_idx] = -y[noise_idx]

    return X, y, true_w


def plot_loss_history(loss_history, title="Training Loss"):
    """Plot the loss history during training."""
    plt.figure(figsize=(10, 6))
    plt.plot(loss_history, linewidth=2)
    plt.xlabel('Iteration', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title(title, fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('loss_history.png', dpi=150)
    print("Loss history plot saved to 'loss_history.png'")


def demo_gradient_descent():
    """Demonstrate gradient descent on synthetic data."""
    print("=" * 60)
    print("Demo: Gradient Descent on Synthetic Data")
    print("=" * 60)

    # Generate data
    print("\n1. Generating synthetic data...")
    X_train, y_train, true_w = generate_synthetic_data(n_samples=1000, n_features=20)
    X_test, y_test, _ = generate_synthetic_data(n_samples=200, n_features=20, random_state=123)

    print(f"   Training samples: {X_train.shape[0]}")
    print(f"   Features: {X_train.shape[1]}")
    print(f"   Class distribution: {-1}: {np.sum(y_train == -1)}, {1}: {np.sum(y_train == 1)}")

    # Test different lambda values
    print("\n2. Testing different regularization parameters...")
    lambda_values = [0.0, 0.001, 0.01, 0.1, 1.0]

    for lambda_reg in lambda_values:
        w, loss_history = gradient_descent(
            X_train, y_train, lambda_reg,
            max_iter=500, tol=1e-6, verbose=False
        )
        train_acc = compute_accuracy(X_train, y_train, w)
        test_acc = compute_accuracy(X_test, y_test, w)
        print(f"   λ={lambda_reg:6.3f}: Iterations={len(loss_history):3d}, "
              f"Train Acc={train_acc:.4f}, Test Acc={test_acc:.4f}")

    # Detailed run with best lambda
    print("\n3. Detailed training with λ=0.01...")
    w, loss_history = gradient_descent(
        X_train, y_train, lambda_reg=0.01,
        max_iter=1000, tol=1e-6, verbose=True
    )

    print(f"\n   Final results:")
    print(f"   Iterations: {len(loss_history)}")
    print(f"   Final loss: {loss_history[-1]:.6f}")
    print(f"   Training accuracy: {compute_accuracy(X_train, y_train, w):.4f}")
    print(f"   Test accuracy: {compute_accuracy(X_test, y_test, w):.4f}")

    # Plot loss history
    try:
        plot_loss_history(loss_history, "Gradient Descent Convergence (Synthetic Data)")
    except Exception as e:
        print(f"Could not plot: {e}")


def demo_cross_validation():
    """Demonstrate cross-validation on synthetic data."""
    print("\n" + "=" * 60)
    print("Demo: Cross-Validation for Hyperparameter Tuning")
    print("=" * 60)

    # Generate data
    print("\n1. Generating synthetic data...")
    X, y, _ = generate_synthetic_data(n_samples=500, n_features=10)

    # Cross-validation
    print("\n2. Running 5-fold cross-validation...")
    lambda_values = [0.0001, 0.001, 0.01, 0.1, 1.0]

    best_lambda, cv_scores = approximate_loocv(
        X, y, lambda_values,
        n_folds=5, max_iter=300, verbose=True
    )

    print(f"\n3. Results:")
    print(f"   Best λ: {best_lambda}")
    print("   All CV scores:")
    for lam, score in sorted(cv_scores.items()):
        marker = " <-- best" if lam == best_lambda else ""
        print(f"     λ={lam:.4f}: CV error = {score:.4f}{marker}")


def demo_backtracking():
    """Demonstrate backtracking line search behavior."""
    print("\n" + "=" * 60)
    print("Demo: Backtracking Line Search")
    print("=" * 60)

    # Generate small dataset
    X, y, _ = generate_synthetic_data(n_samples=100, n_features=5)
    lambda_reg = 0.01

    # Initialize
    w = np.zeros(X.shape[1])

    print("\nStep size selection at different iterations:")

    from logistic_regression import compute_gradient, backtracking_line_search, compute_loss

    for i in range(5):
        grad = compute_gradient(X, y, w, lambda_reg)
        loss_before = compute_loss(X, y, w, lambda_reg)

        step_size = backtracking_line_search(X, y, w, grad, lambda_reg)

        w_new = w - step_size * grad
        loss_after = compute_loss(X, y, w_new, lambda_reg)

        print(f"  Iteration {i}: Step size = {step_size:.6f}, "
              f"Loss: {loss_before:.6f} -> {loss_after:.6f}")

        w = w_new


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("LOGISTIC REGRESSION IMPLEMENTATION DEMO")
    print("=" * 60)
    print("\nThis demo verifies the implementation using synthetic data.")
    print("For MNIST experiments, run: python logistic_regression.py")
    print()

    # Run demos
    demo_gradient_descent()
    demo_cross_validation()
    demo_backtracking()

    print("\n" + "=" * 60)
    print("Demo completed successfully!")
    print("=" * 60)
