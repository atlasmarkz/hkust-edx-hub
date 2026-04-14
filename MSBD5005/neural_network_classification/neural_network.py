"""
Neural Network Classification for HKUST MSBD5005x
Binary classification using feedforward neural network
"""

import numpy as np
import pandas as pd
from typing import Tuple, List
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix


class NeuralNetwork:
    """Feedforward Neural Network with backpropagation."""

    def __init__(self, layer_sizes: List[int], learning_rate: float = 0.01,
                 max_iterations: int = 1000, batch_size: int = 32,
                 activation: str = 'relu', verbose: bool = True):
        """
        Initialize neural network.

        Args:
            layer_sizes: List of layer dimensions [input, hidden1, ..., output]
            learning_rate: Learning rate for gradient descent
            max_iterations: Maximum training iterations
            batch_size: Mini-batch size
            activation: Activation function ('relu', 'sigmoid', 'tanh')
            verbose: Print training progress
        """
        self.layer_sizes = layer_sizes
        self.learning_rate = learning_rate
        self.max_iterations = max_iterations
        self.batch_size = batch_size
        self.activation = activation
        self.verbose = verbose

        # Initialize weights and biases
        np.random.seed(42)  # For reproducibility
        self.weights = []
        self.biases = []
        for i in range(len(layer_sizes) - 1):
            # Xavier initialization with smaller scale
            w = np.random.randn(layer_sizes[i], layer_sizes[i+1]) * np.sqrt(1.0 / layer_sizes[i])
            b = np.zeros((1, layer_sizes[i+1]))
            self.weights.append(w)
            self.biases.append(b)

        # Store activations and gradients for backprop
        self.activations = []
        self.z_values = []

    def _activation(self, z: np.ndarray) -> np.ndarray:
        """Apply activation function."""
        # Clip z to prevent overflow
        z = np.clip(z, -50, 50)
        if self.activation == 'relu':
            return np.maximum(0, z)
        elif self.activation == 'sigmoid':
            return 1 / (1 + np.exp(-z))
        elif self.activation == 'tanh':
            return np.tanh(z)
        else:
            raise ValueError(f"Unknown activation: {self.activation}")

    def _activation_derivative(self, z: np.ndarray, a: np.ndarray) -> np.ndarray:
        """Compute derivative of activation function."""
        if self.activation == 'relu':
            return (z > 0).astype(float)
        elif self.activation == 'sigmoid':
            return a * (1 - a)
        elif self.activation == 'tanh':
            return 1 - a ** 2
        else:
            raise ValueError(f"Unknown activation: {self.activation}")

    def forward(self, X: np.ndarray) -> np.ndarray:
        """Forward propagation."""
        self.activations = [X]
        self.z_values = []

        current = X
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            z = current @ w + b
            # Clip z to prevent overflow
            z = np.clip(z, -50, 50)
            self.z_values.append(z)

            # Output layer uses sigmoid for binary classification
            if i == len(self.weights) - 1:
                current = 1 / (1 + np.exp(-z))
            else:
                current = self._activation(z)

            self.activations.append(current)

        return current

    def backward(self, X: np.ndarray, y: np.ndarray, y_pred: np.ndarray) -> Tuple[List, List]:
        """Backward propagation."""
        m = X.shape[0]

        # Output layer gradient
        dz = y_pred - y.reshape(-1, 1)
        dw = (self.activations[-2].T @ dz) / m
        db = np.mean(dz, axis=0, keepdims=True)

        weight_grads = [dw]
        bias_grads = [db]

        # Hidden layers gradients
        for i in range(len(self.weights) - 2, -1, -1):
            dz = dz @ self.weights[i+1].T
            dz *= self._activation_derivative(self.z_values[i], self.activations[i+1])

            dw = (self.activations[i].T @ dz) / m
            db = np.mean(dz, axis=0, keepdims=True)

            weight_grads.insert(0, dw)
            bias_grads.insert(0, db)

        return weight_grads, bias_grads

    def update_weights(self, weight_grads: List, bias_grads: List):
        """Update weights using gradient descent."""
        for i in range(len(self.weights)):
            self.weights[i] -= self.learning_rate * weight_grads[i]
            self.biases[i] -= self.learning_rate * bias_grads[i]

    def compute_loss(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Compute binary cross-entropy loss."""
        epsilon = 1e-15
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))

    def fit(self, X: np.ndarray, y: np.ndarray, X_val: np.ndarray = None,
            y_val: np.ndarray = None) -> dict:
        """Train the neural network."""
        history = {'loss': [], 'val_loss': [], 'accuracy': [], 'val_accuracy': []}

        for iteration in range(self.max_iterations):
            # Mini-batch training
            indices = np.random.permutation(len(X))
            X_shuffled = X[indices]
            y_shuffled = y[indices]

            for i in range(0, len(X), self.batch_size):
                X_batch = X_shuffled[i:i+self.batch_size]
                y_batch = y_shuffled[i:i+self.batch_size]

                # Forward pass
                y_pred = self.forward(X_batch)

                # Backward pass
                weight_grads, bias_grads = self.backward(X_batch, y_batch, y_pred)

                # Update weights
                self.update_weights(weight_grads, bias_grads)

            # Compute metrics
            y_pred_full = self.forward(X)
            loss = self.compute_loss(y, y_pred_full)
            acc = accuracy_score(y, (y_pred_full > 0.5).astype(int))

            history['loss'].append(loss)
            history['accuracy'].append(acc)

            if X_val is not None and y_val is not None:
                y_val_pred = self.forward(X_val)
                val_loss = self.compute_loss(y_val, y_val_pred)
                val_acc = accuracy_score(y_val, (y_val_pred > 0.5).astype(int))
                history['val_loss'].append(val_loss)
                history['val_accuracy'].append(val_acc)

            if self.verbose and iteration % 100 == 0:
                if X_val is not None:
                    print(f"Iteration {iteration}: Loss = {loss:.4f}, "
                          f"Acc = {acc:.4f}, Val Loss = {val_loss:.4f}, Val Acc = {val_acc:.4f}")
                else:
                    print(f"Iteration {iteration}: Loss = {loss:.4f}, Acc = {acc:.4f}")

        return history

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions."""
        y_pred = self.forward(X)
        return (y_pred > 0.5).astype(int).flatten()

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Get prediction probabilities."""
        return self.forward(X).flatten()


def load_and_preprocess_data(filepath: str, has_labels: bool = True) -> Tuple:
    """Load and preprocess data."""
    # Read data
    data = []
    with open(filepath, 'r') as f:
        for line in f:
            parts = line.strip().split('\t')
            data.append(parts)

    # Convert to DataFrame
    if has_labels:
        columns = [f'feature_{i}' for i in range(9)] + ['age', 'gender', 'country', 'label']
    else:
        columns = [f'feature_{i}' for i in range(9)] + ['age', 'gender', 'country']

    df = pd.DataFrame(data, columns=columns)

    # Convert binary features to numeric
    for i in range(9):
        df[f'feature_{i}'] = pd.to_numeric(df[f'feature_{i}'])

    # Encode categorical variables
    le_age = LabelEncoder()
    le_gender = LabelEncoder()
    le_country = LabelEncoder()

    df['age_encoded'] = le_age.fit_transform(df['age'])
    df['gender_encoded'] = le_gender.fit_transform(df['gender'])
    df['country_encoded'] = le_country.fit_transform(df['country'])

    # Select features
    feature_cols = [f'feature_{i}' for i in range(9)] + ['age_encoded', 'gender_encoded', 'country_encoded']
    X = df[feature_cols].values.astype(float)

    if has_labels:
        y = pd.to_numeric(df['label']).values
        return X, y, le_age, le_gender, le_country
    else:
        return X, df, le_age, le_gender, le_country


def evaluate_model(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Evaluate model performance."""
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred),
        'recall': recall_score(y_true, y_pred),
        'f1': f1_score(y_true, y_pred),
        'confusion_matrix': confusion_matrix(y_true, y_pred)
    }


def plot_training_history(history: dict, save_path: str = 'training_history.png'):
    """Plot training history."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # Loss plot
    ax1.plot(history['loss'], label='Training Loss')
    if 'val_loss' in history and history['val_loss']:
        ax1.plot(history['val_loss'], label='Validation Loss')
    ax1.set_xlabel('Iteration')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training Loss')
    ax1.legend()
    ax1.grid(True)

    # Accuracy plot
    ax2.plot(history['accuracy'], label='Training Accuracy')
    if 'val_accuracy' in history and history['val_accuracy']:
        ax2.plot(history['val_accuracy'], label='Validation Accuracy')
    ax2.set_xlabel('Iteration')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Training Accuracy')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Training history plot saved to {save_path}")


def main():
    """Main execution function."""
    print("=" * 70)
    print("Neural Network Classification - HKUST MSBD5005x")
    print("=" * 70)

    # Load training data
    print("\n1. Loading and preprocessing training data...")
    X, y, le_age, le_gender, le_country = load_and_preprocess_data('firstData.txt', has_labels=True)
    print(f"   Training samples: {X.shape[0]}")
    print(f"   Features: {X.shape[1]}")
    print(f"   Class distribution: {np.bincount(y)}")

    # Split training data for validation
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"   Training set: {X_train.shape[0]} samples")
    print(f"   Validation set: {X_val.shape[0]} samples")

    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    # Train neural network
    print("\n2. Training Neural Network...")
    input_size = X_train.shape[1]
    hidden_size = 64
    output_size = 1

    nn = NeuralNetwork(
        layer_sizes=[input_size, hidden_size, output_size],
        learning_rate=0.001,
        max_iterations=500,
        batch_size=64,
        activation='relu',
        verbose=True
    )

    history = nn.fit(X_train_scaled, y_train, X_val_scaled, y_val)

    # Evaluate on validation set
    print("\n3. Validation Results:")
    y_val_pred = nn.predict(X_val_scaled)
    metrics = evaluate_model(y_val, y_val_pred)

    print(f"   Accuracy:  {metrics['accuracy']:.4f}")
    print(f"   Precision: {metrics['precision']:.4f}")
    print(f"   Recall:    {metrics['recall']:.4f}")
    print(f"   F1-Score:  {metrics['f1']:.4f}")
    print(f"\n   Confusion Matrix:")
    print(f"   {metrics['confusion_matrix']}")

    # Plot training history
    try:
        plot_training_history(history)
    except Exception as e:
        print(f"Could not plot training history: {e}")

    # Train on full dataset
    print("\n4. Training on full dataset...")
    X_full_scaled = scaler.fit_transform(X)
    nn_full = NeuralNetwork(
        layer_sizes=[input_size, hidden_size, output_size],
        learning_rate=0.001,
        max_iterations=500,
        batch_size=64,
        activation='relu',
        verbose=False
    )
    nn_full.fit(X_full_scaled, y)

    # Load test data and make predictions
    print("\n5. Making predictions on test data...")
    X_test, test_df, _, _, _ = load_and_preprocess_data('secondData.txt', has_labels=False)
    X_test_scaled = scaler.transform(X_test)

    predictions = nn_full.predict(X_test_scaled)
    probabilities = nn_full.predict_proba(X_test_scaled)

    print(f"   Test samples: {X_test.shape[0]}")
    print(f"   Predicted class distribution: {np.bincount(predictions)}")

    # Save predictions
    output_file = 'predictions.txt'
    with open(output_file, 'w') as f:
        f.write("Sample_ID\tPredicted_Label\tProbability\n")
        for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
            f.write(f"{i+1}\t{pred}\t{prob:.6f}\n")

    print(f"\n   Predictions saved to {output_file}")

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Model Architecture: {input_size} -> {hidden_size} -> {output_size}")
    print(f"Activation: ReLU (hidden), Sigmoid (output)")
    print(f"Learning Rate: 0.01")
    print(f"Batch Size: 32")
    print(f"Max Iterations: 1000")
    print(f"\nValidation Accuracy: {metrics['accuracy']:.4f}")
    print(f"Validation F1-Score: {metrics['f1']:.4f}")
    print(f"\nTest Predictions: {len(predictions)} samples")
    print(f"Predicted Positive (1): {np.sum(predictions)}")
    print(f"Predicted Negative (0): {len(predictions) - np.sum(predictions)}")


if __name__ == "__main__":
    main()
