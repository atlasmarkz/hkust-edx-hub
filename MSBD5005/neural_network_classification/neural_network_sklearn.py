"""
Neural Network Classification using scikit-learn MLPClassifier
HKUST MSBD5005x Project
"""

import numpy as np
import pandas as pd
from typing import Tuple, List
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import warnings
warnings.filterwarnings('ignore')


def load_and_preprocess_data(filepath: str, has_labels: bool = True) -> Tuple:
    """Load and preprocess data from text file."""
    # Read data
    data = []
    with open(filepath, 'r', encoding='utf-8') as f:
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

    # Select features (9 binary + 3 categorical encoded = 12 features)
    feature_cols = [f'feature_{i}' for i in range(9)] + ['age_encoded', 'gender_encoded', 'country_encoded']
    X = df[feature_cols].values.astype(float)

    if has_labels:
        y = pd.to_numeric(df['label']).values
        return X, y, le_age, le_gender, le_country, df
    else:
        return X, df, le_age, le_gender, le_country


def evaluate_model(y_true: np.ndarray, y_pred: np.ndarray, dataset_name: str = "") -> dict:
    """Evaluate model performance."""
    print(f"\n{dataset_name} Results:")
    print("-" * 50)

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")

    print(f"\nConfusion Matrix:")
    print(f"                 Predicted")
    print(f"               0      1")
    print(f"Actual 0    {cm[0,0]:4d}   {cm[0,1]:4d}")
    print(f"       1    {cm[1,0]:4d}   {cm[1,1]:4d}")

    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'confusion_matrix': cm
    }


def main():
    """Main execution function."""
    print("=" * 70)
    print("Neural Network Classification - HKUST MSBD5005x")
    print("Using scikit-learn MLPClassifier")
    print("=" * 70)

    # Load training data
    print("\n1. Loading and preprocessing training data...")
    X, y, le_age, le_gender, le_country, train_df = load_and_preprocess_data(
        'firstData.txt', has_labels=True
    )
    print(f"   Training samples: {X.shape[0]}")
    print(f"   Features: {X.shape[1]}")
    print(f"   Class distribution: {np.bincount(y)}")
    print(f"   Class 0: {np.sum(y == 0)} ({np.sum(y == 0)/len(y)*100:.1f}%)")
    print(f"   Class 1: {np.sum(y == 1)} ({np.sum(y == 1)/len(y)*100:.1f}%)")

    # Split training data for validation
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\n   Split into:")
    print(f"   Training set: {X_train.shape[0]} samples")
    print(f"   Validation set: {X_val.shape[0]} samples")

    # Standardize features
    print("\n2. Standardizing features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    # Define neural network architectures to test
    architectures = [
        (12,),           # Single hidden layer with 12 neurons
        (24,),           # Single hidden layer with 24 neurons
        (12, 6),         # Two hidden layers
        (24, 12),        # Two hidden layers
    ]

    best_model = None
    best_score = 0
    best_arch = None

    print("\n3. Training and evaluating different architectures...")
    print("-" * 70)

    for arch in architectures:
        print(f"\nArchitecture: {arch}")

        # Create MLPClassifier
        mlp = MLPClassifier(
            hidden_layer_sizes=arch,
            activation='relu',
            solver='adam',
            alpha=0.0001,
            batch_size='auto',
            learning_rate='constant',
            learning_rate_init=0.001,
            max_iter=500,
            shuffle=True,
            random_state=42,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=10,
            verbose=False
        )

        # Train
        mlp.fit(X_train_scaled, y_train)

        # Validate
        y_val_pred = mlp.predict(X_val_scaled)
        val_accuracy = accuracy_score(y_val, y_val_pred)

        print(f"  Training iterations: {mlp.n_iter_}")
        print(f"  Final loss: {mlp.loss_:.6f}")
        print(f"  Validation accuracy: {val_accuracy:.4f}")

        if val_accuracy > best_score:
            best_score = val_accuracy
            best_model = mlp
            best_arch = arch

    print("\n" + "=" * 70)
    print(f"Best Architecture: {best_arch}")
    print(f"Best Validation Accuracy: {best_score:.4f}")
    print("=" * 70)

    # Evaluate best model on validation set
    y_val_pred = best_model.predict(X_val_scaled)
    val_metrics = evaluate_model(y_val, y_val_pred, "Validation Set")

    # Train on full dataset with best architecture
    print("\n4. Training final model on full dataset...")
    X_full_scaled = scaler.fit_transform(X)

    final_model = MLPClassifier(
        hidden_layer_sizes=best_arch,
        activation='relu',
        solver='adam',
        alpha=0.0001,
        batch_size='auto',
        learning_rate='constant',
        learning_rate_init=0.001,
        max_iter=500,
        shuffle=True,
        random_state=42,
        early_stopping=False,
        verbose=False
    )

    final_model.fit(X_full_scaled, y)

    print(f"   Training completed in {final_model.n_iter_} iterations")
    print(f"   Final loss: {final_model.loss_:.6f}")

    # Evaluate on training data
    y_train_pred = final_model.predict(X_full_scaled)
    train_metrics = evaluate_model(y, y_train_pred, "Training Set (Full)")

    # Cross-validation on full dataset
    print("\n5. Cross-validation on full dataset...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(final_model, X_full_scaled, y, cv=cv, scoring='accuracy')

    print(f"   5-Fold CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")
    print(f"   Individual fold scores: {[f'{s:.4f}' for s in cv_scores]}")

    # Load test data and make predictions
    print("\n6. Making predictions on test data...")
    X_test, test_df, _, _, _ = load_and_preprocess_data('secondData.txt', has_labels=False)
    X_test_scaled = scaler.transform(X_test)

    predictions = final_model.predict(X_test_scaled)
    probabilities = final_model.predict_proba(X_test_scaled)

    print(f"   Test samples: {X_test.shape[0]}")
    print(f"   Predicted class distribution:")
    unique, counts = np.unique(predictions, return_counts=True)
    for u, c in zip(unique, counts):
        print(f"     Class {u}: {c} ({c/len(predictions)*100:.1f}%)")

    # Save predictions
    output_file = 'predictions.txt'
    with open(output_file, 'w') as f:
        f.write("Sample_ID\tPredicted_Label\tProbability_Class_0\tProbability_Class_1\n")
        for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
            f.write(f"{i+1}\t{pred}\t{prob[0]:.6f}\t{prob[1]:.6f}\n")

    print(f"\n   Predictions saved to {output_file}")

    # Feature importance analysis (using weight magnitudes)
    print("\n7. Model Analysis...")
    print("   Neural Network Weights:")
    for i, (name, weights) in enumerate(zip(['Input->Hidden', 'Hidden->Output'], final_model.coefs_)):
        print(f"   {name}: shape {weights.shape}")
        print(f"     Mean absolute weight: {np.mean(np.abs(weights)):.4f}")
        print(f"     Max absolute weight: {np.max(np.abs(weights)):.4f}")

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Model Architecture: Input(12) -> Hidden{best_arch} -> Output(1)")
    print(f"Activation: ReLU (hidden), Sigmoid (output)")
    print(f"Solver: Adam")
    print(f"Learning Rate: 0.001")
    print(f"\nTraining Performance:")
    print(f"  Training Accuracy: {train_metrics['accuracy']:.4f}")
    print(f"  Training F1-Score: {train_metrics['f1']:.4f}")
    print(f"\nValidation Performance:")
    print(f"  Validation Accuracy: {val_metrics['accuracy']:.4f}")
    print(f"  Validation F1-Score: {val_metrics['f1']:.4f}")
    print(f"\nCross-Validation:")
    print(f"  5-Fold CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")
    print(f"\nTest Predictions:")
    print(f"  Total samples: {len(predictions)}")
    print(f"  Predicted as 0: {np.sum(predictions == 0)}")
    print(f"  Predicted as 1: {np.sum(predictions == 1)}")


if __name__ == "__main__":
    main()
