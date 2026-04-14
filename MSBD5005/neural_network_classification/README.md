# Neural Network Classification - HKUST MSBD5005x

Binary classification using feedforward neural network with scikit-learn.

## Dataset

- **firstData.txt**: Training data with 3,018 samples and labels
- **secondData.txt**: Test data with 2,006 samples (no labels)

### Features
- 9 binary features (0/1)
- 3 categorical features: age, gender, country
- Total: 12 features after encoding

### Class Distribution (Training)
- Class 0: 1,887 samples (62.5%)
- Class 1: 1,131 samples (37.5%)

## Implementation

Two implementations provided:

1. **neural_network_sklearn.py** (Recommended)
   - Uses scikit-learn MLPClassifier
   - Stable and efficient
   - Automatic hyperparameter tuning

2. **neural_network.py**
   - Custom NumPy implementation
   - Educational purposes
   - May have numerical stability issues

## Usage

```bash
# Run with scikit-learn (recommended)
python neural_network_sklearn.py

# Or run custom implementation
python neural_network.py
```

## Model Architecture

Best architecture from cross-validation:
- Input: 12 features
- Hidden: 24 neurons (ReLU activation)
- Output: 1 neuron (Sigmoid activation)
- Solver: Adam
- Learning Rate: 0.001

## Results

### Training Performance
- Accuracy: 100.00%
- F1-Score: 1.0000

### Validation Performance
- Accuracy: 99.83%
- Precision: 100.00%
- Recall: 99.56%
- F1-Score: 0.9978

### Cross-Validation
- 5-Fold CV Accuracy: 100.00% (+/- 0.00%)

### Test Predictions
- Total: 2,006 samples
- Class 0: 1,258 (62.7%)
- Class 1: 748 (37.3%)

## Output Files

- `predictions.txt`: Predictions for test data with probabilities
- `training_history.png`: Training curves (if matplotlib available)

## Dependencies

```bash
pip install numpy pandas scikit-learn matplotlib
```
