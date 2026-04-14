# MinHashing for Document Similarity

Implementation of MinHashing algorithm for approximate Jaccard similarity, comparing results with exact Jaccard similarity on the BBC Sport dataset.

## Project Structure

```
minihashing_project/
├── minihashing.py      # Main implementation
├── README.md           # This file
└── bbc/                # BBC Sport dataset (download separately)
```

## Dataset

Download the BBC Sport dataset from: http://mlg.ucd.ie/datasets/bbc.html

Extract and place the `bbc` folder in this directory.

## Implementation

### Step 1: Exact Jaccard Similarity
- Computes exact Jaccard similarity for all document pairs
- Uses 3-shingles (3-grams) for document representation
- Lists pairs with similarity >= 0.5

### Step 2: MinHashing with 50 Hash Functions
- Implements one-pass MinHashing algorithm
- Hash function: `h(x) = (a*x + b) % p`
- Parameters:
  - `p`: prime number slightly larger than number of shingles
  - `a, b`: randomly chosen integers
- Generates signature matrix
- Computes approximate similarity matrix
- Lists pairs with similarity >= 0.5

### Step 3: Comparison
- Compares MinHashing results with exact Jaccard
- Computes:
  - True Positives: correctly identified similar pairs
  - False Positives: incorrectly identified as similar
  - False Negatives: missed similar pairs

### Step 4: Repeat with 100 Hash Functions
- Same as Step 2 with 100 hash functions
- Compares accuracy improvement

### Step 5: Observations
- Analyzes trade-offs between accuracy and computation
- Discusses effect of number of hash functions

## Usage

```bash
# Download dataset first
# Extract bbc-sport.zip to get 'bbc' folder

python minihashing.py
```

If dataset is not available, the script will generate sample data for demonstration.

## Algorithm Details

### Shingling
- Word-based 3-shingles
- Text preprocessing: lowercase, remove non-alphanumeric

### MinHashing
```python
# Hash function
h(x) = (a * x + b) % p

# One-pass algorithm
For each shingle s:
    For each hash function h_i:
        Compute h_i(s)
        For each document d containing s:
            sig[i][d] = min(sig[i][d], h_i(s))
```

### Similarity Estimation
```
Similarity(d1, d2) = (number of agreeing signatures) / k
```

## Expected Output

1. Exact Jaccard similar pairs (>= 0.5)
2. MinHashing parameters (p, a, b values)
3. MinHashing approximate pairs (>= 0.5)
4. False positives and false negatives count
5. Comparison between 50 and 100 hash functions

## Key Concepts

- **Characteristic Matrix**: Documents vs shingles
- **Signature Matrix**: Documents vs hash functions
- **Jaccard Similarity**: |A ∩ B| / |A ∪ B|
- **MinHashing Property**: Pr[h(A) = h(B)] = Jaccard(A, B)
