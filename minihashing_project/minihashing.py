"""
MinHashing Implementation for Document Similarity
Compares MinHashing approximate Jaccard similarity with exact Jaccard similarity
"""

import numpy as np
import os
import re
from typing import List, Tuple, Dict, Set
from collections import defaultdict
import random


class MinHashing:
    """MinHashing implementation for approximate Jaccard similarity."""

    def __init__(self, num_hash_functions: int = 50):
        self.num_hash_functions = num_hash_functions
        self.signature_matrix = None
        self.hash_params = None
        self.num_docs = 0
        self.prime = 0

    def _generate_shingles(self, text: str, k: int = 3) -> Set[str]:
        """Generate k-shingles (k-grams) from text."""
        # Clean text: lowercase and keep only alphanumeric
        text = re.sub(r'[^a-zA-Z0-9\s]', '', text.lower())
        words = text.split()

        # Generate k-shingles (word-based shingles)
        shingles = set()
        for i in range(len(words) - k + 1):
            shingle = ' '.join(words[i:i + k])
            shingles.add(shingle)

        return shingles

    def _create_characteristic_matrix(self, documents: List[str]) -> Tuple[Dict[str, Set[int]], int]:
        """
        Create characteristic matrix representation.
        Returns: (shingle_to_docs mapping, num_docs)
        """
        self.num_docs = len(documents)
        shingle_to_docs = defaultdict(set)

        for doc_id, doc in enumerate(documents):
            shingles = self._generate_shingles(doc)
            for shingle in shingles:
                shingle_to_docs[shingle].add(doc_id)

        return shingle_to_docs, len(shingle_to_docs)

    def _init_hash_functions(self, max_shingle_id: int):
        """
        Initialize hash function parameters.
        Hash function: h(x) = (a*x + b) % p
        where p is a prime number slightly larger than max_shingle_id
        """
        # Find a prime number slightly larger than max_shingle_id
        self.prime = self._next_prime(max_shingle_id + 1)

        # Generate random parameters for hash functions
        self.hash_params = []
        random.seed(42)  # For reproducibility

        for _ in range(self.num_hash_functions):
            a = random.randint(1, self.prime - 1)
            b = random.randint(0, self.prime - 1)
            self.hash_params.append((a, b))

        print(f"Hash function parameters:")
        print(f"  Prime p = {self.prime}")
        print(f"  Number of hash functions = {self.num_hash_functions}")
        print(f"  First 5 (a, b) pairs: {self.hash_params[:5]}")

    def _next_prime(self, n: int) -> int:
        """Find the next prime number >= n."""
        def is_prime(num):
            if num < 2:
                return False
            for i in range(2, int(num**0.5) + 1):
                if num % i == 0:
                    return False
            return True

        while not is_prime(n):
            n += 1
        return n

    def _hash(self, x: int, a: int, b: int) -> int:
        """Compute hash value h(x) = (a*x + b) % p."""
        return (a * x + b) % self.prime

    def fit(self, documents: List[str]):
        """
        Generate signature matrix using MinHashing.
        One-pass implementation as described in the handout.
        """
        print(f"\nGenerating signature matrix with {self.num_hash_functions} hash functions...")

        # Create characteristic matrix representation
        shingle_to_docs, num_shingles = self._create_characteristic_matrix(documents)

        # Assign unique IDs to shingles
        shingle_to_id = {shingle: idx for idx, shingle in enumerate(shingle_to_docs.keys())}

        print(f"  Number of documents: {self.num_docs}")
        print(f"  Number of unique shingles: {num_shingles}")

        # Initialize hash functions
        self._init_hash_functions(num_shingles)

        # Initialize signature matrix with infinity
        self.signature_matrix = np.full((self.num_hash_functions, self.num_docs), np.inf)

        # One-pass MinHashing algorithm
        for shingle, doc_ids in shingle_to_docs.items():
            shingle_id = shingle_to_id[shingle]

            # Compute hash values for this shingle across all hash functions
            for i, (a, b) in enumerate(self.hash_params):
                hash_val = self._hash(shingle_id, a, b)

                # Update signature matrix for documents containing this shingle
                for doc_id in doc_ids:
                    if hash_val < self.signature_matrix[i, doc_id]:
                        self.signature_matrix[i, doc_id] = hash_val

        print("  Signature matrix generated successfully.")
        return self

    def compute_similarity_matrix(self) -> np.ndarray:
        """
        Compute similarity matrix from signature matrix.
        Similarity = fraction of hash functions that agree.
        """
        print("\nComputing similarity matrix from signatures...")

        sim_matrix = np.zeros((self.num_docs, self.num_docs))

        for i in range(self.num_docs):
            for j in range(i, self.num_docs):
                # Count agreements
                agreements = np.sum(self.signature_matrix[:, i] == self.signature_matrix[:, j])
                similarity = agreements / self.num_hash_functions

                sim_matrix[i, j] = similarity
                sim_matrix[j, i] = similarity

        return sim_matrix

    def get_similar_pairs(self, threshold: float = 0.5) -> List[Tuple[int, int, float]]:
        """Get pairs of documents with similarity >= threshold."""
        sim_matrix = self.compute_similarity_matrix()

        pairs = []
        for i in range(self.num_docs):
            for j in range(i + 1, self.num_docs):
                if sim_matrix[i, j] >= threshold:
                    pairs.append((i, j, sim_matrix[i, j]))

        # Sort by similarity (descending)
        pairs.sort(key=lambda x: x[2], reverse=True)
        return pairs


class JaccardSimilarity:
    """Exact Jaccard similarity computation."""

    def __init__(self, k: int = 3):
        self.k = k

    def _generate_shingles(self, text: str) -> Set[str]:
        """Generate k-shingles from text."""
        text = re.sub(r'[^a-zA-Z0-9\s]', '', text.lower())
        words = text.split()

        shingles = set()
        for i in range(len(words) - self.k + 1):
            shingle = ' '.join(words[i:i + self.k])
            shingles.add(shingle)

        return shingles

    def compute_jaccard(self, set1: Set, set2: Set) -> float:
        """Compute Jaccard similarity: |A ∩ B| / |A ∪ B|."""
        intersection = len(set1 & set2)
        union = len(set1 | set2)

        if union == 0:
            return 0.0

        return intersection / union

    def compute_all_pairs(self, documents: List[str]) -> np.ndarray:
        """Compute exact Jaccard similarity for all pairs."""
        print("\nComputing exact Jaccard similarities...")

        n = len(documents)
        shingles_list = [self._generate_shingles(doc) for doc in documents]

        sim_matrix = np.zeros((n, n))

        for i in range(n):
            for j in range(i, n):
                sim = self.compute_jaccard(shingles_list[i], shingles_list[j])
                sim_matrix[i, j] = sim
                sim_matrix[j, i] = sim

        return sim_matrix

    def get_similar_pairs(self, documents: List[str], threshold: float = 0.5) -> List[Tuple[int, int, float]]:
        """Get pairs with Jaccard similarity >= threshold."""
        sim_matrix = self.compute_all_pairs(documents)

        pairs = []
        for i in range(len(documents)):
            for j in range(i + 1, len(documents)):
                if sim_matrix[i, j] >= threshold:
                    pairs.append((i, j, sim_matrix[i, j]))

        # Sort by similarity (descending)
        pairs.sort(key=lambda x: x[2], reverse=True)
        return pairs


def compare_results(exact_pairs: List[Tuple], minhash_pairs: List[Tuple], n_docs: int) -> Dict:
    """
    Compare exact and MinHashing results.
    Compute false positives and false negatives.
    """
    exact_set = set((min(i, j), max(i, j)) for i, j, _ in exact_pairs)
    minhash_set = set((min(i, j), max(i, j)) for i, j, _ in minhash_pairs)

    # False positives: pairs in minhash but not in exact
    false_positives = minhash_set - exact_set

    # False negatives: pairs in exact but not in minhash
    false_negatives = exact_set - minhash_set

    # True positives
    true_positives = exact_set & minhash_set

    return {
        'false_positives': len(false_positives),
        'false_negatives': len(false_negatives),
        'true_positives': len(true_positives),
        'fp_pairs': false_positives,
        'fn_pairs': false_negatives,
        'tp_pairs': true_positives
    }


def load_bbc_sport_data(data_dir: str = "bbcsport") -> Tuple[List[str], List[str]]:
    """Load BBC Sport dataset."""
    documents = []
    doc_names = []

    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Dataset directory '{data_dir}' not found. "
                                f"Please download from http://mlg.ucd.ie/datasets/bbc.html")

    # BBC Sport has 5 categories: athletics, cricket, football, rugby, tennis
    categories = ['athletics', 'cricket', 'football', 'rugby', 'tennis']

    for category in categories:
        category_path = os.path.join(data_dir, category)
        if not os.path.exists(category_path):
            continue

        for filename in sorted(os.listdir(category_path)):
            if filename.endswith('.txt'):
                filepath = os.path.join(category_path, filename)
                with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                    documents.append(f.read())
                    doc_names.append(f"{category}/{filename}")

    return documents, doc_names


def create_sample_data(n_docs: int = 50) -> Tuple[List[str], List[str]]:
    """Create sample documents for testing when dataset is not available."""
    sample_texts = [
        "The football match was exciting with goals scored in the first half",
        "Football players trained hard for the upcoming championship match",
        "The tennis tournament featured top players from around the world",
        "Tennis champions practice daily to improve their serve and volley",
        "Cricket match ended with a close finish in the final over",
        "The cricket team celebrated their victory in the test match",
        "Rugby players showed great strength in the physical match",
        "The rugby championship attracted fans from across the country",
        "Athletes competed in various track and field events",
        "The athletics meet set new records in sprint events",
    ]

    # Generate variations by adding/modifying words
    documents = []
    doc_names = []

    topics = ["football", "tennis", "cricket", "rugby", "athletics"]

    for i in range(n_docs):
        base = sample_texts[i % len(sample_texts)]
        # Add some variations
        words = base.split()
        # Randomly duplicate some words to create similarity
        if random.random() > 0.5:
            idx = random.randint(0, len(words) - 1)
            words.insert(idx, words[idx])

        doc = ' '.join(words)
        documents.append(doc)
        doc_names.append(f"doc_{i:03d}.txt ({topics[i % len(topics)]})")

    return documents, doc_names


def run_experiment(documents: List[str], doc_names: List[str], num_hash: int, threshold: float = 0.5):
    """Run MinHashing experiment with specified number of hash functions."""
    print("=" * 70)
    print(f"EXPERIMENT WITH {num_hash} HASH FUNCTIONS")
    print("=" * 70)

    # Step 1: Exact Jaccard similarity
    print("\n" + "-" * 50)
    print("STEP 1: Exact Jaccard Similarity")
    print("-" * 50)

    jaccard = JaccardSimilarity(k=3)
    exact_pairs = jaccard.get_similar_pairs(documents, threshold)

    print(f"\nPairs with similarity >= {threshold}:")
    print(f"  Total pairs found: {len(exact_pairs)}")
    for i, j, sim in exact_pairs[:10]:  # Show top 10
        print(f"  ({i}, {j}): {sim:.4f}")
    if len(exact_pairs) > 10:
        print(f"  ... and {len(exact_pairs) - 10} more")

    # Step 2: MinHashing
    print("\n" + "-" * 50)
    print(f"STEP 2: MinHashing with {num_hash} Hash Functions")
    print("-" * 50)

    minhash = MinHashing(num_hash_functions=num_hash)
    minhash.fit(documents)
    minhash_pairs = minhash.get_similar_pairs(threshold)

    print(f"\nPairs with similarity >= {threshold}:")
    print(f"  Total pairs found: {len(minhash_pairs)}")
    for i, j, sim in minhash_pairs[:10]:  # Show top 10
        print(f"  ({i}, {j}): {sim:.4f}")
    if len(minhash_pairs) > 10:
        print(f"  ... and {len(minhash_pairs) - 10} more")

    # Step 3: Compare results
    print("\n" + "-" * 50)
    print("STEP 3: Comparison and Evaluation")
    print("-" * 50)

    comparison = compare_results(exact_pairs, minhash_pairs, len(documents))

    print(f"\nComparison Results:")
    print(f"  True Positives:  {comparison['true_positives']}")
    print(f"  False Positives: {comparison['false_positives']}")
    print(f"  False Negatives: {comparison['false_negatives']}")

    if comparison['false_positives'] > 0:
        print(f"\n  False Positive pairs:")
        for pair in list(comparison['fp_pairs'])[:5]:
            print(f"    {pair}")

    if comparison['false_negatives'] > 0:
        print(f"\n  False Negative pairs:")
        for pair in list(comparison['fn_pairs'])[:5]:
            print(f"    {pair}")

    return {
        'exact_pairs': exact_pairs,
        'minhash_pairs': minhash_pairs,
        'comparison': comparison,
        'num_hash': num_hash
    }


def main():
    """Main execution function."""
    print("=" * 70)
    print("MinHashing for Document Similarity - BBC Sport Dataset")
    print("=" * 70)

    # Try to load BBC Sport dataset, fallback to sample data
    try:
        documents, doc_names = load_bbc_sport_data("bbcsport")
        print(f"\nLoaded {len(documents)} documents from BBC Sport dataset")
    except FileNotFoundError:
        print("\nBBC Sport dataset not found. Using sample data for demonstration.")
        print("To use the actual dataset, download from:")
        print("  http://mlg.ucd.ie/datasets/bbc.html")
        documents, doc_names = create_sample_data(n_docs=50)
        print(f"Generated {len(documents)} sample documents")

    threshold = 0.5

    # Step 4: Run with 50 hash functions
    results_50 = run_experiment(documents, doc_names, num_hash=50, threshold=threshold)

    # Step 5: Run with 100 hash functions
    results_100 = run_experiment(documents, doc_names, num_hash=100, threshold=threshold)

    # Step 6: Report observations
    print("\n" + "=" * 70)
    print("STEP 5: OBSERVATIONS AND ANALYSIS")
    print("=" * 70)

    print("\nComparison of 50 vs 100 Hash Functions:")
    print(f"\n  50 Hash Functions:")
    print(f"    True Positives:  {results_50['comparison']['true_positives']}")
    print(f"    False Positives: {results_50['comparison']['false_positives']}")
    print(f"    False Negatives: {results_50['comparison']['false_negatives']}")

    print(f"\n  100 Hash Functions:")
    print(f"    True Positives:  {results_100['comparison']['true_positives']}")
    print(f"    False Positives: {results_100['comparison']['false_positives']}")
    print(f"    False Negatives: {results_100['comparison']['false_negatives']}")

    print("\n" + "-" * 50)
    print("Key Observations:")
    print("-" * 50)
    print("""
1. Accuracy vs Number of Hash Functions:
   - More hash functions generally provide better approximation
   - With 100 hash functions, we expect fewer false positives/negatives than 50

2. Trade-offs:
   - More hash functions = higher computational cost
   - More hash functions = larger signature matrix
   - Diminishing returns after certain point

3. MinHashing Properties:
   - One-pass algorithm is efficient for large datasets
   - Approximation quality depends on number of hash functions
   - False positives: pairs incorrectly identified as similar
   - False negatives: similar pairs missed by the approximation

4. Practical Considerations:
   - For large-scale similarity search, MinHashing is much faster
   - Exact Jaccard is O(n² × |shingles|), MinHashing is O(n × k)
   - Choice of k (number of hash functions) balances accuracy vs speed
    """)

    print("\n" + "=" * 70)
    print("Experiment Complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()
