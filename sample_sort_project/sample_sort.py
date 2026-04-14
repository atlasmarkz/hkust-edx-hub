"""
Sample Sort Implementation in PySpark

This module implements the Sample Sort algorithm for sorting large RDDs in Spark
without using the built-in sortBy() or sortByKey() functions.

Sample Sort is the algorithm used by big data systems like Spark for sorting
large datasets in a distributed manner.
"""

import random
import bisect
import time
from pyspark import SparkContext


def sample_sort(rdd, n, p, s, seed=None):
    """
    Sort an RDD using the Sample Sort algorithm.

    Args:
        rdd: Input RDD to be sorted
        n: Size of the RDD
        p: Number of partitions/workers
        s: Sample size factor (sample size = s * p)
        seed: Random seed for reproducibility (optional)

    Returns:
        Sorted RDD
    """
    # Step 1: Take a sample of size s*p from the RDD
    sample_size = s * p
    sample = rdd.takeSample(False, sample_size, seed)

    # Step 2: Sort the sample in the driver program
    sample.sort()

    # Step 3: Pick the splitters
    # Choose the (i*s)-th element from the sorted sample
    # Add 0 at the beginning for easier binary search
    splitters = [0]  # Hint 1: Add 0 at the beginning
    for i in range(1, p):
        splitter_index = i * s
        if splitter_index < len(sample):
            splitters.append(sample[splitter_index])

    # Broadcast splitters to all workers (optional, using global variable approach)
    splitters_bc = rdd.context.broadcast(splitters)

    # Step 4: Split items in each partition using mapPartitions
    def split_partition(iterator):
        """
        Split items in a partition into buckets based on splitters.

        Args:
            iterator: Iterator over items in the partition

        Yields:
            Tuples of (bucket_number, [items_in_bucket])
        """
        items = list(iterator)
        splitters_local = splitters_bc.value
        num_buckets = len(splitters_local)

        # Initialize buckets
        buckets = [[] for _ in range(num_buckets)]

        # Assign each item to the appropriate bucket using binary search
        for item in items:
            # bisect_right returns the insertion point which gives us the bucket number
            bucket_idx = bisect.bisect_right(splitters_local, item) - 1
            if bucket_idx < 0:
                bucket_idx = 0
            if bucket_idx >= num_buckets:
                bucket_idx = num_buckets - 1
            buckets[bucket_idx].append(item)

        # Yield (bucket_number, items) pairs
        for i, bucket in enumerate(buckets):
            yield (i, bucket)

    # Apply mapPartitions to split data into buckets
    bucketed_rdd = rdd.mapPartitions(split_partition)

    # Step 5: Shuffle using groupByKey
    # This brings all items with the same bucket number to the same partition
    grouped_rdd = bucketed_rdd.groupByKey()

    # Step 6 & 7: Sort each bucket and flatten using flatMap
    def sort_and_flatten(bucket_tuple):
        """
        Sort all items in a bucket and yield them in order.

        Args:
            bucket_tuple: (bucket_number, iterator_of_sublists)

        Yields:
            Sorted items from the bucket
        """
        bucket_num, sublists = bucket_tuple
        # Flatten all sublists into one list
        all_items = []
        for sublist in sublists:
            all_items.extend(sublist)
        # Sort the bucket
        all_items.sort()
        # Yield each item
        for item in all_items:
            yield item

    sorted_rdd = grouped_rdd.flatMap(sort_and_flatten)

    return sorted_rdd


def verify_sorted(rdd):
    """
    Verify that an RDD is properly sorted.

    Args:
        rdd: RDD to verify

    Returns:
        True if sorted, False otherwise
    """
    collected = rdd.collect()
    for i in range(len(collected) - 1):
        if collected[i] > collected[i + 1]:
            return False
    return True


def run_sample_sort_test(sc, n=100, p=8, s=4, seed=None):
    """
    Run a sample sort test with the given parameters.

    Args:
        sc: SparkContext
        n: Size of RDD to be sorted
        p: Number of partitions/workers
        s: Sample size factor
        seed: Random seed for reproducibility

    Returns:
        Tuple of (sorted_rdd, execution_time)
    """
    print(f"\n{'='*60}")
    print(f"Running Sample Sort with n={n}, p={p}, s={s}")
    print(f"{'='*60}")

    # Create random data
    print(f"Creating RDD with {n} random integers (range: 1 to {n*100})...")
    random.seed(seed)
    data = [random.randrange(1, n * 100, 1) for _ in range(n)]
    rdd = sc.parallelize(data, p)

    print(f"Number of partitions: {rdd.getNumPartitions()}")

    # Run sample sort and measure time
    start_time = time.time()
    sorted_rdd = sample_sort(rdd, n, p, s, seed)

    # Trigger computation by counting
    sorted_count = sorted_rdd.count()
    end_time = time.time()

    execution_time = end_time - start_time

    print(f"Sorted RDD count: {sorted_count}")
    print(f"Execution time: {execution_time:.4f} seconds")

    # Verify correctness
    is_sorted = verify_sorted(sorted_rdd)
    print(f"Verification: {'PASSED' if is_sorted else 'FAILED'}")

    # Show first 20 elements
    print(f"First 20 elements: {sorted_rdd.take(20)}")

    return sorted_rdd, execution_time


def compare_with_spark_sort(sc, n=100, p=8):
    """
    Compare sample sort performance with Spark's built-in sort.

    Args:
        sc: SparkContext
        n: Size of RDD
        p: Number of partitions
    """
    print(f"\n{'='*60}")
    print(f"Comparing Sample Sort vs Spark's built-in sort")
    print(f"{'='*60}")

    # Create random data
    random.seed(42)
    data = [random.randrange(1, n * 100, 1) for _ in range(n)]

    # Test Spark's built-in sort
    rdd_spark = sc.parallelize(data, p)
    start_time = time.time()
    spark_sorted = rdd_spark.sortBy(lambda x: x)
    spark_sorted.count()  # Trigger computation
    spark_time = time.time() - start_time
    print(f"Spark built-in sort time: {spark_time:.4f} seconds")

    # Test Sample Sort with different s values
    for s in [1, 2, 4, 8]:
        rdd_sample = sc.parallelize(data, p)
        start_time = time.time()
        sample_sorted = sample_sort(rdd_sample, n, p, s, seed=42)
        sample_sorted.count()  # Trigger computation
        sample_time = time.time() - start_time
        print(f"Sample Sort (s={s}) time: {sample_time:.4f} seconds")


def test_with_varying_s(sc, n=10000, p=8):
    """
    Test sample sort with varying sample size factor s.

    Args:
        sc: SparkContext
        n: Size of RDD
        p: Number of partitions
    """
    import math

    print(f"\n{'='*60}")
    print(f"Testing with varying s values (n={n}, p={p})")
    print(f"{'='*60}")

    # Create random data
    random.seed(42)
    data = [random.randrange(1, n * 100, 1) for _ in range(n)]

    # Test with different s values from 1 to log(p)
    max_s = int(math.log2(p)) + 1
    results = []

    for s in range(1, max_s + 1):
        rdd = sc.parallelize(data, p)
        start_time = time.time()
        sorted_rdd = sample_sort(rdd, n, p, s, seed=42)
        sorted_rdd.count()  # Trigger computation
        execution_time = time.time() - start_time

        is_sorted = verify_sorted(sorted_rdd)
        results.append((s, execution_time, is_sorted))
        print(f"s={s}: time={execution_time:.4f}s, sorted={is_sorted}")

    return results


if __name__ == "__main__":
    # Initialize SparkContext
    sc = SparkContext("local[*]", "SampleSort")

    try:
        # Basic test with small values
        print("Running basic test...")
        sorted_rdd, exec_time = run_sample_sort_test(sc, n=100, p=8, s=4, seed=42)

        # Test with larger values
        print("\nRunning larger test...")
        sorted_rdd2, exec_time2 = run_sample_sort_test(sc, n=10000, p=8, s=4, seed=42)

        # Test with varying s values
        results = test_with_varying_s(sc, n=10000, p=8)

        # Compare with Spark's built-in sort
        compare_with_spark_sort(sc, n=10000, p=8)

        print("\n" + "="*60)
        print("All tests completed!")
        print("="*60)

    finally:
        sc.stop()
