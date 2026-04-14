# Sample Sort Implementation in PySpark

This project implements the **Sample Sort** algorithm for sorting large RDDs in Apache Spark without using the built-in `sortBy()` or `sortByKey()` functions.

## Overview

Sample Sort is the algorithm used by big data systems like Spark, Hadoop, and others for sorting large datasets in a distributed manner. This implementation demonstrates how to:

1. Take a sample from the distributed dataset
2. Determine splitters from the sorted sample
3. Partition data into buckets using `mapPartitions`
4. Shuffle data using `groupByKey`
5. Sort each bucket in parallel
6. Concatenate results using `flatMap`

## Algorithm Steps

### 1. Configuration Parameters

```python
n = 100      # Size of RDD to be sorted
p = 8        # Number of partitions/workers
s = 4        # Sample size factor (sample size = s * p)
```

### 2. Data Preparation

Generate random integers to populate the RDD:

```python
import random
r = sc.parallelize([random.randrange(1, n*100, 1) for i in range(n)], p)
```

### 3. Sampling

Take a sample of size `s*p` from the RDD:

```python
sample = rdd.takeSample(False, s * p, seed)
```

### 4. Sort Sample and Pick Splitters

Sort the sample locally and pick splitters at positions `(i*s)`:

```python
sample.sort()
splitters = [0]  # Add 0 at beginning for easier binary search
for i in range(1, p):
    splitters.append(sample[i * s])
```

### 5. Partition Data into Buckets

Use `mapPartitions` to split each partition's data into buckets:

```python
def split_partition(iterator):
    items = list(iterator)
    buckets = [[] for _ in range(len(splitters))]

    for item in items:
        bucket_idx = bisect.bisect_right(splitters, item) - 1
        buckets[bucket_idx].append(item)

    for i, bucket in enumerate(buckets):
        yield (i, bucket)

bucketed_rdd = rdd.mapPartitions(split_partition)
```

### 6. Shuffle and Sort

Use `groupByKey` to shuffle data, then sort each bucket:

```python
grouped_rdd = bucketed_rdd.groupByKey()

def sort_and_flatten(bucket_tuple):
    bucket_num, sublists = bucket_tuple
    all_items = []
    for sublist in sublists:
        all_items.extend(sublist)
    all_items.sort()
    for item in all_items:
        yield item

sorted_rdd = grouped_rdd.flatMap(sort_and_flatten)
```

## Project Structure

```
sample_sort_project/
├── sample_sort.py      # Main implementation
├── README.md           # This file
└── requirements.txt    # Python dependencies
```

## Usage

### Running the Sample Sort

```python
from pyspark import SparkContext
from sample_sort import sample_sort, run_sample_sort_test

# Initialize SparkContext
sc = SparkContext("local[*]", "SampleSort")

# Run with custom parameters
sorted_rdd, exec_time = run_sample_sort_test(sc, n=10000, p=8, s=4, seed=42)

# Stop SparkContext
sc.stop()
```

### Using the sample_sort Function Directly

```python
from pyspark import SparkContext
from sample_sort import sample_sort

sc = SparkContext("local[*]", "SampleSort")

# Create your RDD
rdd = sc.parallelize([3, 1, 4, 1, 5, 9, 2, 6], 4)

# Sort using sample sort
sorted_rdd = sample_sort(rdd, n=8, p=4, s=2)

# Collect results
result = sorted_rdd.collect()
print(result)  # [1, 1, 2, 3, 4, 5, 6, 9]

sc.stop()
```

## Testing with Different Parameters

### Varying Sample Size Factor (s)

The project includes a function to test how different values of `s` affect performance:

```python
from sample_sort import test_with_varying_s

results = test_with_varying_s(sc, n=10000, p=8)
```

This tests `s` values from 1 to `log(p)` and reports execution times.

### Comparing with Spark's Built-in Sort

```python
from sample_sort import compare_with_spark_sort

compare_with_spark_sort(sc, n=10000, p=8)
```

## Performance Considerations

1. **Sample Size (s)**: Larger values of `s` provide better load balancing but increase overhead:
   - Small `s`: Faster sampling, but potentially imbalanced buckets
   - Large `s`: Better balance, but more overhead in sorting sample

2. **Number of Partitions (p)**: Should match the number of available cores for optimal performance

3. **Data Size (n)**: Sample Sort shows better scalability than single-machine sorting for large datasets

## Running the Tests

### Basic Test

```bash
cd sample_sort_project
python sample_sort.py
```

This will run:
1. A basic test with n=100, p=8, s=4
2. A larger test with n=10000, p=8, s=4
3. Tests with varying s values
4. Comparison with Spark's built-in sort

## Requirements

- Python 3.6+
- PySpark

Install dependencies:

```bash
pip install pyspark
```

## Notes

- For single-core execution, you may not see significant performance differences
- For best results, run on a multi-core machine with `p` equal to the number of cores
- For large-scale testing, consider setting up a Spark cluster (in-house or cloud)

## References

- HKUSTx MSBD5003x: Algorithm Design for Big Data / Sorting
- Spark Documentation: https://spark.apache.org/docs/latest/
