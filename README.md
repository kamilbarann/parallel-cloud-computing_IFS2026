# Parallel Computing Labs

Implementation of parallel computing tasks using CUDA and Python multiprocessing.

## Overview

This repository contains three implementations demonstrating parallel computing concepts:

| Task | Description | Technology |
|------|-------------|------------|
| 1 | Vector Addition (GPU) | PyCUDA |
| 2 | Vector Addition (CPU) | multiprocessing |
| 3 | Matrix Multiplication (CPU) | multiprocessing |

## Requirements

- Python 3.6+
- NumPy
- PyCUDA

```bash
pip install numpy
pip install pycuda
```

## Usage

```bash
python 01_cuda_vector_add.py
python 02_multiprocessing_vector_add.py
python 03_multiprocessing_matrix_mult.py
```

## Task Descriptions

### Task 1: CUDA Vector Addition

Parallel vector addition on GPU using CUDA. Each GPU thread computes one element of the result vector.

**CUDA Kernel:**
```c
__global__ void vector_add(float *a, float *b, float *c, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        c[idx] = a[idx] + b[idx];
    }
}
```

**Process:**
1. Allocate memory on GPU
2. Copy vectors from CPU to GPU
3. Execute kernel (parallel computation)
4. Copy result back to CPU

### Task 2: Multiprocessing Vector Addition

Parallel vector addition using Python's multiprocessing module.

**Strategy:**
- Split vectors into chunks
- Each process computes sum of its chunk
- Combine results

```
Input:  a = [a0, a1, a2, a3, a4, a5, a6, a7]
        b = [b0, b1, b2, b3, b4, b5, b6, b7]

Process 0: a[0:2] + b[0:2]
Process 1: a[2:4] + b[2:4]
Process 2: a[4:6] + b[4:6]
Process 3: a[6:8] + b[6:8]

Output: c = [c0, c1, c2, c3, c4, c5, c6, c7]
```

### Task 3: Multiprocessing Matrix Multiplication

Parallel matrix multiplication C = A × B using row decomposition.

**Strategy:**
- Split matrix A by rows
- Each process multiplies its rows by entire matrix B
- Combine row results into final matrix C

```
Matrix A (split)     Matrix B     Matrix C (result)
┌──────────────┐    ┌────────┐    ┌──────────────┐
│ rows 0-k     │    │        │    │ rows 0-k     │
├──────────────┤  × │ (full) │  = ├──────────────┤
│ rows k-2k    │    │        │    │ rows k-2k    │
├──────────────┤    │        │    ├──────────────┤
│ rows 2k-n    │    │        │    │ rows 2k-n    │
└──────────────┘    └────────┘    └──────────────┘
```

## Performance Notes

### CUDA (Task 1)

For simple vector addition, GPU can be **slower** than CPU because:
- Data transfer overhead (CPU ↔ GPU memory copy)
- Each thread performs only 1 addition operation
- Vector addition is memory-bound, not compute-bound

GPU acceleration works better for:
- Complex computations (neural networks, physics simulations)
- Data already on GPU (no transfer needed)
- Operations with high arithmetic intensity

### Multiprocessing (Tasks 2, 3)

- Process creation and data serialization (pickle) adds overhead
- For small data, sequential execution is faster
- NumPy uses optimized BLAS libraries - hard to beat with simple parallelization

## Project Structure

```
├── 01_cuda_vector_add.py              # GPU vector addition
├── 02_multiprocessing_vector_add.py   # CPU parallel vector addition
├── 03_multiprocessing_matrix_mult.py  # CPU parallel matrix multiplication
└── README.md
```

