# Parallel Computing Labs

Two vector addition examples use the same operation to explore different overheads. The CUDA version moves arrays between the host and the GPU. The CPU version splits the inputs between processes. A third example distributes matrix multiplication.

## Overview

| Task | Description | Technology |
|------|-------------|------------|
| 1 | [Vector addition on the GPU](01_cuda_vector_add.py) | PyCUDA |
| 2 | [Vector addition on the CPU](02_multiprocessing_vector_add.py) | multiprocessing |
| 3 | [Matrix multiplication on the CPU](03_multiprocessing_matrix_mult.py) | multiprocessing |

## Requirements

- Python 3.6+
- NumPy
- PyCUDA and a CUDA-capable GPU for the GPU measurement in Task 1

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

## What the timers include

| Experiment | Timed work | Baseline |
|---|---|---|
| CUDA addition | A call to `vector_add_gpu` after a warm-up, including transfers to and from GPU memory | NumPy addition |
| Process-based addition | Creating a pool, passing arrays and slice boundaries to workers, and assembling the output | Sequential addition |
| Matrix multiplication | Starting the pool and distributing rows of A along with matrix B | NumPy matrix multiplication |

The scripts print timings for each run. There is no saved benchmark series in this repository. To compare runs, keep input size and hardware fixed, repeat each configuration and record the NumPy thread settings. The matrix baseline may already use multiple BLAS threads.

## Project Structure

```
├── 01_cuda_vector_add.py              # GPU vector addition
├── 02_multiprocessing_vector_add.py   # CPU parallel vector addition
├── 03_multiprocessing_matrix_mult.py  # CPU parallel matrix multiplication
└── README.md
```
