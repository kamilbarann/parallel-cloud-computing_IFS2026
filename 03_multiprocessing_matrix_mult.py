#!/usr/bin/env python3
"""
Zadanie 3: Mnozenie macierzy z multiprocessing
"""

import numpy as np
import time
import multiprocessing as mp
import os


def mult_numpy(A, B):
    """Mnozenie przez NumPy"""
    return np.dot(A, B)


def compute_rows(args):
    """Oblicza fragment wierszy - dla procesu"""
    A, B, start, end = args
    return (start, np.dot(A[start:end, :], B))


def mult_parallel(A, B, num_proc):
    """Rownolegle mnozenie"""
    m = A.shape[0]
    rows_per_proc = m // num_proc
    
    tasks = []
    for i in range(num_proc):
        start = i * rows_per_proc
        end = m if i == num_proc - 1 else (i + 1) * rows_per_proc
        tasks.append((A, B, start, end))
    
    with mp.Pool(num_proc) as pool:
        results = pool.map(compute_rows, tasks)
    
    C = np.empty((m, B.shape[1]), dtype=A.dtype)
    for start, rows in results:
        C[start:start + len(rows), :] = rows
    
    return C


def benchmark(size, proc_list):
    """Test wydajnosci"""
    print(f"\nTest: {size}x{size}")
    print("-" * 50)
    
    np.random.seed(42)
    A = np.random.rand(size, size).astype(np.float32)
    B = np.random.rand(size, size).astype(np.float32)
    
    mem_mb = A.nbytes / 1024 / 1024
    print(f"Pamiec: {mem_mb:.1f} MB na macierz")
    
    # numpy
    start = time.perf_counter()
    C_np = mult_numpy(A, B)
    np_time = time.perf_counter() - start
    print(f"NumPy: {np_time * 1000:.2f} ms")
    
    # rownolegle
    for num_proc in proc_list:
        start = time.perf_counter()
        C_par = mult_parallel(A, B, num_proc)
        par_time = time.perf_counter() - start
        
        ok = "OK" if np.allclose(C_np, C_par, rtol=1e-4) else "BLAD"
        ratio = np_time / par_time
        print(f"{num_proc} procesy: {par_time * 1000:.2f} ms, vs NumPy: {ratio:.2f}x, {ok}")


def main():
    print("Mnozenie macierzy - multiprocessing")
    print("=" * 50)
    
    cpu_count = mp.cpu_count()
    print(f"Rdzenie CPU: {cpu_count}")
    
    # dzielimy macierz A na wiersze
    # kazdy proces mnozy swoje wiersze przez cala macierz B
    print("\nStrategia: dekompozycja wierszowa")
    
    proc_list = sorted(set([1, 2, 4, cpu_count]))
    
    sizes = [100, 500, 1000, 2000]
    for size in sizes:
        benchmark(size, proc_list)


if __name__ == "__main__":
    mp.freeze_support()
    main()
