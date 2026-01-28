#!/usr/bin/env python3
"""
Zadanie 2: Dodawanie wektorow z multiprocessing
"""

import numpy as np
import time
import multiprocessing as mp
import os


def add_sequential(a, b):
    """Zwykle dodawanie"""
    return a + b


def add_chunk(args):
    """Dodaje fragment wektora"""
    a, b, start, end = args
    return (start, a[start:end] + b[start:end])


def add_parallel(a, b, num_proc):
    """Rownolegle dodawanie"""
    n = len(a)
    chunk_size = n // num_proc
    
    # przygotowanie zadan
    tasks = []
    for i in range(num_proc):
        start = i * chunk_size
        end = n if i == num_proc - 1 else (i + 1) * chunk_size
        tasks.append((a, b, start, end))
    
    # wykonanie rownolegele
    with mp.Pool(num_proc) as pool:
        results = pool.map(add_chunk, tasks)
    
    # zlozenie wyniku
    c = np.empty(n, dtype=a.dtype)
    for start, chunk in results:
        c[start:start + len(chunk)] = chunk
    
    return c


def benchmark(size, proc_list):
    """Test wydajnosci"""
    print(f"\nTest: {size:,} elementow")
    print("-" * 50)
    
    np.random.seed(42)
    a = np.random.rand(size).astype(np.float32)
    b = np.random.rand(size).astype(np.float32)
    
    # sekwencyjnie
    start = time.perf_counter()
    c_seq = add_sequential(a, b)
    seq_time = time.perf_counter() - start
    print(f"Sekwencyjnie: {seq_time * 1000:.4f} ms")
    
    # rownolegle
    for num_proc in proc_list:
        start = time.perf_counter()
        c_par = add_parallel(a, b, num_proc)
        par_time = time.perf_counter() - start
        
        ok = "OK" if np.allclose(c_seq, c_par) else "BLAD"
        speedup = seq_time / par_time
        print(f"{num_proc} procesy: {par_time * 1000:.4f} ms, {speedup:.2f}x, {ok}")


def main():
    print("Dodawanie wektorow - multiprocessing")
    print("=" * 50)
    
    cpu_count = mp.cpu_count()
    print(f"Rdzenie CPU: {cpu_count}")
    
    proc_list = sorted(set([1, 2, 4, cpu_count]))
    
    sizes = [100_000, 1_000_000, 10_000_000, 50_000_000]
    for size in sizes:
        benchmark(size, proc_list)
    

if __name__ == "__main__":
    mp.freeze_support()
    main()
