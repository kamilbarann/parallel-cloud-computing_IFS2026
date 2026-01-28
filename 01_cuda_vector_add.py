#!/usr/bin/env python3
"""
Zadanie 1: Dodawanie wektorow na GPU (CUDA)
"""

import numpy as np
import time

try:
    import pycuda.autoinit
    import pycuda.driver as cuda
    from pycuda.compiler import SourceModule
    CUDA_AVAILABLE = True
except ImportError:
    CUDA_AVAILABLE = False
    print("PyCUDA nie jest zainstalowany")
    print("Zainstaluj: pip install pycuda")
except Exception as e:
    CUDA_AVAILABLE = False
    print(f"Blad CUDA: {e}")


# Kernel CUDA - kazdy watek dodaje jeden element
CUDA_KERNEL = """
__global__ void vector_add(float *a, float *b, float *c, int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n)
    {
        c[idx] = a[idx] + b[idx];
    }
}
"""


def vector_add_cpu(a, b):
    """Dodawanie na CPU"""
    return a + b


def vector_add_gpu(a, b):
    """Dodawanie na GPU"""
    if not CUDA_AVAILABLE:
        raise RuntimeError("CUDA niedostepna")
    
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    n = len(a)
    
    # kompilacja kernela
    mod = SourceModule(CUDA_KERNEL)
    kernel = mod.get_function("vector_add")
    
    # alokacja pamieci GPU
    a_gpu = cuda.mem_alloc(a.nbytes)
    b_gpu = cuda.mem_alloc(b.nbytes)
    c_gpu = cuda.mem_alloc(a.nbytes)
    
    # kopiowanie CPU -> GPU
    cuda.memcpy_htod(a_gpu, a)
    cuda.memcpy_htod(b_gpu, b)
    
    # konfiguracja watkow
    threads = 256
    blocks = (n + threads - 1) // threads
    
    # uruchomienie kernela
    kernel(a_gpu, b_gpu, c_gpu, np.int32(n),
           block=(threads, 1, 1), grid=(blocks, 1))
    
    # kopiowanie GPU -> CPU
    c = np.empty_like(a)
    cuda.memcpy_dtoh(c, c_gpu)
    
    return c


def benchmark(size):
    """Test wydajnosci dla danego rozmiaru"""
    print(f"\nTest: {size:,} elementow")
    print("-" * 40)
    
    np.random.seed(42)
    a = np.random.rand(size).astype(np.float32)
    b = np.random.rand(size).astype(np.float32)
    
    # CPU
    start = time.perf_counter()
    c_cpu = vector_add_cpu(a, b)
    cpu_time = time.perf_counter() - start
    print(f"CPU: {cpu_time * 1000:.4f} ms")
    
    # GPU
    if CUDA_AVAILABLE:
        # rozgrzewka
        _ = vector_add_gpu(a[:1000], b[:1000])
        
        start = time.perf_counter()
        c_gpu = vector_add_gpu(a, b)
        gpu_time = time.perf_counter() - start
        print(f"GPU: {gpu_time * 1000:.4f} ms")
        
        # sprawdzenie poprawnosci
        if np.allclose(c_cpu, c_gpu, rtol=1e-5):
            print("Wyniki zgodne")
        else:
            print("BLAD: wyniki sie roznia!")
        
        speedup = cpu_time / gpu_time
        print(f"Przyspieszenie: {speedup:.2f}x")
    
    return cpu_time, gpu_time if CUDA_AVAILABLE else None


def main():
    print("Dodawanie wektorow - CUDA vs CPU")
    print("=" * 40)
    
    if CUDA_AVAILABLE:
        device = cuda.Device(0)
        print(f"GPU: {device.name()}")
    else:
        print("CUDA niedostepna")
    
    # testy
    sizes = [10_000, 100_000, 1_000_000, 10_000_000]
    for size in sizes:
        benchmark(size)
    
    # wnioski
    print("\n" + "=" * 40)
    print("Wnioski:")
    print("- GPU moze byc wolniejsze dla prostych operacji")
    print("- Narzut transferu CPU<->GPU dominuje")
    print("- Dodawanie to tylko 1 operacja na element")
    print("- GPU oplaca sie dla zlozonych obliczen (np. sieci neuronowe)")
    print("\nZakonczone.")


if __name__ == "__main__":
    main()
