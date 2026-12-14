# PySAD-C++

**Hardware-aware standalone C++20/23 streaming anomaly detection engine (`libsad_kernels`) with transparent drop-in `PySAD` Python bindings.**

[![PyPI](https://img.shields.io/pypi/v/pysad-cpp.svg)](https://pypi.org/project/pysad-cpp/)
[![CI](https://github.com/shaginhekvs/pysad-cpp/actions/workflows/ci.yml/badge.svg)](https://github.com/shaginhekvs/pysad-cpp/actions/workflows/ci.yml)
[![C++20](https://img.shields.io/badge/C%2B%2B-20%2F23-blue.svg)](https://github.com/shaginhekvs/pysad-cpp#standalone-c-cmake-usage)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://github.com/shaginhekvs/pysad-cpp#python-drop-in-usage)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://github.com/shaginhekvs/pysad-cpp/blob/main/LICENSE)

PySAD-C++ ports **18 core streaming anomaly detection components** (15 detectors + 3 transforms/calibrators) from [PySAD](https://github.com/selimfirat/pysad) into a zero-Python-dependency C++20/23 library with:
- **Cache-resident SoA data structures** (flat Eytzinger trees, generational-handle slab pools, aligned ring matrices, split complex RFF, fixed-stack 10×10 banded LDL IRLS).
- **Three-tier zero-contention memory & concurrency runtime** (`SlabPool<T>` + lock-free MPSC remote-free queues, per-stream scrubbed `ScratchArena`, `ThreadPool` + `BusyGuard`).
- **Roofline-gated hardware dispatch** across scalar, ARM64 NEON, x86 AVX2/AVX-512, Apple Accelerate AMX, and opt-in `float32` Apple Metal GPU compute.
- **100% drop-in Python interoperability** inheriting `pysad.core.BaseModel` / `BaseTransformer` / `BasePostprocessor`, plus `BackendRegistry` (`"cpp"` | `"python"` | `"verify"`), `patch_pysad()`, `FusedStreamPipeline`, Arrow C Data Interface, and validated `SAD1` binary snapshots.

---

## Real-World Kaggle & PySAD Benchmark Highlights (Apple M1 Pro)

Run via `PYTHONPATH=python python benchmarks/kaggle_real_world_bench.py` against `pysad==0.9.0`:

### Kaggle Credit Card Fraud Detection (`creditcard.arff` — 15,000 chronological txns, 30 features, 61 frauds)
| Model | Py AUROC | C++ AUROC | Py Train (ms) | C++ Train (ms) | Py Infer (ms) | C++ Infer (ms) | Py p99 (µs) | C++ p99 (µs) | 1-pt Speedup | Fused Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **LODA** | 0.9592 | **0.9651** | 315.58 | **28.57** | 255.95 | **40.25** | 220.38 | **6.12** | **7.80×** | **35.46×** |
| **HalfSpaceTrees** | 0.9694 | **0.9752** | 107.90 | **55.64** | 113.88 | **54.23** | 29.62 | **13.21** | **1.97×** | **5.80×** |
| **RSHash** | 0.9666 | **0.9693** | 2,433.27 | **108.04** | 2,564.26 | **123.29** | 477.42 | **21.21** | **21.11×** | **41.61×** |
| **xStream** | 0.9669 | 0.9613 | 3,134.84 | **577.22** | 3,683.12 | **623.09** | 735.89 | **154.88** | **5.65×** | **8.92×** |

> **Full 284,807-transaction Kaggle Credit Card Fraud stream (492 frauds)** on `pysad_cpp.LODA` (fused): **282.10 ms total** (**1,009,605 txns/s**, **0.99 µs/txn**), **AUROC = 0.9528**, **AUPRC = 0.3541**.

### NAB NYC Taxi, PySAD Cardio & KDD Cup 99 HTTP Highlights
| Dataset | Model | Py AUROC | C++ AUROC | 1-pt Speedup | Fused Speedup |
|---|---|---:|---:|---:|---:|
| **NAB NYC Taxi** (10,320 pts) | `OneShotSTL(period=48)` | 0.4846 | **0.4846** | **116.67×** | **225.08×** |
| **NAB NYC Taxi** (10,320 pts) | `PEWMA` | 0.4918 | **0.4918** | 0.99× | **84.33×** |
| **PySAD Cardio** (1,831 × 21) | `RobustRandomCutForest` | 0.8801 | **0.8872** | **17.39×** | **19.39×** |
| **PySAD Cardio** (1,831 × 21) | `StreamKMPlusPlus` | 0.7634 | 0.7284 | **23.12×** | **23.46×** |
| **KDD Cup 99 HTTP** (15,000 × 3) | `LODA` | 0.8904 | **0.9369** | **10.19×** | **59.66×** |
| **KDD Cup 99 HTTP** (15,000 × 3) | `EXPoSE` | 0.9942 | **0.9942** | **3.78×** | **14.72×** |

Across the full 18-component suite, PySAD-C++ beats pure-Python `pysad==0.9.0` by **3.6×–172.0×**, beats upstream Rust `pysad-kernels==0.1.0` on **4/4** models (**3.36×–32.62×**), and scales to **5.13M pts/s** in Python (**393×–410×** over `ThreadPoolExecutor(8)`) and **6.14M pts/s** natively in C++.

---

## Included Components (18)

- **Detectors (15):** `LODA`, `HalfSpaceTrees`, `RobustRandomCutForest`, `ExactStorm`, `PEWMA`, `MedianAbsoluteDeviation`, `StandardAbsoluteDeviation`, `StreamKMPlusPlus`, `KNNCAD`, `xStream`, `RSHash`, `OnlineIsolationForest`, `DAMP`, `SAND`, `EXPoSE`
- **Transforms & Calibrators (3):** `ConformalProbabilityCalibrator`, `DrainLogParser` (zero-regex, DoS-bounded), `OneShotSTL`

---

## Installation

```bash
pip install pysad-cpp
```

Or build from source:
```bash
pip install --no-build-isolation .
```

## Python Drop-In Usage

```python
import numpy as np
import pysad_cpp as pysad  # Drop-in replacement for PySAD!

# 1. Direct drop-in usage (inherits pysad.core.BaseModel)
model = pysad.LODA(num_bins=10, num_random_cuts=100, window_size=256, random_state=42)
X = np.random.randn(10_000, 16)

# Single-point prequential streaming
for x in X[:100]:
    score = model.fit_score_partial(x)

# Fused C++ chunk scoring (zero per-point FFI overhead, GIL-free)
scores = model.fit_score(X)

# 2. Zero-code-change monkey-patch for existing PySAD scripts
with pysad.patch_pysad():
    from pysad.models import LODA
    fast_loda = LODA(random_state=42)
```

## Standalone C++ CMake Usage

`libsad_kernels` has **zero Python linkage** (`otool -L` / `ldd` verified) and installs a standard CMake package:

```cmake
find_package(sad_kernels CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE sad::sad_kernels)
```

See [examples/cpp_consumer/main.cpp](https://github.com/shaginhekvs/pysad-cpp/blob/main/examples/cpp_consumer/main.cpp) for a complete standalone C++ example.

## Research Paper & Kaggle Notebook

- **Research Paper (PDF & HTML):** [PDF (8 pages)](https://github.com/shaginhekvs/pysad-cpp/blob/main/output/pdf/pysad-cpp-streaming-anomaly-detection-2026-12-14.pdf) | [HTML](https://github.com/shaginhekvs/pysad-cpp/blob/main/paper/index.html)
- **Live Kaggle Benchmark Notebook:** [Kaggle Credit Card Fraud Benchmark](https://www.kaggle.com/code/shaginhekvs/pysad-c-streaming-credit-card-fraud-benchmark) | [Source .ipynb](https://github.com/shaginhekvs/pysad-cpp/blob/main/notebooks/pysad_cpp_kaggle_creditcard_benchmark.ipynb)
- **Architecture & Verification Logs:** [ARCHITECTURE.md](https://github.com/shaginhekvs/pysad-cpp/blob/main/ARCHITECTURE.md) | [AGENT_LOG.md](https://github.com/shaginhekvs/pysad-cpp/blob/main/AGENT_LOG.md)
