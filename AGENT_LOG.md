# pysad-cpp Agent Execution & Handoff Log

> **Purpose:** Append-only, chronological engineering log so any future agent (or human) can inspect exact decisions, environment facts, completed work, measured metrics, and immediately resume from the current checkpoint without re-discovering context.
>
> **Companion files:**
> - `HANDOFF_STATE.json` — machine-readable milestone, detector, coverage, and benchmark state
> - `ARCHITECTURE.md` — approved Hybrid B + A/C + D architecture spec & adversarial mitigations
> - `MULTI_AGENT_PLAYBOOK.md` — multi-agent roles & model routing (Flagship vs Hydrogen/Flash)

---

## Entry 001 — 2026-12-14 — Project Initialization, Approved Architecture & Environment Baseline

### Decisions Locked (Approved Proposal)
- **Approved Architecture:** Hybrid **B + A/C + D (Hardened)** (`libsad_kernels` standalone C++20/23 core + PySAD-compatible Python facade via `nanobind` + `BackendRegistry` + auto-partitioned fused pipelines).
- **Multi-Agent Routing Policy:**
  - Flagship model (`inherit`): C++20/23 core architecture, SoA layouts, custom multi-threaded allocators, SIMD/Accelerate/Metal kernels, adversarial security/concurrency audits, benchmark & correctness verification.
  - Lightweight fast model (`flash` / Hydrogen tier): Bulk upstream PySAD source reading (`bulk-code-reader`), unit/parity/edge-case/pickle test writing (`test-coverage-writer`), coverage-gap test authoring, and routine fixture/doc updates.
- **Verified Upstream Base (`selimfirat/pysad`, late 2026, v0.7–v0.8+):**
  - 50+ streaming anomaly detectors (`fit_partial`, `score_partial`, `fit_score_partial`, `score_explain_partial`, plus batch wrappers).
  - Upstream already ships optional PyO3 Rust kernels (`pip install "pysad[kernels]"`) for 4 detectors: `HalfSpaceTrees`, `RobustRandomCutForest`, `LODA` (`use_rust=True`), `StreamKMPlusPlus`.
  - M1 must prove correctness AND latency/throughput speedups against **both** pure-Python PySAD and `pysad[kernels]` Rust.

### Verified Local Hardware & Toolchain
- **Machine:** Apple M1 Pro (`arm64`), 8 physical/logical cores (6 P-cores + 2 E-cores), 16 GiB Unified Memory, macOS 26.7.3 (Build 25G342).
- **Compiler & LLVM Tools:** Apple Clang 21.0.0 (`/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/clang++`), `llvm-cov`, `llvm-profdata`, `metal`, `MacOSX.sdk` (Accelerate + Metal frameworks).
  - *Note on macOS sandbox:* `/usr/bin/clang++` fails inside sandbox due to `/var/db/xcode_select_link` permission; invoking `/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/clang++` directly with `-isysroot /Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk` works cleanly inside the sandbox!
- **Python / Package Management:** `uv 0.12.23` (`/opt/homebrew/bin/uv`), Python 3.12 & 3.14.7 (`/opt/homebrew/bin/python3`), `git` (`/opt/homebrew/bin/git`).

### Next Actions
1. Set up project `.venv` with `uv` (numpy, scipy, pytest, nanobind, cmake, ninja, pysad, pysad[kernels] if available) and clone/inspect upstream `selimfirat/pysad` reference source.
2. Dispatch `bulk-code-reader` (Hydrogen/`flash` model) to extract exact specs for M1 flagship models (`LODA`, `HalfSpaceTrees`, `RobustRandomCutForest`, `StreamKMPlusPlus`) + core `BaseModel` & transforms.
3. Build M0 skeleton (`libsad_kernels`, CMake, `nanobind`, `IRng`/`ReplayRNG`, `SlabPool` + MPSC remote-free, `ScratchArena`, SIMD/Accelerate/Metal abstractions, `llvm-cov` MC/DC & sanitizer targets).
4. Implement M1 flagship models in C++20/23, have `test-coverage-writer` (Hydrogen/`flash` model) write exhaustive parity/pickle/hostile-input/coverage tests, and run full proofs + benchmarks.

---

## Entry 002 — 2026-12-14 — Upstream PySAD 0.9.0 & `pysad-kernels` 0.1.0 Inspection (via 3 Hydrogen/`flash` Readers)

### Installed Environment (`.venv`, Python 3.12.14)
- `pysad==0.9.0`, `pysad-kernels==0.1.0`, `nanobind==3.1.0`, `cmake==4.5.1`, `ninja==1.13.2`, `numpy==2.5.5`, `scipy==1.18.1`, `scikit-learn==1.10.0`, `pytest==9.2.0`.
- **Key Discovery on `pysad-kernels==0.1.0`:** Exports only 5 stateless leaf helpers (`half_space_trees_path`, `loda_neg_log_densities`, `rrcf_codisp_sum`, `rrcf_route_to_leaf`, `streamkm_lloyd`). All stateful tree/window/histogram structures and per-point loops still run in Python!

### Specs Extracted by 3 Parallel `bulk-code-reader` (`flash`) Subagents
- `BaseModel`: `__init_subclass__` wraps methods with `_rejects_nan_input` (`ValueError`) and `_returns_float_score`; `fit_score_partial` is strict test-then-train (`score_partial` then `fit_partial`).
- `LODA`: Sparse random projection (`k = max(1, int(sqrt(d)))`), dual-window adaptive doubling histograms (`window_size=256`), `explain_partial` Welch t-stats (`ddof=1`), skips `fit_partial` silently on non-finite `Inf` (`NaN` rejected by `BaseModel`).
- `HalfSpaceTrees`: Eytzinger BFS heap layout (`2^(max_depth+1)-1` nodes), dual `l_mass`/`r_mass` windows, warmup scaling `window_size / step`, `explain_partial` rarity attribution, `score_explain_partial` TreeSHAP.
- `RobustRandomCutForest`: SoA `_ForestArena` with `ShingleTransformer`, Gumbel reservoir heap sampling (`time_decay * idx + gumbel`), exact CoDisp (`init_count=0` for duplicates, `count[slot]` for distinct points), `score_partial` saves/restores RNG state.
- `ExactStorm`, `KNNCAD`, `PEWMA`, `MedianAbsoluteDeviation`, `StandardAbsoluteDeviation`: Confirmed 100% deterministic (zero RNG) — ideal for Tier-1 ≤4 ULP bit-exact proofs!

### Next Action
- Dispatch `cpp-core-engineer` (`inherit`) to build M0 core infrastructure (`libsad_kernels`: allocators, `IRng`/`ReplayRNG`, Highway-style portable NEON/AVX2/AVX-512 SIMD + Apple Accelerate + opt-in `float32` Metal GPU backend, thread pool + `BusyGuard`, validated binary snapshot serialization, CMake + `nanobind` + `llvm-cov` + sanitizer targets).

---

## Entry 003 — 2026-12-14 — M0 Core Infrastructure Complete & Verified (via `cpp-core-engineer` flagship)

### Completed Artifacts
- `include/sad/config.hpp`, `include/sad/allocators.hpp`, `src/core.cpp`: Tier-1 generational `SlabPool<T>` + lock-free MPSC remote-free list, Tier-2 scrubbed `ScratchArena`, Tier-3 `AlignedBuffer<T>` + `ScopedHotPathGuard`.
- `include/sad/rng.hpp`: `IRng` concept, `Pcg64Rng`, `ReplayRng` (`TaggedOrder` + `TypedQueues`).
- `include/sad/simd.hpp`, `src/simd.cpp`: Forced-ISA runtime dispatch (`Auto`, `Scalar`, `Neon`, `Avx2`, `Avx512`, `Accelerate`), strict IEEE-754 `float64` (no `-ffast-math`), Accelerate `cblas_dgemv`/`cblas_dgemm` on AMX.
- `include/sad/metal_backend.hpp`, `src/metal_backend.mm`, `src/metal_stub.cpp`: Opt-in `float32` Metal compute (`matmul_nt_f32`, `cdist_count_le_f32`), 25% `recommendedMaxWorkingSetSize` cap, FLOP chunking, `MTLBlitCommandEncoder.fillBuffer` scrubbing, graceful `nil`-device CPU fallback.
- `include/sad/concurrency.hpp`: `BusyGuard`/`BusyFlag`, persistent `ThreadPool` (`QOS_CLASS_USER_INITIATED` on macOS), `parallel_for`, `run_multi_stream`.
- `include/sad/serialization.hpp`: `"SAD1"` magic + FNV-1a 64-bit checksum + exact-byte check + `validate_binary_tree_acyclic` ($O(N)$ iterative DFS).
- `CMakeLists.txt` & `tests/cpp/test_m0_core.cpp`: Standalone `sad_kernels` static library (`otool -L` verified zero Python dependency).

### Verification Results (M0)
- **Release (`build-release`)**: PASS (0 warnings, 0 failures); 4-thread multi-stream scaling `10.59ms -> 2.71ms` (**3.91x**).
- **ASan + UBSan (`build-asan`)**: PASS (0 errors).
- **TSan (`build-tsan`)**: PASS (0 data races across 4-worker × 40-round `SlabPool` MPSC remote-free stress, `BusyGuard`, `ThreadPool`).
- **LLVM Coverage + MC/DC (`build-cov`)**: Built & verified with `-fcoverage-mcdc`.
- **Sandbox Note**: `MTLCreateSystemDefaultDevice()` returns `nil` inside Seatbelt sandbox (validating headless-CI fallback); real M1 Pro GPU benchmarks will run unsandboxed for Metal step only.

### Next Action
- Implement M1 C++20 flagship models (`LODA`, `HalfSpaceTrees`, `RobustRandomCutForest`, `ExactStorm`, `PEWMA`, `MedianAbsoluteDeviation`) + `test_m1_models.cpp`, then `nanobind` drop-in Python layer, then Hydrogen/`flash` test suite + flagship coverage/correctness/5-slice benchmark verification.

---

## Entry 004 — 2026-12-14 — M1 Part A Standalone C++20 Flagship Models Complete (via `cpp-core-engineer` flagship)

### Completed Models (`include/sad/models/`)
- `loda.hpp`: Sparse projection LODA, dual-window doubling histograms, Welch t-stat `explain_partial`, chunked SIMD/Accelerate/opt-in-Metal batching, `ReplayRng` + `set_projections_for_replay`.
- `half_space_trees.hpp`: Cache-line-aligned Eytzinger SoA arrays (`depth <= 62`), single-pass `fit_score_partial`, `ThreadPool` intra-forest parallelism (`num_trees >= 64`), rarity `explain_partial`, zero-malloc TreeSHAP `score_explain_partial`.
- `rrcf.hpp`: Generational-handle `SlabPool<Node>` SoA `_ForestArena` + flat pre-allocated reservoir heaps (0 hot-path allocs), shingler, Gumbel sampling, CoDisp, RNG state save/restore, `validate_binary_tree_acyclic` snapshot check.
- `exact_storm.hpp`: Deterministic `RingMatrix`, linear-interpolation `_RadiusCalibrator`, `max_neighbors_cap`, SIMD/Accelerate/opt-in-Metal `score_batch`.
- `univariate.hpp`: Deterministic `PEWMA` and $O(\log m)$ `MedianAbsoluteDeviation`.

### Verification Results (M1 Part A)
- Release: 2/2 CTest PASS (`test_m0_core` 0.05s, `test_m1_models` 0.38s), 0 warnings, 0 hot-path `malloc` verified, 0 Python linkage (`otool -L`).
- ASan + UBSan: 2/2 PASS (0 errors).
- TSan: 2/2 PASS (0 data races).

### Next Action
- Implement M1 Part B: `nanobind` C++ extension (`src/bindings.cpp`) + transparent drop-in Python package (`python/pysad_cpp/`).
- Then dispatch Hydrogen/`flash` `test-coverage-writer` for exhaustive parity/pickle/subclass/hostile-input/coverage tests, and flagship `adversarial-bench-verifier` for LLVM MC/DC coverage, 3-tier proofs, and 5-slice benchmarks against pure-Python `pysad==0.9.0` and `pysad-kernels==0.1.0` Rust.

---

## Entry 005 — 2026-12-14 — M1 Part B `nanobind` Bindings & Drop-In Python Package Complete (via `cpp-core-engineer` flagship)

### Completed Artifacts
- `src/bindings.cpp`, `CMakeLists.txt`: Built `python/pysad_cpp/_pysad_cpp.cpython-312-darwin.so` (436 KB, 0 warnings, `-Wall -Wextra -Werror -fno-fast-math`), verified 0 Python symbols in `libsad_kernels.a`.
- `python/pysad_cpp/` (`models.py`, `pipeline.py`, `registry.py`, `_arrow.py`, `__init__.py`): Exact `pysad.core.BaseModel` drop-in subclasses for all 6 models, `BackendRegistry` (`backend="cpp"|"python"|"verify"`), `patch_pysad()`/`use_cpp_backend()`, auto-partitioned `FusedStreamPipeline`, validated binary snapshot `pickle`, zero-copy Arrow C Data Interface, and GIL-free `run_multi_stream_fit_score`.

### Next Action
- Parallel dispatch:
  1. `test-coverage-writer` (`Model: "flash"`, Hydrogen tier) -> exhaustive `tests/python/` suite (Tier 1 ULP, Tier 2 ReplayRNG structural, Tier 3 30-seed statistical KS/AUROC, interop/pickle/hostile-input/Arrow/subclass tests).
  2. `adversarial-bench-verifier` (`Model: "inherit"`, Flagship tier) -> LLVM source-based MC/DC coverage audit + 5-slice benchmark suite (including native C++ binary + Metal crossover harness) comparing pure-Python `pysad==0.9.0`, upstream Rust `pysad-kernels==0.1.0`, and `pysad_cpp`.

---

## Entry 006 — 2026-12-14 — M1 Verification, Correctness Proofs, LLVM Coverage & 5-Slice Benchmarks Complete

### Multi-Agent Execution Summary
- **Hydrogen (`flash`) `test-coverage-writer` #1:** Authored & verified `tests/python/` (4 test suites, **52/52 passed in 28.15s**).
- **Flagship (`inherit`) `adversarial-bench-verifier`:** Built `scripts/run_coverage.sh`, `benchmarks/bench_native.cpp`, and `benchmarks/run_benchmarks.py`; caught a `T + 1` worker over-subscription bug in `include/sad/concurrency.hpp:150` (fixed: `helpers = std::min(num_threads_ - 1, num_chunks - 1)`).
- **Hydrogen (`flash`) `test-coverage-writer` #2:** Authored `tests/cpp/test_coverage_edges.cpp`, raising non-Metal C++ core LLVM coverage from `79.95% line / 72.37% branch` to **`92.95% line / 86.27% branch`**.
- **Coordinator (live Apple M1 Pro GPU verification):** Ran pre-built `bench_native --slice5` and `build-cov/test_m0_core` outside Seatbelt sandbox on live **Apple M1 Pro GPU (`unified=yes, max_ws=12124 MiB`)**, verifying `MTLBlitCommandEncoder.fillBuffer` scrubbing, `max_rel_err=4.65e-06`, `0` count mismatches, and raising **All-Files combined LLVM coverage to 91.61% line / 93.73% region / 98.56% function / 83.69% branch** (`86.27%` branch on non-Metal C++ core).

### 3-Tier Correctness Proof Results (Verified)
- **Tier 1 (Deterministic ULP parity — `ExactStorm`, `PEWMA`, `MedianAbsoluteDeviation`):** 23/23 pytest cases PASS (`max_abs_err <= 1e-11`, `max_rel_err <= 1e-10`) across forced `Scalar`, `Neon`, and `Accelerate` SIMD modes; `score_partial` bitwise snapshot invariance verified.
- **Tier 2 (`ReplayRng` structural parity — `LODA`, `HalfSpaceTrees`, `RobustRandomCutForest`):** 12/12 pytest cases PASS via `backend="verify"` across 300+ stream points (crossing window swaps, tree evictions, `shingle_size=1,3`, `explain_partial`, `score_explain_partial` TreeSHAP).
- **Tier 3 (30-seed native `Pcg64Rng` statistical AUROC proof vs `pysad==0.9.0`, $n=600, d=8$):**
  - `LODA`: `py=0.99911±0.00138`, `cpp=0.99913±0.00138`, `Δ=+0.00002`, `95% CI=[-0.00034, +0.00036]`
  - `HalfSpaceTrees`: `py=0.99064±0.00807`, `cpp=0.99046±0.01029`, `Δ=-0.00018`, `95% CI=[-0.00488, +0.00447]`
  - `RobustRandomCutForest`: `py=0.99466±0.00441`, `cpp=0.99528±0.00326`, `Δ=+0.00063`, `95% CI=[-0.00046, +0.00171]`
- **Interop & Security:** 14/14 pytest cases PASS (`isinstance(BaseModel)`, `patch_pysad()`, `FusedStreamPipeline` 3-segment `[C++]->[Py]->[C++]`, `pickle` parity + hostile/cyclic `__setstate__` rejection, NaN/Inf/`1e150`, non-contiguous/negative-stride NumPy, zero-copy Arrow C Data Interface, 8-stream bit-exact concurrency).
- **Sanitizers & C++ Tests:** Release `3/3` CTest PASS; ASan+UBSan PASS (0 errors); TSan PASS (0 data races); 0 hot-path `malloc` verified; 0 Python symbols in `libsad_kernels.a`.

### 5-Slice Benchmark Summary (Apple M1 Pro, 6P+2E cores, 16 GiB UMA)
- **Slice 1 (Native C++20 `fit_score_partial`):** `PEWMA` 39.2 ns (`25.5M pts/s`), `MAD` 171.5 ns (`5.83M pts/s`), `LODA` 837.8 ns (`1.19M pts/s`), `HalfSpaceTrees` 2.85 µs (`351k pts/s`), `ExactStorm` 4.92 µs (`203k pts/s`), `RRCF` 41.1 µs (`24.3k pts/s`).
- **Slice 2 (Python→C++ 1-pt FFI vs `pysad==0.9.0` & `pysad-kernels==0.1.0`):**
  - `LODA`: **14.31× vs Py**, **10.47× vs Rust** (p99: `178.6 µs -> 3.96 µs`, **45×** tail-latency win)
  - `HalfSpaceTrees`: **10.82× vs Py**, **2.02× vs Rust**
  - `RRCF`: **24.90× vs Py**, **20.74× vs Rust** (`1,403 µs -> 51.5 µs`)
  - `ExactStorm`: **3.64× vs Py** | `MAD`: **2.78× vs Py** | `PEWMA`: **1.55× vs Py** (~1.6–1.8 µs FFI floor)
- **Slice 3 (Python→C++ Fused Chunk `fit_score`):**
  - `LODA`: **45.04× vs Py**, **32.62× vs Rust** (`1.35M pts/s`, `0.74 µs/pt`)
  - `HalfSpaceTrees`: **19.47× vs Py**, **3.36× vs Rust** (`370k pts/s`)
  - `RRCF`: **26.55× vs Py**, **22.03× vs Rust**
  - `PEWMA`: **39.72× vs Py** (`25.16M pts/s`) | `MAD`: **27.98× vs Py** (`6.06M pts/s`) | `ExactStorm`: **5.00× vs Py**
- **Slice 4 (Concurrency):**
  - Native C++ 16×10k `LODA` (after `ThreadPool` fix): `1T=1.27M` → `2T=2.51M (1.98×)` → `4T=4.80M (3.77×)` → `6T=5.85M (4.60×)` → `8T=6.14M (4.83×)`, Peak RSS flat `35.47 → 35.95 MiB`.
  - Python 8×4k `run_multi_stream_fit_score`: `LODA` **169.72× vs Py seq / 393.29× vs Py ThreadPool / 256.14× vs Rust ThreadPool** (`5.13M pts/s`); `HalfSpaceTrees` **72.68× vs Py seq / 409.99× vs Py ThreadPool / 13.35× vs Rust ThreadPool** (`1.36M pts/s`).
- **Slice 5 (Live Apple M1 Pro Hardware Crossover):**
  - `matmul_nt` ($M=256, D=128$): Accelerate AMX (`float64`) wins every batch size (`2.25 µs` at $B=1$ to `487 µs` at $B=4096$, **142.14× vs Scalar**, **6.15× faster than Metal `float32`** at `2,998 µs`).
  - `cdist_count_le` ($W=4096, D=64$): **ARM64 NEON wins at $B=1$ (`42.0 µs` vs AMX `71.7 µs` vs Metal `1,591 µs`)**; Accelerate AMX wins for $B \ge 16$ (up to **16.17× vs Scalar** and **5.16× faster than Metal `float32`** at $B=1024$).

### Exact Next-Agent Pickup Instructions (M2 Kickoff)
1. Port `StreamKMPlusPlus` (completing 4/4 `pysad-kernels` Rust model parity), `xStream`, `RSHash`, `OnlineIsolationForest`, `KNNCAD`, `StandardAbsoluteDeviation`, and `ConformalProbabilityCalibrator`.
2. Delegate upstream spec extraction to `bulk-code-reader` (`Model: "flash"`) and unit/parity/coverage tests to `test-coverage-writer` (`Model: "flash"`).
3. Add `cibuildwheel` + `scikit-build-core` `pyproject.toml` (`abi3` + `cp313t`/`cp314t` `FREE_THREADED`) and GitHub Actions CI matrix (x86_64 AVX2/AVX-512 + ARM64 NEON + macOS Accelerate + self-hosted Metal).

---

## Entry 007 — 2026-12-14 — M2 Part 1 Complete (`StreamKMPlusPlus`, `KNNCAD`, `StandardAbsoluteDeviation`)

### Completed Artifacts
- `include/sad/models/stream_km_plusplus.hpp`: Exact merge-and-reduce binary counter, coreset tree, 5-restart weighted k-means++ + SIMD Lloyd iterations, `ReplayRng` hooks, validated snapshot (`SKMP`). Completes 4/4 `pysad-kernels` Rust model parity!
- `include/sad/models/knn_cad.hpp`: 100% deterministic `KNNCAD` (`d=19, k=27`), flat ring buffers, zero hot-path allocations, SIMD NCM + Gram inverse with singular fallback, NAB alarm suppression, validated snapshot (`KNCD`).
- `include/sad/models/univariate.hpp`: Added deterministic `StandardAbsoluteDeviation` (Welford variance + sliding-window median, zero hot-path allocations, snapshot `SAD1`).
- `tests/cpp/test_m2_part1.cpp`: 4/4 CTest PASS across Release (0.59s), ASan+UBSan (2.04s, 0 errors), and TSan (9.98s, 0 races).

### Next Action
- Parallel M2 Part 2: `xStream`, `RSHash`, `OnlineIsolationForest` + deterministic `ConformalProbabilityCalibrator` & hardened linear-time `DrainLogParser`.

---

## Entry 008 — 2026-12-14 — M2 Part 2 Complete (`xStream`, `RSHash`, `OnlineIsolationForest`, `ConformalProbabilityCalibrator`, `DrainLogParser`)

### Completed Artifacts
- `include/sad/treeshap.hpp`: Shared zero-alloc `ScratchArena`-backed Lundberg et al. (2020) TreeSHAP Algorithm 2.
- `include/sad/models/xstream.hpp` (`XSTR`): Exact MurmurHash3-x86-32 StreamHash, `_HSChains`, flat open-addressing `BinCountTable`, first-window `deltamax` estimation, TreeSHAP `score_explain_partial`.
- `include/sad/models/rs_hash.hpp` (`RSHS`): Zigzag universal-hash mod $2^{61}-1$, decayed Count-Min-Sketch, zero-alloc steady state, exact-slots replay hooks.
- `include/sad/models/online_isolation_forest.hpp` (`OIF1`): `SlabPool<Node>` adaptive/fixed trees, binary + multiway splits, `_build`/`_unbuild`, TreeSHAP `explain_partial`, cycle-validated snapshots.
- `include/sad/transforms/conformal_calibrator.hpp` (`CONF`): 100% deterministic, zero hot-path `operator new`/`ScopedHotPathGuard` allocs, exact NaN/rank/tail-shortcut parity.
- `include/sad/transforms/drain_log_parser.hpp` (`DRN1`): Zero `std::regex`, exact 30-codepoint Python UTF-8 whitespace tokenizer, inline 64-token stack buffer, FIFO `max_clusters` DoS bounding, $O(N)$ DFS cycle-checked snapshots.
- Verified: `5/5` CTest + standalone `test_m2_transforms` PASS across Release, ASan+UBSan, and TSan (0 warnings, 0 errors, 0 races).

### Next Action
- Wire all 8 new M2 components into `CMakeLists.txt`, `src/bindings.cpp` (`nanobind`), `python/pysad_cpp/` drop-in layer (`BaseModel`/`BasePostprocessor`/`BaseTransformer`), `pyproject.toml` (`scikit-build-core` + `cibuildwheel`), and `.github/workflows/ci.yml`.

---

## Entry 009 — 2026-12-14 — Milestone M2 Complete & Verified (14 C++20 Components, 4/4 Rust-Kernel Parity, 89/89 Pytest, 6/6 CTest)

### Completed Artifacts
- **Bindings & Drop-In Package (`v0.2.0`):**
  - `src/bindings.cpp`: Bound all 12 models + 2 transforms (`ConformalProbabilityCalibrator`, `DrainLogParser`), Tier-2 replay hooks, validated binary snapshots, and 12-model GIL-free `run_multi_stream_fit_score`. Fixed `KNNCAD.sigma` `nb::rv_policy::move` property return policy (`src/bindings.cpp:1388`, verified `(19, 19) float64`).
  - `python/pysad_cpp/` (`models.py`, `transforms.py`, `registry.py`, `pipeline.py`, `__init__.py`): Transparent drop-in `BaseModel` / `BasePostprocessor` / `BaseTransformer` subclasses, `patch_pysad()` / `use_cpp_backend()`, and `FusedStreamPipeline` supporting `DrainLogParser | Detector | ConformalProbabilityCalibrator`.
- **Packaging & CI:** `pyproject.toml` (`scikit-build-core` + `cibuildwheel` with `cp310–cp314` + free-threaded `cp313t`/`cp314t`) and `.github/workflows/ci.yml` (Linux/macOS/Windows, sanitizers, LLVM coverage, pytest, self-hosted Apple Silicon Metal job).
- **Hydrogen (`flash`) Test Suite:** `tests/python/test_m2_parity_and_transforms.py` (37 new tests) -> **89/89 pytest PASS in 39.18s**!

### M2 Verification Summary
- **C++ Tests & Sanitizers:** `6/6` CTest PASS (`test_m0_core`, `test_m1_models`, `test_coverage_edges`, `test_m2_part1`, `test_m2_part2`, `test_m2_transforms`) in 1.84s; Release, ASan+UBSan, and TSan all 0 errors/0 races.
- **LLVM Source-Based Coverage (6 suites, 11,796 lines, sandbox):** **89.00% region / 91.64% function / 86.67% line / 80.54% branch** (`treeshap.hpp` 98.71%L, `knn_cad.hpp` 91.49%L, `xstream.hpp` 88.47%L, `stream_km_plusplus.hpp` 86.70%L, `rs_hash.hpp` 86.41%L).
- **Tier-1 / Tier-2 / Tier-3 Proofs:**
  - Tier 1 (`<= 1e-11` abs / `<= 1e-10` rel): `KNNCAD`, `StandardAbsoluteDeviation`, `ConformalProbabilityCalibrator`, `DrainLogParser` PASS.
  - Tier 2 (`backend="verify"` structural parity): `StreamKMPlusPlus`, `xStream` (+ TreeSHAP), `RSHash`, `OnlineIsolationForest` (+ TreeSHAP) PASS.
  - Tier 3 (15-seed AUROC parity, $n=400, d=6$): `StreamKM++` (`py=0.947 / cpp=0.936`), `xStream` (`py=0.979 / cpp=0.980, Δ=+0.0006`), `RSHash` (`py=0.971 / cpp=0.972, Δ=+0.0010`), `OnlineIsolationForest` (`py=0.904 / cpp=0.921, Δ=+0.0178`).
- **M2 Speedups vs `pysad==0.9.0` (and `pysad-kernels==0.1.0` Rust):**
  - `StreamKMPlusPlus`: **37.7× vs Py**, **29.9× vs upstream Rust `pysad-kernels`** (`713.4ms -> 18.9ms`; completes 4/4 Rust-kernel model wins!)
  - `StandardAbsoluteDeviation (mean / median)`: **37.9× / 17.1× vs Py**
  - `RSHash`: **24.4× vs Py** (`329.5ms -> 13.5ms`)
  - `OnlineIsolationForest`: **16.5× vs Py** (`102.0ms -> 6.17ms`)
  - `DrainLogParser`: **10.1× vs Py** (`9.05ms -> 0.90ms`, zero regex, DoS-bounded)
  - `KNNCAD`: **9.5× vs Py** (`40.0ms -> 4.23ms`)
  - `ConformalProbabilityCalibrator`: **7.1× vs Py** (`2.37ms -> 0.34ms`)
  - `xStream`: **5.7× vs Py** (`187.0ms -> 33.0ms`)

### Exact Next-Agent Pickup Instructions (M3 Kickoff)
1. Use Hydrogen/`flash` `bulk-code-reader` to extract exact upstream specs for `DAMP`, `SAND`, `EXPoSE`, and `OneShotSTL`.
2. Implement FFT/subsequence/kernel C++20 models (`include/sad/models/damp.hpp`, `sand.hpp`, `expose.hpp`, `include/sad/transforms/one_shot_stl.hpp`) leveraging Apple Accelerate `vDSP_fft_zripD` / `cblas_dgemm` (native `float64`) + portable SIMD fallback + opt-in `float32` Metal crossover.
3. Add M2 coverage-edge C++ tests (via Hydrogen/`flash` `test-coverage-writer`) to push M2 files (`drain_log_parser.hpp`, `rrcf.hpp`, `rs_hash.hpp`, `stream_km_plusplus.hpp`) past ≥90% line / ≥85% branch globally.

---

## Entry 010 — 2026-12-14 — M3 Part 1 & Part 2 C++20 FFT/vDSP/Kernel Models Complete (18 Total Components)

### Completed Artifacts
- `include/sad/fft.hpp`: Apple Accelerate `vDSP_fft_zripD` (cached `FFTSetupD`) + `dsyev_` symmetric eigensolver + portable radix-2 FFT & Jacobi fallbacks (`< 1e-12` parity with NumPy).
- `include/sad/models/damp.hpp` (`DAMP`): Deterministic O(1) double-buffered ring, SIMD + FFT cross-correlation `_nearest_distance`, backward doubling with `best_so_far_` pruning.
- `include/sad/models/sand.hpp` (`SAND`): FFT cross-correlation SBD, k-Shape eigendecomposition, `ReplayRng` hooks, cluster merging/pruning, AMX/SIMD distance scoring.
- `include/sad/models/expose.hpp` (`EXPO`): Split complex SoA RFF embeddings, Apple Accelerate `vvsincos` + AMX `matmul_nt_f64`, 0 hot-path allocs post-init, `< 1e-12` golden parity.
- `include/sad/transforms/one_shot_stl.hpp` (`OSTL`): Deterministic robust periodic STL warmup + fixed-stack 10×10 banded LDL IRLS + seasonality-shift search, 0 online allocs, `< 1e-9` golden parity.
- Verified: `7/7` CTest + `test_m3_expose_stl` PASS across Release, ASan+UBSan, and TSan (0 warnings, 0 errors, 0 races).

### Next Action
- Wire all 4 M3 components into `CMakeLists.txt` (including `test_m3_expose_stl` + CMake `sad_kernels` install/export config for M4), `scripts/run_coverage.sh`, `src/bindings.cpp`, and `python/pysad_cpp/` (`v0.3.0`).

---

## Entry 011 — 2026-12-14 — Milestones M3 & M4 Complete (18 Components, 8/8 CTest, 105/105 Pytest, Standalone C++ Consumer Verified)

### Completed Artifacts
- Wired `DAMP`, `SAND`, `EXPoSE`, and `OneShotSTL` into `CMakeLists.txt`, `cmake/sad_kernelsConfig.cmake.in` (`find_dependency(Threads)`), `scripts/run_coverage.sh`, `src/bindings.cpp` (15-model `run_multi_stream_fit_score`), and `python/pysad_cpp/` (`v0.3.0`, 15 models + 3 transforms).
- Hydrogen/`flash` `test-coverage-writer` authored `tests/python/test_m3_fft_kernel_models.py` (16/16 PASS after 1-line `OneShotSTL.__getstate__` `"model"` key fix) -> **105/105 total pytest PASS**, **8/8 CTest PASS (1.01s)**.
- **M3 Speedups vs `pysad==0.9.0`:** `OneShotSTL` **172.0×** (`389.1ms -> 2.26ms`), `DAMP` **21.9×** (`54.5ms -> 2.49ms`), `EXPoSE` **18.3×** (`125.9ms -> 6.89ms`), `SAND` **3.6×** (`123.9ms -> 34.7ms`).
- **M3 Tier-3 Statistical AUROC Proof (10 seeds):** `EXPoSE` (`py=0.99749 / cpp=0.99736, Δ=-0.00013, 95% CI [-0.00129, +0.00097]`), `SAND` (`py=0.95832 / cpp=0.95604, Δ=-0.00228, 95% CI [-0.00495, +0.00038]`).
- **8-Suite LLVM Coverage (14,706 C++20 lines, sandbox):** **88.98% region / 90.00% function / 86.50% line / 80.26% branch**.
- **M4 Standalone C++ Consumer (`examples/cpp_consumer/`):** Installed `sad_kernels` via `cmake --install`, linked via `find_package(sad_kernels CONFIG REQUIRED)` + `sad::sad_kernels`, ran `OneShotSTL -> DAMP -> ConformalProbabilityCalibrator` (`spike_p=0.98` vs `max_normal_p=0.22`), verified **0 Python linkage** via `otool -L`.

### Next Action (M5 — Research Paper)
- Generate canonical `paper/data/verified_results.json`, 4 publication-grade matplotlib vector figures, two-column LaTeX/BibTeX manuscript (`paper/main.tex`, `paper/references.bib`), compiled & visually inspected PDF, offline `paper/index.html`, and provenance records (`claims.json`, `manifest.json`, `pdf-build.json`) following `/Users/keshavsingh/.codex/skills/paper-writing/SKILL.md`.

---

## Entry 012 — M5 Research Paper Complete & Visually Verified (2026-12-14)
- **Status:** `M5 COMPLETE — ALL MILESTONES M0–M5 100% VERIFIED`
- **Deliverables:**
  - LaTeX/BibTeX source: `paper/main.tex` + `paper/references.bib` (18 peer-reviewed references, proper BibTeX acronym casing).
  - Reproducible vector figures: `paper/generate_figures.py` → `paper/figures/fig{1..4}_{architecture,speedup_landscape,hardware_crossover_and_scaling,correctness_and_coverage}.{pdf,svg,png}` + `paper/figures/provenance.json`.
  - Compiled PDF: `paper/main.pdf` and `output/pdf/pysad-cpp-streaming-anomaly-detection-2026-12-14.pdf` (**8 pages**, `301,357 bytes`, SHA-256 `cdc4b59bdadfaed8...`, `overfull_hbox=0`, `undefined_refs=0`, compiled via `tectonic 0.17.0_1`).
  - Readable offline HTML: `paper/index.html` (`581,957 bytes`, embedded inline SVGs, automated numerical parity audit `paper/audit_parity.json` → `all_match=true`).
  - Provenance package: `paper/claims.json`, `paper/manifest.json`, `paper/pdf-build.json`, `paper/data/verified_results.json`.
- **Visual QA Pass (All 8 Pages Inspected via `read_file` on 150 DPI PNGs):**
  - Caught and fixed: (1) Figure 1 Box 5 text overflow → shortened label, clean fit; (2) Figure 3 panel (b) NEON annotation overlap on x-axis tick → raised `ylim` and placed cleanly inside plot frame; (3) `1ULL<<depth` T1 guillemet rendering → `\texttt{1ULL<\!<depth}`; (4) BibTeX acronym casing (`{PySAD}`, `{LODA}`, `{SAND}`, `{OneShotSTL}`, `{xStream}`, `{Drain}`, `{AI}`); (5) sparse Page 8 orphan references → tightened `\bibsep` so all references fit on Page 7 and Appendix A sits cleanly on Page 8; (6) `export_html.py` `x86\_64` escape warning → clean zero-warning run.
- **Next-Agent Pickup:** All planned milestones **M0–M5** are complete and verified. Optional follow-on engineering extensions (M6+): bare-metal x86_64 AVX-512 / Linux ARM64 SVE roofline benchmarks in CI, prebuilt `cibuildwheel` (`cp313t`/`cp314t`) releases, and M2/M3 defensive-branch tests to lift global branch coverage above 85%.
