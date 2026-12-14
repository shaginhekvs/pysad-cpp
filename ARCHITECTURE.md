# Proposal: Converting PySAD to C++20/23 (`libsad_kernels`) with Transparent Python Interoperability

> [!IMPORTANT]
> **Verdict:** Adopt **Hybrid Approach B + A/C + D (Hardened)**—an incremental strangler C++20/23 core (`libsad_kernels`) behind PySAD's exact Python class hierarchy and `nanobind` facade, combining **Approach B**'s `BackendRegistry`, auto-partitioned fused pipelines, and Apple Accelerate/MPS defaults with **Approach A**'s SoA/Eytzinger layouts and `SlabPool`/`ScratchArena` allocators, **Approach C**'s contention-free thread-local slab isolation for GIL-free multi-stream execution (dropping core pinning, SPSC rings, and single-stream coalescing), and **Approach D**'s 3-tier correctness proof, LLVM MC/DC coverage, and 5-slice benchmark protocol—hardened against **18 findings** from our 3-lens adversarial review (Saboteur, Maintainability, Security).
>
> **Deciding Base Discovery:** Upstream `selimfirat/pysad` (v0.7–v0.8+, late 2026) **already ships optional PyO3 Rust kernels (`pip install "pysad[kernels]"`) for 4 flagship detectors** (`HalfSpaceTrees`, `RobustRandomCutForest`, `LODA`, `StreamKMPlusPlus`, with LODA benchmarked at ~0.06 ms/pt). Therefore, **Milestone M1 is gated on beating both pure-Python PySAD and `pysad[kernels]` Rust**—and if a standalone C++20/23 core is a preference rather than an embedding contract, extending Baseline 0 (Rust) remains a valid lower-risk alternative.

---

## 1. Problem & Verified Base (`selimfirat/pysad`, late 2026)

### What Exists Today (Verified Base)
- **API & Scope (`selimfirat/pysad` v0.7–v0.8+):** 50+ streaming anomaly detectors inheriting from `pysad.core.BaseModel` (`fit_partial`, `score_partial`, `fit_score_partial`, `score_explain_partial`, plus sequential batch wrappers `fit`, `score`, `fit_score`), alongside `pysad.transform` (`ShingleTransformer`, `DrainLogParser`, `ConformalProbabilityCalibrator`, projections, `Average`/`Max`/`Median`/`ZScore`/`QuantileFilter` postprocessors, score ensemblers), rolling metrics, adversarial stream generators (`SlowPoisonStream`, `StealthBurstStream`), and `pysad.integrations` (`ReferenceWindowModel`, `OneFitModel`, `PySADToRiverAdapter`).
- **Existing Native Acceleration (Already Deployed):** `pip install "pysad[kernels]"` provides optional PyO3 Rust kernels for 4 models (`HalfSpaceTrees`, `RobustRandomCutForest`, `LODA` via `use_rust=True`, `StreamKMPlusPlus`).
- **Verified Gaps:**
  1. The remaining **~46+ detectors** (including compute-heavy distance/subsequence/kernel models: `DAMP`, `SAND`, `ExactStorm`, `KNNCAD`, `EXPoSE`, `xStream`, `RSHash`, `OnlineIsolationForest`, `IForestASD`, `SeasonalESD`, `OneShotSTL`), all transforms, calibrators, postprocessors, and pipelines remain Python/NumPy.
  2. **No standalone C++ runtime** (zero-Python embedding for edge/C++/HFT/IDS agents).
  3. **No fused C++ pipeline execution** (per-point Python loops pay CPython + FFI crossing overhead on every sample).
  4. **No multi-threaded custom allocator hierarchy**, no runtime-dispatched x86/ARM SIMD (`AVX2`/`AVX-512`/`NEON`/`SVE`), and no roofline-gated Apple Silicon (AMX / Metal) acceleration.

### Workload Classes (System Design Principle 2)

| Class | Pattern | Latency / Throughput Target *(Clock Start → Stop)* | Source |
| :--- | :--- | :--- | :--- |
| **Class A (Single-Point Stream)** | 1 point at a time (`fit_score_partial(x)`), $d \in [1, 128]$ | Native C++ p99 < 5–20 µs; Python→C++ p99 < 25 µs (never regressing vs `pysad[kernels]`) | Assumption (to validate in M1) |
| **Class B (Multi-Stream / Micro-Batch)** | $M$ concurrent streams or chunks $B \in [64, 4096]$, large windows ($W \ge 1024$) or ensembles (`DAMP`, `SAND`, `KNNCAD`, `ExactStorm`, `LODA`) | Linear scaling across physical cores; $10^5$–$10^6+$ pts/sec throughput; flat RSS over $10^7+$ points | Assumption (to validate in M2–M3) |
| **Class C (Drop-In Python Interop)** | Existing `pysad` scripts, custom Python `BaseModel` subclasses, PyOD/River/DL wrappers (`KitNet`, `MemStream`), `pickle`/`joblib` | 100% upstream `pysad` unit-test & serialization compatibility without user code changes | Fact (user requirement) |

---

## 2. Explicit Requirements (Hard & Soft)

| ID | Requirement | Hard/Soft | Source Type | How We Check It | Owner |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **R1** | Transparent Python interoperability: exact drop-in `pysad` API (`fit_partial`, `score_partial`, `fit_score_partial`, `score_explain_partial`, batch wrappers, custom Python subclasses, versioned `pickle`). | **Hard** | Fact (user ask) | Upstream `pysad` test suite + mixed C++/Python pipeline + N-1 pickle roundtrip CI tests | Maintainer / User |
| **R2** | Provable correctness and test coverage: deterministic ULP bounds, RNG-locked structural parity, 30-seed statistical AUROC/KS equivalence, and ≥90% line / ≥85% branch / ≥80% MC/DC C++ coverage. | **Hard** | Fact (user ask) | 3-tier verification harness + `llvm-cov` MC/DC + forced-ISA CI matrix + ASan/TSan/UBSan/LSan/libFuzzer | Engineering Lead |
| **R3** | Standalone C++20/23 core (zero Python dependency at link/runtime) with lock-free/sharded concurrency and custom multi-threaded slab/arena memory allocators (zero hot-path `malloc`/`free`, bounded RSS). | **Hard** | Fact (user ask) | Pure C++ CMake target link check; `malloc` interposition counter = 0 in steady state; $10^7$-point RSS flatness test | Systems Lead |
| **R4** | Hardware-aware acceleration across x86 (`AVX2`/`AVX-512`), ARM (`NEON`/`SVE`), and Apple Silicon (`Accelerate`/AMX + roofline-gated Metal GPU) with zero single-point latency regression. | **Hard** | Fact (user ask) | Forced-ISA CI dispatch tests + `(B, W, d)` roofline crossover benchmarks on x86_64, ARM64, and Apple Silicon | Performance Lead |
| **R5** | Reproducible latency (p50/p95/p99/p99.9) and throughput speedup proofs against **both** pure-Python PySAD and upstream `pysad[kernels]` Rust kernels. | **Hard** | Fact (user ask + base discovery) | 5-slice benchmark suite (HdrHistogram + `perf`/Instruments) across ODDS, NAB, SMD, INSECTS | Performance Lead |
| **R6** | Maintainability, packaging portability (Linux/macOS/Windows, Python 3.10–3.14 + free-threaded `3.13t`/`3.14t`), and phased migration without dual-stack rot. | **Soft** | Assumption | `cibuildwheel` + `scikit-build-core` wheel matrix; upstream tag conformance CI | Maintainer |

---

## 3. Arena Comparison & Decisions

### Approaches Evaluated
- **Baseline 0 (Extend Existing Base):** Expand upstream `pysad[kernels]` in Rust via PyO3 instead of creating a C++ core.
- **Approach A (Unified C++20/23 SoA Engine):** Full standalone C++ rewrite of all 50+ models/transforms, flat Eytzinger/`uint32_t` SoA layouts, 3-tier allocator, work-stealing pool, Highway SIMD, custom Metal shaders, `nanobind` shell replacement.
- **Approach B (Hybrid Incremental Strangler):** Standalone `libsad_kernels` C++20 library swapped incrementally beneath PySAD's existing Python class hierarchy via `BackendRegistry`, auto-partitioned fused pipelines (`[C++] -> [Python] -> [C++]`), Highway SIMD, Apple Accelerate (`vDSP`/AMX) + MPS.
- **Approach C (Thread-Per-Core Shared-Nothing Runtime):** Pinned workers per core, lock-free SPSC rings, 3-tier thread-local slab/epoch/unified-memory allocators, 150 µs adaptive Metal coalescer, C ABI + `nanobind`.
- **Winner — Hybrid B + A/C + D (Hardened):** Approach B's strangler shell, auto-partitioned fused pipelines, and Accelerate/MPS defaults + Approach A's Eytzinger/SoA layouts, `SlabPool`/`ScratchArena`, and selective Metal shaders + Approach C's thread-local slab isolation for GIL-free multi-stream batching + Approach D's 3-tier verification/coverage/benchmark framework + all 18 adversarial mitigations.

### Dimensions Explained
- **R1–R5:** Hard pass/fail gates (`Yes` / `Partly` / `No`). Unmeasured performance projections are marked *reasoned* until verified in M1–M3.
- **Size / TTV:** Engineering effort to first measurable value (`S` < 2d, `M` 1–4w, `L` > 4w).
- **Risk:** Combined architectural, memory-safety, and maintenance risk (`Low` / `Med` / `High`).

### Comparison Matrix

| Approach | R1 Python Interop | R2 Proof & ≥90% C++ Cov | R3 C++ Core & Allocators | R4 x86 / ARM / Metal | R5 Speedups vs Py + Rust | Size / TTV | Risk |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Baseline 0** *(Rust `pysad[kernels]`)* | Yes, PyO3 *(verified)* | No: Rust, not C++ *(verified)* | **No: ruled out by R3** *(verified)* | Partly: lacks AMX/Metal *(reasoned)* | Partly: ties Rust *(reasoned)* | S–M / 2w | Low |
| **Approach A** *(Unified SoA Rewrite)* | Partly: shell rewrite risks subclass/PyOD drift *(reasoned)* | Yes (with D) | Yes: SoA + 3-tier arenas *(reasoned)* | Yes: Hwy + custom Metal *(reasoned)* | Yes: strong layouts *(reasoned)* | L / 8–12w | High |
| **Approach B** *(Hybrid Strangler)* | Yes: 100% shell + auto-fusion *(reasoned)* | Yes (with D) | Partly: generic pools lack O(1) bounded SoA *(reasoned)* | Partly: MPS misses custom fused reductions *(reasoned)* | Partly: needs SoA to beat Rust *(reasoned)* | M / 2–4w | Low–Med |
| **Approach C** *(Thread-Per-Core)* | **No: pinned shards break `pickle`/subclasses** *(reasoned)* | Yes (with D) | Yes: TL slabs *(reasoned; fails macOS pinning & GC free)* | **No: 150 µs coalescer breaks causality & 1-pt latency** *(reasoned)* | **No: 2.5× slower than 60 µs Rust LODA on 1-pt** *(reasoned)* | L / 10+w | High |
| **Winner: Hybrid B + A/C + D** | **Yes:** B shell + `nanobind` + Arrow *(reasoned)* | **Yes:** D 3-tier + MC/DC + fuzzing *(reasoned)* | **Yes:** A SoA/arenas + C TL isolation + remote-free *(reasoned)* | **Yes:** Hwy + `vDSP`/AMX + opt-in `f32` MPS/Metal *(reasoned)* | **Yes:** targets beating both Py & Rust *(reasoned)* | **M / 2–4w** | **Med** |

---

## 4. Target Architecture (Hardened Against All Adversarial Findings)

```mermaid
flowchart TD
    Py["Python Caller / Existing PySAD Code<br/>(fit_partial / score_partial / fit_score / score_explain_partial / Arrow)"]
    Reg["PySAD Python Shell + BackendRegistry<br/>(backend='cpp' | 'python' | 'verify')"]
    NB["nanobind Layer (abi3 + cp313t/cp314t FREE_THREADED)<br/>Zero-copy C-contiguous NumPy + Arrow C Data Interface<br/>Adaptive GIL: hold <2us, release >=2us"]
    Fuse["Auto-Partitioned Fused Pipeline<br/>[C++ Prefix] -> [Python Custom Subclass] -> [C++ Suffix]"]
    Core["Standalone C++20/23 Core: libsad_kernels (zero Python dep)<br/>SoA Eytzinger Trees | Generational-Handle RRCF | Aligned RingMatrix"]
    Alloc["3-Tier Zero-Contention Allocator<br/>T1: Generational SlabPool + MPSC Remote-Free<br/>T2: Per-Stream Scrubbed ScratchArena<br/>T3: Isolated mimalloc (MI_OVERRIDE=OFF)"]
    HW["Roofline-Gated Hardware Dispatch<br/>1. Scalar/Highway SIMD (AVX2/AVX-512/NEON/SVE, f64)<br/>2. CPU Pool (QOS_CLASS_USER_INITIATED, >=64 trees / >=16K FLOPs)<br/>3. Apple Accelerate (vDSP/AMX, f64)<br/>4. Opt-in f32 MPS / Metal (MTLStorageModeShared, >=2M FLOPs, <50ms chunks)"]

    Py --> Reg --> NB --> Fuse --> Core
    Core --> Alloc
    Core --> HW
```

### 4.1 Cache-Resident Data Layouts (from Approach A, Security-Hardened)
- **Flat Eytzinger Arrays (`HalfSpaceTrees`, `FeedbackHST`, `OnlineIsolationForest`):** Store trees in contiguous, cache-line-aligned (`kCacheLine = 64` on x86_64, `128` on Apple Silicon) SoA vectors (`split_dim[]`, `split_val[]`, `mass_ref[]`, `mass_cur[]`) with explicit **`depth < 63` hard cap** (preventing `1ULL << depth` C++ shift UB). Eliminates pointer chasing and halves L1/L2 miss rates.
- **Generational Index Pools (`RobustRandomCutForest`, `StreamKMPlusPlus`):** Replace 64-bit pointers with **64-bit generational handles** (`struct Handle { uint32_t idx; uint32_t gen; };`) indexing contiguous SoA node arrays (`left[]`, `right[]`, `parent[]`, `cut_dim[]`, `cut_val[]`, `bbox_min[]`, `bbox_max[]`). Every free increments `slot.gen`; every dereference validates `handle.gen == slot.gen` in debug/hardened builds, eliminating ABA use-after-free bugs under high eviction churn.
- **Contiguous Aligned Window Slabs (`KNNCAD`, `ExactStorm`, `DAMP`, `SAND`, `EXPoSE`):** `RingMatrix<double, kCacheLine>` stores sliding windows in contiguous $W \times D$ slabs for direct SIMD/BLAS/vDSP consumption. `ExactStorm` enforces a configurable `max_neighbors_per_point` cap to eliminate $O(W^2)$ dense-cluster DoS blowup.
- **Linear-Time Log Parsing (`DrainLogParser`):** Ban `std::regex` (exponential backtracking / stack-overflow DoS); implement a linear-time deterministic tokenizer with bounded depth, max children, max token length, and LRU template cluster eviction.

### 4.2 Multi-Threaded Memory Management & Allocators (from A + C, Saboteur/Security-Hardened)
Hot paths perform **zero** calls to system `malloc`/`free`:
1. **Tier 1 — Per-Detector / Thread-Local Segregated `SlabPool<T>` + Lock-Free MPSC Remote-Free List:**
   - Pre-allocated fixed-block slabs serve dynamic tree nodes (`RRCF`, `HST`, `OIF`, `ExactStorm` links) in $O(1)$ with intrusive freelists.
   - **Saboteur fix (cross-thread Python GC `tp_dealloc` UB):** If a detector is finalized or freed on thread $j \neq k$ (the owning shard/thread), frees route to a lock-free MPSC remote-free list drained by owner $k$ (or delegate to `mimalloc`'s thread-safe remote-free queue), completely eliminating cross-thread slab corruption.
2. **Tier 2 — Per-Stream Monotonic `ScratchArena`:**
   - Bump-pointer allocator (64B/128B aligned) holding per-point/per-chunk temporaries (LODA projections, DAMP FFT buffers, KNNCAD top-$k$ heaps), reset in $O(1)$ per step/chunk.
   - **Saboteur fix:** Per-stream arenas (never a single global epoch watermark) so one slow stream cannot stall memory reclamation for others.
   - **Security fix (cross-tenant isolation):** Partition arenas per tenant, or scrub on release via `memset_explicit` before returning to a shared pool.
3. **Tier 3 — Isolated `mimalloc` Heaps (`MI_OVERRIDE=OFF`):**
   - **Maintainability critical fix:** NEVER compile `mimalloc` with `MI_OVERRIDE=ON` inside a Python wheel (global malloc override collides with CPython's `obmalloc`/3.13 mimalloc, NumPy, and PyTorch heaps, causing `free(): invalid pointer` crashes and Windows `/MT` vs `/MD` heap splits).
   - Instead, link `mimalloc` with `MI_OVERRIDE=OFF` and dynamic CRT (`/MD`), allocating exclusively via private `mi_heap_new()` / `mi_heap_malloc()` handles internal to `libsad_kernels`.
   - Enforce checked overflow math (`std::ckd_mul`) on all user dimensions (`n_trees * window_size * d`) and hard `max_bytes` ceilings returning `std::expected<T, SadError>` on exhaustion.

### 4.3 Concurrency, Free-Threaded Python & GIL Safety
- **Two Orthogonal Parallelism Modes:**
  1. **Inter-stream (Primary Scaling Axis):** Zero shared mutable state across independent detector instances. `nanobind` releases the GIL on pure-C++ calls above a ~2 µs work threshold (keeping the GIL held below ~2 µs to avoid lock-acquisition jitter on tiny kernels like `MAD`/`PEWMA`) and compiles with `FREE_THREADED` for Python `3.13t`/`3.14t` (`Py_GIL_DISABLED`).
  2. **Intra-detector:** Persistent C++20 work-stealing thread pool (`QOS_CLASS_USER_INITIATED` on macOS—explicitly **dropping `pthread_setaffinity_np`**, which does not exist on macOS and causes P/E-core head-of-line blocking). Parallelizes independent trees/projections/ensemble branches strictly when `trees >= 64` or `FLOPs >= 16K`.
- **Deadlock & Data-Race Guards (Saboteur fixes):**
  - **No C++ lock held across Python callbacks:** When `CompiledPipeline` hits a custom Python `BaseModel` stage (`[C++ prefix] -> [Python stage] -> [C++ suffix]`), it copies boundary tensors, releases all C++ locks, re-acquires the GIL, invokes Python, and resumes the C++ suffix—making ABBA GIL/mutex deadlocks impossible.
  - **Concurrent same-instance access guard:** Mutable detectors carry a non-blocking `std::atomic<bool> in_use_` guard (compare-exchange on entry) raising a clean Python `RuntimeError("Concurrent mutation/read on stateful detector")` rather than undefined-behavior races if two threads invoke `fit_partial` + `score_partial` on the exact same instance.

### 4.4 Hardware-Aware Acceleration (x86, ARM, Apple Silicon AMX & Metal GPU)

| Compute Tier | Target Hardware | Precision | Dispatch Gate | Algorithms |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 0: Scalar CPU** | All | IEEE `float64` | $B=1$ and $\text{ops} < 4\text{K}$ | `PEWMA`, `MAD`, `SAD`, small `HST`/`RRCF`, `DrainLogParser` |
| **Tier 1: Portable SIMD** | x86_64 (`AVX2+FMA`, `AVX-512`), ARM64 (`NEON`, `SVE`) via **Google Highway (`HWY_DYNAMIC_DISPATCH`)** | IEEE `float64` | $\text{ops} \in [4\text{K}, 64\text{K}]$ | `LODA` projections, `KNNCAD`/`ExactStorm` distances, `RSHash`/`xStream` hashing, batched tree traversal |
| **Tier 2: Multi-Core SIMD + Apple Accelerate** | Multi-core CPU + macOS **Accelerate (`vDSP` FFT / `BLAS` AMX)** | IEEE `float64` *(runs on headless CI!)* | $\text{ops} \ge 64\text{K}$ or $T \ge 64$ trees | `DAMP`/`SAND` FFT-MASS, `OneShotSTL`, `EXPoSE`, `LODA` matrix projections, large forests & `ModelEnsemble` |
| **Tier 3: Roofline-Gated Metal GPU** | Apple Silicon (`MTLBuffer` `MTLResourceStorageModeShared`, **MPS first**, selective `.metal` shaders only for non-MPS fused ops) | **Opt-in `float32` ONLY** *(Metal lacks native `float64`!)* | $B \cdot W \cdot D \ge 2\text{M}$ FLOPs **AND** explicit `precision="float32"` / `device="metal"` (cross-stream batches or large-window micro-batches ONLY) | Batched `KNNCAD`/`ExactStorm` distance sweeps, large-window `DAMP`/`SAND`, large-batch `LODA`/`EXPoSE` |

> [!CAUTION]
> **Hard Metal Guardrails (from Saboteur & Security Audits):**
> 1. **Never downcast `float64` silently to Metal `float32`**—Apple Silicon GPUs lack native `float64`. Default precision stays IEEE `float64` on CPU/Accelerate; Metal requires explicit opt-in `float32` with documented `1e-5` tolerance.
> 2. **Never coalesce single-stream synchronous `fit_score_partial`**—holding point $t$ for a 150 µs GPU batch violates prequential causality (point $t+1$ must observe state updated by $t$). Coalescing is strictly restricted to *cross-stream* disjoint detectors or explicit async batch APIs.
> 3. **Watchdog, UMA OOM & Tenant Isolation:** Chunk Metal dispatches to <50 ms (avoiding macOS 2–5 s GPU watchdog kills), check `MTLCommandBuffer.error` with clean CPU fallback, cap `MTLBuffer` pools to a fraction of `recommendedMaxWorkingSetSize`, and scrub shared buffers (`MTLBlitCommandEncoder.fillBuffer`) between tenants.

### 4.5 Transparent Python Interoperability & Hardened Serialization
- **Drop-In Facade (`nanobind` + `BackendRegistry`):** Preserves PySAD's exact class hierarchy (`isinstance(m, BaseModel)`), `fit_partial`, `score_partial`, `fit_score_partial`, `score_explain_partial` (feature attributions), batch wrappers (`fit`, `score`, `fit_score`), and `backend="cpp" | "python" | "verify"` shadow mode.
- **Zero-Copy Buffer & Arrow Interop:** Accepts C-contiguous `nb::ndarray<const double, nb::c_contig, nb::device::cpu>` (with safe copy fallback for non-contiguous/negative-stride NumPy views; rejecting 0-length arrays cleanly), PLUS additive **Arrow C Data Interface** (`__arrow_c_array__`) for zero-copy ingestion from Polars, DuckDB, and Kafka/Arrow streams.
- **Validated Versioned Checkpointing (`__getstate__` / `__setstate__`):** Little-endian binary snapshot with `magic`, `schema_version`, `checksum`, and RNG state. On load (`__setstate__`), C++ strictly validates exact byte length, all `uint32_t` node indices `< node_count <= cap`, and runs an $O(N)$ iterative DFS cycle + `depth < 63` check **before** committing state (blocking OOB/cycle exploits). Tested with N-1 backward-compatibility fixtures in CI.
- **Hostile Input Guardrails:** Entrypoints check `std::isfinite` with configurable `nan_policy` (`"raise" | "quarantine" | "impute"`) and magnitude clamps so a single `NaN`/`±Inf`/`1e308` cannot permanently poison Welford variance, PEWMA, or RRCF bounding boxes.

---

## 5. Correctness Proof, Code Coverage & Benchmark Specification (Architect D + Hardened)

### 5.1 Three-Tier Correctness Proof Hierarchy
1. **Tier 1 — Deterministic Bit/ULP Equivalence** (`PEWMA`, `MAD`, `SAD`, `SeasonalESD`, `ExactStorm`, `DAMP`, `KNNCAD`, transforms, `ConformalProbabilityCalibrator`, rolling metrics):
   - Point-by-point differential runner vs Python PySAD: `abs_err <= 1e-12`, `rel_err <= 1e-10` (≤4 ULP IEEE-754 `float64` scalar; ≤16 ULP SIMD/FMA; `1e-5` opt-in Metal `float32`).
   - **Global ban on `-ffast-math`** (preserves `NaN`/`Inf`/subnormal semantics; FTZ/DAZ disabled). Stable index-keyed tie-breaking matching NumPy/SciPy in quantiles/MAD/KNN.
2. **Tier 2 — RNG-Coupled Structural Equivalence** (`HalfSpaceTrees`, `RRCF`, `LODA`, `xStream`, `RSHash`, `OIF`, `StreamKM++`):
   - Standard seeds diverge across NumPy (`PCG64`/Ziggurat/Lemire) and C++ (`std::mt19937`). Every stochastic C++ detector accepts a zero-overhead `IRng` template policy. In verification mode, Python records NumPy draws into a binary tape fed to `ReplayRNG` in C++—proving **exact step-by-step structural equivalence** (identical tree cuts, codisp, projections, centroids, and Tier-1 score bounds).
3. **Tier 3 — Distribution-Level Statistical & Invariant Proofs (Production Fast RNG):**
   - Under native fast C++ RNG (`PCG64`/`Xoshiro256++`), run 30 seeds across PySAD's suites (ODDS 17 datasets, NAB, SMD, SMAP, MSL, KDD, INSECTS):
     - Two-sample KS test on score distributions ($p > 0.01$, Benjamini–Hochberg FDR).
     - Paired bootstrap 95% CI on $\Delta\text{AUROC}$ and $\Delta\text{AUPRC}$ spanning $0$ with $|\overline{\Delta}| \le 0.002$.
   - **Hard Invariants:** (i) Bitwise state-hash invariance before/after `score_partial` and `score_explain_partial` (zero prequential leakage); (ii) RSS slope $\le 0$ over $10^7$ points post-warmup; (iii) Parity on `SlowPoisonStream` and `StealthBurstStream` plus hostile `NaN`/`Inf`/`1e308` poisoning tests.

### 5.2 Code Coverage, Sanitizers & Fuzzing Matrix
- **LLVM Source-Based Coverage (`llvm-cov`, `-fprofile-instr-generate -fcoverage-mapping -fcoverage-mcdc`):**
  - Hard CI gates on `libsad_kernels`: **≥90% line**, **≥85% branch**, **≥80% MC/DC**.
  - **Forced-ISA CI Matrix:** No blanket coverage exclusions—scalar, AVX2, AVX-512, NEON, Accelerate, and Metal (on self-hosted Apple Silicon runners, since standard GitHub Actions macOS runners lack Metal GPU passthrough) are each exercised via runtime dispatch overrides.
- **Sanitizers & Fuzzing:**
  - **ASan + UBSan** (`undefined,float-divide-by-zero,integer`) on the full differential suite.
  - **TSan** mandatory on multi-stream runners, `SlabPool` MPSC remote-free lists, and thread pools.
  - **LSan + $10^7$-point RSS flatness gate** proving zero leaks/fragmentation.
  - **libFuzzer + RapidCheck** targeting: (1) `__setstate__` binary snapshots, (2) malformed/strided/0-length NumPy views, (3) `DrainLogParser` hostile strings, (4) `NaN`/`Inf`/`1e308` & constant-stream inputs, and (5) canary-taint cross-tenant buffer isolation tests.

### 5.3 Five-Slice Honest Hardware Benchmark Protocol
Every ported model is benchmarked against **both** pure-Python PySAD **and** upstream `pysad[kernels]` Rust kernels (`LODA` ~0.06 ms/pt baseline) across 5 isolated slices (reporting HdrHistogram p50/p95/p99/p99.9, throughput pts/s, RSS, page faults, LLC misses via `perf`/Instruments):
1. **Native C++ Single-Point (`fit_score_partial`)** — true algorithmic latency floor (ns/pt).
2. **Python→C++ Single-Point FFI** — explicitly exposes `nanobind` + NumPy marshaling overhead.
3. **Python→C++ Fused Chunk/Stream (`fit_score` / Arrow)** — amortized FFI + SIMD prefetching.
4. **Multi-Stream Concurrent Scaling (1..N cores)** — GIL-released & free-threaded `cp313t` scaling + allocator contention check.
5. **Hardware Crossover Frontier $(B, W, d)$** — x86 AVX2/AVX-512 vs ARM NEON vs Apple Accelerate/AMX vs opt-in `float32` Metal GPU, explicitly plotting the exact threshold where GPU beats CPU.

---

## 6. What Else You Might Have Missed (Surfaced by Adversarial Swarm)

1. **Upstream PySAD Already Has 4 Rust Kernels (`pysad[kernels]`):** Benchmarks must beat both pure Python AND Rust/PyO3 (`HST`, `RRCF`, `LODA`, `StreamKM++`)—not cherry-pick pure Python.
2. **Global `mimalloc` Override Crashes Python Wheels:** Must compile `MI_OVERRIDE=OFF` and use isolated `mi_heap_t` arenas.
3. **Apple Silicon Metal Has No Native `float64` & Standard macOS CI Has No Metal GPU:** Accelerate (`vDSP`/AMX) gives native `float64` acceleration testable in standard CI; Metal must be opt-in `float32` and tested on self-hosted Apple Silicon hardware.
4. **macOS Lacks `pthread_setaffinity_np` + P/E-Core Asymmetry:** Static core pinning breaks on macOS and causes E-core head-of-line blocking; use `QOS_CLASS_USER_INITIATED` + work-stealing.
5. **Free-Threaded Python (`3.13t`/`3.14t`, `Py_GIL_DISABLED`):** `abi3` wheels ignore `Py_GIL_DISABLED`; must ship explicit `cp313t`/`cp314t` wheels with `nanobind`'s `FREE_THREADED` flag.
6. **Security Surface of Moving an IDS Engine to C++:** Untrusted `__setstate__` snapshots (tree-cycle/OOB attacks), `uint32_t` ABA UAF (needs generational handles), `std::regex` DoS in `DrainLogParser`, cross-tenant `ScratchArena`/`MTLBuffer` scrubbing, and `NaN`/`1e308` detector blinding.
7. **Explainability (`score_explain_partial`) & Arrow Zero-Copy:** Upstream PySAD already exposes per-feature attributions (`score_explain_partial`), and production streams arrive via Arrow (Kafka/Polars/DuckDB)—supporting `__arrow_c_array__` eliminates a major copy bottleneck.
8. **Production Field Replay & Telemetry Hooks:** Exposing `ReplayRNG` trace dumps and lightweight C++ telemetry callbacks (p99 latency, arena bytes, NaN-quarantine count, drift triggers) makes debugging production anomalies tractable.

---

## 7. Smallest Effective Phased Plan (Diff Against Base)

| Milestone | Status vs Base | Scope | Size | Done-When Gate |
| :--- | :--- | :--- | :--- | :--- |
| **M0 — Verification & CI Foundation** | **NEW** | CMake + `scikit-build-core` + `nanobind` skeleton (`MI_OVERRIDE=OFF` `mimalloc`), `IRng`/`ReplayRNG` tape harness, 3-tier differential runner, `llvm-cov` MC/DC + ASan/TSan/UBSan/libFuzzer + 5-slice benchmark harness pinned to upstream PySAD tag. | **M** (1–2w) | CI builds on Linux x86_64/aarch64 + macOS arm64 + Windows; `ReplayRNG` reproduces Python NumPy draws bit-for-bit; baseline Python & `pysad[kernels]` numbers recorded. |
| **M1 — Core Runtime & Rust Parity Gate** | **PARTIAL → CHANGES** *(replaces/beats 4 `pysad[kernels]` models)* | Build `libsad_kernels` core (Eytzinger SoA, generational `SlabPool` + MPSC remote-free, per-stream `ScratchArena`, Highway SIMD, validated `__setstate__`, `BackendRegistry` with `verify` mode). Port **`LODA`, `HalfSpaceTrees`, `RobustRandomCutForest`, `StreamKMPlusPlus`** + `score_explain_partial`. | **M** (2–3w) | 100% upstream tests + N-1 pickle tests pass; Tier 1–3 proofs green; ≥90% line / ≥85% branch C++ coverage; 0 hot-path `malloc`; beats both pure Python AND `pysad[kernels]` on Slices 1–4. |
| **M2 — Fused Pipelines, Multi-Stream & Classic Detectors** | **NEW** | Auto-partitioned fused pipelines (`[C++] -> [Python] -> [C++]`), adaptive GIL + `cp313t` free-threaded wheels, Arrow C Data Interface, non-blocking concurrent busy-guard. Port Tier-1/2/3 hot models (`xStream`, `RSHash`, `OIF`, `IForestASD`, `KNNCAD`, `ExactStorm`, `PEWMA`, `MAD`, `SAD`, `SeasonalESD`, `ConformalProbabilityCalibrator`, transforms, linear-time `DrainLogParser`). | **L** (3–5w) | Mixed Python-subclass pipelines pass parity; TSan + canary-taint tenant tests + libFuzzer green; linear multi-stream scaling (1..N cores) with flat $10^7$-pt RSS. |
| **M3 — Apple Accelerate/AMX & Roofline-Gated Metal** | **NEW** | Port FFT/subsequence/kernel models (`DAMP`, `SAND`, `OneShotSTL`, `EXPoSE`, `LocalPolynomial`) with Apple Accelerate (`vDSP`/AMX, `float64`), plus opt-in `float32` MPS and selective `.metal` shaders (`<50 ms` chunks, `MTLBuffer` scrubbing, `recommendedMaxWorkingSetSize` cap). | **M–L** (3–4w) | Forced-ISA CI (AVX2/AVX-512/NEON/SVE/Accelerate) + self-hosted Apple Silicon Metal CI pass; explicit `(B, W, d)` crossover plots published; 0% single-point regression. |
| **M4 — Long-Tail Stabilization & Wheel Release** | **PARTIAL** | Freeze PyOD/River/DL wrappers (`KitNet`, `MemStream`, `ZeroShotEmbedding`, `ReferenceWindowModel`) cleanly in Python shell with zero-copy array handoff; publish `cibuildwheel` `abi3` + `cp313t`/`cp314t` wheels + C++ CMake package (`find_package(sad_kernels)`). | **S–M** (1–2w) | Full wheel install matrix tested end-to-end; standalone C++ consumer builds & runs with zero Python linked; public benchmark & correctness report reproducible via one command. |

---

## 8. Not Doing (Explicit Exclusions)

- **No big-bang Python shell rewrite (Approach A full shell):** Too high R1 regression risk across custom Python subclasses, PyOD/River bridges, and active upstream PySAD churn.
- **No Thread-Per-Core pinning, SPSC rings, or 150 µs single-stream GPU coalescing (Approach C runtime):** Breaks macOS portability (`pthread_setaffinity_np` absent), breaks prequential causality, breaks `pickle`, and regresses single-point latency 2.5× behind Rust LODA.
- **No C++ rewrite of PyTorch/PyOD/River wrappers (`KitNet`, `MemStream`, `ZeroShotEmbedding`, `ReferenceWindowModel`, `OneFitModel`):** Kept in the Python shell with zero-copy handoff to C++ transforms/metrics.
- **No silent `float64 → float32` Metal auto-offload & no global `-ffast-math`:** Violates R2 numerical correctness guarantees.

---

## 9. Open Decisions Needed Before Implementation (M0 Kickoff)

| # | Decision | Impact if Changed | Owner |
| :--- | :--- | :--- | :--- |
| **D1** | **Hard C++ embedding requirement vs. Rust preference?** Is a standalone C++20/23 library a hard requirement (e.g., for C++ systems/edge/HFT embedding), or is Python speedup the only goal? | If Python speedup is the sole goal, **Baseline 0 (expanding `pysad[kernels]` in Rust)** eliminates C++ memory-safety risk and dual-toolchain drift. | User / Arch Lead |
| **D2** | **Fork / drop-in package name vs. upstream PR?** Will this ship as a standalone drop-in package (e.g., `pysad-cpp` monkey-patching/mirroring `pysad.*`) or directly upstream inside `selimfirat/pysad` (and deprecating `pysad[kernels]` Rust)? | Determines packaging structure, `BackendRegistry` hook point, and whether dual Rust+C++ wheels must be maintained. | User / PySAD Maintainer |
| **D3** | **Primary target workload shape ($B=1$ vs. micro-batch $B \ge 256$ / large $W$)?** | If real workloads are predominantly $B=1, D < 64$, **drop custom `.metal` shaders in M3** and keep Apple Accelerate (`vDSP`/AMX) + Highway SIMD—cutting M3 complexity and self-hosted Metal CI cost in half. | User / ML Platform |
