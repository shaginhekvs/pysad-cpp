# Multi-Agent Playbook (`pysad-cpp`)

This project uses a structured multi-agent workflow separating **high-complexity systems engineering** from **high-volume/routine code reading and test writing** so work stays fast, cost-effective, and resumable by any future agent.

## 1. Agent Roles & Model Routing

| Role (`TypeName`) | Model Tier | Ownership | Must NOT Do |
| :--- | :--- | :--- | :--- |
| **Coordinator / Principal Architect** (Main agent) | Flagship (`inherit`) | Architecture decisions, integration, adversarial judging, final verification, updating `AGENT_LOG.md` & `HANDOFF_STATE.json` | Reading 5,000+ lines of boilerplate Python inline when `bulk-code-reader` can summarize |
| **`bulk-code-reader`** | Hydrogen / Fast (`flash`) | Bulk reading of upstream `selimfirat/pysad` Python source; extracting exact `__init__` signatures, defaults, math formulas, RNG draw order, pickle fields, and edge cases | Editing files or guessing unverified behavior |
| **`test-coverage-writer`** | Hydrogen / Fast (`flash`) | Writing C++ unit tests, Python `pytest` parity/pickle/subclass/hostile-input tests, and branch-coverage-gap tests; running pytest/ctest and reporting exact counts | Modifying core C++ allocator, SIMD, Metal, or concurrency logic |
| **`cpp-core-engineer`** | Flagship (`inherit`) | Implementing `libsad_kernels` C++20/23 core: SoA Eytzinger trees, generational `SlabPool` + MPSC remote-free, `ScratchArena`, Highway/NEON/AVX2 SIMD, Apple Accelerate (`vDSP`/AMX), roofline-gated Metal GPU shaders/MPS, and `nanobind` bindings | Skipping sanitizer checks or enabling `-ffast-math` |
| **`adversarial-bench-verifier`** | Flagship (`inherit`) | Running 3-tier correctness proofs (ULP, `ReplayRNG`, 30-seed KS/AUROC), `llvm-cov` MC/DC audits, ASan/UBSan/TSan, fuzz harnesses, and 5-slice HdrHistogram benchmarks against both pure-Python PySAD and `pysad[kernels]` Rust | Hiding FFI overhead or cherry-picking benchmarks |

## 2. Pickup Protocol for Any Future Agent
1. Read `HANDOFF_STATE.json` first to see the exact active milestone, completed detectors, coverage numbers, and `next_agent_pickup`.
2. Read the last 2–3 entries of `AGENT_LOG.md` for chronological context, gotchas (e.g., macOS Xcode clang++ direct path inside sandbox), and exact commands.
3. Read `ARCHITECTURE.md` before changing any allocator, threading, SIMD, Metal, or Python binding invariant.
4. Delegate bulk upstream reading to `bulk-code-reader` (`Model: "flash"`) and unit/parity/coverage test authoring to `test-coverage-writer` (`Model: "flash"`).
5. After every milestone or major change, append a dated entry to `AGENT_LOG.md` and update `HANDOFF_STATE.json` with verified test, coverage, and benchmark numbers.
