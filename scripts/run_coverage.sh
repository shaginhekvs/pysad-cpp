#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${ROOT_DIR}/build-cov"
TOOLCHAIN_BIN="/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin"
SDK_PATH="/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk"

CLANGXX="${CLANGXX:-${TOOLCHAIN_BIN}/clang++}"
LLVM_PROFDATA="${LLVM_PROFDATA:-${TOOLCHAIN_BIN}/llvm-profdata}"
LLVM_COV="${LLVM_COV:-${TOOLCHAIN_BIN}/llvm-cov}"
CMAKE_BIN="${CMAKE_BIN:-${ROOT_DIR}/.venv/bin/cmake}"
NINJA_BIN="${NINJA_BIN:-${ROOT_DIR}/.venv/bin/ninja}"

echo "=== Configuring Coverage Build (${BUILD_DIR}) ==="
"${CMAKE_BIN}" -S "${ROOT_DIR}" -B "${BUILD_DIR}" -G Ninja \
    -DCMAKE_MAKE_PROGRAM="${NINJA_BIN}" \
    -DCMAKE_CXX_COMPILER="${CLANGXX}" \
    -DCMAKE_OBJCXX_COMPILER="${CLANGXX}" \
    -DCMAKE_OSX_SYSROOT="${SDK_PATH}" \
    -DCMAKE_BUILD_TYPE=Debug \
    -DSAD_ENABLE_COVERAGE=ON \
    -DSAD_BUILD_TESTS=ON \
    -DSAD_BUILD_PYTHON=OFF

echo "=== Building all 8 C++ test executables ==="
"${CMAKE_BIN}" --build "${BUILD_DIR}" --target \
    test_m0_core \
    test_m1_models \
    test_coverage_edges \
    test_m2_part1 \
    test_m2_part2 \
    test_m2_transforms \
    test_m3_damp_sand \
    test_m3_expose_stl

rm -f "${BUILD_DIR}"/*.profraw "${BUILD_DIR}/coverage.profdata"

echo "=== Running test_m0_core ==="
LLVM_PROFILE_FILE="${BUILD_DIR}/sad_m0_%p.profraw" "${BUILD_DIR}/test_m0_core"

echo "=== Running test_m1_models ==="
LLVM_PROFILE_FILE="${BUILD_DIR}/sad_m1_%p.profraw" "${BUILD_DIR}/test_m1_models"

echo "=== Running test_coverage_edges ==="
LLVM_PROFILE_FILE="${BUILD_DIR}/sad_edges_%p.profraw" "${BUILD_DIR}/test_coverage_edges"

echo "=== Running test_m2_part1 ==="
LLVM_PROFILE_FILE="${BUILD_DIR}/sad_m2p1_%p.profraw" "${BUILD_DIR}/test_m2_part1"

echo "=== Running test_m2_part2 ==="
LLVM_PROFILE_FILE="${BUILD_DIR}/sad_m2p2_%p.profraw" "${BUILD_DIR}/test_m2_part2"

echo "=== Running test_m2_transforms ==="
LLVM_PROFILE_FILE="${BUILD_DIR}/sad_m2tr_%p.profraw" "${BUILD_DIR}/test_m2_transforms"

echo "=== Running test_m3_damp_sand ==="
LLVM_PROFILE_FILE="${BUILD_DIR}/sad_m3ds_%p.profraw" "${BUILD_DIR}/test_m3_damp_sand"

echo "=== Running test_m3_expose_stl ==="
LLVM_PROFILE_FILE="${BUILD_DIR}/sad_m3es_%p.profraw" "${BUILD_DIR}/test_m3_expose_stl"

echo "=== Merging Profile Data ==="
"${LLVM_PROFDATA}" merge -sparse "${BUILD_DIR}"/sad_*.profraw -o "${BUILD_DIR}/coverage.profdata"

echo "=== LLVM Source-Based Coverage Report (Line / Region / Branch / MC/DC) ==="
"${LLVM_COV}" report \
    "${BUILD_DIR}/test_m0_core" \
    -object "${BUILD_DIR}/test_m1_models" \
    -object "${BUILD_DIR}/test_coverage_edges" \
    -object "${BUILD_DIR}/test_m2_part1" \
    -object "${BUILD_DIR}/test_m2_part2" \
    -object "${BUILD_DIR}/test_m2_transforms" \
    -object "${BUILD_DIR}/test_m3_damp_sand" \
    -object "${BUILD_DIR}/test_m3_expose_stl" \
    -instr-profile="${BUILD_DIR}/coverage.profdata" \
    --show-branch-summary \
    --show-mcdc-summary \
    "${ROOT_DIR}/include/sad" \
    "${ROOT_DIR}/src"

echo ""
echo "=== Exporting JSON Summary to ${BUILD_DIR}/coverage_summary.json ==="
"${LLVM_COV}" export \
    "${BUILD_DIR}/test_m0_core" \
    -object "${BUILD_DIR}/test_m1_models" \
    -object "${BUILD_DIR}/test_coverage_edges" \
    -object "${BUILD_DIR}/test_m2_part1" \
    -object "${BUILD_DIR}/test_m2_part2" \
    -object "${BUILD_DIR}/test_m2_transforms" \
    -object "${BUILD_DIR}/test_m3_damp_sand" \
    -object "${BUILD_DIR}/test_m3_expose_stl" \
    -instr-profile="${BUILD_DIR}/coverage.profdata" \
    --summary-only \
    "${ROOT_DIR}/include/sad" \
    "${ROOT_DIR}/src" > "${BUILD_DIR}/coverage_summary.json"
