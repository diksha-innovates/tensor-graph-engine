#!/usr/bin/env bash
# Configures, builds, and tests tensor-graph-engine from a clean clone:
#   - Debug build + CTest (64 GoogleTest cases: tensor, ops, matmul,
#     graph, NumPy-reference cross-checks)
#   - AddressSanitizer + UndefinedBehaviorSanitizer build + CTest
#     (this project is single-threaded -- no ThreadSanitizer build;
#     see README "Testing strategy")
#   - Release build of graph_runner + the benchmark binaries, run
#     against a project-local Python venv's NumPy for comparison,
#     writing results/*.csv
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if ! command -v cmake >/dev/null 2>&1; then
  if command -v brew >/dev/null 2>&1; then
    echo "cmake not found; installing via Homebrew..."
    brew install cmake
  else
    echo "error: cmake not found and Homebrew is not available; install cmake manually." >&2
    exit 1
  fi
fi

build_and_test() {
  local dir="$1"
  shift
  echo "=== Configuring $dir ($*) ==="
  cmake -S . -B "$dir" -DCMAKE_BUILD_TYPE=Debug "$@"
  echo "=== Building $dir ==="
  cmake --build "$dir" -j"$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)"
  echo "=== Testing $dir ==="
  ctest --test-dir "$dir" --output-on-failure
}

build_and_test build
build_and_test build-asan -DENABLE_ASAN=ON

echo "=== Setting up Python virtualenv (NumPy reference generator + benchmark comparison) ==="
if [ ! -x "$ROOT_DIR/.venv/bin/python" ]; then
  python3 -m venv "$ROOT_DIR/.venv"
fi
"$ROOT_DIR/.venv/bin/pip" install --quiet --upgrade pip
"$ROOT_DIR/.venv/bin/pip" install --quiet -r requirements.txt

echo "=== Configuring + building build-release (Release, benchmarks only) ==="
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release -DTGE_BUILD_TESTS=OFF
cmake --build build-release -j"$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)"

mkdir -p results
echo "=== Running bench_ops -> results/bench_ops.csv ==="
./build-release/bench_ops | tee results/bench_ops.csv

echo "=== Running bench_matmul -> results/bench_matmul.csv ==="
./build-release/bench_matmul | tee results/bench_matmul.csv

echo "=== Running compare_numpy.py -> results/bench_numpy_matmul.csv ==="
"$ROOT_DIR/.venv/bin/python" benchmarks/compare_numpy.py

echo
echo "All builds and tests passed."
