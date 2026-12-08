#!/usr/bin/env bash
# Full local acceptance gate:
#   1. build release + ASan/UBSan binaries (g++, C++17)
#   2. C++ unit/regression tests (release and ASan/UBSan)
#   3. end-to-end criteria in tests/verify.py
#      (0.002 accuracy vs fine reference, 0.1% mass balance,
#       128 MiB @ 256k, ASan clean at flip==sample, JSON parity)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "############ 1/3 build ############"
./build.sh all

echo "############ 2/3 C++ tests (release) ############"
./build/test_solver

echo "############ 2/3 C++ tests (ASan+UBSan) ############"
ASAN_OPTIONS="detect_leaks=1:halt_on_error=1:abort_on_error=1" \
  ./build/test_solver_asan

echo "############ 3/3 end-to-end acceptance ############"
ADVEC_SKIP_BUILD=1 python3 tests/verify.py

echo "ALL CHECKS PASSED"
