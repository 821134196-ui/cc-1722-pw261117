#!/usr/bin/env bash
# Build the advection-diffusion reversal solver with the system g++.
# Usage: ./build.sh [release|asan|test|all|clean]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$ROOT/src"
BUILD="$ROOT/build"
mkdir -p "$BUILD"

CXX="${CXX:-g++}"
STD="-std=c++17"
WARN="-Wall -Wextra -Wpedantic -Wno-unused-parameter"
RELEASE_FLAGS="-O2 -g -DNDEBUG"
ASAN_FLAGS="-O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all"

CORE_SRCS="$SRC/config.cpp $SRC/solver.cpp"

build_main() {
    local out="$1"; shift
    local flags="$1"; shift
    echo "==> building $out ($flags)"
    # shellcheck disable=SC2086
    "$CXX" $STD $WARN $flags "$SRC/main.cpp" $CORE_SRCS -o "$out"
}

build_test() {
    local out="$1"; shift
    local flags="$1"; shift
    echo "==> building $out ($flags)"
    # shellcheck disable=SC2086
    "$CXX" $STD $WARN $flags "$ROOT/tests/test_solver.cpp" $CORE_SRCS -o "$out"
}

target="${1:-release}"
case "$target" in
    release)
        build_main "$BUILD/advecdiff" "$RELEASE_FLAGS"
        ;;
    asan)
        build_main "$BUILD/advecdiff_asan" "$ASAN_FLAGS"
        build_test "$BUILD/test_solver_asan" "$ASAN_FLAGS"
        ;;
    test)
        build_test "$BUILD/test_solver" "$RELEASE_FLAGS"
        ;;
    all)
        build_main "$BUILD/advecdiff" "$RELEASE_FLAGS"
        build_test "$BUILD/test_solver" "$RELEASE_FLAGS"
        build_main "$BUILD/advecdiff_asan" "$ASAN_FLAGS"
        build_test "$BUILD/test_solver_asan" "$ASAN_FLAGS"
        ;;
    clean)
        rm -rf "$BUILD"
        echo "removed $BUILD"
        ;;
    *)
        echo "unknown target: $target (use release|asan|test|all|clean)" >&2
        exit 2
        ;;
esac

echo "build OK"
