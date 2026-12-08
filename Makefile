# Convenience build for environments that have make.  The canonical path is
# ./build.sh (only g++ + bash required); this Makefile wraps the same sources.
CXX ?= g++
CXXSTD := -std=c++17
WARN := -Wall -Wextra -Wpedantic -Wno-unused-parameter
OPT ?= -O2 -g -DNDEBUG
SAN ?= -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined \
       -fno-sanitize-recover=all

CORE := src/config.cpp src/solver.cpp
BIN := build/advecdiff
TEST := build/test_solver
ASAN_BIN := build/advecdiff_asan
ASAN_TEST := build/test_solver_asan

.PHONY: all test asan check clean

all: $(BIN) $(TEST)

build:
	mkdir -p build

$(BIN): src/main.cpp $(CORE) src/config.h src/solver.h | build
	$(CXX) $(CXXSTD) $(WARN) $(OPT) src/main.cpp $(CORE) -o $@

$(TEST): tests/test_solver.cpp $(CORE) src/config.h src/solver.h | build
	$(CXX) $(CXXSTD) $(WARN) $(OPT) tests/test_solver.cpp $(CORE) -o $@

$(ASAN_BIN): src/main.cpp $(CORE) src/config.h src/solver.h | build
	$(CXX) $(CXXSTD) $(WARN) $(SAN) src/main.cpp $(CORE) -o $@

$(ASAN_TEST): tests/test_solver.cpp $(CORE) src/config.h src/solver.h | build
	$(CXX) $(CXXSTD) $(WARN) $(SAN) tests/test_solver.cpp $(CORE) -o $@

test: $(TEST)
	./$(TEST)

asan: $(ASAN_BIN) $(ASAN_TEST)
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 ./$(ASAN_TEST)

check: all
	./$(TEST)
	ADVEC_SKIP_BUILD=1 python3 tests/verify.py

clean:
	rm -rf build run_output runs
