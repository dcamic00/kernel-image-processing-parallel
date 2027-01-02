CXX           := g++
CXXFLAGS      := -O3 -std=c++17 -fopenmp -march=native -Iinclude -Wall -Wextra
NOSIMD_FLAGS  := -fno-tree-vectorize -fno-tree-loop-vectorize -fno-tree-slp-vectorize -DNO_SIMD
TARGET        := conv_cpp.exe
TARGET_NOSIMD := conv_cpp_nosimd.exe
SRC           := src/cpp/main.cpp
HEADERS       := $(wildcard src/cpp/*.hpp)

# 64-bit MinGW only guarantees 16-byte stack alignment, so aligned 32-byte AVX moves
# can crash (GCC bug 54412). Emit unaligned moves instead: same speed on modern CPUs.
ifeq ($(OS),Windows_NT)
CXXFLAGS += -Wa,-muse-unaligned-vector-move
endif

all: $(TARGET) $(TARGET_NOSIMD)

$(TARGET): $(SRC) $(HEADERS)
	$(CXX) $(CXXFLAGS) $(SRC) -o $@

$(TARGET_NOSIMD): $(SRC) $(HEADERS)
	$(CXX) $(CXXFLAGS) $(NOSIMD_FLAGS) $(SRC) -o $@

# Vectorization report of the convolution loops only
vecreport: $(SRC) $(HEADERS)
	$(CXX) $(CXXFLAGS) -fopt-info-vec-optimized=vec_report.txt $(SRC) -o $(TARGET)

vecreport_nosimd: $(SRC) $(HEADERS)
	$(CXX) $(CXXFLAGS) $(NOSIMD_FLAGS) -fopt-info-vec-optimized $(SRC) -o $(TARGET_NOSIMD)

.PHONY: all vecreport vecreport_nosimd