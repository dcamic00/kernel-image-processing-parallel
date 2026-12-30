CXX      := g++
CXXFLAGS := -O3 -std=c++17 -fopenmp -march=native -Iinclude -Wall -Wextra
TARGET   := conv_cpp.exe
SRC      := src/cpp/main.cpp
HEADERS  := $(wildcard src/cpp/*.hpp)

# 64-bit MinGW only guarantees 16-byte stack alignment, so aligned 32-byte AVX moves
# can crash (GCC bug 54412). Emit unaligned moves instead: same speed on modern CPUs.
ifeq ($(OS),Windows_NT)
CXXFLAGS += -Wa,-muse-unaligned-vector-move
endif

all: $(TARGET)

$(TARGET): $(SRC) $(HEADERS)
	$(CXX) $(CXXFLAGS) $(SRC) -o $@

# Vectorization report of the convolution loops only
vecreport: $(SRC) $(HEADERS)
	$(CXX) $(CXXFLAGS) -fopt-info-vec-optimized=vec_report.txt $(SRC) -o $(TARGET)

.PHONY: all vecreport
