CXX := g++
CXXFLAGS := -O3 -std=c++17 -fopenmp -march=native -fopt-info-vec-optimized -Iinclude -Wall -Wextra
TARGET := conv_cpp.exe
SRC := src/cpp/main.cpp
HEADERS := src/cpp/image_io.hpp src/cpp/kernels.hpp src/cpp/conv_seq.hpp src/cpp/conv_omp.hpp

all: $(TARGET)

$(TARGET): $(SRC) $(HEADERS)
	$(CXX) $(CXXFLAGS) $(SRC) -o $(TARGET)

clean:
	rm -f $(TARGET) *.o