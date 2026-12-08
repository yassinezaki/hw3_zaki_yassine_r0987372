ifndef MATRIXLIBRARY
$(error MATRIXLIBRARY is not set, set it using export MATRIXLIBRARY=<path_to_tws_matrix>)
endif

CXX=g++
CPPFLAGS=-std=c++20 -Wall -Wextra -pedantic -O3 -march=native -DNDEBUG
HEADERS=lu.hpp triangular_solve.hpp matmul.hpp fortran_functions.h
TARGETS=run_all_code time_lu test_lu
TESTFLAGS=-std=c++20 -Wall -Wextra -pedantic -O2

.PHONY: all clean

all: $(TARGETS)

run_all_code: run_all_code.cpp $(HEADERS)
	$(CXX) $(CPPFLAGS) -o $@ $<  -I"$(MATRIXLIBRARY)" -lblas -llapack

time_lu : time_lu.cpp $(HEADERS)
	$(CXX) $(CPPFLAGS) -o $@ $<  -I"$(MATRIXLIBRARY)" -lblas -llapack

test_lu: test_lu.cpp $(HEADERS)
	$(CXX) $(TESTFLAGS) -o $@ $<  -I"$(MATRIXLIBRARY)" -lblas -llapack

clean:
	rm -f $(TARGETS) *.o