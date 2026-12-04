ifndef MATRIXLIBRARY
$(error MATRIXLIBRARY is not set, set it using export MATRIXLIBRARY=<path_to_tws_matrix>)
endif

CXX=g++
CPPFLAGS=-std=c++20 -Wall -Wextra -pedantic -O3 -march=native

HEADERS=lu.hpp triangular_solve.hpp matmul.hpp fortran_functions.h

run_all_code: run_all_code.cpp $(HEADERS)
	$(CXX) $(CPPFLAGS) -o $@ $<  -I$(MATRIXLIBRARY) -lblas -llapack

time_lu : time_lu.cpp $(HEADERS)
	$(CXX) $(CPPFLAGS) -o $@ $<  -I$(MATRIXLIBRARY) -lblas -llapack

clean:
	rm -f run_all_code time_lu *.o