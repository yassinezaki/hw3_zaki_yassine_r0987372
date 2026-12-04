#include "lu.hpp"
#include <iostream>
#include <string>
#include <chrono>
#include <climits>

int function_pointer_dispatch(std::string& methodname, const tws::matrixview<double> A, const tws::vectorview<int> ipiv) {
    if (methodname == "lu_v1") {
        tws::lu_v1(A, ipiv);
    } else if (methodname == "lu_v2") {
        tws::lu_v2(A, ipiv);
    } else if (methodname == "lu_v3") {
        tws::lu_v3(A, ipiv);
    } else if (methodname == "lu_v4") {
        tws::lu_v4(A, ipiv);
    } else if (methodname == "lu_lapack") {
        tws::lu_lapack(A, ipiv);
    } else {
        std::cerr << "Unknown method: " << methodname << std::endl;
        return -1;
    }
    return 0;
}

int main(int argc, char* argv[]) {

    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <method_name>" << std::endl;
        return 1;
    }

    std::cout << "n time gflops" << std::endl;
    std::string methodname = argv[1];
    int runs = 5;

    for(int i = 8; i <= 128; i+=8) {
        long long best = LLONG_MAX;
        for(int r = 0 ; r < runs; ++r) {
            tws::matrix<double> A(i,i);
            tws::vector<int> ipiv(i);

            randomize(A);

            auto start = std::chrono::steady_clock::now();
            function_pointer_dispatch(methodname, A, ipiv);
            auto end = std::chrono::steady_clock::now();

            auto duration = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
            if (duration < best) {
                best = duration;
            }
        }

        double seconds = best / 1e9;
        double total_flops = (2.0/3.0) * i * i * i;
        double gflops = (total_flops / best);

        std::cout << i << " " << seconds << " "<< gflops << std::endl;
    }

    for(int i = 256; i <= 2048; i+=128) {
        long long best = LLONG_MAX;
        for(int r = 0 ; r < runs; ++r) {
            tws::matrix<double> A(i,i);
            tws::vector<int> ipiv(i);
            
            randomize(A);

            auto start = std::chrono::steady_clock::now();
            function_pointer_dispatch(methodname, A, ipiv);
            auto end = std::chrono::steady_clock::now();

            auto duration = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
            if (duration < best) {
                best = duration;
            }
        }

        double seconds = best / 1e9;
        double total_flops = (2.0/3.0) * i * i * i;
        double gflops = (total_flops / best);

        std::cout << i << " " << seconds << " "<< gflops << std::endl;
    }
        

    return 0;
}