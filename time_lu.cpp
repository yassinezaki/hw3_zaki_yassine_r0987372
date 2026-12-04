#include "lu.hpp"
#include <iostream>
#include <string>
#include <chrono>
#include <climits>

#include "twsmatrix.hpp"

using lu_fn = void (*) (tws::matrixview<double>, tws::vectorview<int>);

lu_fn function_pointer_dispatch(const std::string& methodname) {
    if (methodname == "lu_v1")     return tws::lu_v1<double>;
    if (methodname == "lu_v2")     return tws::lu_v2<double>;
    if (methodname == "lu_v3")     return tws::lu_v3<double>;
    if (methodname == "lu_v4")     return tws::lu_v4<double>;
    if (methodname == "lu_lapack") return tws::lu_lapack<double>;
    return nullptr;
}

void one_time(lu_fn lu, int n, int runs) {
    long long best = LLONG_MAX;
    for(int r = 0 ; r <= runs; ++r) {
        tws::matrix<double> A(n,n);
        tws::vector<int> ipiv(n);

        randomize(A);

        auto start = std::chrono::steady_clock::now();
        lu(A, ipiv);
        auto end = std::chrono::steady_clock::now();

        auto duration = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
        if (r > 0 && duration < best) {
            best = duration;
        }
    }

    double seconds = best / 1e9;
    double total_flops = (2.0/3.0) * n * n * n;
    double gflops = (total_flops / best);

    std::cout << n << " " << seconds << " "<< gflops << std::endl;
}

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <method_methodname>" << std::endl;
        return 1;
    }

    
    std::string methodmethodname = argv[1];
    lu_fn lu = function_pointer_dispatch(methodmethodname);
    if (!lu) {std::cerr << "Unknown method: " << methodmethodname << '\n'; return 1;}
    const int runs = 5;

    std::cout << "n time gflops" << std::endl;
    for(int i = 8; i <= 128; i+=8) {one_time(lu, i, runs);}
    for(int i = 256; i <= 2048; i+=128) {one_time(lu, i, runs);}

    return 0;
}