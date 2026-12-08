#include <algorithm>
#include <cmath>
#include <iostream>
#include <iterator>
#include <limits>
#include <utility>

#include "lu.hpp"
#include "matmul.hpp"
#include "matrix_operations.hpp"
#include "triangular_solve.hpp"
#include "twsmatrix.hpp"
#include "vector.hpp"

// frobenius norm of difference
template <typename T>
double frobenius_diff(const tws::matrix<T>& A, const tws::matrix<T>& B) {
    tws::matrix<T> D(A.num_rows(), A.num_columns());
    for (int j = 0; j < A.num_columns(); ++j) {
        for (int i = 0; i < A.num_rows(); ++i) {
            D(i, j) = A(i, j) - B(i, j);
        }
    }
    return static_cast<double>(tws::norm(D));
}

// pivot rows of B
template <typename T>
void pivot_rows(tws::matrix<T>& B, const tws::vector<int>& ipiv) {
    for (int i = 0; i < ipiv.size(); ++i) {
        if (ipiv[i] != i) {
            for (int j = 0; j < B.num_columns(); ++j) {
                std::swap(B(i, j), B(ipiv[i], j));
            }
        }
    }
}

// check the pivots
bool valid_pivots(const tws::vector<int>& ipiv, int m) {
    for (int i = 0; i < ipiv.size(); ++i) {
        if (ipiv[i] < i || ipiv[i] >= m) {
            return false;
        }
    }
    return true;
}

// Check reconstruction error and check triangular structure & L
template <typename T>
double reconstruction_error(const tws::matrix<T>& A_orig,
                            const tws::matrix<T>& M,
                            const tws::vector<int>& ipiv) {
    int m = M.num_rows();
    int n = M.num_columns();
    int k = std::min(m, n);

    tws::matrix<T> L(m, k), U(k, n), PA(A_orig), LU(m, n);

    // fill L
    for (int j = 0; j < k; ++j) {
        for (int i = 0; i < m; ++i) {
            if (i == j)      L(i, j) = T(1);
            else if (i > j)  L(i, j) = M(i, j);
            else             L(i, j) = T(0);
        }
    }
    // fil U
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < k; ++i) {
            U(i, j) = (i <= j) ? M(i, j) : T(0);
        }
    }

    pivot_rows(PA, ipiv); //pivot rows
    tws::matmul_blocks(tws::matrixview<T>(L), tws::matrixview<T>(U), tws::matrixview<T>(LU));

    double norm_A = static_cast<double>(tws::norm(A_orig));
    return frobenius_diff(PA, LU) / norm_A;
}


template <typename T>
bool check_trsm(int n, int mm) {
    const double eps = static_cast<double>(std::numeric_limits<T>::epsilon());
    const double tol = 100.0 * n * eps;

    tws::matrix<T> L(n, n), B_orig(n, mm), X(n, mm), LX(n, mm);
    tws::randomize(L);
    tws::randomize(B_orig);

    // make L unit lower triangular and well conditioned
    const T scale = T(1) / std::sqrt(T(n));
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            if (i == j)     L(i, j) = T(1);
            else if (i < j) L(i, j) = T(0);
            else            L(i, j) *= scale;
        }
    }

    X = B_orig;
    tws::trsm_ll_v2(tws::matrixview<T>(L), tws::matrixview<T>(X));
    tws::matmul_blocks(tws::matrixview<T>(L), tws::matrixview<T>(X), tws::matrixview<T>(LX));

    double ratio = frobenius_diff(LX, B_orig)/ (static_cast<double>(tws::norm(L)) * static_cast<double>(tws::norm(X)));
    if (!(ratio < tol)) {
        std::cout << "failed trsm_ll_v2 " << n << "x" << mm << ": error =" << ratio << "\n";
        return false;
    }
    return true;
}

template <typename T, typename LU>
bool check_lu(const char* name, LU lu_version, int m, int n, bool zero_pivot) {
    const double eps = static_cast<double>(std::numeric_limits<T>::epsilon());
    const double tol = 100.0 * std::max(m, n) * eps;

    int k = std::min(m, n);
    tws::matrix<T> A_orig(m, n);
    tws::randomize(A_orig);
    if (zero_pivot && m >= 2 && n >= 1) {
        A_orig(0, 0) = T(0);
    }

    tws::matrix<T> A_test(A_orig);
    tws::vector<int> ipiv_test(k);

    lu_version(A_test, ipiv_test);

    if (!valid_pivots(ipiv_test, m)) {
        std::cout << "failed " << name << " " << m << "x" << n << ": invalid pivot\n";
        return false;
    }

    double error = reconstruction_error(A_orig, A_test, ipiv_test);
    if (!(error < tol)) {
        std::cout << "failed " << name << " " << m << "x" << n << ": error =" << error << "\n";
        return false;
    }
    return true;
}

template <typename T>
bool run_suite(const char* label) {
    bool ok = true;

    ok &= check_trsm<T>(16, 8);
    ok &= check_trsm<T>(64, 12);
    ok &= check_trsm<T>(129, 5);

    // square, tall and wide tests
    int m[] = {16, 32, 64, 64, 40, 150, 200,  97};
    int n[] = {16, 32, 64, 40, 64, 150,  97, 200};

    for (int t = 0; t < static_cast<int>(std::size(m)); ++t) {
        bool pivot = (t % 2 == 1);
        ok &= check_lu<T>("lu_v2",     tws::lu_v2<T>,     m[t], n[t], pivot);
        ok &= check_lu<T>("lu_v3",     tws::lu_v3<T>,     m[t], n[t], pivot);
        ok &= check_lu<T>("lu_v4",     tws::lu_v4<T>,     m[t], n[t], pivot);
        ok &= check_lu<T>("lu_lapack", tws::lu_lapack<T>, m[t], n[t], pivot);
    }

    std::cout << label << ": " << (ok ? "ok" : "failed") << "\n";
    return ok;
}

int main() {
    bool ok_double = run_suite<double>("double");
    bool ok_float  = run_suite<float>("float");
    return (ok_double && ok_float) ? 0 : 1;
}