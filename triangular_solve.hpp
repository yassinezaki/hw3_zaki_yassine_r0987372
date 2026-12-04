#ifndef triangular_solve_hpp
#define triangular_solve_hpp

#include <cassert>

#include "matrix.hpp"
#include "matmul_blocks.hpp"

namespace tws {

/**
 * Solves the triangular system L*X = B, where L is a unit lower triangular
 * matrix. The solution X is stored in B.
 * 
 * Initial version of the triangular solve provided by the assistants.
 * NOTE: do not change this function.
 */
template <typename T>
void trsm_ll_v1(const matrixview<T> L, matrixview<T> B)
{
    int n = L.num_rows();
    int m = B.num_columns();

    for (int j = 0; j < m; ++j) {
        for (int k = 0; k < n; ++k) {
            // Note: we assume that the diagonal of L is equal to 1.
            // so we don't need to divide by L(j, j).
            // B(k, j) = B(k, j) / L(k, k);
            for (int i = k + 1; i < n; ++i) {
                B(i, j) -= L(i, k) * B(k, j);
            }
        }
    }
}

/**
 * Solves the triangular system L*X = B, where L is a unit lower triangular
 * matrix. The solution X is stored in B.
 * 
 * Optimized version of the triangular solve using recursion.
 */
template <typename T>
void trsm_ll_v2(const matrixview<T> L, matrixview<T> B)
{
    int m = L.num_rows();
    int k = B.num_columns();
    int threshold = 32;

    int mid_m = m / 2;

    if(m <= threshold) {
        trsm_ll_v1(L, B);
        return;
    }

    auto L00 = L.submatrix(0, mid_m, 0, mid_m);
    auto L10 = L.submatrix(mid_m, m, 0, mid_m);
    auto L11 = L.submatrix(mid_m, m, mid_m, m);

    auto B00 = B.submatrix(0, mid_m, 0, k);
    auto B10 = B.submatrix(mid_m, m, 0, k);

    trsm_ll_v2(L00, B00);
    matmul_blocks(L10, B00, B10, T(-1), T(1)); // to compute B10 - L10X00 and store in B10, use B00 for X00
    trsm_ll_v2(L11, B10);
}

}  // namespace tws

#endif