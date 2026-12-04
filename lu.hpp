#ifndef lu_hpp
#define lu_hpp

#include <algorithm>
#include <cassert>
#include <cmath>
#include <type_traits>
#include <utility>

#include "matrix.hpp"
#include "vector.hpp"
#include "matmul.hpp"
#include "triangular_solve.hpp"

extern "C" {
    #include "fortran_functions.h"
}

namespace tws {


/** 
 * Calculates the LU decomposition with partial pivoting of a nonsingular matrix A.
 *
 * The LU decomposition is stored in A, where the lower triangular part
 * of A contains the lower triangular matrix L and the upper triangular part of
 * A contains the upper triangular matrix U.
 * 
 * This is the initial version of the LU decomposition provided by the assistants.
 * NOTE: do not change this function.
 *
 * @param A [in,out] size m x n matrix
 *                   On input, the matrix A.
 *                   On output,
 *                   The strictly lower triangular part of A contains
 *                   the lower triangular matrix L. The diagonal of L is 1,
 *                   so we don't store it. The upper triangular part of A
 *                   contains the upper triangular matrix U.
 *                   Note:
 *                   If m > n, L is lower trapezoidal instead.
 *                   If m < n, U is upper trapezoidal instead.
 * 
 * @param ipiv [out] size min(m,n) vector of integers
 *                   On output, the vector ipiv contains the permutation of the
 *                   rows of A. The permutation is encoded as follows:
 *                   ipiv[i] = j means that the i-th row of A has been swapped
 *                   with the j-th row of A.
 *                   Example code to apply P to a matrix B :
 *                   for(int i = 0; i < std::min(m,n); ++i){ 
 *                       for(int j = 0; j < n; ++j){
 *                          std::swap(B(i,j), B(ipiv[i],j));
 *                       }
 *                   }
 *                   Example code to apply P**T to a matrix B :
 *                   for(int i = std::min(m,n)-1; i >= 0; --i){
 *                      for(int j = 0; j < n; ++j){
 *                         std::swap(B(i,j), B(ipiv[i],j));
 *                      }
 *                   }
 */
template <typename T>
void lu_v1(matrixview<T> A, vectorview<int> ipiv)
{
    assert(ipiv.size() == std::min(A.num_rows(), A.num_columns()));

    int m = A.num_rows();
    int n = A.num_columns();
    for (int j = 0; j < std::min(m, n); ++j) {
        // Find the pivot element.
        // We take the largest element in the column.
        int pivot = j;
        for (int i = j + 1; i < m; ++i) {
            if (std::abs(A(i, j)) > std::abs(A(pivot, j))) {
                pivot = i;
            }
        }
        ipiv[j] = pivot;

        // Apply the row swap to A.
        if (j != pivot) {
            for (int k = 0; k < n; ++k) {
                std::swap(A(j, k), A(pivot, k));
            }
        }

        for (int i = j + 1; i < m; ++i) {
            A(i, j) = A(i, j) / A(j, j);
            for (int k = j + 1; k < n; ++k) {
                A(i, k) = A(i, k) - A(i, j) * A(j, k);
            }
        }
    }
}

/**
 * See the documentation of the lu function.
 *
 * Slightly optimized version of the LU decomposition.
 */
template <typename T>
void lu_v2(matrixview<T> A, vectorview<int> ipiv)
{
    assert(ipiv.size() == std::min(A.num_rows(), A.num_columns()));

    int m = A.num_rows();
    int n = A.num_columns();
    for (int j = 0; j < std::min(m, n); ++j) {
        // Find the pivot element.
        // We take the largest element in the column.
        int pivot = j;
        for (int i = j + 1; i < m; ++i) {
            if (std::abs(A(i, j)) > std::abs(A(pivot, j))) {
                pivot = i;
            }
        }
        ipiv[j] = pivot;

        // Apply the row swap to A.
        if (j != pivot) {
            for (int k = 0; k < n; ++k) {
                std::swap(A(j, k), A(pivot, k));
            }
        }

        for(int i = j + 1; i < m; ++i) {
            A(i, j) = A(i, j) / A(j, j);
        }
            
        for (int k = j + 1; k < n; ++k) {
            T ajk = A(j, k);
            for(int i = j + 1; i < m; ++i) {
                A(i, k) = A(i, k) - A(i,j) * ajk;
            }
        }
    }
}

/**
 * See the documentation of the lu function.
 *
 * Recursive version of the LU decomposition.
 */
template <typename T>
void lu_v3(matrixview<T> A, vectorview<int> ipiv)
{
    assert(ipiv.size() == std::min(A.num_rows(), A.num_columns()));

    int m = A.num_rows();
    int n = A.num_columns();
    int threshold = 32;

    if (m <= threshold || n <= threshold) {
        lu_v2(A, ipiv);
        return;
    }

    int mid = std::min(m,n)/2;

    //Divide A into 2 parts
    auto A1 = A.submatrix(0, m, 0, mid);
    auto A2 = A.submatrix(0, m, mid, n);

    auto ipiv1 = ipiv.subvector(0, mid);
    auto ipiv2 = ipiv.subvector(mid, ipiv.size());

    auto L00 = A.submatrix(0, mid, 0, mid);
    auto L10 = A.submatrix(mid, m, 0, mid);
    auto A01 = A.submatrix(0, mid, mid, n);
    auto A11 = A.submatrix(mid, m, mid, n);

    lu_v3(A1, ipiv1);

    for(int i = 0; i < mid; ++i) {
        if (ipiv1[i] != i) {
            for (int j = 0; j < A2.num_columns(); ++j) {
                std::swap(A2(i, j), A2(ipiv1[i], j));
            }
        }
    }

    trsm_ll_v2(L00, A01);

    matmul_blocks(L10, A01, A11, T(-1), T(1));

    lu_v3(A11, ipiv2);

    for (int i = 0; i < ipiv2.size(); ++i) {
        if (ipiv2[i] != i) {
            for (int j = 0; j < mid; ++j) {
                std::swap(L10(i, j), L10(ipiv2[i], j));
            }
        }
        ipiv2[i] += mid;
    }
}

/**
 * See the documentation of the lu function.
 *
 * Recursive version of the LU decomposition.
 * Uses efficient BLAS implementations where possible.
 */
template <typename T>
void lu_v4(matrixview<T> A, vectorview<int> ipiv)
{
    assert(ipiv.size() == std::min(A.num_rows(), A.num_columns()));

    int m = A.num_rows();
    int n = A.num_columns();
    int threshold = 32;

    if (m <= threshold || n <= threshold) {
        lu_v2(A, ipiv);
        return;
    }

    int mid = std::min(m,n)/2;

    //Divide A into 2 parts
    auto A1 = A.submatrix(0, m, 0, mid);
    auto A2 = A.submatrix(0, m, mid, n);

    auto ipiv1 = ipiv.subvector(0, mid);
    auto ipiv2 = ipiv.subvector(mid, ipiv.size());

    auto L00 = A.submatrix(0, mid, 0, mid);
    auto L10 = A.submatrix(mid, m, 0, mid);
    auto A01 = A.submatrix(0, mid, mid, n);
    auto A11 = A.submatrix(mid, m, mid, n);

    lu_v4(A1, ipiv1);

    for(int i = 0; i < mid; ++i) {
        if (ipiv1[i] != i) {
            for (int j = 0; j < A2.num_columns(); ++j) {
                std::swap(A2(i, j), A2(ipiv1[i], j));
            }
        }
    }

    char side = 'L';
    char uplo = 'L';
    char transa = 'N';
    char diag = 'U';
    int m_trsm = A01.num_rows();
    int n_trsm = A01.num_columns();
    int lda_L00 = L00.ldim();
    int ldb_A01 = A01.ldim();

    if constexpr(std::is_same_v<T, double>) {
        double alpha = 1.0;
        dtrsm_(&side, &uplo, &transa, &diag, &m_trsm, &n_trsm,
               &alpha, L00.data(), &lda_L00, A01.data(), &ldb_A01);
    } else if constexpr(std::is_same_v<T, float>) {
        float alpha = 1.0f;
        strsm_(&side, &uplo, &transa, &diag, &m_trsm, &n_trsm,
               &alpha, L00.data(), &lda_L00, A01.data(), &ldb_A01);
    }

    char transb = 'N';
    int m_gemm = A11.num_rows();
    int n_gemm = A11.num_columns();
    int k_gemm = L10.num_columns();
    int lda_L10 = L10.ldim();
    int ldb_U01 = A01.ldim();
    int ldc_A11 = A11.ldim();

    if constexpr(std::is_same_v<T, double>) {
        double alpha = -1.0;
        double beta = 1.0;
        dgemm_(&transa, &transb, &m_gemm, &n_gemm, &k_gemm,
               &alpha, L10.data(), &lda_L10, A01.data(), &ldb_U01,
               &beta, A11.data(), &ldc_A11);
    } else if constexpr(std::is_same_v<T, float>) {
        float alpha = -1.0f;
        float beta = 1.0f;
        sgemm_(&transa, &transb, &m_gemm, &n_gemm, &k_gemm,
               &alpha, L10.data(), &lda_L10, A01.data(), &ldb_U01,
               &beta, A11.data(), &ldc_A11);
    }

    lu_v4(A11, ipiv2);

    for (int i = 0; i < ipiv2.size(); ++i) {
        if (ipiv2[i] != i) {
            for (int j = 0; j < mid; ++j) {
                std::swap(L10(i, j), L10(ipiv2[i], j));
            }
        }
        ipiv2[i] += mid;
    }
}

/**
 * See the documentation of the lu function.
 *
 * Wrapper around the LU factorization from LAPACK.
 */
template <typename T>
void lu_lapack(matrixview<T> A, vectorview<int> ipiv)
{   

    assert(ipiv.size() == std::min(A.num_rows(), A.num_columns()));

    int m = A.num_rows();
    int n = A.num_columns();
    int lda = A.ldim();
    int info = 0;

    if constexpr(std::is_same_v<T, double>) {
        dgetrf_(&m, &n, A.data(), &lda, ipiv.data(), &info);
    } else if constexpr(std::is_same_v<T, float>) {
        sgetrf_(&m, &n, A.data(), &lda, ipiv.data(), &info);
    }

    assert(info >= 0);

    for (int i = 0; i < ipiv.size(); ++i) {
        ipiv[i] -= 1;
    }
}

}  // namespace tws

#endif