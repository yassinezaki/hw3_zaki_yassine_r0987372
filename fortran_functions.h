#ifndef FORTRAN_FUNCTIONS_H
#define FORTRAN_FUNCTIONS_H

#ifdef __cplusplus
extern "C" {
#endif

    void dgemm_(const char* transa, const char* transb, const int* m, const int* n, const int* k, 
                const double* alpha, const double* a, const int* lda, 
                const double* b, const int* ldb, const double* beta, 
                double* c, const int* ldc);

    void sgemm_(const char* transa, const char* transb, const int* m, const int* n, const int* k, 
                const float* alpha, const float* a, const int* lda, 
                const float* b, const int* ldb, const float* beta, 
                float* c, const int* ldc);

    void dtrsm_(const char* side, const char* uplo, const char* transa, const char* diag, const int* m,
                const int* n, const double* alpha, const double* a, const int* lda, const double* b, 
                const int* ldb);

    void strsm_(const char* side, const char* uplo, const char* transa, const char* diag, const int* m,
                const int* n, const float* alpha, const float* a, const int* lda, const float* b, 
                const int* ldb);
    
    void dgetrf_(const int* m, const int* n, double* a, const int* lda, int* ipiv, int* info);

    void sgetrf_(const int* m, const int* n, float* a, const int* lda, int* ipiv, int* info);

#ifdef __cplusplus
}
#endif

#endif