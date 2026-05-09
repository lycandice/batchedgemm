#include "cuda_run.hpp"

void cublas_benchmark::cudagemm_half(cublasHandle_t handle, cublasOperation_t transa,
                          cublasOperation_t transb,
                          int m, int n, int k,
                          const half* alpha,
                          const half* d_A, int lda, long long strideA,
                          const half* d_B, int ldb, long long strideB,
                          const half* beta,
                          half* d_C, int ldc, long long strideC,
                          int batchCount) {
    cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH);
    CUBLAS_CALL(cublasHgemmStridedBatched(
        handle,
        transa,
        transb,
        m,
        n,
        k,
        alpha,
        d_A, lda, strideA,
        d_B, ldb, strideB,
        beta,
        d_C, ldc, strideC,
        batchCount));
}

void cublas_benchmark::cudagemm_float(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int m, int n, int k, const float *alpha, const float *d_A, int lda,
    long long strideA, const float *d_B, int ldb, long long strideB,
    const float *beta, float *d_C, int ldc, long long strideC, int batchCount) {
    cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH);
    CUBLAS_CALL(cublasSgemmStridedBatched(
        handle, transa, transb, m, n, k, alpha, d_A, lda, strideA, d_B, ldb,
        strideB, beta, d_C, ldc, strideC, batchCount));
}