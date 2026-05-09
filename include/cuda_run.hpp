#pragma once
#include "common.hpp"
#include <iostream>
#include <vector>
#include <fstream>


#define CUDA_CALL(func)                                                        \
    {                                                                          \
        cudaError_t e = (func);                                                \
        if (e != cudaSuccess)                                                  \
        printf("%s %d CUDA: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
    }

#define CUBLAS_CALL(func)                                                      \
    do {                                                                       \
            cublasStatus_t status = (func);                                    \
            if (status != CUBLAS_STATUS_SUCCESS) {                             \
            printf("%s:%d cuBLAS error: %d\n", __FILE__, __LINE__, status);    \
        }                                                                      \
    } while (0)


namespace cublas_benchmark {

void cudagemm_half(cublasHandle_t handle, cublasOperation_t transa,
                          cublasOperation_t transb,
                          int m, int n, int k,
                          const half* alpha,
                          const half* d_A, int lda, long long strideA,
                          const half* d_B, int ldb, long long strideB,
                          const half* beta,
                          half* d_C, int ldc, long long strideC,
                          int batchCount);

void cudagemm_float(cublasHandle_t handle, cublasOperation_t transa,
                    cublasOperation_t transb, int m, int n, int k,
                    const float *alpha, const float *d_A, int lda,
                    long long strideA, const float *d_B, int ldb,
                    long long strideB, const float *beta, float *d_C, int ldc,
                    long long strideC, int batchCount);

struct GemmConfig {
    int batch;
    int M, N, K;
    long long strideA = 0;
    long long strideB = 0;
    long long strideC = 0;
};

std::vector<GemmConfig> load_gemm_config(const std::string &path);

}
