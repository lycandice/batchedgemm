#pragma once
#include "common.hpp"
#include "config.hpp"
#include "cublasGemmStridedBatched_fp32.hpp"
#include "cuda_run.hpp"
#include "nanobench.h"
#include "doctest.h"

using KernelFunc = void (*)(sycl::queue *queue, int m, int n, int k,
                            blasOperation_t transa, blasOperation_t transb,
                            const void *alpha, sycl::buffer<float> *A_buf,
                            int lda, long long strideA,
                            sycl::buffer<float> *B_buf, int ldb,
                            long long strideB, const void *beta,
                            sycl::buffer<float> *C_buf, int ldc,
                            long long strideC, int batchCount);

struct Entry {
    int TM;
    int TN;
    int TK;
    int B_MIN;
    int B_MAX;

    KernelFunc func; // 指向某一个 model 的某个实例
};

using Config_32x32x64  = Config<32, 32, 64,  0, 0, 0, 4, 4, 4, 4, 1>;
using Config_32x32x128 = Config<32, 32, 128, 0, 0, 0, 4, 4, 4, 4, 1>;

extern std::vector<Entry> table;


Entry *find_entry(int M, int N, int K, int B);

void run_entry(sycl::queue *queue, const Entry &entry, const Question &q,
               std::vector<float> &A, std::vector<float> &B,
               std::vector<float> &C, ankerl::nanobench::Bench b);
