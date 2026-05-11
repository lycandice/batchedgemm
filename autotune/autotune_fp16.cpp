#include "common.hpp"
#include "cuda_run.hpp"
#include "config.hpp"
#include "sycl_run.hpp"

#define ANKERL_NANOBENCH_IMPLEMENT
#include "nanobench.h"


int main(){
    // 1 问题规模
    Question q = {128, 128, 64, 100};

    for(int i = 100; i <= 1000; i += 100){
        // 初始化运行数据
        int M = q.M;
        int N = q.N;
        int K = q.K;
        q.B = i;
        int batchCount = i;
        int lda = M;
        int ldb = K;
        int ldc = M;
        long long strideA = M * K;
        long long strideB = K * N;
        long long strideC = M * N;

        int sizeA = (batchCount - 1) * strideA + M * K;
        int sizeB = (batchCount - 1) * strideB + K * N;
        int sizeC = (batchCount - 1) * strideC + M * N;

        std::vector<half> A(sizeA, 0.0f);
        std::vector<half> B(sizeB, 0.0f);
        std::vector<half> C(sizeC, 1.0f);
        random_vector(A, -10, 10);
        random_vector(B, -10, 10);

        half alpha = 1.0;
        half beta = 0.0;

        std::vector<double> res = {(double)batchCount, (double)M, (double)N, (double)K};

        // 创建日志文件流
        std::ofstream logFile("benchmark_results.log", std::ios::app);

        ankerl::nanobench::Bench b;
        b.title("cuda run")
            .unit("float")
            .warmup(10)
            .epochs(10)
            .relative(true)
            .epochIterations(100)
            .output(&logFile);       // 将输出重定向到日志文件;
        b.performanceCounters(true);

        // 3 cuda 侧运行
        cublasHandle_t cublasHandle;
        CUBLAS_CALL(cublasCreate(&cublasHandle));

        // // 分配 device 内存
        half* d_A = nullptr;
        half* d_B = nullptr;
        half* d_C = nullptr;
        CUDA_CALL(cudaMalloc(&d_A, sizeof(half) * A.size()));
        CUDA_CALL(cudaMalloc(&d_B, sizeof(half) * B.size()));
        CUDA_CALL(cudaMalloc(&d_C, sizeof(half) * C.size()));
        CUDA_CALL(cudaMemcpy(d_A, A.data(), sizeof(half) * A.size(), cudaMemcpyHostToDevice));
        CUDA_CALL(cudaMemcpy(d_B, B.data(), sizeof(half) * B.size(), cudaMemcpyHostToDevice));
        CUDA_CALL(cudaMemcpy(d_C, C.data(), sizeof(half) * C.size(), cudaMemcpyHostToDevice));

        // b.run("cublasGemmStridedBatched_gpu_fp32", [&]() {
        //     cublas_benchmark::cudagemm_half(cublasHandle, CUBLAS_OP_N, CUBLAS_OP_N,
        //                             M, N, K, &alpha, d_A, lda, strideA, d_B, ldb,
        //                             strideB, &beta, d_C, ldc, strideC, batchCount);
        //     cudaDeviceSynchronize();
        // });

        CUDA_CALL(cudaFree(d_A));
        CUDA_CALL(cudaFree(d_B));
        CUDA_CALL(cudaFree(d_C));
        CUBLAS_CALL(cublasDestroy(cublasHandle));
        // double cuda_time = b.results().back().median(ankerl::nanobench::Result::Measure::elapsed);
        // syclgemm_run_all(model3_256x256_k64{}, q, A, B, C, b);
        // printf("%f\n", cuda_time);
    }

    return 0;
}