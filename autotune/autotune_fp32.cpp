#include "common.hpp"
#include "config_candidate.hpp"
#include "cuda_run.hpp"
#include "sycl_run.hpp"

#define ANKERL_NANOBENCH_IMPLEMENT
#include "nanobench.h"

#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace {

struct BestConfigResult {
    std::string name;
    double elapsed = std::numeric_limits<double>::max();
};

template <int MODEL, typename... Cs>
void autotune_config_list(ConfigList<Cs...>, Question q, std::vector<float> &A,
                          std::vector<float> &B, std::vector<float> &C,
                          ankerl::nanobench::Bench &bench,
                          BestConfigResult &best) {
    ::sycl::queue queue{::sycl::gpu_selector_v};
    sycl::buffer<float> buf_A = memcpy_h2d<float>(
        queue, reinterpret_cast<float *>(A.data()), A.size(), 0);
    sycl::buffer<float> buf_B = memcpy_h2d<float>(
        queue, reinterpret_cast<float *>(B.data()), B.size(), 0);

    (
        [&]() {
            auto buf_C = memcpy_h2d<float>(queue, C.data(), C.size(), 0);
            std::string config_name = demangle(typeid(Cs).name());
            bench.run(config_name.c_str(), [&]() {
                syclgemm_run_one_fp32<MODEL, Cs>(&queue, q, buf_A, buf_B,
                                                 buf_C);
            });

            double elapsed = bench.results().back().median(
                ankerl::nanobench::Result::Measure::elapsed);
            if (elapsed < best.elapsed) {
                best.elapsed = elapsed;
                best.name = config_name;
            }
        }(),
        ...);
}

void autotune_sycl_fp32(Question q, std::vector<float> &A,
                        std::vector<float> &B, std::vector<float> &C,
                        ankerl::nanobench::Bench &bench,
                        BestConfigResult &best) {
    if (q.M == 32 && q.N == 32 && q.K == 64) {
        autotune_config_list<1>(model1_M32N32K64{}, q, A, B, C, bench, best);
        autotune_config_list<2>(model2_M32N32K64{}, q, A, B, C, bench, best);
    // } else if (q.M == 32 && q.N == 32 && q.K == 128) {
    //     autotune_config_list<1>(model1_M32N32K128{}, q, A, B, C, bench, best);
    //     autotune_config_list<2>(model2_M32N32K128{}, q, A, B, C, bench, best);
    // } else if (q.M == 64 && q.N == 64 && q.K == 64) {
    //     autotune_config_list<1>(model1_M64N64K64{}, q, A, B, C, bench, best);
    //     autotune_config_list<2>(model2_M64N64K64{}, q, A, B, C, bench, best);
    // } else if (q.M == 64 && q.N == 64 && q.K == 128) {
    //     autotune_config_list<1>(model1_M64N64K128{}, q, A, B, C, bench, best);
    //     autotune_config_list<2>(model2_M64N64K128{}, q, A, B, C, bench, best);
    // } else if (q.M == 128 && q.N == 128 && q.K == 64) {
    //     autotune_config_list<1>(model1_M128N128K64{}, q, A, B, C, bench, best);
    //     autotune_config_list<2>(model2_M128N128K64{}, q, A, B, C, bench, best);
    // } else if (q.M == 128 && q.N == 128 && q.K == 128) {
    //     autotune_config_list<1>(model1_M128N128K128{}, q, A, B, C, bench, best);
    //     autotune_config_list<2>(model2_M128N128K128{}, q, A, B, C, bench, best);
    // } else if (q.M == 256 && q.N == 256 && q.K == 64) {
    //     autotune_config_list<3>(model3_M256N256K64{}, q, A, B, C, bench, best);
    // } else if (q.M == 256 && q.N == 256 && q.K == 128) {
    //     autotune_config_list<3>(model3_M256N256K128{}, q, A, B, C, bench, best);
    } else {
        std::cout << "No config list for [M N K] = [" << q.M << " " << q.N
                  << " " << q.K << "]" << std::endl;
    }
}

} // namespace

int main() {
    Question q = {32, 32, 64, 100};

    for (int i = 100; i <= 1500; i += 100) {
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

        std::vector<float> A(sizeA, 0.0f);
        std::vector<float> B(sizeB, 0.0f);
        std::vector<float> C(sizeC, 1.0f);
        random_vector(A, -10, 10);
        random_vector(B, -10, 10);

        float alpha = 1.0f;
        float beta = 0.0f;

        std::ofstream logFile("benchmark_results.log", std::ios::app);

        std::string title = "autotune fp32 [B M N K] = [" +
                            std::to_string(batchCount) + " " +
                            std::to_string(M) + " " + std::to_string(N) + " " +
                            std::to_string(K) + "]";

        ankerl::nanobench::Bench b;
        size_t flops_per_iter = batchCount * 2ull * M * N * K;
        b.title(title)
            .unit("FLOPs")
            .batch(flops_per_iter)
            .warmup(10)
            .epochs(10)
            .relative(true)
            .epochIterations(100)
            .output(&logFile);
        b.performanceCounters(true);

        cublasHandle_t cublasHandle;
        CUBLAS_CALL(cublasCreate(&cublasHandle));

        float *d_A = nullptr;
        float *d_B = nullptr;
        float *d_C = nullptr;
        CUDA_CALL(cudaMalloc(&d_A, sizeof(float) * A.size()));
        CUDA_CALL(cudaMalloc(&d_B, sizeof(float) * B.size()));
        CUDA_CALL(cudaMalloc(&d_C, sizeof(float) * C.size()));
        CUDA_CALL(cudaMemcpy(d_A, A.data(), sizeof(float) * A.size(),
                             cudaMemcpyHostToDevice));
        CUDA_CALL(cudaMemcpy(d_B, B.data(), sizeof(float) * B.size(),
                             cudaMemcpyHostToDevice));
        CUDA_CALL(cudaMemcpy(d_C, C.data(), sizeof(float) * C.size(),
                             cudaMemcpyHostToDevice));

        b.run("cublasGemmStridedBatched_gpu_fp32", [&]() {
            cublas_benchmark::cudagemm_float(
                cublasHandle, CUBLAS_OP_N, CUBLAS_OP_N, M, N, K, &alpha, d_A,
                lda, strideA, d_B, ldb, strideB, &beta, d_C, ldc, strideC,
                batchCount);
            cudaDeviceSynchronize();
        });

        CUDA_CALL(cudaFree(d_A));
        CUDA_CALL(cudaFree(d_B));
        CUDA_CALL(cudaFree(d_C));
        CUBLAS_CALL(cublasDestroy(cublasHandle));

        double cuda_time = b.results().back().median(
            ankerl::nanobench::Result::Measure::elapsed);

        BestConfigResult best;
        autotune_sycl_fp32(q, A, B, C, b, best);

        if (best.name.empty()) {
            std::cout << "No SYCL config found for [B M N K] = [" << batchCount
                      << " " << M << " " << N << " " << K << "]" << std::endl;
            continue;
        }

        double percent_of_cuda = cuda_time / best.elapsed * 100.0;

        std::cout << "Case [B M N K] = [" << batchCount << " " << M << " "
                  << N << " " << K << "]" << std::endl;
        std::cout << "CUDA time: " << cuda_time << " s" << std::endl;
        std::cout << "Best config: " << best.name << std::endl;
        std::cout << "Best config time: " << best.elapsed << " s" << std::endl;
        std::cout << "Performance vs CUDA: " << percent_of_cuda << "%"
                  << std::endl;
    }

    return 0;
}
