#include "common.hpp"
#include "config_candidate.hpp"
#include "cuda_run.hpp"
#include "sycl_run.hpp"

#define ANKERL_NANOBENCH_IMPLEMENT
#include "nanobench.h"

#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <string>
#include <vector>

// Define exactly one shape to compile/run for FP16 autotune.
// #define AUTOTUNE_FP16_M32N32K64
// #define AUTOTUNE_FP16_M32N32K128
// #define AUTOTUNE_FP16_M64N64K64
#define AUTOTUNE_FP16_M64N64K128

#ifdef AUTOTUNE_FP16_M32N32K64
#define AUTOTUNE_FP16_M32N32K64_ENABLED 1
#else
#define AUTOTUNE_FP16_M32N32K64_ENABLED 0
#endif

#ifdef AUTOTUNE_FP16_M32N32K128
#define AUTOTUNE_FP16_M32N32K128_ENABLED 1
#else
#define AUTOTUNE_FP16_M32N32K128_ENABLED 0
#endif

#ifdef AUTOTUNE_FP16_M64N64K64
#define AUTOTUNE_FP16_M64N64K64_ENABLED 1
#else
#define AUTOTUNE_FP16_M64N64K64_ENABLED 0
#endif

#ifdef AUTOTUNE_FP16_M64N64K128
#define AUTOTUNE_FP16_M64N64K128_ENABLED 1
#else
#define AUTOTUNE_FP16_M64N64K128_ENABLED 0
#endif

#define AUTOTUNE_FP16_ENABLED_SHAPE_COUNT                                      \
    (AUTOTUNE_FP16_M32N32K64_ENABLED +                                        \
     AUTOTUNE_FP16_M32N32K128_ENABLED +                                       \
     AUTOTUNE_FP16_M64N64K64_ENABLED +                                        \
     AUTOTUNE_FP16_M64N64K128_ENABLED)

#if AUTOTUNE_FP16_ENABLED_SHAPE_COUNT != 1
#error "Define exactly one AUTOTUNE_FP16_MxNxK macro in autotune_fp16.cpp"
#endif

namespace {

struct BestConfigResult {
    std::string name;
    std::string run_name;
    int model = 0;
    int thread_num = 0;
    double elapsed = std::numeric_limits<double>::max();
    double percent_of_cuda = 0.0;
};

using ConfigPercentages = std::map<std::string, std::vector<double>>;

template <int MODEL, int THREAD_NUM>
std::string run_name() {
    if constexpr (MODEL == 1) {
        return "db_t" + std::to_string(THREAD_NUM);
    } else {
        return "fp16_model" + std::to_string(MODEL) + "_t" +
               std::to_string(THREAD_NUM);
    }
}

template <int MODEL, int THREAD_NUM, typename... Cs>
void autotune_config_list(ConfigList<Cs...>, Question q, std::vector<half> &A,
                          std::vector<half> &B, std::vector<half> &C,
                          ankerl::nanobench::Bench &bench,
                          double cuda_time, BestConfigResult &best,
                          ConfigPercentages &config_percentages) {
    ::sycl::queue queue{::sycl::gpu_selector_v};
    sycl::buffer<sycl::half> buf_A = memcpy_h2d<sycl::half>(
        queue, reinterpret_cast<sycl::half *>(A.data()), A.size(), 0);
    sycl::buffer<sycl::half> buf_B = memcpy_h2d<sycl::half>(
        queue, reinterpret_cast<sycl::half *>(B.data()), B.size(), 0);

    (
        [&]() {
            auto buf_C = memcpy_h2d<sycl::half>(
                queue, reinterpret_cast<sycl::half *>(C.data()), C.size(), 0);
            std::string config_name = demangle(typeid(Cs).name());
            bench.run(config_name.c_str(), [&]() {
                syclgemm_run_one_fp16<MODEL, THREAD_NUM, Cs>(
                    &queue, q, buf_A, buf_B, buf_C);
            });

            double elapsed = bench.results().back().median(
                ankerl::nanobench::Result::Measure::elapsed);
            double percent_of_cuda = cuda_time / elapsed * 100.0;
            std::string current_run_name = run_name<MODEL, THREAD_NUM>();
            std::string result_name = current_run_name + " " + config_name;
            config_percentages[result_name].push_back(percent_of_cuda);

            if (elapsed < best.elapsed) {
                best.elapsed = elapsed;
                best.name = config_name;
                best.run_name = current_run_name;
                best.model = MODEL;
                best.thread_num = THREAD_NUM;
                best.percent_of_cuda = percent_of_cuda;
            }
        }(),
        ...);
}

void autotune_sycl_fp16(Question q, std::vector<half> &A,
                        std::vector<half> &B, std::vector<half> &C,
                        ankerl::nanobench::Bench &bench,
                        double cuda_time, BestConfigResult &best,
                        ConfigPercentages &config_percentages) {
    bool found = false;

#ifdef AUTOTUNE_FP16_M32N32K64
    if (q.M == 32 && q.N == 32 && q.K == 64) {
        found = true;
        autotune_config_list<1, 32>(db_t32_M32N32K64{}, q, A, B, C,
                                    bench, cuda_time, best,
                                    config_percentages);
        autotune_config_list<1, 64>(db_t64_M32N32K64{}, q, A, B, C,
                                    bench, cuda_time, best,
                                    config_percentages);
        autotune_config_list<1, 128>(db_t128_M32N32K64{}, q, A, B, C,
                                     bench, cuda_time, best,
                                     config_percentages);
        autotune_config_list<1, 256>(db_t256_M32N32K64{}, q, A, B, C,
                                     bench, cuda_time, best,
                                     config_percentages);
    }
#endif

#ifdef AUTOTUNE_FP16_M32N32K128
    if (q.M == 32 && q.N == 32 && q.K == 128) {
        found = true;
        autotune_config_list<1, 32>(db_t32_M32N32K128{}, q, A, B, C,
                                    bench, cuda_time, best,
                                    config_percentages);
        autotune_config_list<1, 64>(db_t64_M32N32K128{}, q, A, B, C,
                                    bench, cuda_time, best,
                                    config_percentages);
        autotune_config_list<1, 128>(db_t128_M32N32K128{}, q, A, B, C,
                                     bench, cuda_time, best,
                                     config_percentages);
        autotune_config_list<1, 256>(db_t256_M32N32K128{}, q, A, B, C,
                                     bench, cuda_time, best,
                                     config_percentages);
    }
#endif

#ifdef AUTOTUNE_FP16_M64N64K64
    if (q.M == 64 && q.N == 64 && q.K == 64) {
        found = true;
        autotune_config_list<1, 32>(db_t32_M64N64K64{}, q, A, B, C,
                                    bench, cuda_time, best,
                                    config_percentages);
        autotune_config_list<1, 64>(db_t64_M64N64K64{}, q, A, B, C,
                                    bench, cuda_time, best,
                                    config_percentages);
        autotune_config_list<1, 128>(db_t128_M64N64K64{}, q, A, B, C,
                                     bench, cuda_time, best,
                                     config_percentages);
        autotune_config_list<1, 256>(db_t256_M64N64K64{}, q, A, B, C,
                                     bench, cuda_time, best,
                                     config_percentages);
    }
#endif

#ifdef AUTOTUNE_FP16_M64N64K128
    if (q.M == 64 && q.N == 64 && q.K == 128) {
        found = true;
        autotune_config_list<1, 64>(db_t64_M64N64K128{}, q, A, B, C,
                                    bench, cuda_time, best,
                                    config_percentages);
        autotune_config_list<1, 128>(db_t128_M64N64K128{}, q, A, B, C,
                                     bench, cuda_time, best,
                                     config_percentages);
        autotune_config_list<1, 256>(db_t256_M64N64K128{}, q, A, B, C,
                                     bench, cuda_time, best,
                                     config_percentages);
    }
#endif

    if (!found) {
        std::cout << "No fp16 config list for [M N K] = [" << q.M << " "
                  << q.N << " " << q.K << "]" << std::endl;
    }
}

} // namespace

int main() {
#ifdef AUTOTUNE_FP16_M32N32K64
    Question q = {32, 32, 64, 100};
#elif defined(AUTOTUNE_FP16_M32N32K128)
    Question q = {32, 32, 128, 100};
#elif defined(AUTOTUNE_FP16_M64N64K64)
    Question q = {64, 64, 64, 100};
#elif defined(AUTOTUNE_FP16_M64N64K128)
    Question q = {64, 64, 128, 100};
#endif
    ConfigPercentages config_percentages;

    for (int i = 1000; i <= 1500; i += 100) {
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

        q.stride_A = strideA;
        q.stride_B = strideB;
        q.stride_C = strideC;
        q.alpha = 1.0f;
        q.beta = 0.0f;
        q.transa = 0;
        q.transb = 0;

        int sizeA = (batchCount - 1) * strideA + M * K;
        int sizeB = (batchCount - 1) * strideB + K * N;
        int sizeC = (batchCount - 1) * strideC + M * N;

        std::vector<half> A(sizeA, 0.0f);
        std::vector<half> B(sizeB, 0.0f);
        std::vector<half> C(sizeC, 1.0f);
        random_vector(A, -10, 10);
        random_vector(B, -10, 10);

        half alpha = static_cast<half>(q.alpha);
        half beta = static_cast<half>(q.beta);

        std::string title = "autotune fp16 [B M N K] = [" +
                            std::to_string(batchCount) + " " +
                            std::to_string(M) + " " + std::to_string(N) +
                            " " + std::to_string(K) + "]";

        ankerl::nanobench::Bench b;
        size_t flops_per_iter = batchCount * 2ull * M * N * K;
        b.title(title)
            .unit("FLOPs")
            .batch(flops_per_iter)
            .warmup(3)
            .epochs(3)
            .relative(true)
            .epochIterations(20)
            .output(nullptr);
        b.performanceCounters(true);

        cublasHandle_t cublasHandle;
        CUBLAS_CALL(cublasCreate(&cublasHandle));

        half *d_A = nullptr;
        half *d_B = nullptr;
        half *d_C = nullptr;
        CUDA_CALL(cudaMalloc(&d_A, sizeof(half) * A.size()));
        CUDA_CALL(cudaMalloc(&d_B, sizeof(half) * B.size()));
        CUDA_CALL(cudaMalloc(&d_C, sizeof(half) * C.size()));
        CUDA_CALL(cudaMemcpy(d_A, A.data(), sizeof(half) * A.size(),
                             cudaMemcpyHostToDevice));
        CUDA_CALL(cudaMemcpy(d_B, B.data(), sizeof(half) * B.size(),
                             cudaMemcpyHostToDevice));
        CUDA_CALL(cudaMemcpy(d_C, C.data(), sizeof(half) * C.size(),
                             cudaMemcpyHostToDevice));

        b.run("cublasGemmStridedBatched_gpu_fp16", [&]() {
            cublas_benchmark::cudagemm_half(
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
        autotune_sycl_fp16(q, A, B, C, b, cuda_time, best,
                           config_percentages);

        if (best.name.empty()) {
            std::cout << "No SYCL fp16 config found for [B M N K] = ["
                      << batchCount << " " << M << " " << N << " " << K
                      << "]" << std::endl;
            continue;
        }

        std::cout << std::fixed << std::setprecision(2)
                  << "[B M N K] = [" << batchCount << " " << M << " " << N
                  << " " << K << "] best: " << best.run_name << " "
                  << best.name << " | " << best.percent_of_cuda << "%"
                  << std::endl;
    }

    std::ofstream logFile("benchmark_results_fp16.log");
    logFile << std::fixed << std::setprecision(2);
    for (const auto &[config_name, percentages] : config_percentages) {
        logFile << config_name;
        for (double percentage : percentages) {
            logFile << " " << percentage << "%";
        }
        logFile << '\n';
    }

    return 0;
}
