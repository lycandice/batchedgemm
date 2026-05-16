#include "performance.hpp"

#include <chrono>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <map>
#include <set>
#include <sstream>
#include <tuple>

extern int32_t warmup;
extern int32_t epochs;
extern std::vector<std::vector<int>> configs;

#define SDANDARD 48.74

namespace {

std::string current_timestamp() {
    auto now = std::chrono::system_clock::now();
    std::time_t now_time = std::chrono::system_clock::to_time_t(now);
    std::tm local_time{};
    localtime_r(&now_time, &local_time);

    std::ostringstream oss;
    oss << std::put_time(&local_time, "%Y-%m-%d %H:%M:%S");
    return oss.str();
}

std::string case_label(int M, int N, int K) {
    std::ostringstream oss;
    oss << "[" << M << " " << N << " " << K << "]";
    return oss.str();
}

void write_performance_log(const std::vector<BestConfigRunResult> &results) {
    std::ofstream logFile("performance_fp32.log", std::ios::app);
    REQUIRE(logFile.is_open());

    std::set<int> batch_values;
    std::map<std::tuple<int, int, int>, std::string> best_configs;
    std::map<std::tuple<int, int, int>, std::map<int, BestConfigRunResult>>
        table;

    for (const auto &result : results) {
        auto key = std::make_tuple(result.M, result.N, result.K);
        batch_values.insert(result.batch);
        table[key][result.batch] = result;
        best_configs[key] = result.best_config;
    }

    logFile << "\n============================================================\n";
    logFile << "Performance test run\n";
    logFile << "time: " << current_timestamp() << "\n";
    logFile << "warmup: " << warmup << "\n";
    logFile << "epochs: " << epochs << "\n";
    logFile << "best configs:\n";
    for (const auto &[key, best_config] : best_configs) {
        auto [M, N, K] = key;
        logFile << "  [M N K] = " << case_label(M, N, K) << " -> "
                << best_config << "\n";
    }

    logFile << "\nperformance ratio (% of CUDA, cuda_time / sycl_time * 100)\n";
    logFile << std::left << std::setw(18) << "[M N K] \\ batch";
    for (int batch : batch_values) {
        logFile << std::right << std::setw(12) << batch;
    }
    logFile << "\n";

    logFile << std::string(18 + batch_values.size() * 12, '-') << "\n";
    logFile << std::fixed << std::setprecision(2);
    for (const auto &[key, by_batch] : table) {
        auto [M, N, K] = key;
        logFile << std::left << std::setw(18) << case_label(M, N, K);
        for (int batch : batch_values) {
            auto it = by_batch.find(batch);
            if (it == by_batch.end() || !it->second.found) {
                logFile << std::right << std::setw(12) << "N/A";
            }
            else {
                std::ostringstream cell;
                cell << std::fixed << std::setprecision(2)
                     << it->second.percent_of_cuda << "%";
                logFile << std::right << std::setw(12) << cell.str();
            }
        }
        logFile << "\n";
    }
    logFile << "============================================================\n";
}

} // namespace

TEST_CASE("testing performance for fp32") {
    std::vector<BestConfigRunResult> results;

    for (auto config : configs) {
        for (int batchCount = 1000; batchCount <= 1500; batchCount += 100) {
            // 1 初始化数据
            Question q(config[0], config[1], config[2], batchCount);
            int lda = q.M;
            int ldb = q.K;
            int ldc = q.M;
            int sizeA = (batchCount - 1) * q.stride_A + q.M * q.K;
            int sizeB = (batchCount - 1) * q.stride_B + q.K * q.N;
            int sizeC = (batchCount - 1) * q.stride_C + q.M * q.N;

            // 2 创建 benchmark
            std::string subcase = "B M N K :[" + std::to_string(batchCount) +
                                  " " + std::to_string(q.M) + " " +
                                  std::to_string(q.N) + " " + std::to_string(q.K) +
                                  " ]";

            std::vector<float> A(sizeA, 0.0f);
            std::vector<float> B(sizeB, 0.0f);
            std::vector<float> C(sizeC, 1.0f);
            random_vector(A, -10, 10);
            random_vector(B, -10, 10);

            float alpha = 1.0;
            float beta = 0.0;

            ankerl::nanobench::Bench b;
            size_t flops_per_iter = batchCount * 2ull * q.M * q.N * q.K;
            b.title(subcase)
                .unit("FLOPs")
                .batch(flops_per_iter)
                .warmup(warmup)
                .epochs(epochs)
                .relative(true)
                .epochIterations(100)
                .output(nullptr);
            b.performanceCounters(true);

            // 3 cuda 侧运行
            cublasHandle_t cublasHandle;
            CUBLAS_CALL(cublasCreate(&cublasHandle));

            // 分配 device 内存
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

            b.run("cuda_gemm_fp32", [&]() {
                cublas_benchmark::cudagemm_float(
                    cublasHandle, CUBLAS_OP_N, CUBLAS_OP_N, q.M, q.N, q.K,
                    &alpha, d_A, lda, q.stride_A, d_B, ldb, q.stride_B, &beta,
                    d_C, ldc, q.stride_C, q.B);
                cudaDeviceSynchronize();
            });

            CUDA_CALL(cudaFree(d_A));
            CUDA_CALL(cudaFree(d_B));
            CUDA_CALL(cudaFree(d_C));
            CUBLAS_CALL(cublasDestroy(cublasHandle));

            double cuda_time = b.results().back().median(
                ankerl::nanobench::Result::Measure::elapsed);

            // 4 sycl 侧运行：每个 case 只跑一个 bestconfig
            BestConfigRunResult result =
                run_best_config(q, A, B, C, b, cuda_time);
            if (!result.found) {
                WARN("no bestconfig for this performance case");
            }
            results.push_back(result);
        }
    }

    write_performance_log(results);
}
