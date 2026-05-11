#pragma once
#include "common.hpp"

#define ANKERL_NANOBENCH_IMPLEMENT
#include "cublasGemmStridedBatched_fp32.hpp"
#include "nanobench.h"
#include "cuda_run.hpp"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <stdexcept>
#define MODEL3

// template<typename C>
// void syclgemm_run_one(sycl::queue* queue, Question q, void* alpha, void* beta,
//     sycl::buffer<sycl::half> &buf_A, sycl::buffer<sycl::half> &buf_B, sycl::buffer<sycl::half> &buf_C)
// {
//     int m = q.M;
//     int n = q.N;
//     int k = q.K;
//     long long strideA = q.stride_A;
//     long long strideB = q.stride_B;
//     long long strideC = q.stride_C;
//     int batchCount = q.B;
//     int lda = m;
//     int ldb = k;
//     int ldc = m;
// #if defined(MODEL1)
//     cublasGemmStridedBatched_fp16_model1<C>(
//         queue, m, n, k, alpha, &buf_A, lda, strideA,
//         &buf_B, ldb, strideB, beta,
//         &buf_C, ldc, strideC, batchCount
//     );
// #elif defined(MODEL2)
//     cublasGemmStridedBatched_fp16_model2<C>(
//         queue, blasOperation_t::CUBLAS_OP_N, blasOperation_t::CUBLAS_OP_N,
//         m, n, k, alpha, &buf_A, lda, strideA,
//         &buf_B, ldb, strideB, beta,
//         &buf_C, ldc, strideC, batchCount
//     );
// #elif defined(MODEL3)
//     cublasGemmStridedBatched_fp16_model3<C>(
//         queue, blasOperation_t::CUBLAS_OP_N, blasOperation_t::CUBLAS_OP_N,
//         m, n, k, alpha, &buf_A, lda, strideA,
//         &buf_B, ldb, strideB, beta,
//         &buf_C, ldc, strideC, batchCount
//     );
// #endif
//     queue->wait();
// }


template<typename... Cs>
void syclgemm_run_all(ConfigList<Cs...>, Question q,
    std::vector<half> A, std::vector<half> B, std::vector<half> C,
    ankerl::nanobench::Bench b){
    half alpha = 1.0;
    half beta = 0.0;
    ::sycl::queue queue{::sycl::gpu_selector_v};
    sycl::buffer<sycl::half> buf_A = memcpy_h2d<sycl::half>(queue, reinterpret_cast<::sycl::half*>(A.data()), A.size(), 0);
    sycl::buffer<sycl::half> buf_B = memcpy_h2d<sycl::half>(queue, reinterpret_cast<::sycl::half*>(B.data()), B.size(), 0);
    sycl::buffer<sycl::half> buf_C = memcpy_h2d<sycl::half>(queue, reinterpret_cast<::sycl::half*>(C.data()), C.size(), 0);
    (b.run(typeid(Cs).name(), [&](){
        // syclgemm_run_one<Cs>(&queue, q, &alpha, &beta, buf_A, buf_B, buf_C);
    }), ...);
}

template <int MODEL, typename C>
void syclgemm_run_one_fp32(sycl::queue *queue, Question q,
                           sycl::buffer<float> &buf_A,
                           sycl::buffer<float> &buf_B,
                           sycl::buffer<float> &buf_C) {
    int m = q.M;
    int n = q.N;
    int k = q.K;
    float alpha = q.alpha;
    float beta = q.beta;
    auto transa = static_cast<blasOperation_t>(q.transa);
    auto transb = static_cast<blasOperation_t>(q.transb);
    long long strideA = q.stride_A;
    long long strideB = q.stride_B;
    long long strideC = q.stride_C;
    int batchCount = q.B;
    int lda = m;
    int ldb = k;
    int ldc = m;

    if constexpr (MODEL == 1) {
        cublasGemmStridedBatched_fp32_model1<C>(
            queue, m, n, k, transa, transb, &alpha, &buf_A, lda, strideA,
            &buf_B, ldb, strideB, &beta, &buf_C, ldc, strideC, batchCount);
    } else if constexpr (MODEL == 2) {
        cublasGemmStridedBatched_fp32_model2<C>(
            queue, m, n, k, transa, transb, &alpha, &buf_A, lda, strideA,
            &buf_B, ldb, strideB, &beta, &buf_C, ldc, strideC, batchCount);
    } else if constexpr (MODEL == 3) {
        cublasGemmStridedBatched_fp32_model3<C>(
            queue, transa, transb, m, n, k, &alpha, &buf_A, lda, strideA,
            &buf_B, ldb, strideB, &beta, &buf_C, ldc, strideC, batchCount);
    } else if constexpr (MODEL == 4) {
        cublasGemmStridedBatched_fp32_db_t128<C>(
            queue, m, n, k, transa, transb, &alpha, &buf_A, lda, strideA,
            &buf_B, ldb, strideB, &beta, &buf_C, ldc, strideC, batchCount);
    }
    queue->wait();
}

inline const char *model_name(int model) {
    switch (model) {
    case 1:
        return "model1";
    case 2:
        return "model2";
    case 3:
        return "model3";
    case 4:
        return "db_t128";
    default:
        return "unknown_model";
    }
}

inline void write_correctness_log(const std::string &config_name,
                                  const char *model,
                                  const std::vector<float> &cuda_data,
                                  const std::vector<float> &sycl_data) {
    std::ofstream fout("correctness.log", std::ios::app);
    if (!fout) {
        throw std::runtime_error("cannot open correctness.log");
    }

    const size_t print_num =
        std::min<size_t>(8, std::min(cuda_data.size(), sycl_data.size()));

    float max_abs_diff = 0.0f;
    float max_rel_diff = 0.0f;
    for (size_t i = 0; i < cuda_data.size() && i < sycl_data.size(); ++i) {
        float abs_diff = std::abs(sycl_data[i] - cuda_data[i]);
        float rel_diff = abs_diff / std::max(std::abs(cuda_data[i]), 1.0f);
        max_abs_diff = std::max(max_abs_diff, abs_diff);
        max_rel_diff = std::max(max_rel_diff, rel_diff);
    }

    fout << std::setprecision(9);
    fout << "config: " << config_name << ", model: " << model << '\n';
    fout << "cuda:";
    for (size_t i = 0; i < print_num; ++i) {
        fout << ' ' << cuda_data[i];
    }
    fout << '\n';

    fout << "sycl:";
    for (size_t i = 0; i < print_num; ++i) {
        fout << ' ' << sycl_data[i];
    }
    fout << '\n';

    fout << "diff:";
    for (size_t i = 0; i < print_num; ++i) {
        fout << ' ' << sycl_data[i] - cuda_data[i];
    }
    fout << '\n';

    fout << "max_abs_diff: " << max_abs_diff
         << ", max_rel_diff: " << max_rel_diff << "\n\n";
}

template <int MODEL, typename... Cs>
void syclgemm_run_correctness_fp32(ConfigList<Cs...>, Question q,
                                   std::vector<float> A, std::vector<float> B,
                                   std::vector<float> C) {
    // 将数据转移到 DEVICE
    ::sycl::queue queue{::sycl::gpu_selector_v};
    sycl::buffer<float> buf_A = memcpy_h2d<float>(
        queue, reinterpret_cast<float *>(A.data()), A.size(), 0);
    sycl::buffer<float> buf_B = memcpy_h2d<float>(
        queue, reinterpret_cast<float *>(B.data()), B.size(), 0);
    // sycl::buffer<float> buf_C = memcpy_h2d<float>(
    //     queue, reinterpret_cast<float *>(C.data()), C.size(), 0);

    // 准备好 cuda 端的数据
    std::vector<float> expected_C(C); // 复制整个 C
    cublasHandle_t cublasHandle;
    CUBLAS_CALL(cublasCreate(&cublasHandle));
    // 分配 device 内存
    float *d_A = nullptr;
    float *d_B = nullptr;
    float *d_C = nullptr;
    CUDA_CALL(cudaMalloc(&d_A, sizeof(float) * A.size()));
    CUDA_CALL(cudaMalloc(&d_B, sizeof(float) * B.size()));
    CUDA_CALL(cudaMalloc(&d_C, sizeof(float) * expected_C.size()));
    CUDA_CALL(cudaMemcpy(d_A, A.data(), sizeof(float) * A.size(),
                         cudaMemcpyHostToDevice));
    CUDA_CALL(cudaMemcpy(d_B, B.data(), sizeof(float) * B.size(),
                         cudaMemcpyHostToDevice));
    CUDA_CALL(cudaMemcpy(d_C, expected_C.data(),
                         sizeof(float) * expected_C.size(),
                         cudaMemcpyHostToDevice));
    float alpha = q.alpha;
    float beta = q.beta;
    int lda = q.M;
    int ldb = q.K;
    int ldc = q.M;
    cublasOperation_t transa_ = q.transa ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t transb_ = q.transb ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublas_benchmark::cudagemm_float(
        cublasHandle, transa_, transb_, q.M, q.N, q.K, &alpha, d_A, lda,
        q.stride_A, d_B, ldb, q.stride_B, &beta, d_C, ldc, q.stride_C, q.B);
    cudaDeviceSynchronize();
    // 拷回结果
    CUDA_CALL(cudaMemcpy(expected_C.data(), d_C, sizeof(float) * C.size(),
                         cudaMemcpyDeviceToHost));
    // 资源释放
    CUDA_CALL(cudaFree(d_A));
    CUDA_CALL(cudaFree(d_B));
    CUDA_CALL(cudaFree(d_C));
    (cublasDestroy(cublasHandle));

    bool ok_all = ([&]() -> bool {
        auto buf_C = memcpy_h2d<float>(queue, C.data(), C.size(), 0);

        syclgemm_run_one_fp32<MODEL, Cs>(&queue, q, buf_A, buf_B, buf_C);

        std::vector<float> actual_C(C.size());
        memcpy_d2h(queue, buf_C, actual_C.data(), actual_C.size(), 0);

        std::string config_name = demangle(typeid(Cs).name());
        write_correctness_log(config_name, model_name(MODEL), expected_C,
                              actual_C);

        bool ok = check_correctness(actual_C, expected_C);

        std::cout << config_name << " : " << (ok ? "PASS" : "FAIL")
                  << std::endl;

        return ok;
    }() && ...);

    if (!ok_all) {
        throw std::runtime_error("fp32 correctness check failed");
    }
}

template <int MODEL, typename... Cs>
void syclgemm_run_benchmark_fp32(ConfigList<Cs...>, Question q,
                                 std::vector<float> &A,
                                 std::vector<float> &B,
                                 std::vector<float> &C,
                                 ankerl::nanobench::Bench &b) {
    ::sycl::queue queue{::sycl::gpu_selector_v};
    sycl::buffer<float> buf_A = memcpy_h2d<float>(
        queue, reinterpret_cast<float *>(A.data()), A.size(), 0);
    sycl::buffer<float> buf_B = memcpy_h2d<float>(
        queue, reinterpret_cast<float *>(B.data()), B.size(), 0);

    (
        [&]() {
            auto buf_C = memcpy_h2d<float>(queue, C.data(), C.size(), 0);
            std::string name = demangle(typeid(Cs).name());
            b.run(name.c_str(), [&]() {
                syclgemm_run_one_fp32<MODEL, Cs>(&queue, q, buf_A, buf_B,
                                                 buf_C);
            });
        }(),
        ...);
}
