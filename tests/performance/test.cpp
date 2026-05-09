#include "performance.hpp"
extern int32_t warmup;
extern int32_t epochs;
extern std::vector<std::vector<int>> configs;

#define SDANDARD 48.74

TEST_CASE("testing performance for fp32") {
    for (auto config : configs) {
        for (int batchCount = 100; batchCount <= 1000; batchCount += 100) {
            // 1 初始化数据
            Question q(config[0], config[1], config[2], batchCount);
            int lda = q.M;
            int ldb = q.K;
            int ldc = q.M;
            int sizeA = (batchCount - 1) * q.stride_A + q.M * q.K;
            int sizeB = (batchCount - 1) * q.stride_B + q.K * q.N;
            int sizeC = (batchCount - 1) * q.stride_C + q.M * q.N;

            std::vector<float> A(sizeA, 0.0f);
            std::vector<float> B(sizeB, 0.0f);
            std::vector<float> C(sizeC, 1.0f);
            random_vector(A, -10, 10);
            random_vector(B, -10, 10);

            float alpha = 1.0;
            float beta = 0.0;

            // 2 创建 benchmark
            std::string subcase = "B M N K :[" + std::to_string(batchCount) +
                                  " " + std::to_string(q.M) + " " +
                                  std::to_string(q.N) + " " + std::to_string(q.K) +
                                  " ]";

            SUBCASE(subcase.c_str()) {
                ankerl::nanobench::Bench b;
                // 创建日志文件流
                std::ofstream logFile("performance.log", std::ios::app);
                size_t flops_per_iter = batchCount * 2ull * q.M * q.N * q.K;
                b.title(subcase)
                    .unit("FLOPs")
                    .batch(flops_per_iter)
                    .warmup(warmup)
                    .epochs(epochs)
                    .relative(true)
                    .epochIterations(200)
                    .output(&logFile); // 将输出重定向到日志文件;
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
                        cublasHandle, CUBLAS_OP_N, CUBLAS_OP_N, q.M, q.N, q.K, &alpha,
                        d_A, lda, q.stride_A, d_B, ldb, q.stride_B, &beta, d_C, ldc,
                        q.stride_C, q.B);
                    cudaDeviceSynchronize();
                });

                CUDA_CALL(cudaFree(d_A));
                CUDA_CALL(cudaFree(d_B));
                CUDA_CALL(cudaFree(d_C));
                CUBLAS_CALL(cublasDestroy(cublasHandle));

                // 4 sycl 侧运行
                // sycl::queue queue{::sycl::gpu_selector_v};
                // Entry *entry = find_entry(q.M, q.N, q.K, q.B);
                // if(entry == nullptr){
                //     printf("not support %d, %d, %d, %d", q.M, q.N, q.K, q.B);
                // } else {
                //     run_entry(&queue, *entry, q, A, B, C, b);
                // }

            }
        }
    }
}
