#include "doctest.h"
#include "test.hpp"
#include "common.hpp"
#include "config_candidate.hpp"
#include "sycl_run.hpp"

/*
1. 输入数据的布局是调用算子者需要考虑的事情
2. 默认 lda、ldb、ldc 为 一行实际元素个数，在测试阶段不考虑一行之间有 padding
的情况
*/

#define MULTI_DATA_SCALE_TEST_FP32
#define GEMMSB_GPU

extern std::vector<GemmConfig> configs;

#ifdef MULTI_DATA_SCALE_TEST_FP32
TEST_CASE("CORRECTNESS_TEST_FP32") {
    std::ofstream("correctness_fp32.log", std::ios::trunc);

    constexpr int begin_index = 0;
    constexpr int case_num = 8;
    for (int i = begin_index; i < begin_index + case_num; i++) {
        // 读取参数
        Question q(configs[i].M, configs[i].N, configs[i].K, configs[i].batch);
        q.transa = configs[i].transa;
        q.transb = configs[i].transb;
        q.alpha = configs[i].alpha;
        q.beta = configs[i].beta;

        printf("测试参数：[M N K B] %d %d %d %d\n", q.M, q.N, q.K, q.B);
        printf("测试参数：[transa transb alpha beta] %d %d %.2f %.2f\n",
               q.transa, q.transb, q.alpha, q.beta);

        // 生成数据
        std::vector<float> A((q.B - 1) * q.stride_A + q.M * q.K, 1.0f);
        std::vector<float> B((q.B - 1) * q.stride_B + q.K * q.N, 1.0f);
        std::vector<float> C((q.B - 1) * q.stride_C + q.M * q.N, 0.0f);
        random_vector(A, 0, 10);
        random_vector(B, 0, 10);
        random_vector(C, 0, 10);

        if (q.M == 32 && q.N == 32 && q.K == 64) {
            // syclgemm_run_correctness_fp32<1, 32>(db_t32_M32N32K64{}, q, A,
            //                                      B, C);
            // syclgemm_run_correctness_fp32<1, 64>(db_t64_M32N32K64{}, q, A,
            //                                      B, C);
            // syclgemm_run_correctness_fp32<1, 128>(db_t128_M32N32K64{}, q, A,
            //                                       B, C);
            // syclgemm_run_correctness_fp32<1, 256>(db_t256_M32N32K64{}, q, A,
            //                                       B, C);
        } else if (q.M == 32 && q.N == 32 && q.K == 128) {
            // syclgemm_run_correctness_fp32<1, 32>(db_t32_M32N32K128{}, q, A, B, C);
            // syclgemm_run_correctness_fp32<1, 64>(db_t64_M32N32K128{}, q, A, B, C);
            // syclgemm_run_correctness_fp32<1, 128>(db_t128_M32N32K128{}, q, A, B, C);
            // syclgemm_run_correctness_fp32<1, 256>(db_t256_M32N32K128{}, q, A, B, C);
        } else if (q.M == 64 && q.N == 64 && q.K == 64) {
            // syclgemm_run_correctness_fp32<1, 32>(db_t32_M64N64K64{}, q, A, B, C);
            // syclgemm_run_correctness_fp32<1, 64>(db_t64_M64N64K64{}, q, A, B, C);
            // syclgemm_run_correctness_fp32<1, 128>(db_t128_M64N64K64{}, q, A, B, C);
            // syclgemm_run_correctness_fp32<1, 256>(db_t256_M64N64K64{}, q, A, B, C);
        } else if (q.M == 64 && q.N == 64 && q.K == 128) {
            syclgemm_run_correctness_fp32<1, 64>(db_t64_M64N64K128{}, q, A, B, C);
            syclgemm_run_correctness_fp32<1, 128>(db_t128_M64N64K128{}, q, A, B, C);
            syclgemm_run_correctness_fp32<1, 256>(db_t256_M64N64K128{}, q, A, B, C);
        } else if (q.M == 128 && q.N == 128 && q.K == 64) {
            // syclgemm_run_correctness_fp32<1>(model1_M128N128K64{}, q, A, B, C);
            // syclgemm_run_correctness_fp32<2>(model2_M128N128K64{}, q, A, B, C);
        } else if (q.M == 128 && q.N == 128 && q.K == 128) {
            // syclgemm_run_correctness_fp32<1>(model1_M128N128K128{}, q, A, B, C);
            // syclgemm_run_correctness_fp32<2>(model2_M128N128K128{}, q, A, B, C);
        } else if (q.M == 256 && q.N == 256 && q.K == 64) {
            // syclgemm_run_correctness_fp32<3>(model3_M256N256K64{}, q, A, B, C);
        } else if (q.M == 256 && q.N == 256 && q.K == 128) {
            // syclgemm_run_correctness_fp32<3>(model3_M256N256K128{}, q, A, B, C);
        } else {
            FAIL("unsupported correctness case");
        }

        printf("该参数下测试完成：M=%d N=%d K=%d \n", q.M, q.N, q.K);
    }
}
#endif
