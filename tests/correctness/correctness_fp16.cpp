#include "doctest.h"
#include "test.hpp"
#include "common.hpp"
#include "config_candidate.hpp"
#include "sycl_run.hpp"

extern std::vector<GemmConfig> configs;

namespace {

Question make_question(const GemmConfig &config) {
    Question q(config.M, config.N, config.K, config.batch);
    q.transa = config.transa;
    q.transb = config.transb;
    q.alpha = config.alpha;
    q.beta = config.beta;
    return q;
}

void print_question(const Question &q) {
    printf("测试参数：[M N K B] %d %d %d %d\n", q.M, q.N, q.K, q.B);
    printf("测试参数：[transa transb alpha beta] %d %d %.2f %.2f\n",
           q.transa, q.transb, q.alpha, q.beta);
}

} // namespace

TEST_CASE("CORRECTNESS_TEST_FP16") {
    std::ofstream("correctness_fp16.log", std::ios::trunc);

    constexpr int begin_index = 0;
    constexpr int case_num = 4;
    for (int i = begin_index; i < begin_index + case_num; i++) {
        Question q = make_question(configs[i]);
        print_question(q);

        std::vector<half> A((q.B - 1) * q.stride_A + q.M * q.K, 1.0f);
        std::vector<half> B((q.B - 1) * q.stride_B + q.K * q.N, 1.0f);
        std::vector<half> C((q.B - 1) * q.stride_C + q.M * q.N, 0.0f);
        random_vector(A, 0, 10);
        random_vector(B, 0, 10);
        random_vector(C, 0, 10);

        if (q.M == 32 && q.N == 32 && q.K == 64) {
            syclgemm_run_correctness_fp16<1, 32>(db_t32_M32N32K64{}, q, A, B,
                                                 C);
            syclgemm_run_correctness_fp16<1, 64>(db_t64_M32N32K64{}, q, A, B,
                                                 C);
            syclgemm_run_correctness_fp16<1, 128>(db_t128_M32N32K64{}, q, A,
                                                  B, C);
            syclgemm_run_correctness_fp16<1, 256>(db_t256_M32N32K64{}, q, A,
                                                  B, C);
        } else if (q.M == 32 && q.N == 32 && q.K == 128) {
            syclgemm_run_correctness_fp16<1, 32>(db_t32_M32N32K128{}, q, A, B,
                                                 C);
            syclgemm_run_correctness_fp16<1, 64>(db_t64_M32N32K128{}, q, A, B,
                                                 C);
            syclgemm_run_correctness_fp16<1, 128>(db_t128_M32N32K128{}, q, A,
                                                  B, C);
            syclgemm_run_correctness_fp16<1, 256>(db_t256_M32N32K128{}, q, A,
                                                  B, C);
        } else if (q.M == 64 && q.N == 64 && q.K == 64) {
            syclgemm_run_correctness_fp16<1, 32>(db_t32_M64N64K64{}, q, A, B,
                                                 C);
            syclgemm_run_correctness_fp16<1, 64>(db_t64_M64N64K64{}, q, A, B,
                                                 C);
            syclgemm_run_correctness_fp16<1, 128>(db_t128_M64N64K64{}, q, A,
                                                  B, C);
            syclgemm_run_correctness_fp16<1, 256>(db_t256_M64N64K64{}, q, A,
                                                  B, C);
        } else if (q.M == 64 && q.N == 64 && q.K == 128) {
            syclgemm_run_correctness_fp16<1, 64>(db_t64_M64N64K128{}, q, A, B,
                                                 C);
            syclgemm_run_correctness_fp16<1, 128>(db_t128_M64N64K128{}, q, A,
                                                  B, C);
            syclgemm_run_correctness_fp16<1, 256>(db_t256_M64N64K128{}, q, A,
                                                  B, C);
        } else {
            FAIL("unsupported fp16 correctness case");
        }

        printf("该参数下测试完成：M=%d N=%d K=%d \n", q.M, q.N, q.K);
    }
}
