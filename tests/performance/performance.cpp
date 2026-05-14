#include "performance.hpp"
#include "sycl_run.hpp"

namespace {

template <int MODEL, int THREAD_NUM, typename ConfigT>
void run_one_best_config(const Question &q, std::vector<float> &A,
                         std::vector<float> &B, std::vector<float> &C,
                         ankerl::nanobench::Bench &bench,
                         const char *run_name) {
    ::sycl::queue queue{::sycl::gpu_selector_v};
    sycl::buffer<float> buf_A = memcpy_h2d<float>(
        queue, reinterpret_cast<float *>(A.data()), A.size(), 0);
    sycl::buffer<float> buf_B = memcpy_h2d<float>(
        queue, reinterpret_cast<float *>(B.data()), B.size(), 0);
    auto buf_C = memcpy_h2d<float>(queue, C.data(), C.size(), 0);

    bench.run(run_name, [&]() {
        syclgemm_run_one_fp32<MODEL, THREAD_NUM, ConfigT>(&queue, q, buf_A,
                                                          buf_B, buf_C);
    });
}

template <int MODEL, int THREAD_NUM, typename ConfigT>
BestConfigRunResult run_and_record_best_config(const Question &q,
                                               std::vector<float> &A,
                                               std::vector<float> &B,
                                               std::vector<float> &C,
                                               ankerl::nanobench::Bench &bench,
                                               double cuda_time,
                                               const char *run_name,
                                               const char *config_value) {
    run_one_best_config<MODEL, THREAD_NUM, ConfigT>(q, A, B, C, bench,
                                                   run_name);

    double sycl_time = bench.results().back().median(
        ankerl::nanobench::Result::Measure::elapsed);
    BestConfigRunResult result;
    result.batch = q.B;
    result.M = q.M;
    result.N = q.N;
    result.K = q.K;
    result.found = true;
    result.best_config = std::string(run_name) + " " + config_value;
    result.percent_of_cuda = cuda_time / sycl_time * 100.0;
    return result;
}

using BestConfig_M32N32K64 =
    Config<32, 32, 16, 0, 0, 0, 4, 4, 4, 4, 4>;
    // [B M N K] = [1000 32 32 64] best: db_t128 Config<32, 32, 8, 0, 0, 0, 4, 2, 2, 4, 2> | 276.81%
    // [B M N K] = [1100 32 32 64] best: db_t64 Config<32, 32, 8, 0, 0, 0, 4, 4, 4, 4, 4> | 293.66%
    // [B M N K] = [1200 32 32 64] best: db_t32 Config<32, 32, 16, 0, 0, 0, 4, 4, 4, 4, 4> | 291.30%
    // [B M N K] = [1300 32 32 64] best: db_t64 Config<32, 32, 16, 0, 0, 0, 4, 4, 4, 4, 4> | 355.49%
    // [B M N K] = [1400 32 32 64] best: db_t64 Config<32, 32, 32, 0, 0, 0, 4, 4, 4, 4, 4> | 318.75%
    // [B M N K] = [1500 32 32 64] best: db_t128 Config<32, 32, 16, 0, 0, 0, 4, 4, 4, 4, 2> | 313.04%
using BestConfig_M32N32K128 =
    Config<32, 32, 16, 0, 0, 0, 4, 4, 4, 4, 4>;
    // [B M N K] = [1000 32 32 128] best: db_t64 Config<32, 32, 32, 0, 0, 0, 4, 4, 4, 4, 4> | 329.00%
    // [B M N K] = [1100 32 32 128] best: db_t32 Config<32, 32, 16, 0, 0, 0, 4, 4, 4, 4, 4> | 331.58%
    // [B M N K] = [1200 32 32 128] best: db_t32 Config<32, 32, 16, 0, 0, 0, 4, 4, 4, 4, 4> | 323.50%
    // [B M N K] = [1300 32 32 128] best: db_t64 Config<32, 32, 16, 0, 0, 0, 4, 4, 4, 4, 4> | 334.08%
    // [B M N K] = [1400 32 32 128] best: db_t64 Config<32, 32, 16, 0, 0, 0, 4, 4, 4, 4, 4> | 344.10%
    // [B M N K] = [1500 32 32 128] best: db_t64 Config<32, 32, 16, 0, 0, 0, 4, 4, 4, 4, 4> | 356.10%
using BestConfig_M64N64K64 =
    Config<64, 64, 16, 0, 0, 0, 4, 4, 4, 4, 4>;
    // [B M N K] = [1000 64 64 64] best: db_t128 Config<64, 64, 16, 0, 0, 0, 4, 4, 4, 4, 4> | 182.80%
    // [B M N K] = [1100 64 64 64] best: db_t256 Config<64, 64, 16, 0, 0, 0, 4, 4, 4, 4, 4> | 151.41%
    // [B M N K] = [1200 64 64 64] best: db_t256 Config<64, 64, 16, 0, 0, 0, 4, 4, 4, 4, 4> | 158.14%
    // [B M N K] = [1300 64 64 64] best: db_t128 Config<64, 64, 16, 0, 0, 0, 4, 4, 4, 4, 4> | 164.18%
    // [B M N K] = [1400 64 64 64] best: db_t256 Config<64, 64, 16, 0, 0, 0, 4, 4, 4, 4, 4> | 171.39%
    // [B M N K] = [1500 64 64 64] best: db_t128 Config<64, 64, 8, 0, 0, 0, 4, 4, 4, 4, 4> | 178.08%
using BestConfig_M64N64K128 =
    Config<64, 64, 16, 0, 0, 0, 8, 4, 4, 4, 4>;
    // [B M N K] = [1000 64 64 128] best: db_t64 Config<64, 64, 16, 0, 0, 0, 8, 4, 4, 4, 4> | 178.81%
    // [B M N K] = [1100 64 64 128] best: db_t128 Config<64, 64, 16, 0, 0, 0, 4, 4, 4, 4, 4> | 180.06%
    // [B M N K] = [1200 64 64 128] best: db_t128 Config<64, 64, 16, 0, 0, 0, 4, 4, 4, 4, 4> | 213.28%
    // [B M N K] = [1300 64 64 128] best: db_t128 Config<64, 64, 16, 0, 0, 0, 4, 4, 4, 4, 4> | 181.20%
    // [B M N K] = [1400 64 64 128] best: db_t128 Config<64, 64, 16, 0, 0, 0, 4, 4, 4, 4, 4> | 170.11%
    // [B M N K] = [1500 64 64 128] best: db_t128 Config<64, 64, 16, 0, 0, 0, 4, 4, 4, 4, 4> | 183.04%
using BestConfig_M128N128K64 =
    Config<128, 128, 64, 0, 0, 0, 8, 4, 4, 4, 4>;
using BestConfig_M128N128K128 =
    Config<64, 64, 128, 0, 0, 0, 4, 4, 4, 4, 4>;

} // namespace

BestConfigRunResult run_best_config(const Question &q, std::vector<float> &A,
                                    std::vector<float> &B,
                                    std::vector<float> &C,
                                    ankerl::nanobench::Bench &bench,
                                    double cuda_time) {
    if (q.M == 32 && q.N == 32 && q.K == 64) {
        // 将 thread num 改为 64 / 128
        return run_and_record_best_config<1, 32, BestConfig_M32N32K64>(
            q, A, B, C, bench, cuda_time, "db_t32 BestConfig_M32N32K64",
            "Config<32, 32, 16, 0, 0, 0, 4, 4, 4, 4, 4>");
    }
    else if (q.M == 32 && q.N == 32 && q.K == 128) {
        return run_and_record_best_config<1, 64, BestConfig_M32N32K128>(
            q, A, B, C, bench, cuda_time, "db_t64 BestConfig_M32N32K128",
            "Config<32, 32, 16, 0, 0, 0, 4, 4, 4, 4, 4>");
    }
    else if (q.M == 64 && q.N == 64 && q.K == 64) {
        return run_and_record_best_config<1, 128, BestConfig_M64N64K64>(
            q, A, B, C, bench, cuda_time, "db_t128 BestConfig_M64N64K64",
            "Config<64, 64, 16, 0, 0, 0, 4, 4, 4, 4, 4>");
    }
    else if (q.M == 64 && q.N == 64 && q.K == 128) {
        return run_and_record_best_config<1, 128, BestConfig_M64N64K128>(
            q, A, B, C, bench, cuda_time, "db_t128 BestConfig_M64N64K128",
            "Config<64, 64, 16, 0, 0, 0, 8, 4, 4, 4, 4>");
    }
    // if (q.M == 128 && q.N == 128 && q.K == 64) {
    //     return run_and_log_best_config<2, 256, BestConfig_M128N128K64>(
    //         q, A, B, C, bench, log_stream, cuda_time,
    //         "model2_t256 BestConfig_M128N128K64");
    // }
    // if (q.M == 128 && q.N == 128 && q.K == 128) {
    //     return run_and_log_best_config<2, 256, BestConfig_M128N128K128>(
    //         q, A, B, C, bench, log_stream, cuda_time,
    //         "model2_t256 BestConfig_M128N128K128");
    // }

    BestConfigRunResult result;
    result.batch = q.B;
    result.M = q.M;
    result.N = q.N;
    result.K = q.K;
    result.found = false;
    result.best_config = "no bestconfig";
    return result;
}
