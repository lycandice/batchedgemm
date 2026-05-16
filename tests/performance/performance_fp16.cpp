#include "performance.hpp"
#include "sycl_run.hpp"

namespace {

template <int MODEL, int THREAD_NUM, typename ConfigT>
void run_one_best_config(const Question &q, std::vector<half> &A,
                         std::vector<half> &B, std::vector<half> &C,
                         ankerl::nanobench::Bench &bench,
                         const char *run_name) {
    ::sycl::queue queue{::sycl::gpu_selector_v};
    sycl::buffer<sycl::half> buf_A = memcpy_h2d<sycl::half>(
        queue, reinterpret_cast<sycl::half *>(A.data()), A.size(), 0);
    sycl::buffer<sycl::half> buf_B = memcpy_h2d<sycl::half>(
        queue, reinterpret_cast<sycl::half *>(B.data()), B.size(), 0);
    auto buf_C = memcpy_h2d<sycl::half>(
        queue, reinterpret_cast<sycl::half *>(C.data()), C.size(), 0);

    bench.run(run_name, [&]() {
        syclgemm_run_one_fp16<MODEL, THREAD_NUM, ConfigT>(&queue, q, buf_A,
                                                          buf_B, buf_C);
    });
}

template <int MODEL, int THREAD_NUM, typename ConfigT>
BestConfigRunResult run_and_record_best_config(const Question &q,
                                               std::vector<half> &A,
                                               std::vector<half> &B,
                                               std::vector<half> &C,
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
    Config<32, 32, 8, 0, 0, 0, 4, 4, 4, 4, 4>;
    // [B M N K] = [1000 32 32 64] best: db_t64 Config<32, 32, 8, 0, 0, 0, 4, 4, 4, 4, 4> | 318.45%
    // [B M N K] = [1100 32 32 64] best: db_t64 Config<32, 32, 8, 0, 0, 0, 4, 4, 4, 4, 4> | 312.69%
    // [B M N K] = [1200 32 32 64] best: db_t64 Config<32, 32, 16, 0, 0, 0, 4, 4, 4, 4, 4> | 321.19%
    // [B M N K] = [1300 32 32 64] best: db_t32 Config<32, 32, 8, 0, 0, 0, 4, 4, 4, 4, 4> | 331.47%
    // [B M N K] = [1400 32 32 64] best: db_t32 Config<32, 32, 8, 0, 0, 0, 4, 4, 4, 4, 4> | 341.47%
    // [B M N K] = [1500 32 32 64] best: db_t64 Config<32, 32, 8, 0, 0, 0, 4, 4, 4, 4, 4> | 359.54%
using BestConfig_M32N32K128 =
    Config<32, 32, 32, 0, 0, 0, 4, 4, 4, 4, 4>;
    // [B M N K] = [1000 32 32 128] best: db_t64 Config<32, 32, 16, 0, 0, 0, 4, 4, 4, 4, 4> | 370.91%
    // [B M N K] = [1100 32 32 128] best: db_t32 Config<32, 32, 32, 0, 0, 0, 4, 4, 4, 4, 4> | 323.88%
    // [B M N K] = [1200 32 32 128] best: db_t64 Config<32, 32, 8, 0, 0, 0, 4, 4, 4, 4, 4> | 413.39%
    // [B M N K] = [1300 32 32 128] best: db_t32 Config<32, 32, 32, 0, 0, 0, 4, 4, 4, 4, 4> | 318.76%
    // [B M N K] = [1400 32 32 128] best: db_t32 Config<32, 32, 32, 0, 0, 0, 4, 4, 4, 4, 4> | 332.67%
    // [B M N K] = [1500 32 32 128] best: db_t32 Config<32, 32, 16, 0, 0, 0, 4, 4, 4, 4, 4> | 324.42%
using BestConfig_M64N64K64 =
    Config<64, 64, 32, 0, 0, 0, 8, 4, 4, 4, 4>;
    // [B M N K] = [1000 64 64 64] best: db_t128 Config<64, 64, 32, 0, 0, 0, 4, 4, 4, 4, 4> | 166.61%
    // [B M N K] = [1100 64 64 64] best: db_t64 Config<64, 64, 32, 0, 0, 0, 8, 4, 4, 4, 4> | 138.21%
    // [B M N K] = [1200 64 64 64] best: db_t64 Config<64, 64, 32, 0, 0, 0, 8, 4, 4, 4, 4> | 155.54%
    // [B M N K] = [1300 64 64 64] best: db_t64 Config<64, 64, 32, 0, 0, 0, 8, 4, 4, 4, 4> | 153.84%
    // [B M N K] = [1400 64 64 64] best: db_t64 Config<64, 64, 32, 0, 0, 0, 8, 4, 4, 4, 4> | 142.38%
    // [B M N K] = [1500 64 64 64] best: db_t64 Config<64, 64, 32, 0, 0, 0, 8, 4, 4, 4, 4> | 156.39%
using BestConfig_M64N64K128 =
    Config<64, 64, 32, 0, 0, 0, 8, 4, 4, 4, 4>;
    // [B M N K] = [1000 64 64 128] best: db_t64 Config<64, 64, 8, 0, 0, 0, 8, 4, 4, 4, 4> | 175.11%
    // [B M N K] = [1100 64 64 128] best: db_t128 Config<64, 64, 16, 0, 0, 0, 4, 4, 4, 4, 4> | 177.00%
    // [B M N K] = [1200 64 64 128] best: db_t64 Config<64, 64, 8, 0, 0, 0, 8, 4, 4, 4, 4> | 180.55%
    // [B M N K] = [1300 64 64 128] best: db_t64 Config<64, 64, 32, 0, 0, 0, 8, 4, 4, 4, 4> | 585.85%
    // [B M N K] = [1400 64 64 128] best: db_t64 Config<64, 64, 32, 0, 0, 0, 8, 4, 4, 4, 4> | 647.75%
    // [B M N K] = [1500 64 64 128] best: db_t64 Config<64, 64, 32, 0, 0, 0, 8, 4, 4, 4, 4> | 715.20%
using BestConfig_M128N128K64 =
    Config<128, 128, 64, 0, 0, 0, 8, 4, 4, 4, 4>;
using BestConfig_M128N128K128 =
    Config<64, 64, 128, 0, 0, 0, 4, 4, 4, 4, 4>;

} // namespace

BestConfigRunResult run_best_config(const Question &q, std::vector<half> &A,
                                    std::vector<half> &B,
                                    std::vector<half> &C,
                                    ankerl::nanobench::Bench &bench,
                                    double cuda_time) {
    if (q.M == 32 && q.N == 32 && q.K == 64) {
        // 将 thread num 改为 64 / 128
        return run_and_record_best_config<1, 64, BestConfig_M32N32K64>(
            q, A, B, C, bench, cuda_time, "db_t64 BestConfig_M32N32K64",
            "Config<32, 32, 8, 0, 0, 0, 4, 4, 4, 4, 4>");
    }
    else if (q.M == 32 && q.N == 32 && q.K == 128) {
        return run_and_record_best_config<1, 32, BestConfig_M32N32K128>(
            q, A, B, C, bench, cuda_time, "db_t32 BestConfig_M32N32K128",
            "Config<32, 32, 32, 0, 0, 0, 4, 4, 4, 4, 4>");
    }
    else if (q.M == 64 && q.N == 64 && q.K == 64) {
        return run_and_record_best_config<1, 64, BestConfig_M64N64K64>(
            q, A, B, C, bench, cuda_time, "db_t64 BestConfig_M64N64K64",
            "Config<64, 64, 32, 0, 0, 0, 8, 4, 4, 4, 4>");
    }
    else if (q.M == 64 && q.N == 64 && q.K == 128) {
        return run_and_record_best_config<1, 64, BestConfig_M64N64K128>(
            q, A, B, C, bench, cuda_time, "db_t64 BestConfig_M64N64K128",
            "Config<64, 64, 32, 0, 0, 0, 8, 4, 4, 4, 4>");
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
