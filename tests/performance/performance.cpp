#include "performance.hpp"
#include "sycl_run.hpp"

#include <iomanip>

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
bool run_and_log_best_config(const Question &q, std::vector<float> &A,
                             std::vector<float> &B, std::vector<float> &C,
                             ankerl::nanobench::Bench &bench,
                             std::ostream &log_stream, double cuda_time,
                             const char *run_name) {
    run_one_best_config<MODEL, THREAD_NUM, ConfigT>(q, A, B, C, bench,
                                                   run_name);

    double sycl_time = bench.results().back().median(
        ankerl::nanobench::Result::Measure::elapsed);
    double percent_of_cuda = cuda_time / sycl_time * 100.0;

    log_stream << std::fixed << std::setprecision(2)
               << "[B M N K] = [" << q.B << " " << q.M << " " << q.N << " "
               << q.K << "] bestconfig: " << run_name
               << " | sycl/cuda: " << percent_of_cuda << "%\n";

    return true;
}

using BestConfig_M32N32K64 =
    Config<32, 32, 16, 0, 0, 0, 4, 4, 4, 4, 4>;
using BestConfig_M32N32K128 =
    Config<32, 32, 128, 0, 0, 0, 4, 4, 4, 4, 1>;
using BestConfig_M64N64K64 =
    Config<64, 64, 64, 0, 0, 0, 4, 4, 4, 4, 4>;
using BestConfig_M64N64K128 =
    Config<64, 64, 128, 0, 0, 0, 4, 4, 4, 4, 4>;
using BestConfig_M128N128K64 =
    Config<128, 128, 64, 0, 0, 0, 8, 4, 4, 4, 4>;
using BestConfig_M128N128K128 =
    Config<64, 64, 128, 0, 0, 0, 4, 4, 4, 4, 4>;

} // namespace

bool run_best_config(const Question &q, std::vector<float> &A,
                     std::vector<float> &B, std::vector<float> &C,
                     ankerl::nanobench::Bench &bench,
                     std::ostream &log_stream, double cuda_time) {
    if (q.M == 32 && q.N == 32 && q.K == 64) {
        // 将 thread num 改为 64 作为备选项
        return run_and_log_best_config<1, 32, BestConfig_M32N32K64>(
            q, A, B, C, bench, log_stream, cuda_time,
            "db_t32 BestConfig_M32N32K64");
    }
    // if (q.M == 32 && q.N == 32 && q.K == 128) {
    //     return run_and_log_best_config<1, 256, BestConfig_M32N32K128>(
    //         q, A, B, C, bench, log_stream, cuda_time,
    //         "model2_t256 BestConfig_M32N32K128");
    // }
    // if (q.M == 64 && q.N == 64 && q.K == 64) {
    //     return run_and_log_best_config<2, 256, BestConfig_M64N64K64>(
    //         q, A, B, C, bench, log_stream, cuda_time,
    //         "model2_t256 BestConfig_M64N64K64");
    // }
    // if (q.M == 64 && q.N == 64 && q.K == 128) {
    //     return run_and_log_best_config<2, 256, BestConfig_M64N64K128>(
    //         q, A, B, C, bench, log_stream, cuda_time,
    //         "model2_t256 BestConfig_M64N64K128");
    // }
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

    log_stream << "[B M N K] = [" << q.B << " " << q.M << " " << q.N << " "
               << q.K << "] no bestconfig\n";
    return false;
}
