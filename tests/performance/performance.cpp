#include "performance.hpp"

std::vector<Entry> table = {
    {32, 32, 64, 100, 900,
     &cublasGemmStridedBatched_fp32_model2<Config_32x32x64>},
    {32, 32, 128, 100, 500,
     &cublasGemmStridedBatched_fp32_model2<Config_32x32x128>}};

Entry *find_entry(int M, int N, int K, int B){
    for (auto &e : table) {
        if (M == e.TM && N == e.TN && K == e.TK && B >= e.B_MIN &&
            B <= e.B_MAX) {
            return &e;
        }
    }
    return nullptr;
}

void run_entry(sycl::queue *queue, const Entry &entry, const Question &q,
               std::vector<float> &A, std::vector<float> &B,
               std::vector<float> &C, ankerl::nanobench::Bench b) {
    sycl::buffer<float> buf_A = memcpy_h2d<float>(
        *queue, reinterpret_cast<float *>(A.data()), A.size(), 0);
    sycl::buffer<float> buf_B = memcpy_h2d<float>(
        *queue, reinterpret_cast<float *>(B.data()), B.size(), 0);
    sycl::buffer<float> buf_C = memcpy_h2d<float>(
        *queue, reinterpret_cast<float *>(C.data()), C.size(), 0);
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

    b.run("sycl_gemm_fp32", [&]() {
        entry.func(queue, m, n, k, transa, transb, &alpha, &buf_A, lda, strideA,
                   &buf_B, ldb, strideB, &beta, &buf_C, ldc, strideC,
                   batchCount);
    });

    queue->wait();
}