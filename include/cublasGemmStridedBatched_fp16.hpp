#pragma once
#include "common.hpp"

template<typename CONFIG, int THREAD_NUM>
void cublasGemmStridedBatched_fp16_db(
    sycl::queue* queue,
    int m, int n, int k,
    blasOperation_t transa,
    blasOperation_t transb,
    const void* alpha,
    sycl::buffer<sycl::half>* A_buf, int lda, long long strideA,
    sycl::buffer<sycl::half>* B_buf, int ldb, long long strideB,
    const void* beta,
    sycl::buffer<sycl::half>* C_buf, int ldc, long long strideC,
    int batchCount){

    constexpr int TILE_M = CONFIG::TILE_M;
    constexpr int TILE_N = CONFIG::TILE_N;
    constexpr int TILE_K = CONFIG::TILE_K;

    constexpr int CAL_NUM = TILE_M * TILE_N / THREAD_NUM;
    constexpr int M_LEN = CONFIG::M_LEN;
    constexpr int N_LEN = CAL_NUM / M_LEN;

    constexpr int M_LOAD_FETCH_SIZE = CONFIG::M_LOAD_FETCH_SIZE;
    constexpr int N_LOAD_FETCH_SIZE = CONFIG::N_LOAD_FETCH_SIZE;
    constexpr int M_CAL_FETCH_SIZE = CONFIG::M_CAL_FETCH_SIZE;
    constexpr int N_CAL_FETCH_SIZE = CONFIG::N_CAL_FETCH_SIZE;

    constexpr int FACTOR = TILE_M / M_LEN;

    constexpr int LOAD_LOOPS_M = TILE_M * TILE_K / THREAD_NUM / M_LOAD_FETCH_SIZE;
    constexpr int LOAD_LOOPS_N = TILE_N * TILE_K / THREAD_NUM / N_LOAD_FETCH_SIZE;
    constexpr int STEP_M = TILE_K / LOAD_LOOPS_M;
    constexpr int STEP_N = TILE_N / LOAD_LOOPS_N;
    constexpr int STEP_M_T = TILE_M / LOAD_LOOPS_M;
    constexpr int STEP_N_T = TILE_K / LOAD_LOOPS_N;

    static_assert(TILE_M * TILE_N % THREAD_NUM == 0,
                  "TILE_M * TILE_N must be divisible by THREAD_NUM");
    static_assert(CAL_NUM % M_LEN == 0,
                  "CAL_NUM must be divisible by M_LEN");
    static_assert(TILE_M % M_LEN == 0,
                  "TILE_M must be divisible by M_LEN");
    static_assert(TILE_M * TILE_K % (THREAD_NUM * M_LOAD_FETCH_SIZE) == 0,
                  "A tile load must divide evenly across threads");
    static_assert(TILE_N * TILE_K % (THREAD_NUM * N_LOAD_FETCH_SIZE) == 0,
                  "B tile load must divide evenly across threads");
    static_assert(TILE_K % LOAD_LOOPS_M == 0,
                  "TILE_K must be divisible by LOAD_LOOPS_M");
    static_assert(TILE_N % LOAD_LOOPS_N == 0,
                  "TILE_N must be divisible by LOAD_LOOPS_N");
    static_assert(TILE_M % LOAD_LOOPS_M == 0,
                  "TILE_M must be divisible by LOAD_LOOPS_M");
    static_assert(TILE_K % LOAD_LOOPS_N == 0,
                  "TILE_K must be divisible by LOAD_LOOPS_N");

    sycl::range<3> local_range(1, 1, THREAD_NUM);
    sycl::range<3> global_range(
        m / TILE_M,
        n / TILE_N,
        batchCount * THREAD_NUM);

    sycl::half alpha_t = 1.0f;
    sycl::half beta_t  = 0.0f;

    if (alpha) alpha_t = *static_cast<const sycl::half*>(alpha);
    if (beta)  beta_t  = *static_cast<const sycl::half*>(beta);

    queue->submit([&](sycl::handler& cgh) {
        sycl::local_accessor<sycl::half, 3> As(
            sycl::range<3>(2, TILE_K, TILE_M), cgh);
        sycl::local_accessor<sycl::half, 3> Bs(
            sycl::range<3>(2, TILE_K, TILE_N), cgh);

        auto A = A_buf->get_access<sycl::access::mode::read_write>(cgh);
        auto B = B_buf->get_access<sycl::access::mode::read_write>(cgh);
        auto C = C_buf->get_access<sycl::access::mode::read_write>(cgh);

        cgh.parallel_for(
            sycl::nd_range<3>(global_range, local_range),
            [=](sycl::nd_item<3> item) {

            int tid = item.get_local_id(2);
            int block_m = item.get_group(0);
            int block_n = item.get_group(1);
            int block_z = item.get_group(2);

            int m0 = block_m * TILE_M;
            int n0 = block_n * TILE_N;

            int tm = tid % FACTOR;
            int tn = tid / FACTOR;

            float reg_C[N_LEN][M_LEN] = {};
            float reg_A[M_LEN];
            float reg_B[N_LEN];

            #pragma unroll
            for(int i = 0; i < N_LEN; i++){
                for(int j = 0; j < M_LEN; j++){
                    reg_C[i][j] = 0;
                }
            }

            int write_stage = 0;
            int m_offset = tid * M_LOAD_FETCH_SIZE;
            int n_offset = tid * N_LOAD_FETCH_SIZE;
            int loops_k = k / TILE_K;
            // 预取第一个 tile
            if(transa == blasOperation_t::CUBLAS_OP_N){
                // load A [K M]
                int a_sm = m_offset % TILE_M;
                int a_gm = m0 + a_sm;
                int a_sk = m_offset / TILE_M;
                int a_gk = a_sk;
                int a_off = block_z * strideA + a_gk * lda + a_gm;
                for(int i = 0; i < LOAD_LOOPS_M; i++){
                    auto v = load_half<M_LOAD_FETCH_SIZE>(A[a_off + lda * i * STEP_M]);
                    store_half<M_LOAD_FETCH_SIZE>(As[0][a_sk + STEP_M * i][a_sm], v);
                }
            }else{
                // load A [M K]
                int a_sm = m_offset / TILE_K;
                int a_gm = m0 + a_sm;
                int a_sk = m_offset % TILE_K;
                int a_gk = a_sk;
                int a_off = block_z * strideA + a_gm * lda + a_gk;
                for(int i = 0; i < LOAD_LOOPS_M; i++){
                    auto v = load_half<M_LOAD_FETCH_SIZE>(A[a_off + lda * i * STEP_M]);
                    if constexpr(M_LOAD_FETCH_SIZE == 1){
                        As[0][a_sk][a_sm + STEP_M_T * i] = v;
                    }else{
                        for(int j = 0; j < M_LOAD_FETCH_SIZE; j++){
                            As[0][a_sk + j][a_sm + STEP_M_T * i] = v[j];
                        }
                    }
                }
            }
            if(transb == blasOperation_t::CUBLAS_OP_N){
                // load B [N K]
                int b_sn = n_offset / TILE_K;
                int b_gn = n0 + b_sn;
                int b_sk = n_offset % TILE_K;
                int b_gk = b_sk;
                int b_off = block_z * strideB + b_gn * ldb + b_gk;
                for(int i = 0; i < LOAD_LOOPS_N; i++){
                    auto v = load_half<N_LOAD_FETCH_SIZE>(B[b_off + ldb * i * STEP_N]);
                    if constexpr(N_LOAD_FETCH_SIZE == 1){
                        Bs[0][b_sk][b_sn + i * STEP_N] = v;
                    }else{
                        for(int j = 0; j < N_LOAD_FETCH_SIZE; j++){
                            Bs[0][b_sk + j][b_sn + i * STEP_N] = v[j];
                        }
                    }
                }
            }else{
                // load B [K N]
                int b_sn = n_offset % TILE_N;
                int b_gn = n0 + b_sn;
                int b_sk = n_offset / TILE_N;
                int b_gk = b_sk;
                int b_off = block_z * strideB + b_gk * ldb + b_gn;
                for(int i = 0; i < LOAD_LOOPS_N; i++){
                    auto v = load_half<N_LOAD_FETCH_SIZE>(B[b_off + ldb * i * STEP_N]);
                    store_half<N_LOAD_FETCH_SIZE>(
                        Bs[0][b_sk + STEP_N_T * i][b_sn], v);
                }
            }
            item.barrier(sycl::access::fence_space::local_space);

            for(int k_index = 0; k_index < loops_k; k_index++){
                int cal_stage = write_stage;
                write_stage ^= 1;
                // 预取下一个 tile
                if(k_index != loops_k - 1){
                    int k_load_index = k_index + 1;
                    if(transa == blasOperation_t::CUBLAS_OP_N){
                        // load A [K M]
                        int a_sm = m_offset % TILE_M;
                        int a_gm = m0 + a_sm;
                        int a_sk = m_offset / TILE_M;
                        int a_gk = a_sk + k_load_index * TILE_K;
                        int a_off = block_z * strideA + a_gk * lda + a_gm;
                        for(int i = 0; i < LOAD_LOOPS_M; i++){
                            auto v = load_half<M_LOAD_FETCH_SIZE>(A[a_off + lda * i * STEP_M]);
                            store_half<M_LOAD_FETCH_SIZE>(As[write_stage][a_sk + STEP_M * i][a_sm], v);
                        }
                    }else{
                        // load A [M K]
                        int a_sm = m_offset / TILE_K;
                        int a_gm = m0 + a_sm;
                        int a_sk = m_offset % TILE_K;
                        int a_gk = a_sk + k_load_index * TILE_K;
                        int a_off = block_z * strideA + a_gm * lda + a_gk;
                        for(int i = 0; i < LOAD_LOOPS_M; i++){
                            auto v = load_half<M_LOAD_FETCH_SIZE>(A[a_off + lda * i * STEP_M]);
                            if constexpr(M_LOAD_FETCH_SIZE == 1){
                                As[write_stage][a_sk][a_sm + STEP_M_T * i] = v;
                            }else{
                                for(int j = 0; j < M_LOAD_FETCH_SIZE; j++){
                                    As[write_stage][a_sk + j]
                                      [a_sm + STEP_M_T * i] = v[j];
                                }
                            }
                        }
                    }
                    if(transb == blasOperation_t::CUBLAS_OP_N){
                        // load B [N K]
                        int b_sn = n_offset / TILE_K;
                        int b_gn = n0 + b_sn;
                        int b_sk = n_offset % TILE_K;
                        int b_gk = b_sk + k_load_index * TILE_K;
                        int b_off = block_z * strideB + b_gn * ldb + b_gk;
                        for(int i = 0; i < LOAD_LOOPS_N; i++){
                            auto v = load_half<N_LOAD_FETCH_SIZE>(B[b_off + ldb * i * STEP_N]);
                            if constexpr(N_LOAD_FETCH_SIZE == 1){
                                Bs[write_stage][b_sk][b_sn + i * STEP_N] = v;
                            }else{
                                for(int j = 0; j < N_LOAD_FETCH_SIZE; j++){
                                    Bs[write_stage][b_sk + j]
                                      [b_sn + i * STEP_N] = v[j];
                                }
                            }
                        }
                    }else{
                        // load B [K N]
                        int b_sn = n_offset % TILE_N;
                        int b_gn = n0 + b_sn;
                        int b_sk = n_offset / TILE_N;
                        int b_gk = b_sk + k_load_index * TILE_K;
                        int b_off = block_z * strideB + b_gk * ldb + b_gn;
                        for(int i = 0; i < LOAD_LOOPS_N; i++){
                            auto v = load_half<N_LOAD_FETCH_SIZE>(B[b_off + ldb * i * STEP_N]);
                            store_half<N_LOAD_FETCH_SIZE>(
                                Bs[write_stage][b_sk + STEP_N_T * i][b_sn], v);
                        }
                    }
                }
                // 计算
                int atile_index = tm * M_LEN;
                int btile_index = tn * N_LEN;
                for(int k_tile_index = 0; k_tile_index < TILE_K; k_tile_index++){
                    // FETCH A
                    for(int i = 0; i < M_LEN; i += M_CAL_FETCH_SIZE){
                        auto v = load_half<M_CAL_FETCH_SIZE>(As[cal_stage][k_tile_index][atile_index + i]);
                        if constexpr(M_CAL_FETCH_SIZE == 1){
                            reg_A[i] = static_cast<float>(v);
                        }else{
                            auto v_ = v.template convert<float>();
                            for(int j = 0; j < M_CAL_FETCH_SIZE; j++)
                                reg_A[i + j] = v_[j];
                        }
                    }
                    // FETCH B
                    for(int i = 0; i < N_LEN; i += N_CAL_FETCH_SIZE){
                        auto v = load_half<N_CAL_FETCH_SIZE>(Bs[cal_stage][k_tile_index][btile_index + i]);
                        if constexpr(N_CAL_FETCH_SIZE == 1){
                            reg_B[i] = static_cast<float>(v);
                        }else{
                            auto v_ = v.template convert<float>();
                            for(int j = 0; j < N_CAL_FETCH_SIZE; j++)
                                reg_B[i + j] = v_[j];
                        }
                    }
                    // 计算
                    for(int i = 0; i < N_LEN; i++){
                        for(int j = 0; j < M_LEN; j++){
                            reg_C[i][j] = reg_C[i][j] + reg_A[j] * reg_B[i];
                        }
                    }
                }
                // 同步
                item.barrier(sycl::access::fence_space::local_space);

            }
            // 写回
            if(alpha_t != sycl::half(1.0f)){
                for(int i = 0; i < N_LEN; i++){
                    for(int j = 0; j < M_LEN; j++){
                        reg_C[i][j] *= static_cast<float>(alpha_t);
                    }
                }
            }
            int c_gn = n0 + tn * N_LEN;
            int c_gm = m0 + tm * M_LEN;
            int c_off = block_z * strideC + c_gn * ldc + c_gm;
            #pragma unroll
            for(int i = 0; i < N_LEN; i++){
                #pragma unroll
                for(int j = 0; j < M_LEN; j += M_CAL_FETCH_SIZE){
                    if(beta_t != sycl::half(0.0f)){
                        auto origin_data = load_half<M_CAL_FETCH_SIZE>(
                            C[c_off + ldc * i + j]);
                        if constexpr(M_CAL_FETCH_SIZE == 1){
                            reg_C[i][j] += static_cast<float>(beta_t) *
                                           static_cast<float>(origin_data);
                        }else{
                            auto origin_data_f = origin_data.template convert<float>();
                            #pragma unroll
                            for(int k = 0; k < M_CAL_FETCH_SIZE; k++)
                                reg_C[i][j+k] += static_cast<float>(beta_t) * origin_data_f[k];
                        }
                    }
                    sycl::half ans[M_CAL_FETCH_SIZE];
                    #pragma unroll
                    for(int k = 0; k < M_CAL_FETCH_SIZE; k++)
                        ans[k] = static_cast<sycl::half>(reg_C[i][j+k]);
                    if constexpr(M_CAL_FETCH_SIZE == 1){
                        C[c_off + ldc * i + j] = ans[0];
                    }else if constexpr(M_CAL_FETCH_SIZE == 2){
                        FETCH_HALF2(C[c_off + ldc * i + j]) = FETCH_HALF2(ans[0]);
                    }else if constexpr(M_CAL_FETCH_SIZE == 4){
                        FETCH_HALF4(C[c_off + ldc * i + j]) = FETCH_HALF4(ans[0]);
                    }else if constexpr(M_CAL_FETCH_SIZE == 8){
                        FETCH_HALF8(C[c_off + ldc * i + j]) = FETCH_HALF8(ans[0]);
                    }
                }
            }
        });
    });
}

// template<typename CONFIG>
// void cublasGemmStridedBatched_fp16_model2(
//     sycl::queue* queue,
//     blasOperation_t transa,
//     blasOperation_t transb,
//     int m, int n, int k,
//     const void* alpha,
//     sycl::buffer<sycl::half>* A_buf, int lda, long long strideA,
//     sycl::buffer<sycl::half>* B_buf, int ldb, long long strideB,
//     const void* beta,
//     sycl::buffer<sycl::half>* C_buf, int ldc, long long strideC,
//     int batchCount){



//     constexpr int TILE_M = CONFIG::TILE_M;
//     constexpr int TILE_N = CONFIG::TILE_N;
//     constexpr int TILE_K = CONFIG::TILE_K;

//     constexpr int CAL_NUM = TILE_M * TILE_N / 256;
//     constexpr int M_LEN = CONFIG::M_LEN;
//     constexpr int N_LEN = CAL_NUM / M_LEN;

//     constexpr int M_LOAD_FETCH_SIZE = CONFIG::M_LOAD_FETCH_SIZE;
//     constexpr int N_LOAD_FETCH_SIZE = CONFIG::N_LOAD_FETCH_SIZE;
//     constexpr int M_CAL_FETCH_SIZE = CONFIG::M_CAL_FETCH_SIZE;
//     constexpr int N_CAL_FETCH_SIZE = CONFIG::N_CAL_FETCH_SIZE;

//     constexpr int FACTOR = TILE_M / M_LEN;

//     constexpr int LOAD_LOOPS_M = TILE_M * TILE_K / 256 / M_LOAD_FETCH_SIZE;
//     constexpr int LOAD_LOOPS_N = TILE_N * TILE_K / 256 / N_LOAD_FETCH_SIZE;
//     constexpr int STEP_M   = TILE_K / LOAD_LOOPS_M;
//     constexpr int STEP_N   = TILE_N / LOAD_LOOPS_N;
//     constexpr int STEP_M_T = TILE_M / LOAD_LOOPS_M;
//     constexpr int STEP_N_T = TILE_K / LOAD_LOOPS_N;

//     sycl::range<3> local_range(1, 1, 256);
//     sycl::range<3> global_range(
//         m / TILE_M,
//         n / TILE_N,
//         batchCount * 256);

//     sycl::half alpha_t = 1.0f;
//     sycl::half beta_t  = 0.0f;

//     if (alpha) alpha_t = *static_cast<const sycl::half*>(alpha);
//     if (beta)  beta_t  = *static_cast<const sycl::half*>(beta);

//     queue->submit([&](sycl::handler& cgh) {
//         sycl::local_accessor<sycl::half, 2> As(
//             sycl::range<2>(TILE_K, TILE_M), cgh);
//         sycl::local_accessor<sycl::half, 2> Bs(
//             sycl::range<2>(TILE_K, TILE_N), cgh);

//         auto A = A_buf->get_access<sycl::access::mode::read_write>(cgh);
//         auto B = B_buf->get_access<sycl::access::mode::read_write>(cgh);
//         auto C = C_buf->get_access<sycl::access::mode::read_write>(cgh);

//         cgh.parallel_for(
//             sycl::nd_range<3>(global_range, local_range),
//             [=](sycl::nd_item<3> item) {

//             int tid = item.get_local_id(2);
//             int block_m = item.get_group(0);
//             int block_n = item.get_group(1);
//             int block_z = item.get_group(2);

//             int m0 = block_m * TILE_M;
//             int n0 = block_n * TILE_N;

//             int tm = tid % FACTOR;
//             int tn = tid / FACTOR;

//             float reg_C[N_LEN][M_LEN] = {};
//             float reg_A[M_LEN];
//             float reg_B[N_LEN];

//             for(int i = 0; i < N_LEN; i++){
//                 for(int j = 0; j < M_LEN; j++){
//                     reg_C[i][j] = 0;
//                 }
//             }

//             int write_stage = 0;
//             int m_offset = tid * M_LOAD_FETCH_SIZE;
//             int n_offset = tid * N_LOAD_FETCH_SIZE;
//             int loops_k = 1;
//             // 预取第一个 tile
//             if(transb == blasOperation_t::CUBLAS_OP_N){
//                 // load B [N K]
//                 int b_gn = n0 + n_offset / TILE_K;
//                 int b_gk = n_offset % TILE_K;
//                 int b_off = block_z * strideB + b_gn * ldb + b_gk;
//                 int b_sn = n_offset / TILE_K;
//                 for(int i = 0; i < LOAD_LOOPS_N; i++){
//                     auto v = load_half<N_LOAD_FETCH_SIZE>(B[b_off + ldb * i * STEP_N]);
//                     for(int j = 0; j < N_LOAD_FETCH_SIZE; j++){
//                         Bs[b_gk + j][b_sn + i * STEP_N] = v[j];
//                     }
//                 }
//             } else {
//                 // load B [K N]
//                 int b_sn = n_offset % TILE_N;
//                 int b_gn = n0 + b_sn;
//                 int b_gk = n_offset / TILE_N;
//                 int b_off = block_z * strideB + b_gk * ldb + b_gn;
//                 for(int i = 0; i < LOAD_LOOPS_N; i++){
//                     auto v = load_half<N_LOAD_FETCH_SIZE>(B[b_off + ldb * i * STEP_N_T]);
//                     store_half<N_LOAD_FETCH_SIZE>(Bs[b_gk + STEP_N_T * i][b_sn], v);
//                 }
//             }
//             if(transa == blasOperation_t::CUBLAS_OP_N){
//                 // load A [K M]
//                 int a_gm = m0 + m_offset % TILE_M;
//                 int a_gk = m_offset / TILE_M;
//                 int a_off = block_z * strideA + a_gk * lda + a_gm;
//                 int a_sm = a_gm - m0;
//                 for(int i = 0; i < LOAD_LOOPS_M; i++){
//                     auto v = load_half<M_LOAD_FETCH_SIZE>(A[a_off + lda * i * STEP_M]);
//                     store_half<M_LOAD_FETCH_SIZE>(As[a_gk + STEP_M * i][a_sm], v);
//                 }
//             } else {
//                 // load A [M K]
//                 int a_sm = m_offset / TILE_K;
//                 int a_gm = m0 + a_sm;
//                 int a_gk = m_offset % TILE_K;
//                 int a_off = block_z * strideA + a_gm * lda + a_gk;
//                 for(int i = 0; i < LOAD_LOOPS_M; i++){
//                     auto v = load_half<M_LOAD_FETCH_SIZE>(A[a_off + lda * i * STEP_M_T]);
//                     for(int j = 0; j < M_LOAD_FETCH_SIZE; j++){
//                         As[a_gk + j][a_sm + i * STEP_M_T] = v[j];
//                     }
//                 }
//             }

//             item.barrier(sycl::access::fence_space::local_space);

//             for(int k_index = 0; k_index < loops_k; k_index++){
//                 // 计算
//                 int atile_index = tm * M_LEN;
//                 int btile_index = tn * N_LEN;
//                 for(int k_tile_index = 0; k_tile_index < TILE_K; k_tile_index+=1){
//                     auto va = load_half<M_CAL_FETCH_SIZE>(As[k_tile_index][atile_index]);
//                     auto va_ = va.template convert<float>();
//                     auto vb = load_half<N_CAL_FETCH_SIZE>(Bs[k_tile_index][btile_index]);
//                     auto vb_ = vb.template convert<float>();
//                     // 计算
//                     for(int i = 0; i < N_LEN; i++){
//                         for(int j = 0; j < M_LEN; j++){
//                             reg_C[i][j] = reg_C[i][j] + va_[j] * vb_[i];
//                         }
//                     }
//                 }
//             }
//             // 写回
//             int c_gn = n0 + tn * N_LEN;
//             int c_gm = m0 + tm * M_LEN;
//             int c_off = block_z * strideC + c_gn * ldc + c_gm;
//             for(int i = 0; i < N_LEN; i++){
//                 for(int j = 0; j < M_LEN; j += M_CAL_FETCH_SIZE){
//                     sycl::half ans[M_CAL_FETCH_SIZE];
//                     for(int k = 0; k < M_CAL_FETCH_SIZE; k++)
//                         ans[k] = static_cast<sycl::half>(reg_C[i][j+k]);
//                     if constexpr(M_CAL_FETCH_SIZE == 2){
//                         FETCH_HALF2(C[c_off + ldc * i + j]) = FETCH_HALF2(ans[0]);
//                     }else if constexpr(M_CAL_FETCH_SIZE == 4){
//                         FETCH_HALF4(C[c_off + ldc * i + j]) = FETCH_HALF4(ans[0]);
//                     }else if constexpr(M_CAL_FETCH_SIZE == 8){
//                         FETCH_HALF8(C[c_off + ldc * i + j]) = FETCH_HALF8(ans[0]);
//                     }
//                 }
//             }
//         });
//     });
// }


// template<typename CONFIG>
// void cublasGemmStridedBatched_fp16_model3(
//     sycl::queue* queue,
//     blasOperation_t transa,
//     blasOperation_t transb,
//     int m, int n, int k,
//     const void* alpha,
//     sycl::buffer<sycl::half>* A_buf, int lda, long long strideA,
//     sycl::buffer<sycl::half>* B_buf, int ldb, long long strideB,
//     const void* beta,
//     sycl::buffer<sycl::half>* C_buf, int ldc, long long strideC,
//     int batchCount){

//     constexpr int TILE_M = CONFIG::TILE_M;
//     constexpr int TILE_N = CONFIG::TILE_N;
//     constexpr int TILE_K = CONFIG::TILE_K;

//     constexpr int SUB_TILE_N = CONFIG::SUB_TILE_N;
//     constexpr int SUB_TILE_M = CONFIG::SUB_TILE_M;
//     constexpr int SUB_TILE_K = CONFIG::SUB_TILE_K;

//     constexpr int LOOPS_N = TILE_N / SUB_TILE_N;
//     constexpr int LOOPS_M = TILE_M / SUB_TILE_M;
//     constexpr int LOOPS_K = TILE_K / SUB_TILE_K;

//     constexpr int CAL_NUM = SUB_TILE_M * SUB_TILE_N / 256;
//     constexpr int M_LEN = CONFIG::M_LEN;
//     constexpr int N_LEN = CAL_NUM / M_LEN;

//     constexpr int M_LOAD_FETCH_SIZE = CONFIG::M_LOAD_FETCH_SIZE;
//     constexpr int N_LOAD_FETCH_SIZE = CONFIG::N_LOAD_FETCH_SIZE;
//     constexpr int M_CAL_FETCH_SIZE = CONFIG::M_CAL_FETCH_SIZE;
//     constexpr int N_CAL_FETCH_SIZE = CONFIG::N_CAL_FETCH_SIZE;

//     constexpr int FACTOR = SUB_TILE_M / M_LEN;

//     constexpr int LOAD_LOOPS_M = SUB_TILE_M * SUB_TILE_K / 256 / M_LOAD_FETCH_SIZE;
//     constexpr int LOAD_LOOPS_N = SUB_TILE_N * TILE_K / 256 / N_LOAD_FETCH_SIZE;

//     constexpr int STEP_M   = SUB_TILE_K / LOAD_LOOPS_M;
//     constexpr int STEP_M_T = SUB_TILE_M / LOAD_LOOPS_M;
//     constexpr int STEP_N   = SUB_TILE_N / LOAD_LOOPS_N;
//     constexpr int STEP_N_T = TILE_K / LOAD_LOOPS_N;

//     sycl::range<3> local_range(1, 1, 256);
//     sycl::range<3> global_range(
//         m / TILE_M,
//         n / TILE_N,
//         batchCount * 256);

//     float alpha_t = 1.0f;
//     float beta_t  = 0.0f;

//     if (alpha) alpha_t = static_cast<float>(*static_cast<const sycl::half*>(alpha));
//     if (beta)  beta_t = static_cast<float>(*static_cast<const sycl::half*>(beta));

//     queue->submit([&](sycl::handler& cgh) {
//         // A使用双缓冲 B不使用
//         sycl::local_accessor<sycl::half, 3> As(
//             sycl::range<3>(2, SUB_TILE_K, SUB_TILE_M), cgh);
//         sycl::local_accessor<sycl::half, 2> Bs(
//             sycl::range<2>(TILE_K, SUB_TILE_N), cgh);

//         auto A = A_buf->get_access<sycl::access::mode::read_write>(cgh);
//         auto B = B_buf->get_access<sycl::access::mode::read_write>(cgh);
//         auto C = C_buf->get_access<sycl::access::mode::read_write>(cgh);

//         cgh.parallel_for(
//             sycl::nd_range<3>(global_range, local_range),
//             [=](sycl::nd_item<3> item) {

//             int tid = item.get_local_id(2);
//             int block_m = item.get_group(0);
//             int block_n = item.get_group(1);
//             int block_z = item.get_group(2);

//             int m0 = block_m * TILE_M;
//             int n0 = block_n * TILE_N;

//             int tm = tid % FACTOR;
//             int tn = tid / FACTOR;

//             float reg_C[N_LEN][M_LEN] = {};
//             float reg_A[M_LEN];
//             float reg_B[N_LEN];


//             int m_offset = tid * M_LOAD_FETCH_SIZE;
//             int n_offset = tid * N_LOAD_FETCH_SIZE;
//             for(int n_index = 0; n_index < LOOPS_N; n_index++){
//                 int write_stage = 0;
//                 // load B, 128x128, 每线程load 16 个f4
//                 if(transb == blasOperation_t::CUBLAS_OP_N){
//                     // [N K]
//                     int b_sn = n_offset / TILE_K;
//                     int b_gn = n0 + b_sn + n_index * SUB_TILE_N;
//                     int b_sk = n_offset % TILE_K;
//                     int b_gk = b_sk;
//                     int b_off = block_z * strideB + b_gn * ldb + b_gk;
//                     for(int i = 0; i < LOAD_LOOPS_N; i++){
//                         auto v = load_half<N_LOAD_FETCH_SIZE>(B[b_off + ldb * i * STEP_N]);
//                         for(int j = 0; j < N_LOAD_FETCH_SIZE; j++){
//                             Bs[b_sk + j][b_sn + i * STEP_N] = v[j];
//                         }
//                     }
//                 }
//                 else{
//                     // [K N]
//                     int b_sn = n_offset % SUB_TILE_N;
//                     int b_gn = n0 + b_sn + n_index * SUB_TILE_N;
//                     int b_sk = n_offset / SUB_TILE_N;
//                     int b_gk = b_sk;
//                     int b_off = block_z * strideB + b_gk * ldb + b_gn;
//                     for(int i = 0; i < LOAD_LOOPS_N; i++){
//                         auto v = load_half<N_LOAD_FETCH_SIZE>(B[b_off + ldb * i * STEP_N_T]);
//                         store_half<N_LOAD_FETCH_SIZE>(Bs[b_sk + i * STEP_N_T][b_sn], v);
//                     }
//                 }
//                 // load A
//                 if(transa == blasOperation_t::CUBLAS_OP_N){
//                     // [K M]
//                     int a_gm = m0 + m_offset % SUB_TILE_M;
//                     int a_gk = m_offset / SUB_TILE_M;
//                     int a_off = block_z * strideA + a_gk * lda + a_gm;
//                     int a_sm = a_gm - m0;
//                     int a_sk = a_gk;
//                     for(int i = 0; i < LOAD_LOOPS_M; i++){
//                         auto v = load_half<M_LOAD_FETCH_SIZE>(A[a_off + lda * i * STEP_M]);
//                         store_half<M_LOAD_FETCH_SIZE>(As[0][a_sk + STEP_M * i][a_sm], v);
//                     }
//                 }
//                 else{
//                     // [M K]
//                     int a_sm = m_offset / SUB_TILE_K;
//                     int a_gm = m0 + a_sm;
//                     int a_sk = m_offset % SUB_TILE_K;
//                     int a_gk = a_sk;
//                     int a_off = block_z * strideA + a_gm * lda + a_gk;
//                     for(int i = 0; i < LOAD_LOOPS_M; i++){
//                         auto v = load_half<M_LOAD_FETCH_SIZE>(A[a_off + lda * i * STEP_M_T]);
//                         for(int j = 0; j < M_LOAD_FETCH_SIZE; j++){
//                             As[0][a_sk + j][a_sm + i * STEP_M_T] = v[j];
//                         }
//                     }
//                 }
//                 item.barrier(sycl::access::fence_space::local_space);

//                 // 2 main loop
//                 for(int m_index = 0; m_index < LOOPS_M; m_index++){
//                     // 2.1 初始化结果寄存器
//                     for(int i = 0; i < N_LEN; i++){
//                         for(int j = 0; j < M_LEN; j++){
//                             reg_C[i][j] = 0;
//                         }
//                     }
//                     // 3 k loop
//                     for(int k_index = 0; k_index < LOOPS_K; k_index++){
//                         int cal_stage = write_stage;
//                         write_stage ^= 1;
//                         // 3.1 预取下一个 m sub tile
//                         int m_load_index = m_index;
//                         int k_load_index = k_index + 1;
//                         if(k_load_index == LOOPS_K && m_load_index != LOOPS_M - 1){
//                             m_load_index += 1;
//                             k_load_index = 0;
//                         }
//                         if(k_load_index != LOOPS_K && m_load_index != LOOPS_M){
//                             if(transa == blasOperation_t::CUBLAS_OP_N){
//                                 // [K M]
//                                 int a_sk = m_offset / SUB_TILE_M;
//                                 int a_sm = m_offset % SUB_TILE_M;
//                                 int a_gm = m0 + a_sm + SUB_TILE_M * m_load_index;
//                                 int a_gk = a_sk + k_load_index * SUB_TILE_K;
//                                 int a_off = block_z * strideA + a_gk * lda + a_gm;
//                                 for(int i = 0; i < LOAD_LOOPS_M; i++){
//                                     // auto v = load_half<M_LOAD_FETCH_SIZE>(A[a_off + lda * i * STEP_M]);
//                                     // store_half<M_LOAD_FETCH_SIZE>(As[write_stage][a_sk + STEP_M * i][a_sm], v);
//                                 }
//                             }
//                             else{
//                                 // [M K]
//                                 int a_gm = m0 + m_offset / SUB_TILE_K + SUB_TILE_M * m_load_index;
//                                 int a_gk = m_offset % SUB_TILE_K + k_load_index * SUB_TILE_K;
//                                 int a_off = block_z * strideA + a_gm * lda + a_gk;
//                                 int a_sm = m_offset / SUB_TILE_K;
//                                 int a_sk = m_offset % SUB_TILE_K;
//                                 for(int i = 0; i < LOAD_LOOPS_M; i++){
//                                     auto v = load_half<M_LOAD_FETCH_SIZE>(A[a_off + lda * i * STEP_M_T]);
//                                     for(int j = 0; j < M_LOAD_FETCH_SIZE; j++){
//                                         As[write_stage][a_sk + j][a_sm + i * STEP_M_T] = v[j];
//                                     }
//                                 }
//                             }
//                         }

//                         // 3.2 k_loop 计算
//                         int atile_index = tm * M_LEN;
//                         int btile_index = tn * N_LEN;
//                         for(int k_tile_index = 0; k_tile_index < SUB_TILE_K; k_tile_index++){
//                         // FETCH A
//                             for(int i = 0; i < M_LEN; i += M_CAL_FETCH_SIZE){
//                                 auto v = load_half<M_CAL_FETCH_SIZE>(As[cal_stage][k_tile_index][atile_index + i]);
//                                 auto v_ = v.template convert<float>();
//                                 for(int j = 0; j < M_CAL_FETCH_SIZE; j++)
//                                     reg_A[i + j] = v_[j];
//                             }
//                             // FETCH B
//                             for(int i = 0; i < N_LEN; i += N_CAL_FETCH_SIZE){
//                                 auto v = load_half<N_CAL_FETCH_SIZE>(Bs[k_tile_index + SUB_TILE_K * k_index][btile_index + i]);
//                                 auto v_ = v.template convert<float>();
//                                 for(int j = 0; j < N_CAL_FETCH_SIZE; j++)
//                                     reg_B[i + j] = v_[j];
//                             }
//                             // 计算
//                             for(int i = 0; i < N_LEN; i++){
//                                 for(int j = 0; j < M_LEN; j++){
//                                     reg_C[i][j] = reg_C[i][j] + reg_A[j] * reg_B[i];
//                                 }
//                             }
//                         }
//                         // 同步
//                         item.barrier(sycl::access::fence_space::local_space);
//                     }


//                     // 4 写回
//                     int c_gn = n0 + tn * N_LEN + n_index * SUB_TILE_N;
//                     int c_gm = m0 + m_index * SUB_TILE_M + tm * M_LEN;
//                     int c_off = block_z * strideC + c_gn * ldc + c_gm;
//                     for(int i = 0; i < N_LEN; i++){
//                         for(int j = 0; j < M_LEN; j += M_CAL_FETCH_SIZE){
//                             sycl::half ans[M_CAL_FETCH_SIZE];
//                             for(int k = 0; k < M_CAL_FETCH_SIZE; k++)
//                                 ans[k] = static_cast<sycl::half>(reg_C[i][j+k]);
//                             if constexpr(M_CAL_FETCH_SIZE == 2){
//                                 FETCH_HALF2(C[c_off + ldc * i + j]) = FETCH_HALF2(ans[0]);
//                             }else if constexpr(M_CAL_FETCH_SIZE == 4){
//                                 FETCH_HALF4(C[c_off + ldc * i + j]) = FETCH_HALF4(ans[0]);
//                             }else if constexpr(M_CAL_FETCH_SIZE == 8){
//                                 FETCH_HALF8(C[c_off + ldc * i + j]) = FETCH_HALF8(ans[0]);
//                             }
//                         }
//                     }
//                 }
//             }
//         });
//     });
// }
