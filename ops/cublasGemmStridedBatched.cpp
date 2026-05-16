#include "cublasGemmStridedBatched_fp16.hpp"

// A B 均使用双缓冲
// template<typename CONFIG>
// void cublasGemmStridedBatched_fp16_model1(
//     sycl::queue* queue,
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
//     constexpr int STEP_M = TILE_K / LOAD_LOOPS_M;
//     constexpr int STEP_N = TILE_N / LOAD_LOOPS_N;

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
//         sycl::local_accessor<sycl::half, 3> As(
//             sycl::range<3>(2, TILE_K, TILE_M), cgh);
//         sycl::local_accessor<sycl::half, 3> Bs(
//             sycl::range<3>(2, TILE_K, TILE_N), cgh);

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

//             #pragma unroll
//             for(int i = 0; i < N_LEN; i++){
//                 #pragma unroll
//                 for(int j = 0; j < M_LEN; j++){
//                     reg_C[i][j] = 0;
//                 }
//             }

//             int write_stage = 0;
//             int m_offset = tid * M_LOAD_FETCH_SIZE;
//             int n_offset = tid * N_LOAD_FETCH_SIZE;
//             int loops_k = k / TILE_K;
//             // 预取第一个 tile
//             {
//                 // load B [N K]
//                 int b_gn = n0 + n_offset / TILE_K;
//                 int b_gk = n_offset % TILE_K;
//                 int b_off = block_z * strideB + b_gn * ldb + b_gk;
//                 int b_sn = n_offset / TILE_K;
//                 #pragma unroll
//                 for(int i = 0; i < LOAD_LOOPS_N; i++){
//                     auto v = load_half<N_LOAD_FETCH_SIZE>(B[b_off + ldb * i * STEP_N]);
//                     #pragma unroll
//                     for(int j = 0; j < N_LOAD_FETCH_SIZE; j++){
//                         Bs[0][b_gk + j][b_sn + i * STEP_N] = v[j];
//                     }
//                 }
//                 // load A [K M]
//                 {
//                     int a_gm = m0 + m_offset % TILE_M;
//                     int a_gk = m_offset / TILE_M;
//                     int a_off = block_z * strideA + a_gk * lda + a_gm;
//                     int a_sm = a_gm - m0;
//                     #pragma unroll
//                     for(int i = 0; i < LOAD_LOOPS_M; i++){
//                         auto v = load_half<M_LOAD_FETCH_SIZE>(A[a_off + lda * i * STEP_M]);
//                         store_half<M_LOAD_FETCH_SIZE>(As[0][a_gk + STEP_M * i][a_sm], v);
//                     }
//                 }
//                 item.barrier(sycl::access::fence_space::local_space);
//             }

//             for(int k_index = 0; k_index < loops_k; k_index++){
//                 int cal_stage = write_stage;
//                 write_stage ^= 1;
//                 // 预取下一个 tile
//                 if(k_index != loops_k - 1){
//                     int k_load_index = k_index + 1;
//                     // load B [N K]
//                     int b_sk = n_offset % TILE_K;
//                     int b_sn = n_offset / TILE_K;
//                     int b_gn = b_sn + n0;
//                     int b_gk = b_sk + k_load_index * TILE_K;
//                     int b_off = block_z * strideB + b_gn * ldb + b_gk;
//                     #pragma unroll
//                     for(int i = 0; i < LOAD_LOOPS_N; i++){
//                         auto v = load_half<N_LOAD_FETCH_SIZE>(B[b_off + ldb * i * STEP_N]);
//                         #pragma unroll
//                         for(int j = 0; j < N_LOAD_FETCH_SIZE; j++){
//                             Bs[write_stage][b_sk + j][b_sn + i * STEP_N] = v[j];
//                         }
//                     }
//                     // load A [K M]
//                     {
//                         int a_sm = m_offset % TILE_M;
//                         int a_gm = a_sm + m0;
//                         int a_sk = m_offset / TILE_M;
//                         int a_gk = a_sk + k_load_index * TILE_K;
//                         int a_off = block_z * strideA + a_gk * lda + a_gm;
//                         #pragma unroll
//                         for(int i = 0; i < LOAD_LOOPS_M; i++){
//                             auto v = load_half<M_LOAD_FETCH_SIZE>(A[a_off + lda * i * STEP_M]);
//                             store_half<M_LOAD_FETCH_SIZE>(As[0][a_sk + STEP_M * i][a_sm], v);
//                         }
//                     }
//                 }
//                 // 计算
//                 int atile_index = tm * M_LEN;
//                 int btile_index = tn * N_LEN;
//                 for(int k_tile_index = 0; k_tile_index < TILE_K; k_tile_index++){
//                     // FETCH A
//                     #pragma unroll
//                     for(int i = 0; i < M_LEN; i += M_CAL_FETCH_SIZE){
//                         auto v = load_half<M_CAL_FETCH_SIZE>(As[cal_stage][k_tile_index][atile_index + i]);
//                         auto v_ = v.template convert<float>();
//                         #pragma unroll
//                         for(int j = 0; j < M_CAL_FETCH_SIZE; j++)
//                             reg_A[i + j] = v_[j];
//                     }
//                     // FETCH B
//                     #pragma unroll
//                     for(int i = 0; i < N_LEN; i += N_CAL_FETCH_SIZE){
//                         auto v = load_half<N_CAL_FETCH_SIZE>(Bs[cal_stage][k_tile_index][btile_index + i]);
//                         auto v_ = v.template convert<float>();
//                         #pragma unroll
//                         for(int j = 0; j < N_CAL_FETCH_SIZE; j++)
//                             reg_B[i + j] = v_[j];
//                     }
//                     // 计算
//                     #pragma unroll
//                     for(int i = 0; i < N_LEN; i++){
//                         #pragma unroll
//                         for(int j = 0; j < M_LEN; j++){
//                             reg_C[i][j] = reg_C[i][j] + reg_A[j] * reg_B[i];
//                         }
//                     }
//                     // 同步
//                     item.barrier(sycl::access::fence_space::local_space);
//                 }
//                 // 写回
//                 int c_gn = n0 + tn * N_LEN;
//                 int c_gm = m0 + tm * M_LEN;
//                 int c_off = block_z * strideC + c_gn * ldc + c_gm;
//                 #pragma unroll
//                 for(int i = 0; i < N_LEN; i++){
//                     #pragma unroll
//                     for(int j = 0; j < M_LEN; j += M_CAL_FETCH_SIZE){
//                         sycl::half ans[M_CAL_FETCH_SIZE];
//                         #pragma unroll
//                         for(int k = 0; k < M_CAL_FETCH_SIZE; k++)
//                             ans[k] = static_cast<sycl::half>(reg_C[i][j+k]);
//                         if constexpr(M_CAL_FETCH_SIZE == 2){
//                             FETCH_HALF2(C[c_off + ldc * i + j]) = FETCH_HALF2(ans[0]);
//                         }else if constexpr(M_CAL_FETCH_SIZE == 4){
//                             FETCH_HALF4(C[c_off + ldc * i + j]) = FETCH_HALF4(ans[0]);
//                         }else if constexpr(M_CAL_FETCH_SIZE == 8){
//                             FETCH_HALF8(C[c_off + ldc * i + j]) = FETCH_HALF8(ans[0]);
//                         }
//                     }
//                 }
//             }
//         });
//     });
// }



