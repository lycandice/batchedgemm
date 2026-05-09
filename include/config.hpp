#include "common.hpp"

// 调优参数
template<
    int TILE_M_,
    int TILE_N_,
    int TILE_K_,
    int SUB_TILE_M_,
    int SUB_TILE_N_,
    int SUB_TILE_K_,
    int M_LEN_,
    int M_LOAD_FETCH_SIZE_,
    int N_LOAD_FETCH_SIZE_,
    int M_CAL_FETCH_SIZE_,
    int N_CAL_FETCH_SIZE_
>
struct Config {
    static constexpr int TILE_M = TILE_M_;
    static constexpr int TILE_N = TILE_N_;
    static constexpr int TILE_K = TILE_K_;
    static constexpr int SUB_TILE_M = SUB_TILE_M_;
    static constexpr int SUB_TILE_N = SUB_TILE_N_;
    static constexpr int SUB_TILE_K = SUB_TILE_K_;

    static constexpr int M_LEN = M_LEN_;
    static constexpr int M_LOAD_FETCH_SIZE = M_LOAD_FETCH_SIZE_;
    static constexpr int N_LOAD_FETCH_SIZE = N_LOAD_FETCH_SIZE_;
    static constexpr int M_CAL_FETCH_SIZE  = M_CAL_FETCH_SIZE_;
    static constexpr int N_CAL_FETCH_SIZE  = N_CAL_FETCH_SIZE_;
};

template<typename... Cs>
struct ConfigList {};

using model1_fp32_M32N32K64_pack0 =
    ConfigList<Config<8, 32, 32, 0, 0, 0, 1, 1, 4, 1, 1>,
               Config<8, 32, 64, 0, 0, 0, 1, 2, 4, 1, 1>,
               Config<16, 16, 16, 0, 0, 0, 1, 1, 1, 1, 1>,
               Config<16, 16, 32, 0, 0, 0, 1, 2, 2, 1, 1>,
               Config<16, 16, 64, 0, 0, 0, 1, 4, 4, 1, 1>,
               Config<16, 32, 16, 0, 0, 0, 1, 1, 2, 1, 2>,
               Config<16, 32, 16, 0, 0, 0, 2, 1, 2, 2, 1>,
               Config<16, 32, 32, 0, 0, 0, 1, 2, 4, 1, 2>,
               Config<16, 32, 32, 0, 0, 0, 2, 2, 4, 2, 1>,
               Config<16, 32, 64, 0, 0, 0, 1, 4, 4, 1, 2>,
               Config<16, 32, 64, 0, 0, 0, 2, 4, 4, 2, 1>,
               Config<32, 8, 32, 0, 0, 0, 1, 4, 1, 1, 1>,
               Config<32, 8, 64, 0, 0, 0, 1, 4, 2, 1, 1>,
               Config<32, 16, 16, 0, 0, 0, 1, 2, 1, 1, 2>,
               Config<32, 16, 16, 0, 0, 0, 2, 2, 1, 2, 1>,
               Config<32, 16, 32, 0, 0, 0, 1, 4, 2, 1, 2>,
               Config<32, 16, 32, 0, 0, 0, 2, 4, 2, 2, 1>,
               Config<32, 16, 64, 0, 0, 0, 1, 4, 4, 1, 2>,
               Config<32, 16, 64, 0, 0, 0, 2, 4, 4, 2, 1>,
               Config<32, 32, 8, 0, 0, 0, 1, 1, 1, 1, 4>,
               Config<32, 32, 8, 0, 0, 0, 2, 1, 1, 2, 2>,
               Config<32, 32, 8, 0, 0, 0, 4, 1, 1, 4, 1>,
               Config<32, 32, 16, 0, 0, 0, 1, 2, 2, 1, 4>,
               Config<32, 32, 16, 0, 0, 0, 2, 2, 2, 2, 2>,
               Config<32, 32, 16, 0, 0, 0, 4, 2, 2, 4, 1>,
               Config<32, 32, 32, 0, 0, 0, 1, 4, 4, 1, 4>,
               Config<32, 32, 32, 0, 0, 0, 2, 4, 4, 2, 2>,
               Config<32, 32, 32, 0, 0, 0, 4, 4, 4, 4, 1>,
               Config<32, 32, 64, 0, 0, 0, 1, 4, 4, 1, 4>,
               Config<32, 32, 64, 0, 0, 0, 2, 4, 4, 2, 2>,
               Config<32, 32, 64, 0, 0, 0, 4, 4, 4, 4, 1>>;

using model2_fp32_M32N32K64_pack0 =
    ConfigList<Config<8, 32, 64, 0, 0, 0, 1, 2, 4, 1, 1>,
               Config<16, 16, 64, 0, 0, 0, 1, 4, 4, 1, 1>,
               Config<16, 32, 64, 0, 0, 0, 1, 4, 4, 1, 2>,
               Config<16, 32, 64, 0, 0, 0, 2, 4, 4, 2, 1>,
               Config<32, 8, 64, 0, 0, 0, 1, 4, 2, 1, 1>,
               Config<32, 16, 64, 0, 0, 0, 1, 4, 4, 1, 2>,
               Config<32, 16, 64, 0, 0, 0, 2, 4, 4, 2, 1>,
               Config<32, 32, 64, 0, 0, 0, 1, 4, 4, 1, 4>,
               Config<32, 32, 64, 0, 0, 0, 2, 4, 4, 2, 2>,
               Config<32, 32, 64, 0, 0, 0, 4, 4, 4, 4, 1>>;