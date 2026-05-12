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