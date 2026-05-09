#pragma once
#include "common.hpp"
#include <vector>

struct GemmConfig {
    int batch = 1;
    int M, N, K;
    long long strideA = 0;
    long long strideB = 0;
    long long strideC = 0;
    int transa = 0;
    int transb = 0;
    float alpha = 1.0;
    float beta = 0.0;
};

std::vector<GemmConfig> load_gemm_config(const std::string &path);