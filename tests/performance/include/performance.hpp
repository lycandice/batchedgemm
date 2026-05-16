#pragma once
#include "common.hpp"
#include "config.hpp"
#include "cuda_run.hpp"
#include "doctest.h"
#include "nanobench.h"

#include <string>

struct BestConfigRunResult {
    int batch = 0;
    int M = 0;
    int N = 0;
    int K = 0;
    bool found = false;
    std::string best_config;
    double percent_of_cuda = 0.0;
};

BestConfigRunResult run_best_config(const Question &q, std::vector<float> &A,
                                    std::vector<float> &B,
                                    std::vector<float> &C,
                                    ankerl::nanobench::Bench &bench,
                                    double cuda_time);

BestConfigRunResult run_best_config(const Question &q, std::vector<half> &A,
                                    std::vector<half> &B,
                                    std::vector<half> &C,
                                    ankerl::nanobench::Bench &bench,
                                    double cuda_time);
