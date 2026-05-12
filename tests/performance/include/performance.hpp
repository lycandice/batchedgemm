#pragma once
#include "common.hpp"
#include "config.hpp"
#include "cuda_run.hpp"
#include "doctest.h"
#include "nanobench.h"

bool run_best_config(const Question &q, std::vector<float> &A,
                     std::vector<float> &B, std::vector<float> &C,
                     ankerl::nanobench::Bench &bench,
                     std::ostream &log_stream, double cuda_time);
