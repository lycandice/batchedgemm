#define ANKERL_NANOBENCH_IMPLEMENT
// #define NANOBENCH_ERROR_PRINT
#include "nanobench.h"
#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "common.hpp"

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

std::vector<std::vector<int>> configs = {
    {32, 32, 64},   {32, 32, 128},   {64, 64, 64},   {64, 64, 128},
    {128, 128, 64}, {128, 128, 128}, {256, 256, 64}, {256, 256, 128}};

int32_t warmup = 100; // 预热执行次数
int32_t epochs = 100; // 正式执行次数


int main(int argc, char **argv) {
    doctest::Context context;
    // defaults
    context.addFilter("test-case-exclude", "*math*");
    context.setOption("abort-after", 5);
    context.setOption("order-by", "name");
    context.applyCommandLine(argc, argv);

    // overrides
    context.setOption("no-breaks", true);
    std::cout << "benchmark params :" << std::endl;
    std::cout << "--------- warmup : " << warmup << std::endl;
    std::cout << "--------- epochs : " << epochs << std::endl;

    int res = context.run(); // run

    if (context.shouldExit())
        return res;
    int client_stuff_return_code = 0;
    return res + client_stuff_return_code;
}

