
#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "test.hpp"

std::vector<GemmConfig> configs;

namespace {

std::string find_gemm_config_path() {
    for (const char *path :
         {"tests/correctness/gemm.conf", "../tests/correctness/gemm.conf"}) {
        std::ifstream fin(path);
        if (fin) {
            return path;
        }
    }
    return "../tests/correctness/gemm.conf";
}

} // namespace

int main(int argc, char **argv) {
    doctest::Context context;
    context.setOption("no-capture", true);
    context.applyCommandLine(argc, argv);
    configs = load_gemm_config(find_gemm_config_path());
    int result = context.run();
    return result;
}

std::vector<GemmConfig> load_gemm_config(const std::string &path) {
    std::ifstream fin(path);
    std::vector<GemmConfig> configs;

    if (!fin) {
        throw std::runtime_error("cannot open config file");
    }

    GemmConfig current{};
    bool in_case = false;
    std::string line;

    while (std::getline(fin, line)) {
        // 去空白
        line.erase(0, line.find_first_not_of(" \t"));
        if (line.empty() || line[0] == '#')
            continue;

        // section
        if (line.front() == '[' && line.back() == ']') {
            if (in_case)
                configs.push_back(current);

            current = GemmConfig{};
            in_case = true;
            continue;
        }

        // key = value
        auto pos = line.find('=');
        if (pos == std::string::npos)
            continue;

        std::string key = line.substr(0, pos);
        std::string value = line.substr(pos + 1);

        auto trim = [](std::string &s) {
            s.erase(0, s.find_first_not_of(" \t"));
            s.erase(s.find_last_not_of(" \t") + 1);
        };

        trim(key);
        trim(value);

        if (key == "batch")
            current.batch = std::stoi(value);
        else if (key == "M")
            current.M = std::stoi(value);
        else if (key == "N")
            current.N = std::stoi(value);
        else if (key == "K")
            current.K = std::stoi(value);
        else if (key == "strideA")
            current.strideA = std::stoll(value);
        else if (key == "strideB")
            current.strideB = std::stoll(value);
        else if (key == "strideC")
            current.strideC = std::stoll(value);
        else if (key == "transa")
            current.transa = std::stoi(value);
        else if (key == "transb")
            current.transb = std::stoi(value);
        else if (key == "alpha")
            current.alpha = std::stof(value);
        else if (key == "beta")
            current.beta = std::stof(value);
    }

    if (in_case)
        configs.push_back(current);

    return configs;
}
