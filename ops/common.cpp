#include "common.hpp"

void random_vector(std::vector<half>& v, float low, float high) {
    static std::mt19937 gen(33);  // 固定种子，方便复现
    std::uniform_real_distribution<float> dist(low, high);

    for (auto& x : v) {
        x = static_cast<half>(dist(gen));
    }
}

void random_vector(std::vector<float> &v, float low, float high) {
    static std::mt19937 gen(1289); // 固定种子，方便复现
    std::uniform_real_distribution<float> dist(low, high);
    for (auto &x : v) {
        x = dist(gen);
    }
}

bool check_correctness(const std::vector<float> &out,
                       const std::vector<float> &ref, float atol,
                       float rtol) {
    if (out.size() != ref.size()) {
        std::cerr << "Size mismatch: " << out.size() << " vs " << ref.size()
                  << std::endl;
        return false;
    }

    size_t total = out.size();
    size_t correct = 0;

    for (size_t i = 0; i < total; ++i) {
        float diff = std::abs(out[i] - ref[i]);
        float tol = atol + rtol * std::abs(ref[i]);

        if (diff <= tol) {
            correct++;
        } else {
            std::cout << "Mismatch at index " << i << " | out = " << out[i]
                      << " | ref = " << ref[i] << " | diff = " << diff
                      << " | tol = " << tol << std::endl;
        }
    }

    // 总结信息
    std::cout << "----------------------------------" << std::endl;
    std::cout << "Total elements : " << total << std::endl;
    std::cout << "Correct        : " << correct << std::endl;
    std::cout << "Incorrect      : " << (total - correct) << std::endl;
    std::cout << "Accuracy       : " << (100.0 * correct / total) << " %"
              << std::endl;
    std::cout << "----------------------------------" << std::endl;

    return correct == total;
}

std::string demangle(const char *name) {
    int status = 0;
    std::unique_ptr<char, void (*)(void *)> res{
        abi::__cxa_demangle(name, nullptr, nullptr, &status), std::free};
    return (status == 0) ? res.get() : name;
}
