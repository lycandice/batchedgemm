#include <algorithm>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include "config.hpp"

#define MEMORY_LIMIT 64

constexpr int DEFAULT_MODEL = 1;
constexpr int DEFAULT_M = 128;
constexpr int DEFAULT_N = 128;
constexpr int DEFAULT_K = 128;
constexpr int DEFAULT_THREADS = 128;
constexpr const char *DEFAULT_LEVEL = "brief";

std::string make_model_name(std::string head, int M, int N, int K) {
    std::ostringstream oss;
    oss << head << "M" << M << "N" << N << "K" << K;
    return oss.str();
}

std::string gen_config(int tm, int tn, int tk, int mlen, int mload, int nload,
                       int mcal, int ncal) {
    std::ostringstream oss;
    oss << "    Config<" << tm << "," << tn << "," << tk << ","
        << "0,0,0," << mlen << "," << mload << "," << nload << "," << mcal
        << "," << ncal << ">";
    return oss.str();
}

std::string gen_config_model3(int tm, int tn, int tk, int stm, int stn, int stk,
                              int mlen, int mload, int nload, int mcal,
                              int ncal) {
    std::ostringstream oss;
    oss << "    Config<" << tm << "," << tn << "," << tk << "," << stm << ","
        << stn << "," << stk << "," << mlen << "," << mload << "," << nload
        << "," << mcal << "," << ncal << ">";
    return oss.str();
}

std::vector<int> collect_pow2_divisors(int value, int begin = 8) {
    std::vector<int> values;
    for (int i = begin; i <= value; i *= 2) {
        if (value % i == 0) {
            values.push_back(i);
        }
    }
    return values;
}

std::vector<int> collect_pow2_factors(int value) {
    std::vector<int> values;
    for (int i = 1; i <= value; i *= 2) {
        if (value % i == 0) {
            values.push_back(i);
        }
    }
    return values;
}

int pick_cal_fetch_size(int len) {
    for (int fetch : {4, 2, 1}) {
        if (len % fetch == 0) {
            return fetch;
        }
    }
    return 0;
}

int pick_brief_m_len(int num) {
    if (num >= 64) {
        return 8;
    }
    if (num >= 4) {
        return 4;
    }
    return num;
}

int pick_load_fetch_size(int dim_a, int dim_b, int threads) {
    int elements = dim_a * dim_b;
    if (elements % threads != 0) {
        return 0;
    }

    int per_thread = elements / threads;
    for (int fetch : {4, 2, 1}) {
        if (per_thread % fetch != 0) {
            continue;
        }
        int loops = per_thread / fetch;
        if (loops == 0) {
            continue;
        }
        if (dim_a % loops == 0 && dim_b % loops == 0) {
            return fetch;
        }
    }
    return 0;
}

void append_configs_by_mlen(std::vector<std::string> &res, int tm, int tn,
                            int tk, int cal_num, int mload, int nload,
                            bool brief) {
    if (brief) {
        int mlen = pick_brief_m_len(cal_num);
        if (cal_num % mlen != 0) {
            return;
        }
        int nlen = cal_num / mlen;
        int mcal = pick_cal_fetch_size(mlen);
        int ncal = pick_cal_fetch_size(nlen);
        if (mcal == 0 || ncal == 0) {
            return;
        }
        res.push_back(
            gen_config(tm, tn, tk, mlen, mload, nload, mcal, ncal));
        return;
    }

    for (int mlen : collect_pow2_factors(cal_num)) {
        int nlen = cal_num / mlen;
        int mcal = pick_cal_fetch_size(mlen);
        int ncal = pick_cal_fetch_size(nlen);
        if (mcal == 0 || ncal == 0) {
            continue;
        }
        res.push_back(
            gen_config(tm, tn, tk, mlen, mload, nload, mcal, ncal));
    }
}

void append_configs_by_mlen_model3(std::vector<std::string> &res, int tm,
                                   int tn, int tk, int stm, int stn, int stk,
                                   int cal_num, int mload, int nload,
                                   bool brief) {
    auto append_one = [&](int mlen) {
        if (cal_num % mlen != 0) {
            return;
        }
        int nlen = cal_num / mlen;
        int mcal = pick_cal_fetch_size(mlen);
        int ncal = pick_cal_fetch_size(nlen);
        if (mcal == 0 || ncal == 0) {
            return;
        }
        int reg_num = cal_num + mlen + nlen;
        if (reg_num > 128) {
            return;
        }
        res.push_back(gen_config_model3(tm, tn, tk, stm, stn, stk, mlen, mload,
                                        nload, mcal, ncal));
    };

    if (brief) {
        append_one(pick_brief_m_len(cal_num));
        return;
    }

    for (int mlen : collect_pow2_factors(cal_num)) {
        append_one(mlen);
    }
}

std::vector<std::string> generate_config_model12_fp32(int M, int N, int K,
                                                      bool full_k,
                                                      int memory_bytes_per_ab,
                                                      bool brief,
                                                      int threads) {
    std::vector<std::string> res;
    auto m_tile_values = collect_pow2_divisors(M);
    auto n_tile_values = collect_pow2_divisors(N);
    auto k_tile_values =
        full_k ? std::vector<int>{K} : collect_pow2_divisors(K);

    for (int tm : m_tile_values) {
        for (int tn : n_tile_values) {
            for (int tk : k_tile_values) {
                if (!full_k && tk == K) {
                    continue;
                }
                if (tm * tk < threads || tn * tk < threads) {
                    continue;
                }

                int memory =
                    memory_bytes_per_ab * (tm * tk + tn * tk) / 1024;
                if (memory > MEMORY_LIMIT) {
                    continue;
                }

                int cal_area = tm * tn;
                if (cal_area % threads != 0) {
                    continue;
                }
                int cal_num = cal_area / threads;
                if (cal_num == 0) {
                    continue;
                }

                int mload = pick_load_fetch_size(tm, tk, threads);
                int nload = pick_load_fetch_size(tn, tk, threads);
                if (mload == 0 || nload == 0) {
                    continue;
                }

                append_configs_by_mlen(res, tm, tn, tk, cal_num, mload, nload,
                                       brief);
            }
        }
    }
    return res;
}

std::vector<std::string> generate_config_model1_fp32(int M, int N, int K,
                                                     bool brief,
                                                     int threads) {
    constexpr int kDoubleBufferedFloatBytes = 2 * 4;
    return generate_config_model12_fp32(M, N, K, false,
                                        kDoubleBufferedFloatBytes, brief,
                                        threads);
}

std::vector<std::string> generate_config_model2_fp32(int M, int N, int K,
                                                     bool brief) {
    constexpr int kSingleBufferedFloatBytes = 4;
    return generate_config_model12_fp32(M, N, K, true,
                                        kSingleBufferedFloatBytes, brief, 256);
}

std::vector<std::string> generate_config_model3_fp32(int M, int N, int K,
                                                     bool brief) {
    std::vector<std::string> res;
    auto m_tile_values = collect_pow2_divisors(M);
    auto n_tile_values = collect_pow2_divisors(N);

    for (int tm : m_tile_values) {
        if (tm != 128 && tm != 256) {
            continue;
        }
        for (int tn : n_tile_values) {
            if (tn != 128 && tn != 256) {
                continue;
            }
            int tk = K;
            auto sub_m_values = collect_pow2_divisors(tm);
            auto sub_n_values = collect_pow2_divisors(tn);
            auto sub_k_values = collect_pow2_divisors(tk);

            for (int stm : sub_m_values) {
                for (int stn : sub_n_values) {
                    if (stm * stn < 256) {
                        continue;
                    }

                    for (int stk : sub_k_values) {
                        if (stm * stk < 256 || stn * tk < 256) {
                            continue;
                        }

                        int memory =
                            4 * (2 * stm * stk + tk * stn) / 1024;
                        if (memory > MEMORY_LIMIT) {
                            continue;
                        }

                        int cal_num = stm * stn / 256;
                        if (cal_num == 0) {
                            continue;
                        }

                        int mload = pick_load_fetch_size(stm, stk, 256);
                        int nload = pick_load_fetch_size(stn, tk, 256);
                        if (mload == 0 || nload == 0) {
                            continue;
                        }

                        append_configs_by_mlen_model3(
                            res, tm, tn, tk, stm, stn, stk, cal_num, mload,
                            nload, brief);
                    }
                }
            }
        }
    }

    return res;
}

void generate_configs_fp32(int M, int N, int K, int model, bool brief,
                           int threads) {
    std::string head = "model" + std::to_string(model);
    if (model == 1 && threads != 256) {
        head += "_t" + std::to_string(threads);
    }
    head += "_fp32_";
    std::string model_name = make_model_name(head, M, N, K);
    std::ofstream fout("config.log");
    std::vector<std::string> configs;
    if (model == 1) {
        configs = generate_config_model1_fp32(M, N, K, brief, threads);
    } else if (model == 2) {
        configs = generate_config_model2_fp32(M, N, K, brief);
    } else if (model == 3) {
        configs = generate_config_model3_fp32(M, N, K, brief);
    } else {
        std::cerr << "Unsupported model " << model << ", fallback to model "
                  << DEFAULT_MODEL << std::endl;
        model = DEFAULT_MODEL;
        threads = DEFAULT_THREADS;
        head = "model" + std::to_string(model) + "_t" +
               std::to_string(threads) + "_fp32_";
        model_name = make_model_name(head, M, N, K);
        configs = generate_config_model1_fp32(M, N, K, brief, threads);
    }

    const size_t PACK_SIZE = 200;
    size_t total = configs.size();
    size_t num_packs = (total + PACK_SIZE - 1) / PACK_SIZE;

    // 每个 pack 单独生成一个 ConfigList
    for (size_t p = 0; p < num_packs; ++p) {
        size_t begin = p * PACK_SIZE;
        size_t end = std::min(begin + PACK_SIZE, total);

        fout << "using " << model_name << "_pack" << p
             << " = ConfigList<\n";

        for (size_t i = begin; i < end; ++i) {
            fout << configs[i];
            if (i + 1 != end)
                fout << ",\n";
            else
                fout << "\n";
        }

        fout << ">;\n\n";
    }

    std::cout << "Generated: " << model_name << " configs = " << total
              << ", packs = " << num_packs << std::endl;
}




int main(int argc, char **argv) {
    int M = DEFAULT_M;
    int N = DEFAULT_N;
    int K = DEFAULT_K;
    int model = DEFAULT_MODEL;
    int threads = DEFAULT_THREADS;
    std::string level = DEFAULT_LEVEL;
    bool brief = true;

    if (argc >= 5) {
        M = std::stoi(argv[1]);
        N = std::stoi(argv[2]);
        K = std::stoi(argv[3]);
        model = std::stoi(argv[4]);
    }
    if (argc >= 6) {
        level = argv[5];
    }
    if (argc >= 7) {
        threads = std::stoi(argv[6]);
    }

    if (level != "brief") {
        std::cerr << "Only brief config generation is supported, fallback to "
                  << DEFAULT_LEVEL << std::endl;
        level = DEFAULT_LEVEL;
    }

    generate_configs_fp32(M, N, K, model, brief, threads);
    return 0;
}
