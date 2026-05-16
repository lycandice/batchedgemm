#include <algorithm>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "config.hpp"

namespace {

constexpr int DEFAULT_M = 32;
constexpr int DEFAULT_N = 32;
constexpr int DEFAULT_K = 64;
constexpr int DEFAULT_THREADS = 256;
constexpr int DOUBLE_BUFFER_MODEL = 1;
constexpr int FLOAT_BYTES = 4;
constexpr int HALF_BYTES = 2;
constexpr int MAX_SHARED_MEMORY_KB = 64;
constexpr int MIN_TILE_DIM = 8;
constexpr size_t CONFIG_PACK_SIZE = 200;

// 生成双缓冲版本的 brief 配置列表。
std::vector<std::string> generate_config_db(int M, int N, int K,
                                            int THREAD_NUM) {
    std::vector<std::string> configs;

    // Config 的模板参数顺序：
    // TILE_M, TILE_N, TILE_K, SUB_TILE_M, SUB_TILE_N, SUB_TILE_K,
    // M_LEN, M_LOAD_FETCH_SIZE, N_LOAD_FETCH_SIZE, M_CAL_FETCH_SIZE,
    // N_CAL_FETCH_SIZE。
    auto format_config = [](int tm, int tn, int tk, int mlen, int mload,
                            int nload, int mcal, int ncal) {
        std::ostringstream oss;
        oss << "    Config<" << tm << "," << tn << "," << tk << ","
            << "0,0,0," << mlen << "," << mload << "," << nload << ","
            << mcal << "," << ncal << ">";
        return oss.str();
    };

    auto collect_pow2_divisors = [](int value, int begin) {
        std::vector<int> values;
        for (int i = begin; i <= value; i *= 2) {
            if (value % i == 0) {
                values.push_back(i);
            }
        }
        return values;
    };

    // 计算和加载路径一次最多向量化 4 个 float，优先选择能整除工作量的最宽 fetch。
    auto pick_fetch_size = [](int len) {
        for (int fetch : {4, 2, 1}) {
            if (len % fetch == 0) {
                return fetch;
            }
        }
        return 0;
    };

    auto pick_load_fetch_size = [&](int dim_a, int dim_b) {
        int elements = dim_a * dim_b;
        if (elements % THREAD_NUM != 0) {
            return 0;
        }

        int per_thread = elements / THREAD_NUM;
        for (int fetch : {4, 2, 1}) {
            if (per_thread % fetch != 0) {
                continue;
            }

            int loops = per_thread / fetch;
            if (loops > 0 && dim_a % loops == 0 && dim_b % loops == 0) {
                return fetch;
            }
        }
        return 0;
    };

    auto pick_brief_m_len = [](int cal_num) {
        if (cal_num >= 64) {
            return 8;
        }
        if (cal_num >= 4) {
            return 4;
        }
        return cal_num;
    };

    auto m_tile_values = collect_pow2_divisors(M, MIN_TILE_DIM);
    auto n_tile_values = collect_pow2_divisors(N, MIN_TILE_DIM);
    auto k_tile_values = collect_pow2_divisors(K, MIN_TILE_DIM);

    for (int tm : m_tile_values) {
        for (int tn : n_tile_values) {
            for (int tk : k_tile_values) {
                // 双缓冲版本只枚举分块 K；完整 K 留给非双缓冲模型。
                if (tk == K) {
                    continue;
                }

                // A/B 两块 tile 至少要能覆盖所有线程，否则会有空线程参与加载。
                if (tm * tk < THREAD_NUM || tn * tk < THREAD_NUM) {
                    continue;
                }

                // 双缓冲需要为 A 和 B 各保留两份 float tile。
                int shared_memory_kb =
                    2 * FLOAT_BYTES * (tm * tk + tn * tk) / 1024;
                if (shared_memory_kb > MAX_SHARED_MEMORY_KB) {
                    continue;
                }

                int cal_area = tm * tn;
                if (cal_area % THREAD_NUM != 0) {
                    continue;
                }

                int cal_num = cal_area / THREAD_NUM;
                if (cal_num == 0) {
                    continue;
                }

                int mload = pick_load_fetch_size(tm, tk);
                int nload = pick_load_fetch_size(tn, tk);
                if (mload == 0 || nload == 0) {
                    continue;
                }

                // brief 模式只保留一个代表性的 M/N 计算拆法，减少后续编译量。
                int mlen = pick_brief_m_len(cal_num);
                if (cal_num % mlen != 0) {
                    continue;
                }

                int nlen = cal_num / mlen;
                int mcal = pick_fetch_size(mlen);
                int ncal = pick_fetch_size(nlen);
                if (mcal == 0 || ncal == 0) {
                    continue;
                }

                configs.push_back(
                    format_config(tm, tn, tk, mlen, mload, nload, mcal, ncal));
            }
        }
    }

    return configs;
}

std::vector<std::string> generate_config_db_fp16(int M, int N, int K,
                                                 int THREAD_NUM) {
    std::vector<std::string> configs;

    auto format_config = [](int tm, int tn, int tk, int mlen, int mload,
                            int nload, int mcal, int ncal) {
        std::ostringstream oss;
        oss << "    Config<" << tm << "," << tn << "," << tk << ","
            << "0,0,0," << mlen << "," << mload << "," << nload << ","
            << mcal << "," << ncal << ">";
        return oss.str();
    };

    auto pick_fetch_size = [](int len) {
        for (int fetch : {8, 4, 2, 1}) {
            if (len % fetch == 0) {
                return fetch;
            }
        }
        return 0;
    };

    auto pick_load_fetch_size = [&](int dim_a, int dim_b) {
        int elements = dim_a * dim_b;
        for (int fetch : {8, 4, 2}) {
            int work_per_loop = THREAD_NUM * fetch;
            if (elements % work_per_loop != 0) {
                continue;
            }

            int loops = elements / work_per_loop;
            if (loops > 0 && dim_a % loops == 0 && dim_b % loops == 0) {
                return fetch;
            }
        }
        return 0;
    };

    auto collect_pow2_divisors = [](int value, int begin) {
        std::vector<int> values;
        for (int i = begin; i <= value; i *= 2) {
            if (value % i == 0) {
                values.push_back(i);
            }
        }
        return values;
    };

    int tm = M;
    int tn = N;
    auto k_tile_values = collect_pow2_divisors(K, MIN_TILE_DIM);

    int cal_area = tm * tn;
    int cal_num = cal_area / THREAD_NUM;
    if (cal_area % THREAD_NUM != 0 || cal_num == 0) {
        return configs;
    }

    for (int tk : k_tile_values) {
        // 双缓冲版本只枚举分块 K；完整 K 留给非双缓冲模型。
        if (tk == K) {
            continue;
        }

        if (tm * tk < THREAD_NUM || tn * tk < THREAD_NUM) {
            continue;
        }

        int shared_memory_kb = 2 * HALF_BYTES * (tm * tk + tn * tk) / 1024;
        if (shared_memory_kb > MAX_SHARED_MEMORY_KB) {
            continue;
        }

        int mload = pick_load_fetch_size(tm, tk);
        int nload = pick_load_fetch_size(tn, tk);
        if (mload == 0 || nload == 0) {
            continue;
        }

        for (int mlen : {4, 8}) {
            if (cal_num % mlen != 0 || tm % mlen != 0) {
                continue;
            }

            int nlen = cal_num / mlen;
            int mcal = pick_fetch_size(mlen);
            int ncal = pick_fetch_size(nlen);
            if (mcal == 0 || ncal == 0) {
                continue;
            }

            configs.push_back(
                format_config(tm, tn, tk, mlen, mload, nload, mcal, ncal));
        }
    }

    return configs;
}

} // 匿名命名空间

int main(int argc, char **argv) {
    int M = DEFAULT_M;
    int N = DEFAULT_N;
    int K = DEFAULT_K;
    int THREAD_NUM = DEFAULT_THREADS;
    int model = DOUBLE_BUFFER_MODEL;

    if (argc >= 5) {
        M = std::stoi(argv[1]);
        N = std::stoi(argv[2]);
        K = std::stoi(argv[3]);
        THREAD_NUM = std::stoi(argv[4]);
    }
    if (argc >= 6) {
        model = std::stoi(argv[5]);
    }

    if (model != DOUBLE_BUFFER_MODEL) {
        std::cerr << "当前 generate_config 只支持双缓冲版本，model 固定为 "
                  << DOUBLE_BUFFER_MODEL << std::endl;
        model = DOUBLE_BUFFER_MODEL;
    }

#ifdef GENERATE_CONFIG_FP16
    auto configs = generate_config_db_fp16(M, N, K, THREAD_NUM);
#else
    auto configs = generate_config_db(M, N, K, THREAD_NUM);
#endif

    std::ostringstream name_stream;
    name_stream << "db_t" << THREAD_NUM << "_M" << M << "N" << N << "K" << K;
#ifdef GENERATE_CONFIG_FP16
    name_stream << "_fp16";
#endif
    std::string config_name = name_stream.str();

    std::ofstream fout("config.log");
    size_t total = configs.size();
    size_t num_packs = (total + CONFIG_PACK_SIZE - 1) / CONFIG_PACK_SIZE;

    // 每个分包单独生成一个 ConfigList，方便自动调优分批启用模板实例化。
    for (size_t p = 0; p < num_packs; ++p) {
        size_t begin = p * CONFIG_PACK_SIZE;
        size_t end = std::min(begin + CONFIG_PACK_SIZE, total);
        std::string pack_name = config_name;
        if (num_packs > 1) {
            pack_name += "_pack" + std::to_string(p);
        }

        fout << "using " << pack_name << " = ConfigList<\n";

        for (size_t i = begin; i < end; ++i) {
            fout << configs[i] << (i + 1 == end ? "\n" : ",\n");
        }

        fout << ">;\n\n";
    }

    std::cout << "Generated: " << config_name << " configs = " << total
              << ", packs = " << num_packs << std::endl;
    return 0;
}
