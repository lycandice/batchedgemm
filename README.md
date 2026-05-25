
# batchedgemm

`batchedgemm` 是一个面向 NVIDIA GPU 的 Strided Batched GEMM 实验项目。项目使用 Intel oneAPI DPC++/SYCL 编写自定义 GEMM kernel，并使用 CUDA Runtime 与 cuBLAS 作为参考实现、正确性基准和性能对照。

当前代码主要覆盖 FP32 与 FP16 的 `GemmStridedBatched` 场景，支持通过模板配置枚举不同 tile、线程数、向量化加载宽度和计算分配方式，用于正确性验证、性能测试和自动调优。

## 项目特点

- 使用 SYCL CUDA 后端生成 NVIDIA GPU 代码。
- 以 cuBLAS `cublasSgemmStridedBatched` / `cublasHgemmStridedBatched` 作为参考。
- 提供 FP32 与 FP16 两套自定义 kernel。
- 使用 `Config` / `ConfigList` 组织大量编译期调优参数。
- 使用 doctest 编写正确性与性能测试入口。
- 使用 nanobench 统计性能，并输出相对 cuBLAS 的比例。
- 提供配置生成器，辅助生成可调优的 `ConfigList`。

## 目录结构

```text
.
├── CMakeLists.txt
├── autotune/
│   ├── CMakeLists.txt
│   ├── autotune_fp16.cpp
│   └── autotune_fp32.cpp
├── cuda/
│   └── cuda_run.cpp
├── include/
│   ├── common.hpp
│   ├── config.hpp
│   ├── config_candidate.hpp
│   ├── config_candidate_fp16.hpp
│   ├── cuda_run.hpp
│   ├── cublasGemmStridedBatched_fp16.hpp
│   ├── cublasGemmStridedBatched_fp32.hpp
│   ├── sycl_run.hpp
│   └── test.hpp
├── ops/
│   ├── common.cpp
│   └── cublasGemmStridedBatched.cpp
├── plugins/
├── scripts/
├── tests/
│   ├── correctness/
│   ├── generate_config/
│   └── performance/
└── tool/
    ├── doctest.h
    └── nanobench.h
```

## 环境要求

项目依赖以下工具和库：

- CMake 3.17 或更高版本。
- 支持 `-fsycl` 的 C++17 编译器，默认优先查找 `icpx`。
- Intel oneAPI DPC++/C++ Compiler。
- NVIDIA CUDA Toolkit。
- CUDA Runtime。
- cuBLAS。
- 一块支持目标架构的 NVIDIA GPU。

顶层 CMake 默认使用 NVIDIA CUDA SYCL 后端：

```text
-fsycl -fsycl-targets=nvptx64-nvidia-cuda
```

默认 GPU 架构是 `sm_86`，其他 GPU 可以通过 `BATCHEDGEMM_CUDA_ARCH` 修改。

> 注意：CMake 中已经提示 CUDA 13 与 `icpx 2024.2` 的 `fatbinary` 组合可能出现 `Unknown option '-image'` 问题。若遇到该问题，建议使用 CUDA 12.x，并通过 `BATCHEDGEMM_CUDA_ROOT` 指定 CUDA Toolkit 路径。

## 构建

推荐从干净的 `build` 目录配置：

```bash
cmake -S . -B build -DCMAKE_CXX_COMPILER=$(command -v icpx)
cmake --build build -j
```

如果需要指定 GPU 架构：

```bash
cmake -S . -B build \
  -DCMAKE_CXX_COMPILER=$(command -v icpx) \
  -DBATCHEDGEMM_CUDA_ARCH=sm_86
cmake --build build -j
```

如果需要指定 CUDA Toolkit：

```bash
cmake -S . -B build \
  -DCMAKE_CXX_COMPILER=$(command -v icpx) \
  -DBATCHEDGEMM_CUDA_ROOT=/path/to/cuda-12.x
cmake --build build -j
```

所有可执行文件默认输出到：

```text
build/bin/
```

也可以单独构建聚合目标：

```bash
cmake --build build --target correctness
cmake --build build --target performance
cmake --build build --target autotune
```

## 核心数据结构

### `Question`

`include/common.hpp` 中的 `Question` 描述一次 batched GEMM 问题：

```cpp
struct Question {
    int M;
    int N;
    int K;
    int B;
    int stride_A;
    int stride_B;
    int stride_C;
    int transa = 0;
    int transb = 0;
    float alpha = 1.0;
    float beta = 0.0;
};
```

默认构造方式 `Question(m, n, k, b)` 会设置：

- `stride_A = M * K`
- `stride_B = K * N`
- `stride_C = M * N`
- `alpha = 1.0`
- `beta = 0.0`
- `transa = 0`
- `transb = 0`

当前测试代码主要覆盖非转置、无 padding 的连续 strided batched 输入。

### `Config`

`include/config.hpp` 中的 `Config` 是 kernel 的编译期调优参数：

```cpp
template<
    int TILE_M,
    int TILE_N,
    int TILE_K,
    int SUB_TILE_M,
    int SUB_TILE_N,
    int SUB_TILE_K,
    int M_LEN,
    int M_LOAD_FETCH_SIZE,
    int N_LOAD_FETCH_SIZE,
    int M_CAL_FETCH_SIZE,
    int N_CAL_FETCH_SIZE
>
struct Config;
```

主要含义：

- `TILE_M` / `TILE_N` / `TILE_K`：一个 work-group 负责的 GEMM tile 尺寸。
- `SUB_TILE_M` / `SUB_TILE_N` / `SUB_TILE_K`：预留的二级切分参数，当前主要配置中多为 `0`。
- `M_LEN`：单线程在 M 方向累计的元素数量。
- `M_LOAD_FETCH_SIZE`：加载 A tile 时的向量化宽度。
- `N_LOAD_FETCH_SIZE`：加载 B tile 时的向量化宽度。
- `M_CAL_FETCH_SIZE`：计算阶段从 local memory 读取 A 时的向量化宽度。
- `N_CAL_FETCH_SIZE`：计算阶段从 local memory 读取 B 时的向量化宽度。

多个配置通过 `ConfigList<Cs...>` 组织，用于一次性展开多个模板实例进行测试或调优。

## 核心模块说明

### `include/common.hpp`

公共类型、工具函数和向量化访问封装：

- 定义 `FETCH_FLOAT4`、`FETCH_HALF8` 等 reinterpret cast 宏。
- 定义 `load_half` / `store_half`，支持 `half`、`half2`、`half4`、`half8`。
- 定义 `load_float` / `store_float`，支持标量、`float2`、`float4`。
- 定义 `blasOperation_t`，用于在 SYCL kernel 包装层表达 `CUBLAS_OP_N` / `CUBLAS_OP_T`。
- 定义 `Question`。
- 声明随机数据生成、host/device buffer 拷贝、正确性检查和 C++ 类型名 demangle 工具。

### `ops/common.cpp`

公共 host 侧工具实现：

- `random_vector(std::vector<half>&)`：生成可复现的 FP16 随机数据。
- `random_vector(std::vector<float>&)`：生成可复现的 FP32 随机数据。
- `check_correctness`：逐元素比较输出与参考值，并打印总元素数、正确数、错误数和准确率。
- `demangle`：将模板类型名转换成可读字符串，便于日志输出。

### `include/cuda_run.hpp` 与 `cuda/cuda_run.cpp`

cuBLAS 参考实现封装：

- `CUDA_CALL`：CUDA Runtime 错误检查宏。
- `CUBLAS_CALL`：cuBLAS 错误检查宏。
- `cublas_benchmark::cudagemm_float`：调用 `cublasSgemmStridedBatched`。
- `cublas_benchmark::cudagemm_half`：调用 `cublasHgemmStridedBatched`。

这两个函数都会设置：

```cpp
cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH);
```

用于让 cuBLAS 结果更适合作为严格参考。

### `include/cublasGemmStridedBatched_fp32.hpp`

FP32 自定义 SYCL kernel 实现。当前包含多个模型：

- `cublasGemmStridedBatched_fp32_model1`
- `cublasGemmStridedBatched_fp32_db`
- `cublasGemmStridedBatched_fp32_model2`
- `cublasGemmStridedBatched_fp32_model3`

其中 `db` 表示 double buffer 版本，模板参数中额外包含 `THREAD_NUM`：

```cpp
template <typename CONFIG, int THREAD_NUM>
void cublasGemmStridedBatched_fp32_db(...);
```

kernel 的基本工作方式：

- 每个 work-group 负责一个 `(TILE_M, TILE_N)` 输出 tile。
- 第三维 group 覆盖 batch。
- A/B tile 载入 local memory。
- 使用寄存器数组累计 `reg_C`。
- 通过 `Config` 控制 tile 尺寸、每线程计算数量和向量化加载宽度。

### `include/cublasGemmStridedBatched_fp16.hpp`

FP16 自定义 SYCL kernel 实现。当前主要启用的是 double buffer 版本：

```cpp
template<typename CONFIG, int THREAD_NUM>
void cublasGemmStridedBatched_fp16_db(...);
```

FP16 kernel 使用 half 向量化加载，并在计算阶段转换为 float 累计，再写回 half。文件中还保留了部分 model2/model3 的注释代码，方便后续继续扩展。

### `include/sycl_run.hpp`

SYCL kernel 运行、正确性测试和 benchmark 的统一包装层：

- `syclgemm_run_one_fp16`：按 `MODEL`、`THREAD_NUM` 和 `Config` 调用一个 FP16 kernel。
- `syclgemm_run_one_fp32`：按 `MODEL`、`THREAD_NUM` 和 `Config` 调用一个 FP32 kernel。
- `model_name`：将 model 编号转为日志名称。
- `write_correctness_log`：写入 correctness 日志，包含前几个元素、diff、最大绝对误差和最大相对误差。
- `syclgemm_run_correctness_fp32`：用 cuBLAS 生成 FP32 参考结果，再运行 SYCL kernel 比较。
- `syclgemm_run_correctness_fp16`：用 cuBLAS 生成 FP16 参考结果，再转换为 float 比较。
- `syclgemm_run_benchmark_fp32`：用 nanobench 执行 FP32 配置列表 benchmark。

## 配置候选集

### `include/config_candidate.hpp`

FP32 的候选配置集合，包含大量不同 shape、model 和 thread 数的 `ConfigList`，例如：

- `model1_M32N32K64`
- `model2_M32N32K64`
- `db_t64_M64N64K128`
- `db_t128_M64N64K128`
- `model3_M256N256K128`

该文件规模较大，主要用于 correctness、autotune 和 performance 中的模板实例化。

### `include/config_candidate_fp16.hpp`

FP16 的候选配置集合，当前覆盖：

- `M=32, N=32, K=64`
- `M=32, N=32, K=128`
- `M=64, N=64, K=64`
- `M=64, N=64, K=128`

并按 `db_t32`、`db_t64`、`db_t128` 等线程数区分。

## 正确性测试

正确性测试位于 `tests/correctness/`。

```text
tests/correctness/
├── CMakeLists.txt
├── correctness_fp16.cpp
├── correctness_fp32.cpp
├── gemm.conf
└── main.cpp
```

### 配置文件

`tests/correctness/gemm.conf` 使用类似 INI 的格式描述测试 case：

```ini
[case0]
batch   = 10
M       = 32
N       = 32
K       = 64
```

支持字段：

- `batch`
- `M`
- `N`
- `K`
- `strideA`
- `strideB`
- `strideC`
- `transa`
- `transb`
- `alpha`
- `beta`

未指定 stride 时，`Question` 默认使用紧凑布局。

### 运行

构建后运行：

```bash
./build/bin/correctness_fp32
./build/bin/correctness_fp16
```

输出日志：

```text
correctness_fp32.log
correctness_fp16.log
```

测试流程：

1. 读取 `gemm.conf`。
2. 为 A/B/C 生成随机输入。
3. 使用 cuBLAS 计算参考输出。
4. 使用 SYCL 自定义 kernel 计算实际输出。
5. 调用 `check_correctness` 比较结果。
6. 将配置名、前几个输出值、diff 和最大误差写入日志。

## 性能测试

性能测试位于 `tests/performance/`。

```text
tests/performance/
├── CMakeLists.txt
├── include/performance.hpp
├── main.cpp
├── performance_fp16.cpp
├── performance_fp32.cpp
├── test_fp16.cpp
└── test_fp32.cpp
```

`tests/performance/main.cpp` 中定义默认 shape：

```cpp
std::vector<std::vector<int>> configs = {
    {32, 32, 64},
    {32, 32, 128},
    {64, 64, 64},
    {64, 64, 128},
    {128, 128, 64},
    {128, 128, 128}
};
```

默认 benchmark 参数：

```cpp
int32_t warmup = 10;
int32_t epochs = 10;
```

运行：

```bash
./build/bin/performance_fp32
./build/bin/performance_fp16
```

输出日志：

```text
performance_fp32.log
performance_fp16.log
```

性能指标为：

```text
cuda_time / sycl_time * 100
```

也就是说：

- `100%` 表示与 cuBLAS 时间相同。
- 大于 `100%` 表示当前 SYCL kernel 在该测试中比 cuBLAS 更快。
- 小于 `100%` 表示当前 SYCL kernel 比 cuBLAS 更慢。

`performance_fp32.cpp` 与 `performance_fp16.cpp` 中记录了每个 shape 的当前 best config。对于未配置 best config 的 shape，会记录 `N/A` 或触发 doctest warning。

## 自动调优

自动调优位于 `autotune/`。

```text
autotune/
├── CMakeLists.txt
├── autotune_fp16.cpp
└── autotune_fp32.cpp
```

运行：

```bash
./build/bin/autotune_fp32
./build/bin/autotune_fp16
```

或者先构建聚合目标：

```bash
cmake --build build --target autotune
```

### FP32 调优

`autotune/autotune_fp32.cpp` 通过宏选择一个 shape 编译和运行，例如当前启用：

```cpp
#define AUTOTUNE_FP32_M64N64K128
```

同一时间必须只启用一个 `AUTOTUNE_FP32_MxNxK` 宏，否则编译会报错：

```cpp
#error "Define exactly one AUTOTUNE_FP32_MxNxK macro in autotune_fp32.cpp"
```

### FP16 调优

`autotune/autotune_fp16.cpp` 同样通过宏选择一个 shape，例如：

```cpp
#define AUTOTUNE_FP16_M32N32K64
```

同一时间也必须只启用一个 FP16 shape 宏。

### 调优流程

自动调优程序会：

1. 构造指定 shape 的 batched GEMM 问题。
2. 遍历 batch 数，当前通常为 `1000` 到 `1500`。
3. 先运行 cuBLAS，记录参考时间。
4. 展开当前 shape 对应的 `ConfigList`。
5. 对每个配置运行 SYCL kernel。
6. 记录最快配置以及相对 cuBLAS 的性能比例。

调优结果可以用于更新 `tests/performance/performance_fp32.cpp` 或 `tests/performance/performance_fp16.cpp` 中的 `BestConfig_*` 类型别名。

## 配置生成器

配置生成器位于 `tests/generate_config/`。

构建目标：

```bash
cmake --build build --target generate
cmake --build build --target generate_fp16
```

运行格式：

```bash
./build/bin/generate M N K THREAD_NUM [MODEL]
./build/bin/generate_fp16 M N K THREAD_NUM [MODEL]
```

示例：

```bash
./build/bin/generate 64 64 128 128
./build/bin/generate_fp16 32 32 64 64
```

输出文件：

```text
config.log
```

生成器当前只支持 double buffer model，也就是 model 固定为 `1`。当候选配置数量较多时，会按每包 200 个配置拆成多个 `ConfigList`，便于减少单次模板实例化压力。

## 第三方头文件

`tool/` 中包含两个 header-only 工具：

- `doctest.h`：测试框架。
- `nanobench.h`：微基准测试框架。

项目直接通过 `target_include_directories` 将 `tool/` 加入 include 路径。

## CMake 目标

顶层 `CMakeLists.txt` 定义了辅助函数：

```cmake
add_batchedgemm_executable(target ...)
```

该函数会为每个可执行文件自动加入：

- 项目公共源码：
  - `ops/common.cpp`
  - `ops/cublasGemmStridedBatched.cpp`
  - `cuda/cuda_run.cpp`
- include 路径：
  - `include/`
  - `tool/`
  - CUDA Toolkit include
- 链接库：
  - `CUDA::cudart`
  - `CUDA::cublas`

主要目标：

| 目标                 | 说明                   |
| -------------------- | ---------------------- |
| `correctness_fp32` | FP32 正确性测试        |
| `correctness_fp16` | FP16 正确性测试        |
| `correctness`      | 正确性测试聚合构建目标 |
| `performance_fp32` | FP32 性能测试          |
| `performance_fp16` | FP16 性能测试          |
| `performance`      | 性能测试聚合构建目标   |
| `generate`         | FP32 配置生成器        |
| `generate_fp16`    | FP16 配置生成器        |
| `autotune_fp32`    | FP32 自动调优程序      |
| `autotune_fp16`    | FP16 自动调优程序      |
| `autotune`         | 自动调优聚合构建目标   |

## 数据布局与限制

当前代码主要按 cuBLAS 风格处理 GEMM：

```text
C = alpha * A * B + beta * C
```

其中：

- `M` / `N` / `K` 分别对应输出矩阵 C 的行数、列数和规约维度。
- `B` 或 `batch` 表示 batch 数量。
- `stride_A` / `stride_B` / `stride_C` 表示相邻 batch 的矩阵间隔。
- 当前多数测试默认 `lda = M`、`ldb = K`、`ldc = M`。
- 当前主要测试非转置，即 `transa = 0`、`transb = 0`。
- kernel 通常假设 `M`、`N`、`K` 能被对应 `TILE_M`、`TILE_N`、`TILE_K` 整除。
- 已生成的候选配置主要面向固定 shape，不是完整通用 GEMM 库。

## 常见工作流

### 1. 验证已有 kernel

```bash
cmake --build build --target correctness
./build/bin/correctness_fp32
./build/bin/correctness_fp16
```

检查：

```text
correctness_fp32.log
correctness_fp16.log
```

### 2. 生成新候选配置

```bash
./build/bin/generate 64 64 128 128
```

将 `config.log` 中的 `ConfigList` 复制到 `include/config_candidate.hpp` 中合适位置，并在 correctness 或 autotune 中引用。

### 3. 对指定 shape 调优

在 `autotune/autotune_fp32.cpp` 或 `autotune/autotune_fp16.cpp` 中启用一个 shape 宏，然后：

```bash
cmake --build build --target autotune_fp32
./build/bin/autotune_fp32
```

根据输出选择最快配置。

### 4. 固化 best config

将调优得到的最佳配置写入：

```text
tests/performance/performance_fp32.cpp
tests/performance/performance_fp16.cpp
```

然后运行：

```bash
cmake --build build --target performance
./build/bin/performance_fp32
./build/bin/performance_fp16
```

## 开发注意事项

- 修改 `Config` 参数会影响模板实例化数量，编译时间可能显著增加。
- `ConfigList` 中配置越多，autotune 和 correctness 的编译成本越高。
- 运行 correctness 时会创建或覆盖 `correctness_fp32.log` / `correctness_fp16.log`。
- 运行 performance 时会追加写入 `performance_fp32.log` / `performance_fp16.log`。
- 运行 generate 时会覆盖当前工作目录下的 `config.log`。
- 如果更换 GPU，需要重新设置 `BATCHEDGEMM_CUDA_ARCH`。
- 如果更换 CUDA Toolkit，建议清空或重建 `build/`，避免 CMake cache 使用旧路径。

## 当前状态

该项目更像一个 batched GEMM kernel 研究和调优仓库，而不是已经封装好的通用库。它已经具备：

- 自定义 FP32 / FP16 SYCL kernel。
- cuBLAS 对照路径。
- 正确性测试。
- 性能测试。
- 自动调优入口。
- 配置生成工具。

后续如果要作为完整开源库继续完善，建议补充：

- 统一的公共 API。
- 更完整的 README 运行示例输出。
- CI 构建说明。
- 支持更多转置、stride、padding 和非整除 shape。
- benchmark 结果表格和测试硬件说明。
- License 文件。
