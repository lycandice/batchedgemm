# 需要 CUDA Toolkit 的导入目标，以及 target_link_options 等现代目标属性。
cmake_minimum_required(VERSION 3.17)

# 如果没有在命令行指定编译器，则优先从 PATH 和常见安装路径寻找 oneAPI SYCL 编译器。
if(NOT CMAKE_CXX_COMPILER)
  find_program(BATCHEDGEMM_ICPX
    NAMES icpx
    HINTS
      "$ENV{HOME}/.local/bin"
      "/opt/intel/oneapi/compiler/2024.2/bin"
  )

  if(BATCHEDGEMM_ICPX)
    set(CMAKE_CXX_COMPILER "${BATCHEDGEMM_ICPX}" CACHE FILEPATH "C++ compiler")
  endif()
endif()

# 项目只编译 C++/SYCL 源码，不需要单独启用 C 语言。
project(batchedgemm LANGUAGES CXX)

# 本项目必须使用支持 -fsycl 的编译器；GCC/普通 c++ 会在这里提前失败。
include(CheckCXXCompilerFlag)
check_cxx_compiler_flag("-fsycl" BATCHEDGEMM_HAS_FSYCL)
if(NOT BATCHEDGEMM_HAS_FSYCL)
  message(FATAL_ERROR
    "当前 C++ 编译器不支持 -fsycl: ${CMAKE_CXX_COMPILER}\n"
    "请清空 build 目录后使用 icpx 重新配置，例如：\n"
    "  cmake -S . -B build -DCMAKE_CXX_COMPILER=$(command -v icpx)"
  )
endif()

# 源码里使用 if constexpr 等 C++17 特性。
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# 单配置生成器未指定构建类型时，默认使用 Release。
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# 所有可执行文件统一输出到 build/bin，方便运行。
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# 指定 NVIDIA 后端生成的 GPU 架构；RTX 3060 对应 sm_86。
set(BATCHEDGEMM_CUDA_ARCH "sm_86" CACHE STRING "NVIDIA GPU architecture, for example sm_80, sm_86, sm_89 or sm_90")

# 可选：指定与 icpx 兼容的 CUDA Toolkit 根目录；留空则使用 PATH 中的 CUDA。
set(BATCHEDGEMM_CUDA_ROOT "" CACHE PATH "CUDA Toolkit root used by icpx and CMake")
if(BATCHEDGEMM_CUDA_ROOT)
  set(CUDAToolkit_ROOT "${BATCHEDGEMM_CUDA_ROOT}" CACHE PATH "CUDA Toolkit root" FORCE)
endif()

# 全局启用 SYCL CUDA 后端，并把架构参数传给 nvptx64-nvidia-cuda 后端。
set(BATCHEDGEMM_SYCL_FLAGS
  "-fsycl -fsycl-targets=nvptx64-nvidia-cuda -Xsycl-target-backend=nvptx64-nvidia-cuda --cuda-gpu-arch=${BATCHEDGEMM_CUDA_ARCH}"
)
if(BATCHEDGEMM_CUDA_ROOT)
  set(BATCHEDGEMM_SYCL_FLAGS "${BATCHEDGEMM_SYCL_FLAGS} --cuda-path=${BATCHEDGEMM_CUDA_ROOT}")
endif()
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${BATCHEDGEMM_SYCL_FLAGS}")
set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} ${BATCHEDGEMM_SYCL_FLAGS}")

# 项目依赖 CUDA Runtime 和 cuBLAS；源码没有使用 cuDNN。
find_package(CUDAToolkit REQUIRED)
if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL 13)
  message(WARNING
    "检测到 CUDA Toolkit ${CUDAToolkit_VERSION}。icpx 2024.2 调用 CUDA 13 的 fatbinary "
    "可能出现 Unknown option '-image'。建议安装 CUDA 12.x，并通过 "
    "-DBATCHEDGEMM_CUDA_ROOT=/path/to/cuda-12.x 指定。"
  )
endif()

# 所有目标共享的 host 侧工具源码。
set(BATCHEDGEMM_COMMON_SOURCES
  "${CMAKE_SOURCE_DIR}/ops/common.cpp"
  "${CMAKE_SOURCE_DIR}/ops/cublasGemmStridedBatched.cpp"
  "${CMAKE_SOURCE_DIR}/cuda/cuda_run.cpp"
)

# 创建本项目的可执行文件，并统一附加头文件和 CUDA 链接设置。
function(add_batchedgemm_executable target)
  add_executable("${target}" ${ARGN} ${BATCHEDGEMM_COMMON_SOURCES})

  target_include_directories("${target}" PRIVATE
    "${CMAKE_SOURCE_DIR}/include"
    "${CMAKE_SOURCE_DIR}/tool"
    "${CUDAToolkit_INCLUDE_DIRS}"
  )

  target_link_libraries("${target}" PRIVATE
    CUDA::cudart
    CUDA::cublas
  )
endfunction()

# 各子目录只负责声明自己的可执行目标。
add_subdirectory(autotune)
add_subdirectory(tests/correctness)
add_subdirectory(tests/generate_config)
add_subdirectory(tests/performance)
