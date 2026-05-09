# 设置需要的最低的 cmake 版本
cmake_minimum_required(VERSION 2.8.12)

if(NOT CMAKE_C_COMPILER)
  set(CMAKE_C_COMPILER "/opt/intel/oneapi/compiler/2024.2/bin/icx" CACHE STRING "C compiler" FORCE)
endif()

if(NOT CMAKE_CXX_COMPILER)
  set(CMAKE_CXX_COMPILER "/opt/intel/oneapi/compiler/2024.2/bin/icpx" CACHE STRING "C++ compiler" FORCE)
endif()

if(POLICY CMP0022)
  cmake_policy(SET CMP0022 NEW)
endif()

if(POLICY CMP0028)
  cmake_policy(SET CMP0028 NEW)
endif()

if(POLICY CMP0054)
  cmake_policy(SET CMP0054 NEW)
endif()

if(POLICY CMP0042)
  cmake_policy(SET CMP0042 NEW)
endif()

if(POLICY CMP0065)
  cmake_policy(SET CMP0065 NEW)
endif()

if(POLICY CMP0056)
  cmake_policy(SET CMP0056 NEW)
endif()

if(POLICY CMP0060)
  cmake_policy(SET CMP0060 NEW)
endif()

if(POLICY CMP0066)
  cmake_policy(SET CMP0066 NEW)
endif()

if(POLICY CMP0074)
  cmake_policy(SET CMP0074 NEW)
endif()

if(POLICY CMP0082)
  cmake_policy(SET CMP0082 NEW)
endif()

if("${CMAKE_BUILD_TYPE}" STREQUAL "")
  message(STATUS "CMAKE_BUILD_TYPE is unset, defaulting to Release")
  set(CMAKE_BUILD_TYPE "Release" CACHE STRING
    "Choose the type of build, options are: None Debug Release RelWithDebInfo MinSizeRel RelWithAssert RelWithMDd...")
endif()

set(PROJECT_NAME "XHCL")
set(PROJECT_FULL_NAME "XinHe High Performance Compute Library for SYCL (XHCL)")
set(PROJECT_VERSION "0.0.0")

if(CMAKE_VERSION VERSION_LESS 3.0)
  project(${PROJECT_NAME} C CXX)
else()
  cmake_policy(SET CMP0048 NEW)
  project(${PROJECT_NAME} VERSION "${PROJECT_VERSION}" LANGUAGES C CXX)
endif()

# Set the target architecture.
if(NOT XHCL_TARGET_ARCH)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64.*|AARCH64.*|arm64.*|ARM64.*)")
    set(XHCL_TARGET_ARCH "AARCH64")
  elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(ppc64.*|PPC64.*|powerpc64.*)")
    set(XHCL_TARGET_ARCH "PPC64")
  elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(s390x.*|S390X.*)")
    set(XHCL_TARGET_ARCH "S390X")
  elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(rv.*|RV.*|riscv.*|RISCV.*)")
    set(XHCL_TARGET_ARCH "RV64")
  else()
    set(XHCL_TARGET_ARCH "X64")
  endif()
endif()

list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake")

set(LIB_PACKAGE_NAME "xhcl")
set(CMAKE_SRC_CCXX_FLAGS) # SRC specifics
set(CMAKE_EXAMPLE_CCXX_FLAGS) # EXAMPLE specifics
set(CMAKE_TEST_CCXX_FLAGS) # TESTS specifics

string(TOUPPER "${CMAKE_BUILD_TYPE}" UPPERCASE_CMAKE_BUILD_TYPE)

# Set output directories for the project
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)

message(STATUS "XHCL_TARGET_ARCH: ${XHCL_TARGET_ARCH}")

option(CUDA_PLATFORM "NVIDIA GPU" ON)

if(CUDA_PLATFORM)
  add_compile_definitions(NVIDIA_PLATFORM)
  add_compile_definitions(SET_DEVICE_CUDA)

  # 设置 CUDA 相关的参数
  find_package(CUDA REQUIRED)
  include_directories(${CUDA_INCLUDE_DIRS})

  find_path(CUDNN_INCLUDE_DIR cudnn.h
    HINTS
    ${CUDA_TOOLKIT_ROOT_DIR}
    "/usr/local/cuda"
    "/usr/local/corex"
    "/usr/"
    "/home/cudnn/"
    PATH_SUFFIXES include include/cudnn include/x86_64-linux-gnu/cudnn
  )

  find_library(CUDNN_LIBRARY
    NAMES cudnn
    HINTS
    ${CUDA_TOOLKIT_ROOT_DIR}
    "/usr/local/cuda"
    "/usr/local/corex"
    "/usr/"
    "/home/cudnn/"
    PATH_SUFFIXES lib64 lib lib/x86_64-linux-gnu/cudnn
  )

  if(CUDNN_INCLUDE_DIR AND CUDNN_LIBRARY)
    set(CUDNN_FOUND TRUE)
  else()
    set(CUDNN_FOUND FALSE)
  endif()

  if(CUDNN_FOUND)
    set(CUDNN_LIBRARIES ${CUDNN_LIBRARY})
    set(CUDNN_INCLUDE_DIRS ${CUDNN_INCLUDE_DIR})
    include_directories(${CUDNN_INCLUDE_DIRS})
    message(STATUS "Found cuDNN: ${CUDNN_LIBRARY}")
    message(STATUS "cuDNN include directory: ${CUDNN_INCLUDE_DIR}")
  else()
    message(FATAL_ERROR "cuDNN not found!")
  endif()
endif()


if(BUILD_TEST_MODULE)
  add_subdirectory(test_module)
endif(BUILD_TEST_MODULE)

add_subdirectory(autotune)
add_subdirectory(tests/correctness)
add_subdirectory(tests/generate_config)
add_subdirectory(tests/performance)

# set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -g")
execute_process(COMMAND cp ../tools/cpplint/pre-commit ../.git/hooks)
