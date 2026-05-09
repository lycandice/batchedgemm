# 子项目名称
project(autotune)

add_definitions(-DMACRO_NAME)

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fsycl -fsycl-targets=nvptx64-nvidia-cuda")

# 创建可执行文件
file(GLOB OPS_SRC ../ops/*.cpp ../cuda/*.cpp)
add_executable(autotune_fp16
    autotune_fp16.cpp
    ${OPS_SRC}
)

add_executable(autotune_fp32
    autotune_fp32.cpp
    ${OPS_SRC}
)

# 添加 SYCL 编译选项（继承父变量）
target_compile_options(autotune_fp16 PRIVATE ${SYCL_COMPILER_OPTION})
target_compile_options(autotune_fp32 PRIVATE ${SYCL_COMPILER_OPTION})

# 链接cuda库
include_directories("/usr/local/cuda/include")

target_link_libraries(autotune_fp16 PRIVATE
    /usr/local/cuda/lib64/libcudart.so
    /usr/local/cuda/lib64/libcublas.so
)

target_link_libraries(autotune_fp32 PRIVATE
    /usr/local/cuda/lib64/libcudart.so
    /usr/local/cuda/lib64/libcublas.so
)


# 添加头文件路径
target_include_directories(autotune_fp16 PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/tool
)

target_include_directories(autotune_fp32 PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/tool
)
