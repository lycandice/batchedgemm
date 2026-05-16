# 生成 FP32 性能测试程序。
add_batchedgemm_executable(performance_fp32
  performance_fp32.cpp
  main.cpp
  test_fp32.cpp
)

# 性能测试有自己的头文件目录。
target_include_directories(performance_fp32 PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

# 生成 FP16 性能测试程序。
add_batchedgemm_executable(performance_fp16
  performance_fp16.cpp
  main.cpp
  test_fp16.cpp
)

target_include_directories(performance_fp16 PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

add_custom_target(performance
  DEPENDS performance_fp32 performance_fp16
)
