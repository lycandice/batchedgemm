# 生成 FP32 正确性测试程序。
add_batchedgemm_executable(correctness_fp32
  correctness_fp32.cpp
  main.cpp
)

# 生成 FP16 正确性测试程序。
add_batchedgemm_executable(correctness_fp16
  correctness_fp16.cpp
  main.cpp
)

add_custom_target(correctness
  DEPENDS correctness_fp32 correctness_fp16
)
