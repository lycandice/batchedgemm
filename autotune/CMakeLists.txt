# 生成 FP32 自动调优程序。
add_batchedgemm_executable(autotune_fp32
  autotune_fp32.cpp
)

add_batchedgemm_executable(autotune_fp16
  autotune_fp16.cpp
)

# 聚合目标：执行 make autotune 时编译 FP32 自动调优程序。
add_custom_target(autotune
  DEPENDS autotune_fp32 autotune_fp16
)
