# 生成 kernel 配置枚举工具。
add_batchedgemm_executable(generate
  main.cpp
)

add_batchedgemm_executable(generate_fp16
  main.cpp
)
target_compile_definitions(generate_fp16 PRIVATE GENERATE_CONFIG_FP16=1)
