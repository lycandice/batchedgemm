# 生成性能测试程序。
add_batchedgemm_executable(performance
  performance.cpp
  main.cpp
  test.cpp
)

# 性能测试有自己的头文件目录。
target_include_directories(performance PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
