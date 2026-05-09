#pragma once
#include "CL/sycl.hpp"
#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cxxabi.h>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <sys/time.h>

#define FETCH_FLOAT4(pointer) (reinterpret_cast<::sycl::float4 *>(&(pointer))[0])
#define FETCH_FLOAT2(pointer) (reinterpret_cast<::sycl::float2 *>(&(pointer))[0])
#define FETCH_HALF4(pointer) (reinterpret_cast<::sycl::half4 *>(&(pointer))[0])
#define FETCH_HALF2(pointer) (reinterpret_cast<::sycl::half2 *>(&(pointer))[0])
#define FETCH_HALF8(pointer) (reinterpret_cast<::sycl::half8 *>(&(pointer))[0])
#define FETCH_INT4(pointer) (reinterpret_cast<::sycl::int4 *>(&(pointer))[0])
#define FETCH_INT(pointer) (reinterpret_cast<int *>(&(pointer))[0])


template<int Vec>
struct VecType;
template<>
struct VecType<1> { using type = sycl::half; };
template<>
struct VecType<2> { using type = sycl::half2; };
template<>
struct VecType<4> { using type = sycl::half4; };
template<>
struct VecType<8> { using type = sycl::half8; };

template<int Vec>
inline auto load_half(const sycl::half& x) {
    static_assert(Vec == 1 || Vec == 2 || Vec == 4 || Vec == 8,
                  "Vec must be 1, 2, 4, or 8");
    using T = typename VecType<Vec>::type;
    return reinterpret_cast<const T*>(&x)[0];
}

template<int Vec>
inline void store_half(sycl::half& x, typename VecType<Vec>::type v) {
    static_assert(Vec == 1 || Vec == 2 || Vec == 4 || Vec == 8,
                  "Vec must be 1, 2, 4, or 8");
    using T = typename VecType<Vec>::type;
    reinterpret_cast<T*>(&x)[0] = v;
}

template <int Vec> struct FloatVecType;
template <> struct FloatVecType<1> {
    using type = std::array<float, 1>;
};
template <> struct FloatVecType<2> {
    using type = sycl::float2;
};
template <> struct FloatVecType<4> {
    using type = sycl::float4;
};

template <int Vec>
inline typename FloatVecType<Vec>::type load_float(const float &x) {
    static_assert(Vec == 1 || Vec == 2 || Vec == 4);

    if constexpr (Vec == 1) {
        return std::array<float, 1>{x};
    } else if constexpr (Vec == 2) {
        return *reinterpret_cast<const sycl::float2 *>(&x);
    } else if constexpr (Vec == 4) {
        return *reinterpret_cast<const sycl::float4 *>(&x);
    }
}

template <int Vec>
inline void store_float(float &x, typename FloatVecType<Vec>::type v) {
    static_assert(Vec == 1 || Vec == 2 || Vec == 4, "Vec must be 1, 2, or 4");
    if constexpr (Vec == 1) {
        x = v[0];
    } else if constexpr (Vec == 2) {
        *reinterpret_cast<sycl::float2 *>(&x) = v;
    } else if constexpr (Vec == 4) {
        *reinterpret_cast<sycl::float4 *>(&x) = v;
    }
}

// 对转置类型的定义
enum class blasOperation_t : uint16_t {
    CUBLAS_OP_N,
    CUBLAS_OP_T,
};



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

    Question() = default;

    Question(int m, int n, int k, int b)
        : M(m), N(n), K(k), B(b),
          stride_A(m * k),
          stride_B(k * n),
          stride_C(m * n){}
};

void random_vector(std::vector<half>& v, float low = -1.0f, float high = 1.0f);
void random_vector(std::vector<float> &v, float low = -1.0f, float high = 1.0f);

template <typename T>
::sycl::buffer<T> memcpy_h2d(::sycl::queue& q, const T* host_ptr, size_t size, size_t offset){
    if (host_ptr == nullptr) {
        throw std::runtime_error("host_ptr is null");
    }
    // 创建 buffer（大小 = size）
    ::sycl::buffer<T> buf{::sycl::range<1>(size)};
    // 显式提交拷贝任务
    q.submit([&](::sycl::handler& h) {
        auto acc = buf.template get_access<::sycl::access::mode::write>(h);
        h.copy(host_ptr + offset, acc);
    });
    // 强制等待 → 确保数据已经拷贝
    q.wait();
    return buf;
}

template <typename T>
void memcpy_d2h(::sycl::queue &q, ::sycl::buffer<T> &buf, T *host_ptr,
                size_t size, size_t offset) {
    if (host_ptr == nullptr) {
        throw std::runtime_error("host_ptr is null");
    }
    q.submit([&](::sycl::handler &h) {
        auto acc = buf.template get_access<::sycl::access::mode::read>(h);
        h.copy(acc, host_ptr + offset);
    });
    // 确保拷贝完成
    q.wait();
}

bool check_correctness(const std::vector<float> &out,
                       const std::vector<float> &ref, float atol = 1000,
                       float rtol = 1e-1f);

#include <cxxabi.h>
#include <memory>
#include <string>

std::string demangle(const char *name);