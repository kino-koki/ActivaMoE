/*
 * ActivaMoE 可选 C 内核：int8 x int8 -> int32 累加，融合反量化与 bias。
 *
 * 为什么需要它：numpy 没有「int8 乘 int8 累加到 int32」的 GEMM——
 * `int8 @ int8` 的 dtype 仍是 int8（累加溢出），手工转 int32 又比
 * fp32 sgemm 慢 20~36 倍（见 DEPLOYMENT.md 第六轮）。这里用 C 直接做
 * 整数乘加，避免把量化权重展开成 fp32 再乘。
 *
 * 接口全部用平坦数组 + 显式维度，便于 ctypes 直接传 numpy buffer：
 *   A  (M,K) int8, row-major      激活（对称量化，per-row scale）
 *   W  (K,N) int8, row-major      权重（对称量化，per-channel/per-tensor scale）
 *   Y  (M,N) float32              输出 = (A@W) * as[m] * ws[n] + bias[n]
 *
 * 不依赖 BLAS / libm / Python.h。编译产物是普通 .so，运行时按 CPU
 * 能力分派 AVX2 或标量路径；没有编译器时 Python 侧优雅降级到 fp32。
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__x86_64__) || defined(__i386__)
#  include <immintrin.h>
#  define AMOE_X86 1
#endif

/* ------------------------------------------------ 标量基线（任何 CPU 可跑） */
static void gemm_scalar(const int8_t *A, const int8_t *W,
                        int32_t *C, int M, int K, int N)
{
    for (int m = 0; m < M; ++m) {
        int32_t *c = C + (size_t)m * N;
        memset(c, 0, (size_t)N * sizeof(int32_t));
        const int8_t *a = A + (size_t)m * K;
        for (int k = 0; k < K; ++k) {
            int32_t av = (int32_t)a[k];
            const int8_t *w = W + (size_t)k * N;
            /* 内层连续访问，编译器可自动向量化；int32 累加不溢出 */
            for (int n = 0; n < N; ++n)
                c[n] += av * (int32_t)w[n];
        }
    }
}

/* ------------------------------------------------ AVX2 路径 */
#if defined(AMOE_X86)
__attribute__((target("avx2")))
static void gemm_avx2(const int8_t *A, const int8_t *W,
                      int32_t *C, int M, int K, int N)
{
    for (int m = 0; m < M; ++m) {
        int32_t *c = C + (size_t)m * N;
        memset(c, 0, (size_t)N * sizeof(int32_t));
        const int8_t *a = A + (size_t)m * K;
        for (int k = 0; k < K; ++k) {
            __m256i av = _mm256_set1_epi32((int32_t)a[k]);
            const int8_t *w = W + (size_t)k * N;
            int n = 0;
            for (; n + 8 <= N; n += 8) {
                /* 8 个 int8 -> 8 个 int32；unaligned load 安全 */
                __m128i w8 = _mm_loadl_epi64((const __m128i *)(w + n));
                __m256i wv = _mm256_cvtepi8_epi32(w8);
                __m256i prod = _mm256_mullo_epi32(av, wv);
                __m256i acc = _mm256_loadu_si256((const __m256i *)(c + n));
                _mm256_storeu_si256((__m256i *)(c + n),
                                    _mm256_add_epi32(acc, prod));
            }
            for (; n < N; ++n)
                c[n] += (int32_t)a[k] * (int32_t)w[n];
        }
    }
}
#endif

/* ------------------------------------------------ 对外：纯整数 GEMM */
void amoe_i8gemm(const int8_t *A, const int8_t *W, int32_t *C,
                 int M, int K, int N)
{
    if (M <= 0 || K <= 0 || N <= 0) return;
#if defined(AMOE_X86)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2")) {
        gemm_avx2(A, W, C, M, K, N);
        return;
    }
#endif
    gemm_scalar(A, W, C, M, K, N);
}

/* ------------------------------------------------ 对外：融合反量化 + bias
 * ws[n]     : 权重量化 scale，per_channel=1 时长度 N，否则长度 1
 * as[m]     : 激活量化 scale，per_row=1 时长度 M，否则长度 1
 * bias[n]   : fp32 偏置（可为 NULL）
 * 返回 0 表示成功。调用方保证缓冲区长度。
 */
int amoe_i8gemm_f32(const int8_t *A, const int8_t *W,
                    const float *ws, const float *as,
                    const float *bias, float *Y,
                    int M, int K, int N,
                    int per_channel, int per_row)
{
    if (M <= 0 || K <= 0 || N <= 0 || !A || !W || !ws || !as || !Y)
        return -1;
    int32_t *C = (int32_t *)malloc((size_t)M * N * sizeof(int32_t));
    if (!C) return -2;
    amoe_i8gemm(A, W, C, M, K, N);
    for (int m = 0; m < M; ++m) {
        float sa = per_row ? as[m] : as[0];
        const int32_t *c = C + (size_t)m * N;
        float *y = Y + (size_t)m * N;
        for (int n = 0; n < N; ++n) {
            float sw = per_channel ? ws[n] : ws[0];
            float v = (float)c[n] * sa * sw;
            y[n] = bias ? v + bias[n] : v;
        }
    }
    free(C);
    return 0;
}

/* 供 Python 侧查询能力，避免靠猜 */
int amoe_backend_avx2(void)
{
#if defined(AMOE_X86)
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") ? 1 : 0;
#else
    return 0;
#endif
}
