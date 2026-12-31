/*
 * studio_runtime_cpu.c — Runtime-Dispatched AVX2+FMA / Portable Branch-Free Base-3 & Base-5 Packed G=128 CPU Runtime
 * License: PolyForm Noncommercial License 1.0.0 (dual-licensed; see LICENSE)
 *
 * Compiles cleanly with zero warnings WITHOUT -mavx2/-mfma on the compiler command line:
 *   Linux:   gcc -O3 -fopenmp -Wall -Wextra -Werror -shared -fPIC studio_runtime_cpu.c -o libstudio_runtime_cpu.so -lm
 *   Windows: gcc -O3 -fopenmp -Wall -Wextra -Werror -shared -static studio_runtime_cpu.c -o studio_runtime_cpu.dll -lm
 *   (Also builds cleanly without -fopenmp for single-threaded / ARM toolchains.)
 *
 * Safety & Optimizations (zero wire-format changes, bit-exact oracle match):
 *   - Function-multiversioned 8-wide AVX2+FMA SIMD dot product (__attribute__((target("avx2,fma"))))
 *     compiled unconditionally on x86/x86_64 GCC/Clang with ZERO -mavx2/-mfma flags required.
 *   - Runtime CPUID check (__builtin_cpu_init + __builtin_cpu_supports("avx2") && "fma") cached once
 *     before the OpenMP loop -> one single portable binary that runs fast on AVX2 CPUs and NEVER
 *     SIGILL-crashes on older non-AVX2 CPUs or VMs!
 *   - Branch-free 4-way unrolled LUT fallback for non-AVX2 hosts / ARM / MSVC
 *   - Fast path for full G=128 groups + exact tail path for arbitrary K
 *   - Optional OpenMP row parallelism across CPU cores (#ifdef _OPENMP)
 *   - Strict invalid-nibble clamping (nibbles > 4 -> 0.0f) matching CUDA kernel 100%
 *
 * Exact wire-format match with engine/low_ram_codec.py (LQP1_PACKED):
 *   - Base-3: 4 trits/byte (2 bits/trit: 0->0, 1->+1, 2->-1, 3->0), MSB-first planes [r, d_msb, byte]
 *   - Base-5: 2 digits/byte (4 bits/digit: nibble - 2 in {-2,-1,0,+1,+2}), MSB-first planes
 *   - Per-group FP32 scale: scales[r * gpr + g], group_size = 128
 *
 * WORK IN PROGRESS - READ BEFORE EDITING (details and numbers in FINDINGS.md):
 *   - The intended design is EGYPTIAN math for all weight work: a small lookup table, doubling,
 *     adding and subtracting, with NO times tables. That is deliberate; do not "correct" it to a
 *     standard format. This file does not follow it yet: the table only gives each digit's value
 *     and the rest is ordinary float multiply (fmadd). It is to be replaced.
 *   - The exact base-5 test engine in experimental/egyptian_base5 ran a real layer in 2.52 ms (1 thread) and
 *     0.63 ms (8 threads), against 2.88 / 0.73 ms for this file's rounded base-3 D=4.
 *   - What made it work: each weight keeps its OWN power-of-two shift, so four base-5 digits hold
 *     any normal BF16 weight exactly. One shared shift per row needed 34 digit layers.
 *   - OMP_NUM_THREADS=1 in the environment silently holds this library to one core (about 4 times
 *     slower here than with 8 threads). It must be set before the process starts.
 */
#include <stdint.h>
#include <stddef.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#if (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)) && \
    (defined(__GNUC__) || defined(__clang__))
#define STUDIO_HAVE_X86_FMV 1
#include <immintrin.h>
#else
#define STUDIO_HAVE_X86_FMV 0
#endif

#ifdef _WIN32
#define STUDIO_EXPORT __declspec(dllexport)
#else
#define STUDIO_EXPORT __attribute__((visibility("default")))
#endif

#if STUDIO_HAVE_X86_FMV
static int cpu_has_avx2_fma(void) {
    static int cached = -1;
    int val = __atomic_load_n(&cached, __ATOMIC_RELAXED);
    if (val < 0) {
        __builtin_cpu_init();
        val = (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) ? 1 : 0;
        __atomic_store_n(&cached, val, __ATOMIC_RELAXED);
    }
    return val;
}

__attribute__((target("avx2,fma")))
static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 0x55));
    return _mm_cvtss_f32(s);
}

__attribute__((target("avx2,fma")))
static inline __m256 fmadd256_ps(__m256 a, __m256 b, __m256 c) {
    return _mm256_fmadd_ps(a, b, c);
}

/* Unpack 16 trits (4 bytes -> 2 x 8-wide float vectors in {-1, 0, +1}) and accumulate dot with xg[0..15] */
__attribute__((target("avx2,fma")))
static float dot_b3_group128_avx2(const uint8_t * restrict pg, const float * restrict xg) {
    const __m256i shifts_even = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    const __m256i mask3 = _mm256_set1_epi32(3);
    const __m256i one = _mm256_set1_epi32(1);
    const __m256i two = _mm256_set1_epi32(2);

    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();

    for (int b = 0; b < 32; b += 4) {
        uint32_t w = (uint32_t)pg[b]
                   | ((uint32_t)pg[b + 1] << 8)
                   | ((uint32_t)pg[b + 2] << 16)
                   | ((uint32_t)pg[b + 3] << 24);

        __m256i lo_v = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int)(w & 0xFFFFu)), shifts_even), mask3);
        __m256i hi_v = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int)(w >> 16)), shifts_even), mask3);

        /* code==1 -> -1 in cmp -> negate to +1; code==2 -> -1 in cmp -> subtract to -1 */
        __m256i t_lo = _mm256_sub_epi32(_mm256_cmpeq_epi32(lo_v, two), _mm256_cmpeq_epi32(lo_v, one));
        __m256i t_hi = _mm256_sub_epi32(_mm256_cmpeq_epi32(hi_v, two), _mm256_cmpeq_epi32(hi_v, one));

        const float *xb = xg + (b << 2);
        acc0 = fmadd256_ps(_mm256_cvtepi32_ps(t_lo), _mm256_loadu_ps(xb), acc0);
        acc1 = fmadd256_ps(_mm256_cvtepi32_ps(t_hi), _mm256_loadu_ps(xb + 8), acc1);
    }
    return hsum256_ps(_mm256_add_ps(acc0, acc1));
}

/* Unpack 16 Base-5 digits (8 bytes -> 2 x 8-wide float vectors in {-2,-1,0,+1,+2}) and accumulate dot with xg[0..15] */
__attribute__((target("avx2,fma")))
static float dot_b5_group128_avx2(const uint8_t * restrict pg, const float * restrict xg) {
    const __m256i shifts = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    const __m256i mask15 = _mm256_set1_epi32(15);
    const __m256i two_i = _mm256_set1_epi32(2);
    const __m256i five_i = _mm256_set1_epi32(5);

    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();

    for (int b = 0; b < 64; b += 8) {
        uint32_t w0 = (uint32_t)pg[b]
                    | ((uint32_t)pg[b + 1] << 8)
                    | ((uint32_t)pg[b + 2] << 16)
                    | ((uint32_t)pg[b + 3] << 24);
        uint32_t w1 = (uint32_t)pg[b + 4]
                    | ((uint32_t)pg[b + 5] << 8)
                    | ((uint32_t)pg[b + 6] << 16)
                    | ((uint32_t)pg[b + 7] << 24);

        __m256i n0 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int)w0), shifts), mask15);
        __m256i n1 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int)w1), shifts), mask15);

        /* Valid nibbles 0..4 -> (nib - 2); invalid nibbles >= 5 -> 0 */
        __m256i v0 = _mm256_and_si256(_mm256_cmpgt_epi32(five_i, n0), _mm256_sub_epi32(n0, two_i));
        __m256i v1 = _mm256_and_si256(_mm256_cmpgt_epi32(five_i, n1), _mm256_sub_epi32(n1, two_i));

        const float *xb = xg + (b << 1);
        acc0 = fmadd256_ps(_mm256_cvtepi32_ps(v0), _mm256_loadu_ps(xb), acc0);
        acc1 = fmadd256_ps(_mm256_cvtepi32_ps(v1), _mm256_loadu_ps(xb + 8), acc1);
    }
    return hsum256_ps(_mm256_add_ps(acc0, acc1));
}
#else
static int cpu_has_avx2_fma(void) {
    return 0;
}
#endif

STUDIO_EXPORT int studio_cpu_abi_version(void) {
    return 100;
}

STUDIO_EXPORT int studio_cpu_has_avx2_fma(void) {
    return cpu_has_avx2_fma();
}

STUDIO_EXPORT int studio_cpu_matvec_b3_g128(
    const uint8_t * restrict packed_planes,
    const float   * restrict scales,
    const float   * restrict x,
    float         * restrict y,
    int            M,
    int            K,
    int            D
) {
    if (!packed_planes || !scales || !x || !y || M <= 0 || K <= 0 || D <= 0 || D > 8) {
        return -1;
    }
    const int G = 128;
    const int gpr = (K + G - 1) / G;
    const int k_pad = gpr * G;
    const int plane_row_bytes = k_pad >> 2;
    const int use_avx2 = cpu_has_avx2_fma();
    static const float b3_f32[4] = { 0.0f, 1.0f, -1.0f, 0.0f };

    #ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (M >= 64)
    #endif
    for (int r = 0; r < M; ++r) {
        double row_sum = 0.0;
        const size_t row_plane_base = (size_t)r * (size_t)D * (size_t)plane_row_bytes;
        const float *row_scales = scales + (size_t)r * (size_t)gpr;

        for (int g = 0; g < gpr; ++g) {
            const float sc = row_scales[g];
            if (sc == 0.0f) {
                continue;
            }
            const int c0 = g * G;
            const int c1 = (c0 + G < K) ? (c0 + G) : K;
            const int full_group = (c1 - c0 == G);
            double horner = 0.0;

            for (int d = 0; d < D; ++d) {
                const uint8_t *p = packed_planes + row_plane_base + (size_t)d * (size_t)plane_row_bytes;
                double plane_sum = 0.0;

                if (full_group) {
                    const uint8_t *pg = p + (size_t)(g << 5); /* 32 bytes = 128 trits */
                    const float *xg = x + c0;
#if STUDIO_HAVE_X86_FMV
                    if (use_avx2) {
                        plane_sum = (double)dot_b3_group128_avx2(pg, xg);
                    } else
#endif
                    {
                        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                        for (int b = 0; b < 32; ++b) {
                            const uint8_t bv = pg[b];
                            const float *xb = xg + (b << 2);
                            a0 += b3_f32[bv & 0x3u]        * xb[0];
                            a1 += b3_f32[(bv >> 2) & 0x3u] * xb[1];
                            a2 += b3_f32[(bv >> 4) & 0x3u] * xb[2];
                            a3 += b3_f32[(bv >> 6) & 0x3u] * xb[3];
                        }
                        plane_sum = (double)(a0 + a1) + (double)(a2 + a3);
                    }
                } else {
                    float a0 = 0.0f;
                    for (int c = c0; c < c1; ++c) {
                        const uint8_t bv = p[c >> 2];
                        const uint8_t code = (uint8_t)((bv >> ((c & 3) * 2)) & 0x3u);
                        a0 += b3_f32[code] * x[c];
                    }
                    plane_sum = (double)a0;
                }
                horner = horner * 3.0 + plane_sum;
            }
            row_sum += horner * (double)sc;
        }
        y[r] = (float)row_sum;
    }
    (void)use_avx2;
    return 0;
}

STUDIO_EXPORT int studio_cpu_matvec_b5_g128(
    const uint8_t * restrict packed_planes,
    const float   * restrict scales,
    const float   * restrict x,
    float         * restrict y,
    int            M,
    int            K,
    int            D
) {
    if (!packed_planes || !scales || !x || !y || M <= 0 || K <= 0 || D <= 0 || D > 6) {
        return -1;
    }
    const int G = 128;
    const int gpr = (K + G - 1) / G;
    const int k_pad = gpr * G;
    const int plane_row_bytes = k_pad >> 1;
    const int use_avx2 = cpu_has_avx2_fma();
    /* Branch-free nibble LUT: nibbles 0..4 map to {-2,-1,0,+1,+2}, invalid nibbles -> 0 */
    static const float b5_f32[16] = {
        -2.0f, -1.0f, 0.0f, 1.0f, 2.0f,
         0.0f,  0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f
    };

    #ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (M >= 64)
    #endif
    for (int r = 0; r < M; ++r) {
        double row_sum = 0.0;
        const size_t row_plane_base = (size_t)r * (size_t)D * (size_t)plane_row_bytes;
        const float *row_scales = scales + (size_t)r * (size_t)gpr;

        for (int g = 0; g < gpr; ++g) {
            const float sc = row_scales[g];
            if (sc == 0.0f) {
                continue;
            }
            const int c0 = g * G;
            const int c1 = (c0 + G < K) ? (c0 + G) : K;
            const int full_group = (c1 - c0 == G);
            double horner = 0.0;

            for (int d = 0; d < D; ++d) {
                const uint8_t *p = packed_planes + row_plane_base + (size_t)d * (size_t)plane_row_bytes;
                double plane_sum = 0.0;

                if (full_group) {
                    const uint8_t *pg = p + (size_t)(g << 6); /* 64 bytes = 128 nibbles */
                    const float *xg = x + c0;
#if STUDIO_HAVE_X86_FMV
                    if (use_avx2) {
                        plane_sum = (double)dot_b5_group128_avx2(pg, xg);
                    } else
#endif
                    {
                        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                        for (int b = 0; b < 64; b += 2) {
                            const uint8_t bv0 = pg[b];
                            const uint8_t bv1 = pg[b + 1];
                            const float *xb = xg + (b << 1);
                            a0 += b5_f32[bv0 & 0x0Fu] * xb[0];
                            a1 += b5_f32[bv0 >> 4]    * xb[1];
                            a2 += b5_f32[bv1 & 0x0Fu] * xb[2];
                            a3 += b5_f32[bv1 >> 4]    * xb[3];
                        }
                        plane_sum = (double)(a0 + a1) + (double)(a2 + a3);
                    }
                } else {
                    float a0 = 0.0f;
                    for (int c = c0; c < c1; ++c) {
                        const uint8_t bv = p[c >> 1];
                        const uint8_t nib = (c & 1) ? (uint8_t)(bv >> 4) : (uint8_t)(bv & 0x0Fu);
                        a0 += b5_f32[nib] * x[c];
                    }
                    plane_sum = (double)a0;
                }
                horner = horner * 5.0 + plane_sum;
            }
            row_sum += horner * (double)sc;
        }
        y[r] = (float)row_sum;
    }
    (void)use_avx2;
    return 0;
}

/* =========================================================================
 * Bit-Exact Lossless LQS3 Chunk Codec (Base-3 & Base-5, G<=16)
 * 100% byte-for-byte wire-compatible with engine/low_ram_codec.py:
 *   _pack_lossless_chunk() / decode_lossless_chunk()
 *   dt_code: 0 = BF16 (2B), 1 = F16 (2B), 2 = F32 (4B)
 *   Returns: 0 = OK, -1 = invalid args/corrupt input, -2 = out_buf too small, -3 = OOM
 * ========================================================================= */
#include <stdlib.h>
#include <string.h>

static inline int lqs3_ctz32(uint32_t v) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctz(v);
#else
    int c = 0;
    while ((v & 1u) == 0u) { v >>= 1; ++c; }
    return c;
#endif
}

static inline int lqs3_msb32(uint32_t v) {
#if defined(__GNUC__) || defined(__clang__)
    return 31 - __builtin_clz(v);
#else
    int m = 0;
    while (v > 1u) { v >>= 1; ++m; }
    return m;
#endif
}

static inline int lqs3_ctz64(uint64_t v) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctzll(v);
#else
    int c = 0;
    while ((v & 1ull) == 0ull) { v >>= 1; ++c; }
    return c;
#endif
}

static inline int lqs3_msb64(uint64_t v) {
#if defined(__GNUC__) || defined(__clang__)
    return 63 - __builtin_clzll(v);
#else
    int m = 0;
    while (v > 1ull) { v >>= 1; ++m; }
    return m;
#endif
}

static inline uint16_t lqs3_rd_u16(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static inline uint32_t lqs3_rd_u32(const uint8_t *p) {
    return (uint32_t)p[0]
         | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16)
         | ((uint32_t)p[3] << 24);
}

static inline void lqs3_wr_u16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static inline void lqs3_wr_u32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

typedef struct {
    int64_t mant_odd;
    int32_t min_e;
    int32_t max_e;
    uint8_t is_nz_finite;
    uint8_t is_special;
    uint8_t is_neg_zero;
} lqs3_decomp_t;

static inline lqs3_decomp_t lqs3_decompose_one(uint32_t u, int dt_code) {
    lqs3_decomp_t d;
    d.mant_odd = 0;
    d.min_e = 0;
    d.max_e = 0;
    d.is_nz_finite = 0;
    d.is_special = 0;
    d.is_neg_zero = 0;

    int sign;
    uint32_t exp_f, frac, mant;
    int32_t base_e;

    if (dt_code == 0) { /* BF16 */
        sign = ((u >> 15) & 1u) ? -1 : 1;
        exp_f = (u >> 7) & 0xFFu;
        frac = u & 0x7Fu;
        if (exp_f == 0u && frac == 0u) {
            d.is_neg_zero = (sign < 0) ? 1u : 0u;
            return d;
        }
        if (exp_f == 0xFFu) {
            d.is_special = 1u;
            return d;
        }
        mant = (exp_f == 0u) ? frac : (frac | 0x80u);
        base_e = (exp_f == 0u) ? -133 : ((int32_t)exp_f - 134);
    } else if (dt_code == 1) { /* F16 */
        sign = ((u >> 15) & 1u) ? -1 : 1;
        exp_f = (u >> 10) & 0x1Fu;
        frac = u & 0x3FFu;
        if (exp_f == 0u && frac == 0u) {
            d.is_neg_zero = (sign < 0) ? 1u : 0u;
            return d;
        }
        if (exp_f == 0x1Fu) {
            d.is_special = 1u;
            return d;
        }
        mant = (exp_f == 0u) ? frac : (frac | 0x400u);
        base_e = (exp_f == 0u) ? -24 : ((int32_t)exp_f - 25);
    } else { /* F32 */
        sign = ((u >> 31) & 1u) ? -1 : 1;
        exp_f = (u >> 23) & 0xFFu;
        frac = u & 0x7FFFFFu;
        if (exp_f == 0u && frac == 0u) {
            d.is_neg_zero = (sign < 0) ? 1u : 0u;
            return d;
        }
        if (exp_f == 0xFFu) {
            d.is_special = 1u;
            return d;
        }
        mant = (exp_f == 0u) ? frac : (frac | 0x800000u);
        base_e = (exp_f == 0u) ? -149 : ((int32_t)exp_f - 150);
    }

    int tz = lqs3_ctz32(mant);
    int msb = lqs3_msb32(mant);
    d.mant_odd = (int64_t)(mant >> tz) * (int64_t)sign;
    d.min_e = base_e + tz;
    d.max_e = base_e + msb;
    d.is_nz_finite = 1u;
    return d;
}

static inline uint32_t lqs3_reconstruct_one(int64_t val_int, int32_t shift_e, int dt_code) {
    if (val_int == 0) {
        return 0u;
    }
    uint32_t sign_bit = (val_int < 0) ? 1u : 0u;
    uint64_t mag = (val_int < 0)
        ? ((uint64_t)(-(val_int + 1)) + 1ull)
        : (uint64_t)val_int;
    int tz = lqs3_ctz64(mag);
    mag >>= tz;
    int32_t e2 = -shift_e + tz;
    int msb = lqs3_msb64(mag);
    int32_t top_e = e2 + msb;

    if (dt_code == 0) { /* BF16 */
        if (top_e < -126) {
            int32_t sh = e2 - (-133);
            uint64_t frac = (sh >= 0)
                ? ((sh < 64) ? (mag << sh) : 0ull)
                : ((-sh < 64) ? (mag >> (-sh)) : 0ull);
            return (sign_bit << 15) | (uint32_t)(frac & 0x7Fu);
        }
        int32_t exp_field = top_e + 127;
        int32_t sh = 7 - msb;
        uint64_t sig = (sh >= 0)
            ? ((sh < 64) ? (mag << sh) : 0ull)
            : ((-sh < 64) ? (mag >> (-sh)) : 0ull);
        return (sign_bit << 15) | (((uint32_t)exp_field & 0xFFu) << 7) | (uint32_t)(sig & 0x7Fu);
    }
    if (dt_code == 1) { /* F16 */
        if (top_e < -14) {
            int32_t sh = e2 - (-24);
            uint64_t frac = (sh >= 0)
                ? ((sh < 64) ? (mag << sh) : 0ull)
                : ((-sh < 64) ? (mag >> (-sh)) : 0ull);
            return (sign_bit << 15) | (uint32_t)(frac & 0x3FFu);
        }
        int32_t exp_field = top_e + 15;
        int32_t sh = 10 - msb;
        uint64_t sig = (sh >= 0)
            ? ((sh < 64) ? (mag << sh) : 0ull)
            : ((-sh < 64) ? (mag >> (-sh)) : 0ull);
        return (sign_bit << 15) | (((uint32_t)exp_field & 0x1Fu) << 10) | (uint32_t)(sig & 0x3FFu);
    }
    /* F32 */
    if (top_e < -126) {
        int32_t sh = e2 - (-149);
        uint64_t frac = (sh >= 0)
            ? ((sh < 64) ? (mag << sh) : 0ull)
            : ((-sh < 64) ? (mag >> (-sh)) : 0ull);
        return (sign_bit << 31) | (uint32_t)(frac & 0x7FFFFFu);
    }
    int32_t exp_field = top_e + 127;
    int32_t sh = 23 - msb;
    uint64_t sig = (sh >= 0)
        ? ((sh < 64) ? (mag << sh) : 0ull)
        : ((-sh < 64) ? (mag >> (-sh)) : 0ull);
    return (sign_bit << 31) | (((uint32_t)exp_field & 0xFFu) << 23) | (uint32_t)(sig & 0x7FFFFFu);
}

typedef struct {
    uint8_t *data;
    size_t   len;
    size_t   cap;
} lqs3_buf_t;

static int lqs3_buf_reserve(lqs3_buf_t *b, size_t need) {
    if (need <= b->cap) {
        return 0;
    }
    size_t ncap = (b->cap > 0) ? b->cap : 256u;
    while (ncap < need) {
        ncap <<= 1;
    }
    uint8_t *nd = (uint8_t *)realloc(b->data, ncap);
    if (!nd) {
        return -1;
    }
    b->data = nd;
    b->cap = ncap;
    return 0;
}

STUDIO_EXPORT int studio_cpu_lqs3_encode_chunk(
    const uint8_t * restrict raw_bytes,
    uint32_t       n_elems,
    int            dt_code,
    int            base,
    int            group_size,
    uint8_t       * restrict out_buf,
    size_t         out_cap,
    size_t        * restrict out_len,
    uint32_t      * restrict out_stats_5 /* [num_groups, total_d, n_outliers, n_neg_zeros, use_u8_shift] */
) {
    if ((n_elems > 0 && !raw_bytes) || !out_buf || !out_len || !out_stats_5) {
        return -1;
    }
    if (dt_code < 0 || dt_code > 2 || (base != 3 && base != 5) || group_size <= 0 || group_size > 16) {
        return -1;
    }

    const uint32_t num_groups = (n_elems + (uint32_t)group_size - 1u) / (uint32_t)group_size;
    const int elem_bytes = (dt_code == 2) ? 4 : 2;
    const int out_rec_sz = 4 + elem_bytes;
    const int nz_width = (base == 3) ? 1 : 2;
    const int half = base / 2;

    int32_t *shifts = num_groups ? (int32_t *)malloc((size_t)num_groups * sizeof(int32_t)) : NULL;
    uint8_t *group_d = num_groups ? (uint8_t *)malloc((size_t)num_groups) : NULL;
    if (num_groups && (!shifts || !group_d)) {
        free(shifts);
        free(group_d);
        return -3;
    }

    lqs3_buf_t nz_masks = { NULL, 0, 0 };
    lqs3_buf_t payload  = { NULL, 0, 0 };
    lqs3_buf_t outliers = { NULL, 0, 0 };
    lqs3_buf_t neg_zeros = { NULL, 0, 0 };

    /* Pre-size dynamic buffers near typical 1.2x weight size to minimize reallocs */
    if (num_groups > 0) {
        if (lqs3_buf_reserve(&nz_masks, (size_t)num_groups * 16u) != 0 ||
            lqs3_buf_reserve(&payload, (size_t)n_elems * (size_t)elem_bytes + 64u) != 0) {
            free(shifts); free(group_d);
            free(nz_masks.data); free(payload.data);
            return -3;
        }
    }

    uint64_t bit_buf = 0ull;
    int bit_cnt = 0;
    uint32_t total_d = 0u;
    uint32_t n_outliers = 0u;
    uint32_t n_neg_zeros = 0u;
    int use_u8_shift = 1;
    int rc = 0;

    for (uint32_t g = 0; g < num_groups; ++g) {
        const uint32_t g0 = g * (uint32_t)group_size;
        const uint32_t g_len = (n_elems - g0 < (uint32_t)group_size) ? (n_elems - g0) : (uint32_t)group_size;

        uint32_t raw_u[16];
        lqs3_decomp_t dec[16];
        int has_nz = 0;
        int32_t g_max_e = -2147483647;

        for (uint32_t k = 0; k < g_len; ++k) {
            const uint8_t *ep = raw_bytes + (size_t)(g0 + k) * (size_t)elem_bytes;
            uint32_t u = (dt_code == 2) ? lqs3_rd_u32(ep) : (uint32_t)lqs3_rd_u16(ep);
            raw_u[k] = u;
            dec[k] = lqs3_decompose_one(u, dt_code);
            if (dec[k].is_nz_finite) {
                if (!has_nz || dec[k].max_e > g_max_e) {
                    g_max_e = dec[k].max_e;
                }
                has_nz = 1;
            }
            if (dec[k].is_special) {
                if (lqs3_buf_reserve(&outliers, outliers.len + (size_t)out_rec_sz) != 0) { rc = -3; goto cleanup; }
                lqs3_wr_u32(outliers.data + outliers.len, g0 + k);
                if (dt_code == 2) lqs3_wr_u32(outliers.data + outliers.len + 4, u);
                else lqs3_wr_u16(outliers.data + outliers.len + 4, (uint16_t)u);
                outliers.len += (size_t)out_rec_sz;
                ++n_outliers;
            } else if (dec[k].is_neg_zero) {
                if (lqs3_buf_reserve(&neg_zeros, neg_zeros.len + 4u) != 0) { rc = -3; goto cleanup; }
                lqs3_wr_u32(neg_zeros.data + neg_zeros.len, g0 + k);
                neg_zeros.len += 4u;
                ++n_neg_zeros;
            }
        }

        if (!has_nz) {
            shifts[g] = 0;
            group_d[g] = 0u;
            continue;
        }

        const int32_t min_dense_e = g_max_e - 55; /* MAX_EXACT_BITS - 1 */
        int has_dense = 0;
        int32_t dense_min_e = 0;

        for (uint32_t k = 0; k < g_len; ++k) {
            if (!dec[k].is_nz_finite) continue;
            if (dec[k].min_e < min_dense_e) {
                if (lqs3_buf_reserve(&outliers, outliers.len + (size_t)out_rec_sz) != 0) { rc = -3; goto cleanup; }
                lqs3_wr_u32(outliers.data + outliers.len, g0 + k);
                if (dt_code == 2) lqs3_wr_u32(outliers.data + outliers.len + 4, raw_u[k]);
                else lqs3_wr_u16(outliers.data + outliers.len + 4, (uint16_t)raw_u[k]);
                outliers.len += (size_t)out_rec_sz;
                ++n_outliers;
            } else {
                if (!has_dense || dec[k].min_e < dense_min_e) {
                    dense_min_e = dec[k].min_e;
                }
                has_dense = 1;
            }
        }

        if (!has_dense) {
            shifts[g] = 0;
            group_d[g] = 0u;
            continue;
        }

        const int32_t shift_e = -dense_min_e;
        shifts[g] = shift_e;
        if (shift_e < 0 || shift_e > 255) {
            use_u8_shift = 0;
        }

        int8_t lane_digits[16][44];
        uint8_t lane_len[16];
        uint8_t d_max = 0u;

        for (uint32_t k = 0; k < g_len; ++k) {
            if (!dec[k].is_nz_finite || dec[k].min_e < min_dense_e) {
                lane_len[k] = 0u;
                continue;
            }
            const uint32_t sh_amt = (uint32_t)(dec[k].min_e + shift_e);
            const uint64_t mag = (dec[k].mant_odd < 0)
                ? (uint64_t)(-dec[k].mant_odd)
                : (uint64_t)dec[k].mant_odd;
            const uint64_t smag = mag << sh_amt;
            int64_t v = (dec[k].mant_odd < 0) ? -(int64_t)smag : (int64_t)smag;
            uint8_t dl = 0u;
            while (v != 0) {
                int64_t r = v % base;
                if (r < 0) r += base;
                if (r > half) r -= base;
                lane_digits[k][dl++] = (int8_t)r;
                v = (v - r) / base;
            }
            lane_len[k] = dl;
            if (dl > d_max) d_max = dl;
        }

        group_d[g] = d_max;
        total_d += (uint32_t)d_max;

        if (d_max > 0) {
            if (lqs3_buf_reserve(&nz_masks, nz_masks.len + (size_t)d_max * 2u) != 0) { rc = -3; goto cleanup; }
            if (lqs3_buf_reserve(&payload, payload.len + ((size_t)d_max * (size_t)g_len * (size_t)nz_width + 16u) / 8u + 4u) != 0) { rc = -3; goto cleanup; }

            for (int p = (int)d_max - 1; p >= 0; --p) {
                uint16_t mask = 0u;
                for (uint32_t k = 0; k < g_len; ++k) {
                    int8_t dig = (p < (int)lane_len[k]) ? lane_digits[k][p] : 0;
                    if (dig != 0) {
                        mask |= (uint16_t)(1u << k);
                        uint32_t code;
                        if (base == 3) {
                            code = (dig > 0) ? 1u : 0u;
                        } else {
                            code = (dig < 0) ? (uint32_t)(dig + 2) : (uint32_t)(dig + 1);
                        }
                        bit_buf |= ((uint64_t)code) << bit_cnt;
                        bit_cnt += nz_width;
                        while (bit_cnt >= 8) {
                            payload.data[payload.len++] = (uint8_t)(bit_buf & 0xFFu);
                            bit_buf >>= 8;
                            bit_cnt -= 8;
                        }
                    }
                }
                lqs3_wr_u16(nz_masks.data + nz_masks.len, mask);
                nz_masks.len += 2u;
            }
        }
    }

    if (bit_cnt > 0) {
        if (lqs3_buf_reserve(&payload, payload.len + 1u) != 0) { rc = -3; goto cleanup; }
        payload.data[payload.len++] = (uint8_t)(bit_buf & 0xFFu);
    }

    const size_t shift_bytes_len = (size_t)num_groups * (use_u8_shift ? 1u : 2u);
    const size_t gd_bytes_len = (size_t)num_groups;
    const size_t total_out = 32u + shift_bytes_len + gd_bytes_len + nz_masks.len + payload.len + outliers.len + neg_zeros.len;
    *out_len = total_out;
    if (total_out > out_cap) {
        rc = -2;
        goto cleanup;
    }

    /* Header <IBBBBIIIIII (32 bytes) */
    lqs3_wr_u32(out_buf + 0, n_elems);
    out_buf[4] = use_u8_shift ? 0u : 1u;
    out_buf[5] = (uint8_t)base;
    out_buf[6] = (uint8_t)group_size;
    out_buf[7] = 0u;
    lqs3_wr_u32(out_buf + 8,  (uint32_t)shift_bytes_len);
    lqs3_wr_u32(out_buf + 12, (uint32_t)gd_bytes_len);
    lqs3_wr_u32(out_buf + 16, (uint32_t)nz_masks.len);
    lqs3_wr_u32(out_buf + 20, (uint32_t)payload.len);
    lqs3_wr_u32(out_buf + 24, n_outliers);
    lqs3_wr_u32(out_buf + 28, n_neg_zeros);

    size_t pos = 32u;
    if (use_u8_shift) {
        for (uint32_t g = 0; g < num_groups; ++g) {
            out_buf[pos++] = (uint8_t)shifts[g];
        }
    } else {
        for (uint32_t g = 0; g < num_groups; ++g) {
            lqs3_wr_u16(out_buf + pos, (uint16_t)(int16_t)shifts[g]);
            pos += 2u;
        }
    }
    if (gd_bytes_len) { memcpy(out_buf + pos, group_d, gd_bytes_len); pos += gd_bytes_len; }
    if (nz_masks.len) { memcpy(out_buf + pos, nz_masks.data, nz_masks.len); pos += nz_masks.len; }
    if (payload.len)  { memcpy(out_buf + pos, payload.data, payload.len); pos += payload.len; }
    if (outliers.len) { memcpy(out_buf + pos, outliers.data, outliers.len); pos += outliers.len; }
    if (neg_zeros.len){ memcpy(out_buf + pos, neg_zeros.data, neg_zeros.len); pos += neg_zeros.len; }

    out_stats_5[0] = num_groups;
    out_stats_5[1] = total_d;
    out_stats_5[2] = n_outliers;
    out_stats_5[3] = n_neg_zeros;
    out_stats_5[4] = (uint32_t)use_u8_shift;

cleanup:
    free(shifts);
    free(group_d);
    free(nz_masks.data);
    free(payload.data);
    free(outliers.data);
    free(neg_zeros.data);
    return rc;
}

STUDIO_EXPORT int studio_cpu_lqs3_decode_chunk(
    const uint8_t * restrict blob,
    size_t         blob_len,
    int            dt_code,
    uint8_t       * restrict out_raw,
    size_t         out_raw_cap,
    size_t        * restrict out_raw_len
) {
    if (!blob || blob_len < 32u || !out_raw || !out_raw_len || dt_code < 0 || dt_code > 2) {
        return -1;
    }

    const uint32_t n_elems     = lqs3_rd_u32(blob + 0);
    const uint8_t  shift_code  = blob[4];
    const uint8_t  base        = blob[5];
    const uint8_t  group_size  = blob[6];
    const uint32_t len_shift   = lqs3_rd_u32(blob + 8);
    const uint32_t len_gd      = lqs3_rd_u32(blob + 12);
    const uint32_t len_masks   = lqs3_rd_u32(blob + 16);
    const uint32_t len_payload = lqs3_rd_u32(blob + 20);
    const uint32_t n_outliers  = lqs3_rd_u32(blob + 24);
    const uint32_t n_neg_zeros = lqs3_rd_u32(blob + 28);

    if ((base != 3u && base != 5u) || group_size == 0u || group_size > 16u || shift_code > 1u) {
        return -1;
    }

    const size_t elem_bytes = (dt_code == 2) ? 4u : 2u;
    const size_t out_rec_sz = 4u + elem_bytes;
    const size_t req_raw = (size_t)n_elems * elem_bytes;
    *out_raw_len = req_raw;
    if (req_raw > out_raw_cap) {
        return -2;
    }

    const size_t off_shift   = 32u;
    const size_t off_gd      = off_shift + (size_t)len_shift;
    const size_t off_masks   = off_gd + (size_t)len_gd;
    const size_t off_payload = off_masks + (size_t)len_masks;
    const size_t off_out     = off_payload + (size_t)len_payload;
    const size_t off_nz      = off_out + (size_t)n_outliers * out_rec_sz;
    const size_t off_end     = off_nz + (size_t)n_neg_zeros * 4u;
    if (off_end > blob_len) {
        return -1;
    }
    if ((size_t)len_shift < (size_t)len_gd * (shift_code == 0u ? 1u : 2u)) {
        return -1;
    }

    const uint8_t *shift_ptr = blob + off_shift;
    const uint8_t *gd_ptr    = blob + off_gd;
    const uint8_t *mask_ptr  = blob + off_masks;
    const uint8_t *pay_ptr   = blob + off_payload;
    const uint8_t *out_ptr   = blob + off_out;
    const uint8_t *nz_ptr    = blob + off_nz;

    if (req_raw > 0u) {
        memset(out_raw, 0, req_raw);
    }

    const int nz_width = (base == 3u) ? 1 : 2;
    const uint32_t nz_mask_bits = (1u << nz_width) - 1u;
    static const int8_t b3_dec[2] = { -1, 1 };
    static const int8_t b5_dec[4] = { -2, -1, 1, 2 };

    size_t bit_pos = 0u;
    size_t mask_pos = 0u;

    for (uint32_t g = 0; g < len_gd; ++g) {
        const uint8_t d_max = gd_ptr[g];
        if (d_max == 0u) {
            continue;
        }
        const uint32_t g0 = g * (uint32_t)group_size;
        if (g0 >= n_elems) {
            break;
        }
        const uint32_t g_len = (n_elems - g0 < (uint32_t)group_size) ? (n_elems - g0) : (uint32_t)group_size;
        int64_t accs[16];
        for (uint32_t k = 0; k < g_len; ++k) accs[k] = 0;

        for (uint32_t d = 0; d < (uint32_t)d_max; ++d) {
            if (mask_pos + 2u > (size_t)len_masks) {
                return -1;
            }
            const uint16_t mask = lqs3_rd_u16(mask_ptr + mask_pos);
            mask_pos += 2u;
            for (uint32_t k = 0; k < g_len; ++k) {
                int64_t acc = accs[k] * (int64_t)base;
                if ((mask >> k) & 1u) {
                    const size_t byte_i = bit_pos >> 3;
                    const unsigned bit_off = (unsigned)(bit_pos & 7u);
                    if (byte_i >= (size_t)len_payload) {
                        return -1;
                    }
                    uint32_t val = (uint32_t)(pay_ptr[byte_i] >> bit_off);
                    if (bit_off + (unsigned)nz_width > 8u && byte_i + 1u < (size_t)len_payload) {
                        val |= (uint32_t)pay_ptr[byte_i + 1u] << (8u - bit_off);
                    }
                    bit_pos += (size_t)nz_width;
                    const uint32_t code = val & nz_mask_bits;
                    acc += (base == 3u) ? (int64_t)b3_dec[code] : (int64_t)b5_dec[code];
                }
                accs[k] = acc;
            }
        }

        const int32_t sh = (shift_code == 0u)
            ? (int32_t)shift_ptr[g]
            : (int32_t)(int16_t)lqs3_rd_u16(shift_ptr + (size_t)g * 2u);

        for (uint32_t k = 0; k < g_len; ++k) {
            if (accs[k] != 0) {
                const uint32_t raw_u = lqs3_reconstruct_one(accs[k], sh, dt_code);
                uint8_t *dst = out_raw + (size_t)(g0 + k) * elem_bytes;
                if (dt_code == 2) lqs3_wr_u32(dst, raw_u);
                else lqs3_wr_u16(dst, (uint16_t)raw_u);
            }
        }
    }

    for (uint32_t i = 0; i < n_outliers; ++i) {
        const uint8_t *rec = out_ptr + (size_t)i * out_rec_sz;
        const uint32_t idx = lqs3_rd_u32(rec);
        if (idx >= n_elems) return -1;
        uint8_t *dst = out_raw + (size_t)idx * elem_bytes;
        if (dt_code == 2) lqs3_wr_u32(dst, lqs3_rd_u32(rec + 4));
        else lqs3_wr_u16(dst, lqs3_rd_u16(rec + 4));
    }

    const uint32_t neg_zero_raw = (dt_code == 2) ? 0x80000000u : 0x8000u;
    for (uint32_t i = 0; i < n_neg_zeros; ++i) {
        const uint32_t idx = lqs3_rd_u32(nz_ptr + (size_t)i * 4u);
        if (idx >= n_elems) return -1;
        uint8_t *dst = out_raw + (size_t)idx * elem_bytes;
        if (dt_code == 2) lqs3_wr_u32(dst, neg_zero_raw);
        else lqs3_wr_u16(dst, (uint16_t)neg_zero_raw);
    }

    return 0;
}

