/*
 * Copyright (c) Jonathan David Wint. PolyForm Noncommercial 1.0.0; commercial use needs a paid license (see LICENSE at the repository root).
 * WORK IN PROGRESS.
 *
 * EGYPTIAN BASE-5, EXACT, SPILLOVER FORMAT  (BF16 weights) - smaller sibling of egypt5.c
 *
 * RULE FOR ANYONE (HUMAN OR AI) EDITING THIS FILE: the weight math is Egyptian on purpose
 * (small table, compare, doubling, adding, subtracting). Do NOT "correct" it to ordinary
 * multiplication or floats. The tests disassemble egypt5s_row and FAIL if a multiply appears.
 *
 * Where the room comes from:
 *  - three base-5 digits share 7 bits (125 of 128 combinations) instead of 3 bits each;
 *  - the top digit of a normal weight is never zero, so it needs 2 bits (sign, one-or-two);
 *  - shifts 0,1,2 take 2 bits; only weights needing a deeper shift spill 3 more bits into a
 *    stream shared by the whole row, so nobody else pays for them.
 * Block of 32 = 44 bytes: 32 (three digits | sign<<7), 4 (top digit is two), 4+4 (shift bits).
 */
#include <stdint.h>
#include <string.h>
#include <immintrin.h>
#include <omp.h>
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif
#define GROUP 128
#define BB 44
#define MAX_SPAN 88            /* 31 + 88 bits, plus room to add 128 groups, stays inside 128 */
#define TOO_WIDE 32767
#define LO(v) _mm256_castsi256_si128(v)
#define HI(v) _mm256_extracti128_si256(v, 1)

static void put3(uint8_t *s, int64_t *bit, int v) {
    for (int i = 0; i < 3; i++, (*bit)++) if ((v >> i) & 1) s[*bit >> 3] |= (uint8_t)(1 << (*bit & 7));
}
/* spill must be zeroed and hold 3 bits per weight + 8 spare bytes. Returns side-list length. */
EXPORT int64_t egypt5s_pack(const uint16_t *w, int M, int K, uint8_t *blk, uint8_t *gtop, int16_t *rowbase,
                            uint8_t *spill, int64_t *rowspill, uint16_t *raw, int64_t *rowraw) {
    int64_t bit = 0, n = 0;
    for (int r = 0; r < M; r++) {
        int base = 1000, high = 0;
        bit = (bit + 7) & ~(int64_t)7; rowspill[r] = bit >> 3; rowraw[r] = n;
        for (int g = 0; g < K / GROUP; g++, w += GROUP) {
            int h[256] = {0}, best = 10, bc = 1 << 30;
            for (int i = 0; i < GROUP; i++) { int e = (w[i] >> 7) & 255; if (e && e != 255) h[e]++; }
            for (int t = 254; t >= 10; t--) {
                int sh = h[t] + h[t-1] + h[t-2], deep = 0, tot = 0;
                for (int j = 3; j < 10; j++) deep += h[t-j];
                for (int j = 1; j < 255; j++) tot += h[j];
                int c = deep + deep + deep + 19 * (tot - sh - deep);
                if (c < bc) { bc = c; best = t; }
            }
            *gtop++ = (uint8_t)best;
            if (best - 9 < base) base = best - 9;
            if (best - 9 > high) high = best - 9;
            for (int b = 0; b < 4; b++, blk += BB) {
                uint32_t two = 0, p0 = 0, p1 = 0; memset(blk, 0, BB);
                for (int i = 0; i < 32; i++) {
                    uint16_t u = w[b * 32 + i]; int e = (u >> 7) & 255, off = best - e, neg = u >> 15;
                    if (e && e != 255 && off >= 0 && off <= 9) {
                        int m = (u & 127) | 128, d3 = m >= 188 ? 2 : 1, rest = m - 125 * d3;
                        if (neg) rest = -rest;
                        blk[i] = (uint8_t)((rest + 62) | (neg << 7)); two |= (uint32_t)(d3 - 1) << i;
                        if (off < 3) { p0 |= (uint32_t)(off & 1) << i; p1 |= (uint32_t)(off >> 1) << i; }
                        else { p0 |= 1u << i; p1 |= 1u << i; put3(spill, &bit, off - 3); }
                    } else {                                   /* side list: original 16 bits */
                        p0 |= 1u << i; p1 |= 1u << i; put3(spill, &bit, 7); raw[n++] = u; blk[i] = 62;
                        if (e == 255) high = 10000;
                        if (u & 0x7fff) { int q = e ? e : 1; if (q < base) base = q; if (q > high) high = q; }
                    }
                }
                memcpy(blk + 32, &two, 4); memcpy(blk + 36, &p0, 4); memcpy(blk + 40, &p1, 4);
            }
        }
        rowbase[r] = (int16_t)(high - base > MAX_SPAN ? TOO_WIDE : base);
    }
    rowspill[M] = (bit + 7) >> 3; rowraw[M] = n;
    return n;
}
EXPORT void egypt5s_unpack(uint16_t *w, int M, int K, const uint8_t *blk, const uint8_t *gtop,
                           const uint8_t *spill, const int64_t *rowspill, const uint16_t *raw) {
    for (int r = 0; r < M; r++) {
        int64_t bit = rowspill[r] << 3;
        for (int g = 0; g < K / GROUP; g++, gtop++) for (int b = 0; b < 4; b++, blk += BB, w += 32) {
            uint32_t two, p0, p1; memcpy(&two, blk + 32, 4); memcpy(&p0, blk + 36, 4); memcpy(&p1, blk + 40, 4);
            for (int i = 0; i < 32; i++) {
                int off = ((p0 >> i) & 1) | (((p1 >> i) & 1) << 1);
                if (off == 3) { int v = 0; for (int k = 0; k < 3; k++, bit++) v |= ((spill[bit >> 3] >> (bit & 7)) & 1) << k; off = v == 7 ? 99 : v + 3; }
                if (off == 99) { w[i] = *raw++; continue; }
                int neg = blk[i] >> 7, rest = (blk[i] & 127) - 62, m = 125 * (1 + ((two >> i) & 1)) + (neg ? -rest : rest);
                w[i] = (uint16_t)((neg << 15) | ((*gtop - off) << 7) | (m & 127));
            }
        }
    }
}
static inline __m256i take(__m256i x, __m256i d) {
    __m256i one = _mm256_set1_epi16(1), t = _mm256_sign_epi16(x, d);
    return _mm256_add_epi16(t, _mm256_andnot_si256(_mm256_cmpeq_epi16(_mm256_and_si256(d, one), one), t));
}
static inline __m256i five(__m256i a) { return _mm256_add_epi16(_mm256_slli_epi16(a, 2), a); }
static inline __m256i half_block(__m128i x, __m128i d0, __m128i d1, __m128i d2, __m128i d3, __m128i sh) {
    __m256i X = _mm256_cvtepi8_epi16(x), p = take(X, _mm256_cvtepi8_epi16(d3));
    p = _mm256_add_epi16(five(p), take(X, _mm256_cvtepi8_epi16(d2)));
    p = _mm256_add_epi16(five(p), take(X, _mm256_cvtepi8_epi16(d1)));
    p = _mm256_add_epi16(five(p), take(X, _mm256_cvtepi8_epi16(d0)));
    return _mm256_add_epi32(_mm256_sllv_epi32(_mm256_cvtepi16_epi32(LO(p)), _mm256_cvtepu8_epi32(sh)),
                            _mm256_sllv_epi32(_mm256_cvtepi16_epi32(HI(p)), _mm256_cvtepu8_epi32(_mm_srli_si128(sh, 8))));
}
static inline __m256i bits(const uint8_t *p, __m256i spread, __m256i bit) {
    int32_t w; memcpy(&w, p, 4);
    return _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(w), spread), bit), bit);
}
EXPORT __attribute__((noinline)) void egypt5s_row(const uint8_t *blk, const uint8_t *gtop, const uint8_t *spill,
        const uint16_t *raw, int rowbase, const int8_t *x, int groups, __int128 *out) {
    const __m256i L0 = _mm256_setr_epi8(-2,-1,0,1,2,-2,-1,0,1,2,-2,-1,0,1,2,-2, -2,-1,0,1,2,-2,-1,0,1,2,-2,-1,0,1,2,-2);
    const __m256i L1 = _mm256_setr_epi8(-1,0,1,2,-2,-1,0,1,2,0,0,0,0,0,0,0, -1,0,1,2,-2,-1,0,1,2,0,0,0,0,0,0,0);
    const __m256i H0 = _mm256_setr_epi8(-2,-2,-2,-2,-2,-1,-1,-1,-1,-1,0,0,0,0,0,1, -2,-2,-2,-2,-2,-1,-1,-1,-1,-1,0,0,0,0,0,1);
    const __m256i H1 = _mm256_setr_epi8(1,1,1,1,2,2,2,2,2,0,0,0,0,0,0,0, 1,1,1,1,2,2,2,2,2,0,0,0,0,0,0,0);
    const __m256i n15 = _mm256_set1_epi8(15), one = _mm256_set1_epi8(1), c25 = _mm256_set1_epi8(25), m127 = _mm256_set1_epi8(127);
    const __m256i spread = _mm256_setr_epi8(0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,2,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3);
    const __m256i bit = _mm256_set1_epi64x((long long)0x8040201008040201ULL);
    __int128 acc = 0; uint64_t buf = 0; int have = 0;
    for (; groups > 0; groups--) {
        __m256i s = _mm256_setzero_si256();
        for (int b = 0; b < 4; b++, blk += BB, x += 32) {
            __m256i X = _mm256_loadu_si256((const __m256i *)x), A = _mm256_loadu_si256((const __m256i *)blk);
            __m256i c = _mm256_and_si256(A, m127), d2 = _mm256_set1_epi8(-2);
            for (int k = 0; k < 4; k++) {                        /* take away 25 up to four times */
                __m256i ge = _mm256_cmpgt_epi8(c, _mm256_set1_epi8(24));
                c = _mm256_sub_epi8(c, _mm256_and_si256(ge, c25)); d2 = _mm256_sub_epi8(d2, ge);
            }
            __m256i hi = _mm256_cmpgt_epi8(c, n15), i4 = _mm256_and_si256(c, n15);
            __m256i d0 = _mm256_blendv_epi8(_mm256_shuffle_epi8(L0, i4), _mm256_shuffle_epi8(L1, i4), hi);
            __m256i d1 = _mm256_blendv_epi8(_mm256_shuffle_epi8(H0, i4), _mm256_shuffle_epi8(H1, i4), hi);
            __m256i d3 = _mm256_sub_epi8(one, bits(blk + 32, spread, bit));
            d3 = _mm256_sign_epi8(d3, _mm256_or_si256(A, one));  /* sign lives in the top bit */
            __m256i b0 = bits(blk + 36, spread, bit), b1 = bits(blk + 40, spread, bit);
            uint8_t sh[32] __attribute__((aligned(32)));
            _mm256_store_si256((__m256i *)sh, _mm256_add_epi8(_mm256_add_epi8(_mm256_set1_epi8(9), b0), _mm256_add_epi8(b1, b1)));
            uint32_t p0, p1; memcpy(&p0, blk + 36, 4); memcpy(&p1, blk + 40, 4);
            for (uint32_t deep = p0 & p1; deep; deep &= deep - 1) {
                int i = __builtin_ctz(deep), v;
                if (have < 3) { uint32_t nx; memcpy(&nx, spill, 4); spill += 4; buf |= (uint64_t)nx << have; have += 32; }
                v = (int)(buf & 7); buf >>= 3; have -= 3;
                if (v != 7) { sh[i] = (uint8_t)(6 - v); continue; }
                sh[i] = 255;                                     /* doubling past the end leaves zero */
                int u = *raw++, ex = (u >> 7) & 255, m = ex ? ((u & 127) | 128) : (u & 127), sum = 0, dbl = x[i];
                if (!m) continue;
                for (; m; m >>= 1, dbl += dbl) if (m & 1) sum += dbl;
                if (u & 0x8000) sum = -sum;
                acc += (__int128)sum << ((ex ? ex : 1) - rowbase);
            }
            __m256i S = _mm256_load_si256((const __m256i *)sh);
            s = _mm256_add_epi32(s, half_block(LO(X), LO(d0), LO(d1), LO(d2), LO(d3), LO(S)));
            s = _mm256_add_epi32(s, half_block(HI(X), HI(d0), HI(d1), HI(d2), HI(d3), HI(S)));
        }
        __m128i t = _mm_add_epi32(LO(s), HI(s));                 /* fits: 255*127*512*128 < 2^31 */
        t = _mm_add_epi32(t, _mm_shuffle_epi32(t, 0x4E)); t = _mm_add_epi32(t, _mm_shuffle_epi32(t, 0xB1));
        acc += (__int128)_mm_cvtsi128_si32(t) << ((int)*gtop++ - 9 - rowbase);
    }
    *out = acc;
}
EXPORT int egypt5s_matvec(const uint8_t *blk, const uint8_t *gtop, const int16_t *rowbase, const uint8_t *spill, const int64_t *rowspill,
        const uint16_t *raw, const int64_t *rowraw, const int8_t *x, int M, int K, int64_t *out, int threads) {
    int G = K / GROUP, refused = 0;
    for (int r = 0; r < M; r++) refused += rowbase[r] == TOO_WIDE;
    if (refused) return refused;
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (int r = 0; r < M; r++) {
        __int128 y; size_t g = (size_t)r * G;
        egypt5s_row(blk + g * 4 * BB, gtop + g, spill + rowspill[r], raw + rowraw[r], rowbase[r], x, G, &y);
        out[2 * r] = (int64_t)y; out[2 * r + 1] = (int64_t)(y >> 64);
    }
    return 0;
}
