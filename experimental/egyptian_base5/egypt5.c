/*
 * Copyright (c) Jonathan David Wint. PolyForm Noncommercial 1.0.0; commercial use needs a paid license (see LICENSE at the repository root).
 * WORK IN PROGRESS.
 *
 * EGYPTIAN BASE-5, BIT LEVEL, EXACT  (BF16 weights)
 *
 * RULE FOR ANYONE (HUMAN OR AI) EDITING THIS FILE:
 * The weight math is Egyptian on purpose: small lookup table, doubling, adding,
 * subtracting. Do NOT "correct" it to ordinary multiplication or to floats.
 * test_egypt5.py disassembles egypt5_row and FAILS if a multiply appears.
 *
 * Every weight = (four base-5 digits, each -2..+2) doubled 'shift' times.
 * 13 bits per weight: 10 for four digits (two pairs, 25 combinations in 5 bits),
 * 3 for the weight's own shift. Weights that do not fit the group's window of
 * 8 shifts are kept exactly in a side list (position + original 16 bits).
 *
 * Block of 32 weights = 52 bytes: 32 bytes (low pair | shift<<5),
 * 16 bytes (high pair, low 4 bits), 4 bytes (high pair, 5th bit). Group = 4 blocks.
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
#define BLOCK_BYTES 52
#define MAX_SPAN 80            /* widest doubling a row's 128-bit total can safely hold */
#define TOO_WIDE 32767         /* row is stored exactly but must not be run */

/* ---------- storage: pack / unpack (not part of the running math) ---------- */
static int split(uint16_t u, int *mant, int *e) {      /* 1 = ordinary number */
    int ex = (u >> 7) & 255, m = u & 127;
    *e = ex ? ex : 1;
    *mant = ex ? (m | 128) : m;
    if (u & 0x8000) *mant = -*mant;
    return ex != 0 && ex != 255;
}
/* Returns side-list length, or -1 if it would exceed cap. K must be a multiple of 128. */
EXPORT int64_t egypt5_pack(const uint16_t *w, int M, int K, uint8_t *blocks, uint8_t *gtop,
                           uint8_t *gcount, int16_t *rowbase, uint32_t *rowstart,
                           uint8_t *opos, uint16_t *oraw, int64_t cap) {
    int64_t n = 0;
    for (int r = 0; r < M; r++) {
        int base = 1000, high = 0; rowstart[r] = (uint32_t)n;
        for (int g = 0; g < K / GROUP; g++) {
            const uint16_t *q = w + (size_t)r * K + (size_t)g * GROUP;
            int hist[256] = {0}, best = 8, bc = -1, c = 0;
            for (int i = 0; i < GROUP; i++) { int m, e; if (split(q[i], &m, &e)) hist[e]++; }
            for (int t = 254; t >= 8; t--) {
                int s = 0; for (int j = 0; j < 8; j++) s += hist[t - j];
                if (s > bc) { bc = s; best = t; }
            }
            *gtop++ = (uint8_t)best;
            if (best - 7 < base) base = best - 7;
            if (best - 7 > high) high = best - 7;
            for (int b = 0; b < 4; b++, blocks += BLOCK_BYTES) {
                memset(blocks, 0, BLOCK_BYTES);
                for (int i = 0; i < 32; i++) {
                    uint16_t u = q[b * 32 + i]; int m, e, sh = 0, v = 0;
                    int ok = split(u, &m, &e);
                    if (ok && e <= best && e >= best - 7) { v = m; sh = e - (best - 7); }
                    else if (u != 0) {
                        if (n >= cap) return -1;
                        opos[n] = (uint8_t)(b * 32 + i); oraw[n++] = u; c++;
                        if (e < base) base = e;
                        if (e > high) high = e;
                        if (((u >> 7) & 255) == 255) high = 10000;   /* infinity or not-a-number */
                    }
                    int code = v + 312, lo = code % 25, hi = code / 25;
                    blocks[i] = (uint8_t)(lo | (sh << 5));
                    blocks[32 + (i & 15)] |= (uint8_t)((hi & 15) << (i < 16 ? 0 : 4));
                    blocks[48 + (i >> 3)] |= (uint8_t)((hi >> 4) << (i & 7));
                }
            }
            *gcount++ = (uint8_t)c;
        }
        rowbase[r] = (int16_t)(high - base > MAX_SPAN ? TOO_WIDE : base);
    }
    rowstart[M] = (uint32_t)n;
    return n;
}
EXPORT void egypt5_unpack(uint16_t *w, int M, int K, const uint8_t *blocks, const uint8_t *gtop,
                          const uint8_t *gcount, const uint8_t *opos, const uint16_t *oraw) {
    int64_t n = 0, ng = (int64_t)M * (K / GROUP);
    for (int64_t g = 0; g < ng; g++, w += GROUP) {
        for (int b = 0; b < 4; b++, blocks += BLOCK_BYTES)
            for (int i = 0; i < 32; i++) {
                int lo = blocks[i] & 31, sh = blocks[i] >> 5;
                int hi = ((blocks[32 + (i & 15)] >> (i < 16 ? 0 : 4)) & 15) | (((blocks[48 + (i >> 3)] >> (i & 7)) & 1) << 4);
                int v = lo + 25 * hi - 312, a = v < 0 ? -v : v;
                w[b * 32 + i] = v ? (uint16_t)((v < 0 ? 0x8000 : 0) | ((gtop[g] - 7 + sh) << 7) | (a & 127)) : 0;
            }
        for (int c = gcount[g]; c > 0; c--, n++) w[opos[n]] = oraw[n];
    }
}

/* ---------- running math: table, doubling, adding, subtracting ONLY ---------- */
static inline __m256i take(__m256i x, __m256i d) {     /* 0, x, x+x, or the negatives */
    __m256i one = _mm256_set1_epi16(1), t = _mm256_sign_epi16(x, d);
    __m256i odd = _mm256_cmpeq_epi16(_mm256_and_si256(d, one), one);
    return _mm256_add_epi16(t, _mm256_andnot_si256(odd, t));
}
static inline __m256i five(__m256i a) { return _mm256_add_epi16(_mm256_slli_epi16(a, 2), a); }
static inline __m256i half_block(__m128i x, __m128i d0, __m128i d1, __m128i d2, __m128i d3, __m128i sh) {
    __m256i X = _mm256_cvtepi8_epi16(x);
    __m256i p = take(X, _mm256_cvtepi8_epi16(d3));
    p = _mm256_add_epi16(five(p), take(X, _mm256_cvtepi8_epi16(d2)));
    p = _mm256_add_epi16(five(p), take(X, _mm256_cvtepi8_epi16(d1)));
    p = _mm256_add_epi16(five(p), take(X, _mm256_cvtepi8_epi16(d0)));   /* fits: 255*127 < 32768 */
    __m256i a = _mm256_sllv_epi32(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(p)), _mm256_cvtepu8_epi32(sh));
    __m256i b = _mm256_sllv_epi32(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(p, 1)), _mm256_cvtepu8_epi32(_mm_srli_si128(sh, 8)));
    return _mm256_add_epi32(a, b);
}
EXPORT __attribute__((noinline)) void egypt5_row(const uint8_t *blk, const uint8_t *gtop, const uint8_t *gcount,
        const uint8_t *opos, const uint16_t *oraw, int rowbase, const int8_t *x, int groups, __int128 *out) {
    /* the scribe's table: pair code 0..24 -> its two base-5 digits */
    const __m256i L0 = _mm256_setr_epi8(-2,-1,0,1,2,-2,-1,0,1,2,-2,-1,0,1,2,-2, -2,-1,0,1,2,-2,-1,0,1,2,-2,-1,0,1,2,-2);
    const __m256i L1 = _mm256_setr_epi8(-1,0,1,2,-2,-1,0,1,2,0,0,0,0,0,0,0, -1,0,1,2,-2,-1,0,1,2,0,0,0,0,0,0,0);
    const __m256i H0 = _mm256_setr_epi8(-2,-2,-2,-2,-2,-1,-1,-1,-1,-1,0,0,0,0,0,1, -2,-2,-2,-2,-2,-1,-1,-1,-1,-1,0,0,0,0,0,1);
    const __m256i H1 = _mm256_setr_epi8(1,1,1,1,2,2,2,2,2,0,0,0,0,0,0,0, 1,1,1,1,2,2,2,2,2,0,0,0,0,0,0,0);
    const __m256i n15 = _mm256_set1_epi8(15), b16 = _mm256_set1_epi8(16), s7 = _mm256_set1_epi8(7);
    const __m256i spread = _mm256_setr_epi8(0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,2,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3);
    const __m256i bit = _mm256_set1_epi64x((long long)0x8040201008040201ULL);
    __int128 acc = 0;
    for (; groups > 0; groups--, x += GROUP) {
        __m256i s = _mm256_setzero_si256();
        for (int b = 0; b < GROUP; b += 32, blk += BLOCK_BYTES) {
            __m256i X = _mm256_loadu_si256((const __m256i *)(x + b)), A = _mm256_loadu_si256((const __m256i *)blk);
            __m256i ia = _mm256_and_si256(A, n15);
            __m256i ma = _mm256_cmpeq_epi8(_mm256_and_si256(A, b16), b16);
            __m128i h = _mm_loadu_si128((const __m128i *)(blk + 32));
            __m256i ih = _mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(h), _mm_srli_epi16(h, 4), 1), n15);
            int32_t w; memcpy(&w, blk + 48, 4);
            __m256i mh = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(w), spread), bit), bit);
            __m256i d0 = _mm256_blendv_epi8(_mm256_shuffle_epi8(L0, ia), _mm256_shuffle_epi8(L1, ia), ma);
            __m256i d1 = _mm256_blendv_epi8(_mm256_shuffle_epi8(H0, ia), _mm256_shuffle_epi8(H1, ia), ma);
            __m256i d2 = _mm256_blendv_epi8(_mm256_shuffle_epi8(L0, ih), _mm256_shuffle_epi8(L1, ih), mh);
            __m256i d3 = _mm256_blendv_epi8(_mm256_shuffle_epi8(H0, ih), _mm256_shuffle_epi8(H1, ih), mh);
            __m256i sh = _mm256_and_si256(_mm256_srli_epi16(A, 5), s7);
#define LO(v) _mm256_castsi256_si128(v)
#define HI(v) _mm256_extracti128_si256(v, 1)
            s = _mm256_add_epi32(s, half_block(LO(X), LO(d0), LO(d1), LO(d2), LO(d3), LO(sh)));
            s = _mm256_add_epi32(s, half_block(HI(X), HI(d0), HI(d1), HI(d2), HI(d3), HI(sh)));
        }
        __m128i t = _mm_add_epi32(LO(s), HI(s));       /* fits: 255*127*128*128 < 2^31 */
        t = _mm_add_epi32(t, _mm_shuffle_epi32(t, 0x4E)); t = _mm_add_epi32(t, _mm_shuffle_epi32(t, 0xB1));
        acc += (__int128)_mm_cvtsi128_si32(t) << ((int)*gtop++ - 7 - rowbase);
        for (int c = *gcount++; c > 0; c--) {          /* side list: scribe's doubling, bit by bit */
            int u = *oraw++, ex = (u >> 7) & 255, m = ex ? ((u & 127) | 128) : (u & 127), sum = 0, dbl = x[*opos++];
            for (; m; m >>= 1, dbl += dbl) if (m & 1) sum += dbl;
            if (u & 0x8000) sum = -sum;
            acc += (__int128)sum << ((ex ? ex : 1) - rowbase);
        }
    }
    *out = acc;
}
/* Returns 0, or the number of rows it refused to run (then no answers are written). */
EXPORT int egypt5_matvec(const uint8_t *blocks, const uint8_t *gtop, const uint8_t *gcount, const int16_t *rowbase,
        const uint32_t *rowstart, const uint8_t *opos, const uint16_t *oraw, const int8_t *x, int M, int K, int64_t *out, int threads) {
    int G = K / GROUP, refused = 0;
    for (int r = 0; r < M; r++) refused += rowbase[r] == TOO_WIDE;
    if (refused) return refused;
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (int r = 0; r < M; r++) {
        __int128 y; size_t g = (size_t)r * G;
        egypt5_row(blocks + g * 4 * BLOCK_BYTES, gtop + g, gcount + g, opos + rowstart[r], oraw + rowstart[r], rowbase[r], x, G, &y);
        out[2 * r] = (int64_t)y; out[2 * r + 1] = (int64_t)(y >> 64);
    }
    return 0;
}
/* deliberately ORDINARY math: exists only so the test can prove its multiply detector works */
EXPORT __attribute__((noinline)) int64_t ordinary_row(const int16_t *w, const int8_t *x, int K) {
    int64_t s = 0; for (int i = 0; i < K; i++) s += (int64_t)w[i] * x[i]; return s;
}
