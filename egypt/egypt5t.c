/*
 * EGYPTIAN BASE-5, EXACT, TIGHT FORMAT  (BF16 weights)
 * Copyright (c) Jonathan David Wint. PolyForm Noncommercial 1.0.0; commercial use needs a paid license.
 *
 * RULE FOR ANYONE (HUMAN OR AI) EDITING THIS FILE: the weight math is Egyptian on purpose
 * (prepared table, doubling, adding, subtracting). Do NOT "correct" it to ordinary
 * multiplication or floats. test_model.py disassembles the built file and FAILS if a multiply appears.
 *
 * Why nothing is wasted:
 *  - An ordinary BF16 weight is a sign and a size 128..255. In balanced base 5 that is a top digit
 *    (1 or 2) x 125 plus three digits -62..+62. Three digits are 125 codes and 7 bits hold 128.
 *    Sizes 188..255 take codes 0..67 (top digit 2), sizes 131..187 take codes 68..124 (top digit 1),
 *    and 128, 129, 130 take the three spare codes. All 128 codes are used once each, so the top
 *    digit needs no room of its own. One byte = sign + all four base-5 digits.
 *  - Shifts (how often a weight is halved): the three common ones take 2 bits, the next three 4 bits,
 *    the rarest two 6 bits. The extra bits spill into a stream shared by the whole chunk.
 *  - Weights outside the window of 8 shifts keep their byte and add one more with their exponent.
 *
 * Layout: a strip is 32 rows. One block = the 32 weights of one column of a strip = 40 bytes:
 * 32 digit bytes and two rows of 32 shift bits. 64 columns share one top exponent. A chunk is
 * 1024 columns of one strip; chunks can be worked on separately.
 * Running: each input number gets a prepared table once (its multiples for the high digits and for
 * the low digits); all rows then only look up, add and double.
 */
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <immintrin.h>
#include <omp.h>
#include <sched.h>
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif
#define ROWS 32
#define TB 40                  /* bytes per block */
#define TG 64                  /* columns per top exponent */
#define TC 1024                /* columns per chunk */
#define TSPAN 90               /* widest doubling the 128-bit totals can safely hold */
#define LO(v) _mm256_castsi256_si128(v)
#define HI(v) _mm256_extracti128_si256(v, 1)
typedef __int128 i128; typedef unsigned __int128 u128; typedef int64_t i64;
typedef struct { const uint8_t *blocks, *top, *spill, *deep; const i64 *spillat, *deepat; const int16_t *base, *low; int32_t M, K, S, C; void *card; i64 there; const struct Small *small; } Mat;   /* card: copy of the first `there` strips on the graphics card, or NULL */

/* halve one, double the other, keep the rows that count */
/* Newer compilers fold doublings and additions back into one multiply. They cannot see through this, so what is written is what runs. */
static inline __attribute__((always_inline)) i64 hide(i64 x) { __asm__("" : "+r"(x)); return x; }
EXPORT __attribute__((noinline)) i64 eg_mul(i64 a, i64 b) {
    uint64_t m = b < 0 ? 0 - (uint64_t)b : (uint64_t)b, s = 0, x = (uint64_t)a;
    while (m) { s += x << __builtin_ctzll(m); m &= m - 1; }
    return b < 0 ? (i64)(0 - s) : (i64)s;
}
static inline int bitlen(uint64_t v) { return v ? 64 - __builtin_clzll(v) : 0; }
static inline int code_of(int m) { return m >= 188 ? m - 188 : m >= 131 ? m - 63 : m - 3; }     /* size 128..255 -> code */
static inline int size_of(int c) { return c <= 67 ? c + 188 : c <= 124 ? c + 63 : c + 3; }
static inline uint64_t bits_at(const uint8_t *s, i64 bit) { uint64_t v; memcpy(&v, s + (bit >> 3), 8); return v >> (bit & 7); }
/* The shift bits of one block -> three planes of the doubling count, and the weights that go deeper. */
typedef struct { uint32_t s0, s1, s2, esc; } Planes;
static inline __attribute__((always_inline)) Planes planes(uint32_t p0, uint32_t p1, const uint8_t *spill, i64 *bit) {
    Planes o; uint32_t rest = p0 & p1; i64 b = *bit; int n = __builtin_popcount(rest);
    uint32_t q0 = (uint32_t)_pdep_u64(bits_at(spill, b), rest), q1 = (uint32_t)_pdep_u64(bits_at(spill, b + n), rest), more = q0 & q1; b += n + n; n = __builtin_popcount(more);
    uint64_t w = bits_at(spill, b);
    if (__builtin_expect(n > 28, 0)) { o.s0 = (uint32_t)_pdep_u64(w, more); o.esc = (uint32_t)_pdep_u64(bits_at(spill, b + n), more); }
    else { o.s0 = (uint32_t)_pdep_u64(w, more); o.esc = (uint32_t)_pdep_u64(w >> n, more); }
    *bit = b + n + n;
    o.s0 |= (p0 ^ rest) | (q0 ^ q1); o.s1 = (p1 ^ rest) | (rest ^ more); o.s2 = ~rest | (q1 ^ more);
    return o;
}

/* ---------- storage: pack / unpack (not part of the running math) ---------- */
static const uint8_t COST[8] = {4, 2, 2, 2, 4, 4, 6, 6};                /* bits for each distance below the top */
static const int8_t SYM[8] = {3 | 2 << 2, 2, 1, 0, 3 | 1 << 2, 3, 3 | 3 << 2 | 1 << 4, 3 | 3 << 2};
static inline uint16_t cell(const uint16_t *w, int M, int k, i64 r, int c) { return r < M && c < k ? w[r * k + c] : 0x3f80; }
static void put(uint8_t *s, i64 *bit, uint32_t v, uint32_t mask) { for (; mask; mask &= mask - 1, (*bit)++) if ((v >> __builtin_ctz(mask)) & 1) s[*bit >> 3] |= (uint8_t)(1 << (*bit & 7)); }
/* Call first with blocks = NULL: fills top, base, low, spillat, deepat. Then again to write. spill must be zeroed.
   Returns 0, 1 = infinity or not-a-number found, 2 = weights too far apart in size to run safely. */
EXPORT int egypt5t_pack(const uint16_t *w, int M, int k, uint8_t *blocks, uint8_t *top, uint8_t *spill, uint8_t *deep, i64 *spillat, i64 *deepat, int16_t *base, int16_t *low) {
    int K = (k + 127) & ~127, S = (M + ROWS - 1) / ROWS, C = (K + TC - 1) / TC, G = K / TG, bad = 0;
    #pragma omp parallel for schedule(dynamic, 1) num_threads(omp_get_num_procs())
    for (int s = 0; s < S; s++) {
        uint8_t *tp = top + (size_t)s * G; i64 r0 = (i64)s * ROWS;
        if (!blocks) {
            int max = 0, least = 1000, big = 0; int (*h)[256] = calloc(G, sizeof *h);
            for (int g = 0; g < G; g++) {
                for (int r = 0; r < ROWS; r++) for (int j = 0; j < TG; j++) {
                    if (r0 + r >= M || g * TG + j >= k) continue;      /* filler */
                    uint16_t u = w[(r0 + r) * k + g * TG + j]; int e = (u >> 7) & 255; h[g][e]++;
                    if (u & 0x7fff) { if (!e) e = 1; if (e < least) least = e; if (e > big) big = e; }
                }
                if (h[g][255]) { _Pragma("omp atomic write") bad = 1; }
                int best = 0; i64 bc = INT64_MAX;
                for (int t = 254; t >= 8; t--) { i64 c = 0, in = 0; for (int j = 0; j < 8; j++) { c += (i64)COST[j] * h[g][t - j]; in += h[g][t - j]; } c -= 14 * in; if (in && c < bc) { bc = c; best = t; } }
                tp[g] = (uint8_t)best; if (best > max) max = best;
            }
            int B = max - 27; if (B < 1) B = 1;
            if (least > B) least = B;
            if (big > max) max = big;
            if (max - least > TSPAN) { _Pragma("omp atomic write") bad = 2; }
            base[s] = (int16_t)B; low[s] = (int16_t)least;
            for (int g = 0; g < G; g++) if (tp[g] < B + 7) tp[g] = (uint8_t)(B + 7);
            for (int c = 0; c < C; c++) {
                i64 b = 0, d = 0;
                for (int g = c * (TC / TG); g < G && g < (c + 1) * (TC / TG); g++) {
                    /* filler is not counted: it sits at a 2-bit shift and spills nothing */
                    for (int e = 0; e < 256; e++) { int off = tp[g] - e, in = off >= 0 && off < 8; b += (i64)(in ? COST[off] - 2 : 4) * h[g][e]; if (!in) d += h[g][e]; }
                }
                spillat[(size_t)s * C + c + 1] = (b + 7) >> 3; deepat[(size_t)s * C + c + 1] = d;
            }
            free(h); continue;
        }
        for (int c = 0; c < C; c++) {
            uint8_t *sp = spill + spillat[(size_t)s * C + c], *dp = deep + deepat[(size_t)s * C + c]; i64 bit = 0;
            for (int j = c * TC; j < K && j < (c + 1) * TC; j++) {
                uint8_t *blk = blocks + ((size_t)s * K + j) * TB; int t = tp[j / TG]; uint32_t p[6] = {0};
                for (int r = 0; r < ROWS; r++) {
                    int fill = r0 + r >= M || j >= k; uint16_t u = cell(w, M, k, r0 + r, j); int e = (u >> 7) & 255, off = fill ? 1 : t - e, sym;
                    blk[r] = (uint8_t)((u >> 15) << 7 | code_of((u & 127) | 128));
                    if (off >= 0 && off < 8) sym = SYM[off]; else { sym = 3 | 3 << 2 | 2 << 4; *dp++ = (uint8_t)e; }
                    for (int b = 0; b < 6; b++) p[b] |= (uint32_t)((sym >> b) & 1) << r;
                }
                memcpy(blk + 32, p, 8); uint32_t rest = p[0] & p[1], more = rest & p[2] & p[3];
                put(sp, &bit, p[2], rest); put(sp, &bit, p[3], rest); put(sp, &bit, p[4], more); put(sp, &bit, p[5], more);
            }
        }
    }
    if (!blocks) { spillat[0] = deepat[0] = 0; for (i64 i = 0; i < (i64)S * C; i++) { spillat[i + 1] += spillat[i]; deepat[i + 1] += deepat[i]; } }
    return bad;
}
/* One column of a strip back to its original 16 bits. */
static inline void column(const Mat *m, i64 s, int j, const uint8_t *sp, i64 *bit, const uint8_t **dp, uint16_t *o) {
    const uint8_t *blk = m->blocks + (((size_t)eg_mul(s, m->K) + j) << 5) + (((size_t)eg_mul(s, m->K) + j) << 3); int w = m->top[eg_mul(s, m->K >> 6) + (j >> 6)] - 7; uint32_t p[2]; memcpy(p, blk + 32, 8);
    Planes q = planes(p[0], p[1], sp, bit);
    for (int r = 0; r < ROWS; r++) {
        int e = (q.esc >> r) & 1 ? *(*dp)++ : w + (int)(((q.s0 >> r) & 1) | ((q.s1 >> r) & 1) << 1 | ((q.s2 >> r) & 1) << 2);
        o[r] = (uint16_t)((blk[r] >> 7) << 15 | e << 7 | (size_of(blk[r] & 127) & 127));
    }
}
EXPORT void egypt5t_unpack(const Mat *m, uint16_t *w, int k) {
    #pragma omp parallel for schedule(dynamic, 1) num_threads(omp_get_num_procs())
    for (int s = 0; s < m->S; s++) for (int c = 0; c < m->C; c++) {
        i64 at = (i64)s * m->C + c, bit = 0; const uint8_t *sp = m->spill + m->spillat[at], *dp = m->deep + m->deepat[at];
        for (int j = c * TC; j < m->K && j < (c + 1) * TC; j++) {
            uint16_t o[ROWS]; column(m, s, j, sp, &bit, &dp, o);
            for (int r = 0; r < ROWS; r++) { i64 y = (i64)s * ROWS + r; if (y < m->M && j < k) w[y * k + j] = o[r]; }
        }
    }
}
/* One row (a word of the word table) back to its original 16 bits. */
static void egypt5t_word(const Mat *m, int row, uint16_t *o) {
    i64 s = row >> 5;
    for (int c = 0; c < m->C; c++) {
        i64 at = eg_mul(s, m->C) + c, bit = 0; const uint8_t *sp = m->spill + m->spillat[at], *dp = m->deep + m->deepat[at];
        for (int j = c << 10; j < m->K && j < (c + 1) << 10; j++) { uint16_t t[ROWS]; column(m, s, j, sp, &bit, &dp, t); o[j] = t[row & 31]; }
    }
}

/* The same codes in the order a graphics card likes (egypt_card.cu). A job is cols columns of one strip; jobs run down the strips first.
   body: for 16 columns, 16 code bytes per row (32 rows), then 32 shift bits per row. stream: the further shift bits. Each row reads its own,
   32 bits at a time, whenever it holds fewer than 24 before a step of 8 columns; rows that need some take the next words in row order.
   list and size: weights outside the window: row (5 bits) and column (10), and exponent. top follows the jobs too.
   Call with body = NULL first: fills wordat and listat (jobs + 1 entries each). */
EXPORT void egypt5t_lay(const Mat *m, int cols, uint8_t *body, uint8_t *top, uint32_t *stream, i64 *wordat, uint16_t *list, uint8_t *size, i64 *listat) {
    int J = (m->K + cols - 1) / cols; i64 jobs = (i64)J * m->S;
    #pragma omp parallel for schedule(dynamic, 1) num_threads(omp_get_num_procs())
    for (int s = 0; s < m->S; s++) for (int c = 0; c < m->C; c++) {
        i64 at = (i64)s * m->C + c, bit = 0; const uint8_t *sp = m->spill + m->spillat[at], *dp = m->deep + m->deepat[at];
        for (int o = c * TC; o < m->K && o < (c + 1) * TC; o += cols) {
            int w = m->K - o < cols ? m->K - o : cols; i64 job = (i64)(o / cols) * m->S + s; uint64_t own[ROWS][50] = {{0}}; int len[ROWS] = {0}; uint8_t use[TC / 8][ROWS] = {{0}}; i64 nl = 0;
            uint8_t *b = body ? body + ((size_t)o * m->S + (size_t)s * w) * TB : 0; uint16_t *l = list ? list + listat[job] : 0; uint8_t *z8 = list ? size + listat[job] : 0;
            if (body) memcpy(top + ((size_t)o * m->S + (size_t)s * w) / 128 * 2, m->top + ((size_t)s * m->K + o) / TG, (size_t)w / TG);
            for (int j = 0; j < w; j++) {
                const uint8_t *k = m->blocks + ((size_t)s * m->K + o + j) * TB; uint32_t p[2]; memcpy(p, k + 32, 8); Planes q = planes(p[0], p[1], sp, &bit);
                for (int r = 0; r < ROWS; r++) {
                    int y = (int)(((p[0] >> r) & 1) | ((p[1] >> r) & 1) << 1), sh = (int)(((q.s0 >> r) & 1) | ((q.s1 >> r) & 1) << 1 | ((q.s2 >> r) & 1) << 2);
                    if (y == 3) {                              /* 2 -> 0, 3 -> 1, 7 -> 2, 0 -> 3, 1 -> 3 and one bit more */
                        uint64_t v = sh == 7 ? 2 : sh > 1 ? (uint64_t)sh - 2 : 3 + 4 * (uint64_t)sh; int n = sh > 1 ? 2 : 3, i = len[r] >> 6, z = len[r] & 63;
                        own[r][i] |= v << z; if (z + n > 64) own[r][i + 1] |= v >> (64 - z); len[r] += n; use[j >> 3][r] = (uint8_t)(use[j >> 3][r] + n);
                    }
                    if ((q.esc >> r) & 1) { int ex = *dp++; if (l) { l[nl] = (uint16_t)(r | j << 5); z8[nl] = (uint8_t)ex; } nl++; }
                    if (b) { uint8_t *g = b + (j >> 4) * 16 * TB; g[r * 16 + (j & 15)] = k[r]; uint32_t t = 0; if (j & 15) memcpy(&t, g + 512 + r * 4, 4); t |= (uint32_t)y << (2 * (j & 15)); memcpy(g + 512 + r * 4, &t, 4); }
                }
            }
            int have[ROWS] = {0}, fed[ROWS] = {0}; i64 n = 0; uint32_t *out = stream ? stream + wordat[job] : 0;
            for (int g = 0; g < w >> 3; g++) for (int r = 0; r < ROWS; r++) {
                if (have[r] < 24) { if (out) out[n] = (uint32_t)(own[r][fed[r] >> 6] >> (fed[r] & 63)); n++; fed[r] += 32; have[r] += 32; }
                have[r] -= use[g][r];
            }
            if (!body) { wordat[job + 1] = n; listat[job + 1] = nl; }
        }
    }
    if (!body) { wordat[0] = listat[0] = 0; for (i64 i = 0; i < jobs; i++) { wordat[i + 1] += wordat[i]; listat[i + 1] += listat[i]; } }
}

/* ---------- running math: table, doubling, adding, subtracting ONLY ---------- */
/* Codes fall into 12 runs of at most 16 neighbours. A run fixes the high digits; the step inside it is the low part. */
static const uint8_t START[16] = {0, 16, 25, 41, 50, 59, 68, 75, 91, 100, 116, 125, 0, 0, 0, 0};
/* sizes at the starts: 188 204 213 229 238 247 131 138 154 163 179 128, written as balanced base-5 digits, top first, +2 */
static const int32_t D3[16] = {4,4,4,4,4,4,3,3,3,3,3,3,2,2,2,2}, D2[16] = {0,0,1,1,2,2,2,3,3,4,4,2,2,2,2,2},
                     D1[16] = {0,3,0,3,0,1,3,0,3,0,3,3,2,2,2,2}, D0[16] = {0,1,0,1,0,4,3,0,1,0,1,0,2,2,2,2};
typedef struct { uint8_t t[6][16]; uint8_t neg[32]; } Table;          /* 128 bytes per input number */
static void prepare(const int16_t *x, Table *T, int n) {
    const __m256i order = _mm256_setr_epi8(0,4,8,12,1,5,9,13,2,6,10,14,3,7,11,15, 0,4,8,12,1,5,9,13,2,6,10,14,3,7,11,15), pick = _mm256_setr_epi32(0,4,1,5,2,6,3,7);
    const __m256i m1 = _mm256_setr_epi32(0,-1,0,-1,0,-1,0,-1), m2 = _mm256_setr_epi32(0,0,-1,-1,0,0,-1,-1), m4 = _mm256_setr_epi32(0,0,0,0,-1,-1,-1,-1);
    __m256i d[4][2]; const int32_t *D[4] = {D3, D2, D1, D0};
    for (int i = 0; i < 4; i++) for (int j = 0; j < 2; j++) d[i][j] = _mm256_loadu_si256((const __m256i *)(D[i] + (j << 3)));
    for (int i = 0; i < n; i++) {
        int a = x[i] < 0 ? -x[i] : x[i]; __m256i X = _mm256_set1_epi32(a), v[4];
        v[0] = _mm256_add_epi32(_mm256_add_epi32(_mm256_and_si256(X, m1), _mm256_and_si256(_mm256_slli_epi32(X, 1), m2)), _mm256_and_si256(_mm256_slli_epi32(X, 2), m4));
        v[1] = _mm256_add_epi32(v[0], _mm256_slli_epi32(X, 3));
        __m256i row = _mm256_setr_epi32(-(a + a), -a, 0, a, a + a, 0, 0, 0);                    /* the scribe's table: -2, -1, 0, 1, 2 times x */
        for (int j = 0; j < 2; j++) { __m256i p = _mm256_permutevar8x32_epi32(row, d[0][j]); for (int k = 1; k < 4; k++) p = _mm256_add_epi32(_mm256_add_epi32(_mm256_slli_epi32(p, 2), p), _mm256_permutevar8x32_epi32(row, d[k][j])); v[2 + j] = p; }
        for (int h = 0; h < 2; h++) {                                                           /* split into byte rows for the look-up */
            __m256i u = _mm256_permutevar8x32_epi32(_mm256_shuffle_epi8(v[h + h], order), pick), w = _mm256_permutevar8x32_epi32(_mm256_shuffle_epi8(v[h + h + 1], order), pick);
            __m256i l = _mm256_unpacklo_epi64(u, w), g = _mm256_unpackhi_epi64(u, w); int o = h + h + h;
            _mm_storeu_si128((__m128i *)T[i].t[o], LO(l)); _mm_storeu_si128((__m128i *)T[i].t[o + 1], LO(g)); _mm_storeu_si128((__m128i *)T[i].t[o + 2], HI(l));
        }
        _mm256_storeu_si256((__m256i *)T[i].neg, _mm256_set1_epi8(x[i] < 0 ? -128 : 0));
    }
}
static inline __m256i plane(uint32_t w, int v) {
    const __m256i spread = _mm256_setr_epi8(0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,2,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3), bit = _mm256_set1_epi64x((long long)0x8040201008040201ULL);
    return _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32((int)w), spread), bit), bit), _mm256_set1_epi8((char)v));
}
static int i_run[128], i_step[128];                                      /* filled by egypt5t_begin */
EXPORT void egypt5t_begin(void) { for (int c = 0; c < 128; c++) { int s = 11; while (c < START[s]) s--; i_run[c] = s; i_step[c] = c - START[s]; } }
/* One chunk of one strip: 32 exact totals, counting 2^(low-134) steps. */
static __attribute__((noinline)) void chunk(const uint8_t *blk, const uint8_t *top, const uint8_t *spill, const uint8_t *deep, int base, int low, const Table *T, int cols, i128 *out) {
    const __m256i RUN = _mm256_broadcastsi128_si256(_mm_setr_epi8(0,0,0,1,2,2,3,4,5,6,7,7,8,9,9,10));       /* run before the turning point in each stretch of 8 codes */
    const __m256i TURN = _mm256_broadcastsi128_si256(_mm_setr_epi8(127,127,15,24,127,40,49,58,67,74,127,90,99,127,115,124));
    const __m256i FROM = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)START)), n15 = _mm256_set1_epi8(15), m127 = _mm256_set1_epi8(127), one = _mm256_set1_epi8(1), zero = _mm256_setzero_si256();
    __m256i G[4], N[4]; __m256i big[8]; i128 far[ROWS]; int went = 0; i64 bit = 0;
    for (int k = 0; k < 4; k++) {
        int q = k << 2;
        G[k] = _mm256_broadcastsi128_si256(_mm_setr_epi8(q,-1,-1,-1,q+1,-1,-1,-1,q+2,-1,-1,-1,q+3,-1,-1,-1)); N[k] = _mm256_broadcastsi128_si256(_mm_setr_epi8(-1,-1,-1,q,-1,-1,-1,q+1,-1,-1,-1,q+2,-1,-1,-1,q+3));
    }
    for (int k = 0; k < 8; k++) big[k] = zero;
    i64 side[ROWS] = {0};
    for (int g = 0; g < cols; g += TG) {
        int w = *top++ - 7, up = w - base; __m256i mid[8]; for (int k = 0; k < 8; k++) mid[k] = zero;
        for (int f = 0; f < TG; f += 4) {
            __m256i a0 = zero, a1 = zero, a2 = zero, a3 = zero;
            for (int j = 0; j < 4; j++, blk += TB, T++) {
                uint32_t p0, p1; memcpy(&p0, blk + 32, 4); memcpy(&p1, blk + 36, 4); Planes P = planes(p0, p1, spill, &bit);
                __m256i A = _mm256_loadu_si256((const __m256i *)blk), c = _mm256_and_si256(A, m127), q = _mm256_and_si256(_mm256_srli_epi16(A, 3), n15);
                __m256i r = _mm256_sub_epi8(_mm256_shuffle_epi8(RUN, q), _mm256_cmpgt_epi8(c, _mm256_shuffle_epi8(TURN, q))), s = _mm256_sub_epi8(c, _mm256_shuffle_epi8(FROM, r));
#define ROW(n) _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)T->t[n]))
                __m256i l0 = _mm256_shuffle_epi8(ROW(0), s), l1 = _mm256_shuffle_epi8(ROW(1), s), l2 = _mm256_shuffle_epi8(ROW(2), s);
                __m256i h0 = _mm256_shuffle_epi8(ROW(3), r), h1 = _mm256_shuffle_epi8(ROW(4), r), h2 = _mm256_shuffle_epi8(ROW(5), r);
                __m256i la = _mm256_unpacklo_epi8(l0, l1), lb = _mm256_unpackhi_epi8(l0, l1), lc = _mm256_unpacklo_epi8(l2, zero), ld = _mm256_unpackhi_epi8(l2, zero);
                __m256i ha = _mm256_unpacklo_epi8(h0, h1), hb = _mm256_unpackhi_epi8(h0, h1), hc = _mm256_unpacklo_epi8(h2, zero), hd = _mm256_unpackhi_epi8(h2, zero);
                __m256i v0 = _mm256_add_epi32(_mm256_unpacklo_epi16(la, lc), _mm256_unpacklo_epi16(ha, hc)), v1 = _mm256_add_epi32(_mm256_unpackhi_epi16(la, lc), _mm256_unpackhi_epi16(ha, hc));
                __m256i v2 = _mm256_add_epi32(_mm256_unpacklo_epi16(lb, ld), _mm256_unpacklo_epi16(hb, hd)), v3 = _mm256_add_epi32(_mm256_unpackhi_epi16(lb, ld), _mm256_unpackhi_epi16(hb, hd));
                __m256i n = _mm256_or_si256(_mm256_xor_si256(A, _mm256_loadu_si256((const __m256i *)T->neg)), one);
                __m256i sh = _mm256_or_si256(_mm256_or_si256(plane(P.s0, 1), plane(P.s1, 2)), plane(P.s2, 4));
#define LINE(k) a##k = _mm256_add_epi32(a##k, _mm256_sllv_epi32(_mm256_sign_epi32(v##k, _mm256_shuffle_epi8(n, N[k])), _mm256_shuffle_epi8(sh, G[k])));
                LINE(0) LINE(1) LINE(2) LINE(3)                        /* fits: 255 x 16255 x 128 x 4 columns < 2^31 */
                for (uint32_t e = P.esc; e; e &= e - 1) {              /* weights outside the window: take back the stand-in, add the true one */
                    int i = __builtin_ctz(e), u = blk[i], k = i_run[u & 127], t = i_step[u & 127], ex = *deep++;
                    i64 v = T->t[0][t] + (T->t[1][t] << 8) + (T->t[2][t] << 16) + T->t[3][k] + (T->t[4][k] << 8) + (T->t[5][k] << 16), z = v;
                    if (!ex) { z -= (i64)(T->t[0][1] + (T->t[1][1] << 8) + (T->t[2][1] << 16)) << 7; ex = 1; }    /* the smallest numbers have no leading 128 */
                    if ((u ^ T->neg[0]) & 128) { v = -v; z = -z; }
                    side[i] -= v << up;
                    if (ex >= base && ex - base <= 30) side[i] += z << (ex - base);
                    else if (z) { if (!went) { memset(far, 0, sizeof far); went = 1; } far[i] += (i128)z << (ex - low); }
                }
            }
#define WIDE(k) mid[2*k] = _mm256_add_epi64(mid[2*k], _mm256_cvtepi32_epi64(LO(a##k))); mid[2*k+1] = _mm256_add_epi64(mid[2*k+1], _mm256_cvtepi32_epi64(HI(a##k)));
            WIDE(0) WIDE(1) WIDE(2) WIDE(3)
        }
        __m128i u = _mm_cvtsi32_si128(up); for (int k = 0; k < 8; k++) big[k] = _mm256_add_epi64(big[k], _mm256_sll_epi64(mid[k], u));
    }
    i64 t[ROWS]; for (int k = 0; k < 8; k++) _mm256_storeu_si256((__m256i *)(t + (k << 2)), big[k]);
    for (int i = 0; i < ROWS; i++) {
        int at = ((i & 12) << 1) | ((i >> 4) << 2) | (i & 3);            /* the look-up leaves the rows in this order */
        out[i] = ((i128)t[at] + side[i]) << (base - low); if (went) out[i] += far[i];
    }
}

/* ---- one team of threads for a whole word. The usual library hand-off costs 0.2 ms each time and a word needs hundreds.
   ticket = round number (24 bits), jobs in the round (20), next job (20). A job number below the count proves its round is still open. */
typedef void (*Job)(void *, int);
static struct { volatile uint64_t ticket; char a[56]; volatile int64_t left; char b[56]; volatile int quit; int size; Job job[4]; void *arg[4]; } tm_;
static int take_job(void) {
    uint64_t t = tm_.ticket; uint32_t few = (1u << 20) - 1;
    if ((t & few) >= ((t >> 20) & few)) return 0;
    t = __sync_fetch_and_add(&tm_.ticket, 1); uint32_t i = t & few; if (i >= ((t >> 20) & few)) return 0;
    int r = (int)(t >> 40) & 3; tm_.job[r](tm_.arg[r], (int)i); __sync_fetch_and_add(&tm_.left, -1); return 1;
}
static inline void rest_a_bit(int *idle) { if (++*idle < 4000) _mm_pause(); else { *idle = 0; sched_yield(); } }    /* lets other programs in */
static void share(Job job, void *arg, int n) {                 /* do jobs 0..n-1 together; returns when all are done */
    if (tm_.size < 2 || n < 2) { for (int i = 0; i < n; i++) job(arg, i); return; }
    uint64_t r = (tm_.ticket >> 40) + 1; tm_.job[r & 3] = job; tm_.arg[r & 3] = arg; tm_.left = n; __sync_synchronize();
    tm_.ticket = (r << 40) | (uint64_t)n << 20;
    while (take_job()) {} 
    for (int idle = 0; tm_.left > 0;) rest_a_bit(&idle);
    __sync_synchronize();
}
static void together(int threads, void (*lead)(void *), void *arg) {
    tm_.quit = 0; tm_.size = threads; tm_.ticket = (tm_.ticket >> 40) << 40;
    #pragma omp parallel num_threads(threads)
    {
        if (omp_get_thread_num() == 0) { tm_.size = omp_get_num_threads(); lead(arg); tm_.quit = 1; }
        else for (int idle = 0; !tm_.quit;) { if (take_job()) idle = 0; else rest_a_bit(&idle); }
    }
}
/* Several weight tables fed by the same input. True input = q doubled e times; answers at scale 2^-32. */
typedef struct { const Mat *const *m; i64 *const *y; const int16_t *q; int n, e, K, C, first[9]; Table *T; i128 *part; } Work;
static void do_table(void *a, int j) { Work *w = a; prepare(w->q + (j << 7), w->T + (j << 7), 128); }
static void do_chunk(void *a, int job) {
    Work *k = a; int i = 0, C = k->C, K = k->K; while (i + 1 < k->n && job >= k->first[i + 1]) i++;
    const Mat *w = k->m[i]; int at = job - k->first[i], s = 0, c = at;
    for (int b = bitlen(at); b >= 0; b--) { i64 d = (i64)C << b; if (c >= d) { c -= (int)d; s |= 1 << b; } }              /* strip and chunk, by subtracting */
    i64 col = eg_mul(s, K) + ((i64)c << 10); int cols = K - (c << 10); if (cols > TC) cols = TC;
    chunk(w->blocks + (col << 5) + (col << 3), w->top + eg_mul(s, K >> 6) + (c << 4), w->spill + w->spillat[at], w->deep + w->deepat[at], w->base[s], w->low[s], k->T + (c << 10), cols, k->part + ((size_t)job << 5));
}
static void do_total(void *a, int j) {                         /* add up the chunks of 32 strips */
    Work *k = a; int i = 0, C = k->C; while (j >= (k->m[i]->S + 31) >> 5) j -= (k->m[i++]->S + 31) >> 5;
    const Mat *w = k->m[i]; i64 *y = k->y[i];
    for (int s = j << 5; s < w->S && s < (j + 1) << 5; s++) {
        const i128 *p = k->part + ((size_t)(k->first[i] + eg_mul(s, C)) << 5); int sh = 134 - w->low[s] - k->e - 32;
        for (int r = 0; r < ROWS && (s << 5) + r < w->M; r++) { i128 t = 0; for (int c = 0; c < C; c++) t += p[(c << 5) + r]; y[(s << 5) + r] = sh <= 0 ? (i64)(t << -sh) : sh > 126 ? 0 : (i64)((t + ((i128)1 << (sh - 1))) >> sh); }
    }
}
static void run_here(const Mat *const *m, i64 *const *y, int n, const int16_t *q, int e) {
    static Table *T; static i128 *part; static size_t hT, hp;  /* scratch space is kept and reused */
    Work w = {m, y, q, n, e, m[0]->K, m[0]->C, {0}, 0, 0}; int jobs = 0, sums = 0;
    for (int i = 0; i < n; i++) { w.first[i] = jobs; jobs += (int)eg_mul(m[i]->S, w.C); sums += (m[i]->S + 31) >> 5; }
    size_t nT = (size_t)w.K << 7, np = (size_t)jobs << 9;
    if (nT > hT) { _mm_free(T); T = _mm_malloc(nT, 4096); hT = nT; }
    if (np > hp) { _mm_free(part); part = _mm_malloc(np, 4096); hp = np; }
    w.T = T; w.part = part; share(do_table, &w, w.K >> 7); share(do_chunk, &w, jobs); share(do_total, &w, sums);
}
/* ---- optional helper: a graphics card (egypt_card.cu) returns the same exact totals. a + b x 2^32, and far in four parts of 32 bits. */
typedef struct { const uint64_t *a; const i64 *b; const uint64_t *far; } CardOut;
static void (*card_begin)(int, void *const *, const int16_t *, int); static const CardOut *(*card_end)(void);
EXPORT void egypt5t_card(void *begin, void *end) { memcpy(&card_begin, &begin, sizeof begin); memcpy(&card_end, &end, sizeof end); }
EXPORT int egypt5t_card_on(void) { return card_begin != 0; }
typedef struct { const Mat *const *m; i64 *const *y; const CardOut *r; int e; } Back;
static void do_back(void *a, int j) {                          /* round the totals of 32 strips, as in do_total */
    const Back *k = a; int i = 0; while (j >= (k->m[i]->S + 31) >> 5) j -= (k->m[i++]->S + 31) >> 5;
    const Mat *w = k->m[i]; const CardOut *r = k->r + i; i64 *y = k->y[i];
    for (int s = j << 5; s < w->S && s < (j + 1) << 5; s++) {
        int up = w->base[s] - w->low[s], sh = 134 - w->low[s] - k->e - 32;
        for (int x = s << 5; x < (s + 1) << 5 && x < w->M; x++) {
            i128 t = (((i128)r->b[x] << 32) + r->a[x]) << up;
            if (r->far) { const uint64_t *f = r->far + ((size_t)x << 2); t += (i128)(((u128)f[3] << 96) + ((u128)f[2] << 64) + ((u128)f[1] << 32) + f[0]); }
            y[x] = sh <= 0 ? (i64)(t << -sh) : sh > 126 ? 0 : (i64)((t + ((i128)1 << (sh - 1))) >> sh);
        }
    }
}
static void run(const Mat *const *m, i64 *const *y, int n, const int16_t *q, int e) {
    Mat part[16], *spare = part; const Mat *here[8], *there[8]; i64 *yh[8], *yt[8]; void *h[8]; int a = 0, b = 0, sums = 0;
    for (int i = 0; i < n; i++) {
        const Mat *w = m[i]; int s = (int)w->there;
        if (!card_begin || !w->card) { here[a] = w; yh[a++] = y[i]; continue; }
        h[b] = w->card; yt[b] = y[i]; sums += (s + 31) >> 5;
        if (s == w->S) { there[b++] = w; continue; }
        Mat *t = spare++, *r = spare++; *t = *w; t->S = s; t->M = s << 5; there[b++] = t;          /* the card's strips, and the rest for the processor */
        i64 skip = eg_mul(s, w->K), first = eg_mul(s, w->C); *r = *w; r->S -= s; r->M -= s << 5; r->blocks += hide(skip << 5) + (skip << 3); r->top += skip >> 6; r->spillat += first; r->deepat += first; r->base += s; r->low += s;
        here[a] = r; yh[a++] = y[i] + ((i64)s << 5);
    }
    if (b) card_begin(b, h, q, m[0]->K);
    if (a) run_here(here, yh, a, q, e);                        /* tables that did not fit on the card, at the same time */
    if (!b) return;
    const CardOut *r = card_end();
    if (!r) { card_begin = 0; run_here(there, yt, b, q, e); return; }          /* the card failed: the processor takes over from here */
    Back k = {there, yt, r, e}; share(do_back, &k, sums);
}
/* deliberately ORDINARY math: exists only so the test can prove its multiply detector works */
EXPORT __attribute__((noinline)) i64 ordinary_row(const int16_t *w, const int8_t *x, int K) { i64 s = 0; for (int i = 0; i < K; i++) s += (i64)w[i] * x[i]; return s; }
/* for tests: one table, one input */
typedef struct { const Mat *m; const int16_t *q; int e; i64 *y; } One;
static void lead_one(void *a) { One *o = a; run(&o->m, &o->y, 1, o->q, o->e); }
EXPORT void egypt5t_run(const Mat *m, const int16_t *q, int e, i64 *y, int threads) { One o = {m, q, e, y}; together(threads, lead_one, &o); }
