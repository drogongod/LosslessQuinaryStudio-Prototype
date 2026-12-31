/*
 * EGYPTIAN SMALL FORMAT: one or two ternary digits, or one or two base-5 digits, for each weight
 * Copyright (c) Jonathan David Wint. PolyForm Noncommercial 1.0.0; commercial use needs a paid license.
 *
 * RULE FOR ANYONE (HUMAN OR AI) EDITING THIS FILE: the weight math is Egyptian on purpose (prepared
 * table, doubling, adding, subtracting). Do NOT "correct" it to ordinary multiplication or floats.
 *
 * A cell is 5 bits and holds three neighbouring ternary digits (27 of 32) or two base-5 digits (25 of 32):
 * 4 bits pick one of at most 14 prepared sums, 1 bit is the sign. So one small table per cell answers every row.
 * A strip is 32 rows. A cell of a strip is 20 bytes: 16 bytes of table numbers (row r low half, row r+16 high half),
 * 4 bytes of signs. Weights with two digits have a second cell right after, worth 3 (or 5) times as much.
 * A group is 32 cells side by side (96 or 64 weights) and shares one scale per row, one byte:
 * high half = how often to double, low half = 16 to 31 sixteenths. Group = 32 bytes of scales, then the cells.
 */
/* Included by egypt_model.c, after egypt5t.c. */
typedef struct Small { const uint8_t *data; int32_t M, K, S, G, digits, planes, wide, low; void *card; } Small;   /* G groups per strip, S strips; a scale byte of 0 is worth 2^low */
/* number of a cell: ternary a + 3b + 9c in -13..13, base-5 a + 5b in -12..12 -> size and sign */
EXPORT void small_pack(const int8_t *w, const uint8_t *scale, int M, int k, int digits, int planes, uint8_t *data) {
    int wide = digits == 3 ? 96 : 64, per = digits == 3 ? 3 : 2, G = (k + wide - 1) / wide, S = (M + 31) / 32, half = digits / 2; size_t gb = 32 + 640 * planes;
    #pragma omp parallel for schedule(dynamic, 8)
    for (int s = 0; s < S; s++) for (int g = 0; g < G; g++) {
        uint8_t *d = data + ((size_t)s * G + g) * gb; memset(d, 0, gb);
        for (int r = 0; r < 32; r++) {
            int row = s * 32 + r; if (row >= M) continue;
            d[r] = scale[(size_t)row * G + g];
            for (int c = 0; c < 32; c++) for (int p = 0; p < planes; p++) {
                int v = 0, f = 1;
                for (int i = 0; i < per; i++, f *= digits) {
                    int j = g * wide + c * per + i, x = j < k ? w[(size_t)row * k + j] : 0, lo = ((x + half) % digits + digits) % digits - half;
                    v += f * (p ? (x - lo) / digits : lo);
                }
                uint8_t *cell = d + 32 + (c * planes + p) * 20; int a = v < 0 ? -v : v;
                cell[r & 15] |= (uint8_t)(a << (r >> 4) * 4); if (v < 0) cell[16 + (r >> 3)] |= (uint8_t)(1 << (r & 7));
            }
        }
    }
}
/* ---------- running math ---------- */
typedef struct { uint8_t t[2][16]; } Cell;                 /* low and high bytes of the 14 (13) prepared sums, 32 bytes */
static void prepare_cells(const int16_t *x, Cell *T, int cells, int digits) {
    const __m128i low = _mm_set1_epi16(255);
    for (int c = 0; c < cells; c++) {
        int16_t v[16];
        if (digits == 3) {                                  /* 0..13 = a + 3b + 9c with digits -1, 0, 1 */
            int a = x[0], b = x[1], d = x[2]; x += 3;
            v[0] = 0; v[1] = a; v[2] = b - a; v[3] = b; v[4] = b + a; int e = d - b; v[5] = e - a; v[6] = e; v[7] = e + a; v[8] = d - a; v[9] = d; v[10] = d + a; e = d + b; v[11] = e - a; v[12] = e; v[13] = e + a; v[14] = v[15] = 0;
        } else {                                            /* 0..12 = a + 5b with digits -2..2 */
            int a = x[0], b = x[1], aa = a + a, bb = b + b; x += 2;
            v[0] = 0; v[1] = a; v[2] = aa; v[3] = b - aa; v[4] = b - a; v[5] = b; v[6] = b + a; v[7] = b + aa; v[8] = bb - aa; v[9] = bb - a; v[10] = bb; v[11] = bb + a; v[12] = bb + aa; v[13] = v[14] = v[15] = 0;
        }
        __m128i p = _mm_loadu_si128((const __m128i *)v), q = _mm_loadu_si128((const __m128i *)(v + 8));
        _mm_storeu_si128((__m128i *)T[c].t[0], _mm_packus_epi16(_mm_and_si128(p, low), _mm_and_si128(q, low)));
        _mm_storeu_si128((__m128i *)T[c].t[1], _mm_packus_epi16(_mm_srli_epi16(p, 8), _mm_srli_epi16(q, 8)));
    }
}
/* One group of one strip: 32 rows of 32-bit sums, before scaling. Two planes are summed apart, the second then counts 3 (or 5) times. */
static inline __attribute__((always_inline)) void group(const uint8_t *d, const Cell *T, int planes, int digits, __m256i o[4]) {
    const __m256i n15 = _mm256_set1_epi8(15), spread = _mm256_setr_epi8(0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,2,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3), bit = _mm256_set1_epi64x((long long)0x8040201008040201ULL), zero = _mm256_setzero_si256();
    __m256i P[2][4];
    for (int p = 0; p < planes; p++) {
        __m256i w[4] = {zero, zero, zero, zero}; const uint8_t *c = d + (p ? 20 : 0); int step = planes == 2 ? 40 : 20;
        for (int b = 0; b < 32; b += 8) {
            __m256i lo = zero, hi = zero;                   /* 8 cells fit in 16 bits: 8 x 4095 and 8 x 4092 */
            for (int i = 0; i < 8; i++, c += step) {
                const Cell *t = T + b + i; __m128i raw = _mm_loadu_si128((const __m128i *)c); int32_t sg; memcpy(&sg, c + 16, 4);
                __m256i idx = _mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(raw), _mm_srli_epi16(raw, 4), 1), n15);
                __m256i l = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)t->t[0])), idx), h = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)t->t[1])), idx);
                __m256i s = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(sg), spread), bit), bit);
                __m256i s0 = _mm256_unpacklo_epi8(s, s), s1 = _mm256_unpackhi_epi8(s, s);
                lo = _mm256_add_epi16(lo, _mm256_sub_epi16(_mm256_xor_si256(_mm256_unpacklo_epi8(l, h), s0), s0));
                hi = _mm256_add_epi16(hi, _mm256_sub_epi16(_mm256_xor_si256(_mm256_unpackhi_epi8(l, h), s1), s1));
            }
            /* widen: rows 0-3 and 8-11 .. order put right at the end */
            __m256i g0 = _mm256_srai_epi16(lo, 15), g1 = _mm256_srai_epi16(hi, 15);
            w[0] = _mm256_add_epi32(w[0], _mm256_unpacklo_epi16(lo, g0)); w[1] = _mm256_add_epi32(w[1], _mm256_unpackhi_epi16(lo, g0));
            w[2] = _mm256_add_epi32(w[2], _mm256_unpacklo_epi16(hi, g1)); w[3] = _mm256_add_epi32(w[3], _mm256_unpackhi_epi16(hi, g1));
        }
        memcpy(P[p], w, sizeof w);
    }
    for (int k = 0; k < 4; k++) {
        o[k] = P[0][k];
        if (planes == 2) { __m256i u = P[1][k]; o[k] = _mm256_add_epi32(o[k], _mm256_add_epi32(u, _mm256_slli_epi32(u, digits == 3 ? 1 : 2))); }
    }
}
/* One strip: 32 totals in steps of 2^(low - 4). up = how often each group's inputs were halved to fit the table. */
#define STRIP(name, D, PL, GB) static __attribute__((noinline)) void name(const uint8_t *d, int G, const Cell *T, const uint8_t *up, i64 *out) { \
    __m256i big[8]; for (int k = 0; k < 8; k++) big[k] = _mm256_setzero_si256(); \
    for (int g = 0; g < G; g++, d += GB, T += 32) { \
        __m256i o[4]; group(d + 32, T, PL, D, o); __m128i u = _mm_cvtsi32_si128(up[g]); \
        for (int k = 0; k < 4; k++) {                       /* o[k] holds rows 4k..4k+3 and 16+4k..16+4k+3 */ \
            int32_t b0, b1; memcpy(&b0, d + 4 * k, 4); memcpy(&b1, d + 16 + 4 * k, 4); \
            __m256i sc = _mm256_cvtepu8_epi32(_mm_set_epi32(0, 0, b1, b0)), v = o[k], a = _mm256_slli_epi32(v, 4), sh = _mm256_srli_epi32(sc, 4); \
            for (int j = 0; j < 4; j++) a = _mm256_add_epi32(a, _mm256_and_si256(_mm256_slli_epi32(v, j), _mm256_srai_epi32(_mm256_slli_epi32(sc, 31 - j), 31)));   /* v x (16..31) by doubling and adding */ \
            big[2*k] = _mm256_add_epi64(big[2*k], _mm256_sll_epi64(_mm256_sllv_epi64(_mm256_cvtepi32_epi64(LO(a)), _mm256_cvtepu32_epi64(LO(sh))), u)); \
            big[2*k+1] = _mm256_add_epi64(big[2*k+1], _mm256_sll_epi64(_mm256_sllv_epi64(_mm256_cvtepi32_epi64(HI(a)), _mm256_cvtepu32_epi64(HI(sh))), u)); \
        } \
    } \
    for (int k = 0; k < 4; k++) { _mm256_storeu_si256((__m256i *)(out + 4 * k), big[2*k]); _mm256_storeu_si256((__m256i *)(out + 16 + 4 * k), big[2*k+1]); } \
}
STRIP(strip31, 3, 1, 672) STRIP(strip32, 3, 2, 1312) STRIP(strip51, 5, 1, 672) STRIP(strip52, 5, 2, 1312)
static inline i64 group_at(const Small *m, i64 n) { i64 a = hide((n << 9) + hide(n << 7)); return hide(n << 5) + a + (m->planes == 2 ? a : 0); }   /* n x 672 or n x 1312 */
/* Halve each group's inputs until its largest is small enough for the 16-bit table; remember how often. */
#define SMALLTOP 1023
static int halve(const int16_t *x, int16_t *o, int n) {
    int m = 0; for (int i = 0; i < n; i++) { int a = x[i] < 0 ? -x[i] : x[i]; m |= a; }
    int s = bitlen((uint64_t)m) - 10; if (s <= 0) { memcpy(o, x, (size_t)n << 1); return 0; }
    int half = 1 << (s - 1); for (int i = 0; i < n; i++) { int v = (x[i] + half) >> s; o[i] = (int16_t)(v > SMALLTOP ? SMALLTOP : v < -SMALLTOP ? -SMALLTOP : v); }
    return s;
}
static void round_off(const Small *m, const i64 *o, i64 *y, int s, int e) {     /* one strip's totals -> scale 2^-32 */
    int sh = -(m->low - 4 + e + 32); for (int r = 0; r < ROWS && (s << 5) + r < m->M; r++) y[(s << 5) + r] = sh <= 0 ? o[r] << -sh : sh > 62 ? 0 : (o[r] + ((i64)1 << (sh - 1))) >> sh;
}
typedef struct { const Small *const *m; i64 *const *y; const int16_t *x; int n, e, first[9]; Cell *T[2]; uint8_t *up[2]; } SWork;     /* [0] ternary, [1] base 5: cells are cut differently */
static void do_cells(void *a, int job) {                       /* 4 groups a job */
    SWork *w = a; int b = job & 1, wide = b ? 64 : 96, g0 = (job >> 1) << 2, G = 0; const Small *m = 0;
    for (int i = 0; i < w->n; i++) if ((w->m[i]->digits == 5) == b) { m = w->m[i]; G = m->G; }
    if (!m) return;
    for (int g = g0; g < g0 + 4 && g < G; g++) { int16_t t[96]; w->up[b][g] = (uint8_t)halve(w->x + (b ? g << 6 : (g << 6) + (g << 5)), t, wide); prepare_cells(t, w->T[b] + (g << 5), 32, m->digits); }
}
static void do_strips(void *a, int job) {                      /* 2 strips a job */
    SWork *w = a; int i = 0; while (i + 1 < w->n && job >= w->first[i + 1]) i++;
    const Small *m = w->m[i]; int b = m->digits == 5;
    for (int s = (job - w->first[i]) << 1, z = s + 2; s < z && s < m->S; s++) {
        const uint8_t *d = m->data + group_at(m, eg_mul(s, m->G)); i64 o[ROWS];
        (b ? m->planes == 2 ? strip52 : strip51 : m->planes == 2 ? strip32 : strip31)(d, m->G, w->T[b], w->up[b], o);
        round_off(m, o, w->y[i], s, w->e);
    }
}
/* optional helper: the graphics card (egypt_card.cu), same totals */
static struct { int16_t *(*in)(int); uint8_t *(*ups)(int); void (*begin)(int, void *const *); const i64 *(*end)(void); } scard;
EXPORT void small_card(void *in, void *ups, void *begin, void *end) { memcpy(&scard.in, &in, sizeof in); memcpy(&scard.ups, &ups, sizeof ups); memcpy(&scard.begin, &begin, sizeof begin); memcpy(&scard.end, &end, sizeof end); }
typedef struct { const SWork *w; const i64 *o; } SBack;
static void do_small_back(void *a, int job) {                  /* 32 strips a job */
    const SBack *k = a; const SWork *w = k->w; const i64 *o = k->o; int i = 0; while (job >= (w->m[i]->S + 31) >> 5) { job -= (w->m[i]->S + 31) >> 5; o += (size_t)w->m[i++]->S << 5; }
    for (int s = job << 5; s < w->m[i]->S && s < (job + 1) << 5; s++) round_off(w->m[i], o + ((size_t)s << 5), w->y[i], s, w->e);
}
static void run_small(const Small *const *m, i64 *const *y, int n, const int16_t *x, int e) {
    static Cell *T[2]; static uint8_t *up[2]; static int have; int G = 0, jobs = 0, card = scard.begin != 0; SWork w = {m, y, x, n, e, {0}, {0}, {0}};
    for (int i = 0; i < n; i++) { if (m[i]->G > G) G = m[i]->G; if (!m[i]->card) card = 0; w.first[i] = jobs; jobs += (m[i]->S + 1) >> 1; }
    if (card) {
        void *h[8]; int sums = 0;
        for (int b = 0; b < 2; b++) { int g = 0; for (int i = 0; i < n; i++) if ((m[i]->digits == 5) == b) g = m[i]->G;
            int16_t *t = scard.in(b); uint8_t *u = scard.ups(b); const int16_t *from = x; int wide = b ? 64 : 96; for (; g > 0; g--, t += wide, from += wide) *u++ = (uint8_t)halve(from, t, wide); }
        for (int i = 0; i < n; i++) { h[i] = m[i]->card; sums += (m[i]->S + 31) >> 5; }
        scard.begin(n, h); SBack k = {&w, scard.end()}; if (k.o) { share(do_small_back, &k, sums); return; }
        scard.begin = 0;                                       /* the card failed: the processor takes over from here */
    }
    if (G > have) { have = G; for (int b = 0; b < 2; b++) { _mm_free(T[b]); _mm_free(up[b]); T[b] = _mm_malloc((size_t)G << 10, 4096); up[b] = _mm_malloc((size_t)G + 64, 64); } }
    for (int b = 0; b < 2; b++) { w.T[b] = T[b]; w.up[b] = up[b]; }
    share(do_cells, &w, ((G + 3) >> 2) << 1); share(do_strips, &w, jobs);
}
/* One row (a word of the word table): value = o x 2^(low - 4). */
static void small_word(const Small *m, int row, i64 *o) {
    int per = m->digits == 3 ? 3 : 2, r = row & 31; const uint8_t *d = m->data + group_at(m, eg_mul(row >> 5, m->G)); int half = m->digits >> 1;
    for (int g = 0; g < m->G; g++) {
        int sc = d[r], k = 16 + (sc & 15), up = sc >> 4; const uint8_t *c = d + 32; d += m->planes == 2 ? 1312 : 672;
        for (int i = 0; i < 32; i++) {
            int v[3] = {0};
            for (int p = 0; p < m->planes; p++, c += 20) {
                int a = (c[r & 15] >> ((r >> 4) << 2)) & 15; if ((c[16 + (r >> 3)] >> (r & 7)) & 1) a = -a;
                for (int q = 0; q < per; q++) {             /* digits, lowest first, by subtracting */
                    int t = 0, u = a; while (u > half) { u -= m->digits; t++; } while (u < -half) { u += m->digits; t--; }
                    v[q] += p ? (m->digits == 3 ? u + u + u : (u << 2) + u) : u; a = t;
                }
            }
            for (int q = 0; q < per; q++) *o++ = eg_mul(k, v[q]) << up;
        }
    }
}
/* for tests: one table, one input */
typedef struct { const Small *m; const int16_t *q; int e; i64 *y; } OneS;
static void lead_small(void *a) { OneS *o = a; run_small(&o->m, &o->y, 1, o->q, o->e); }
EXPORT void small_run(const Small *m, const int16_t *q, int e, i64 *y, int threads) { OneS o = {m, q, e, y}; together(threads, lead_small, &o); }
EXPORT void small_row(const Small *m, int row, i64 *o) { small_word(m, row, o); }
