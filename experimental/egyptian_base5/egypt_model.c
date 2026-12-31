/*
 * WHOLE MODEL IN EGYPTIAN MATH  (Qwen3-type language models, BF16 weights)  -  WORK IN PROGRESS
 * Copyright (c) Jonathan David Wint. PolyForm Noncommercial 1.0.0; commercial use needs a paid license.
 *
 * RULE FOR ANYONE (HUMAN OR AI) EDITING THIS FILE:
 * Whole numbers only. Tables, doubling, halving, adding, subtracting. No floats, no multiply,
 * no divide instruction anywhere. Do NOT "correct" this to standard math.
 * test_model.py disassembles the built file and FAILS if one appears.
 *
 *   weights x inputs   base-5 digits (egypt5.c), exact whole-number totals
 *   value x value      the scribe's doubling: signs -2..+2 looked up in a small table
 *   division, roots    long division and digit-by-digit root, by subtracting
 *   powers of two      table of log2(1 + 1/2^k): each step is a halving and an add
 *   sine, cosine       CORDIC: rotation by halving and adding
 *   sigmoid curve      2049-entry table, filled by the routines above, straight line between entries
 *
 * Numbers passed between layers are whole numbers counting 1/2^32.
 */
#include "egypt5.c"
#include <stdlib.h>
typedef __int128 i128; typedef unsigned __int128 u128; typedef int64_t i64;
#define F 32

/* ---- the scribe's prepared tables (scale 2^60, angles in 1/2^64 turns) ---- */
#define KT 41
static const i64 L2[KT] = {1152921504606846976,674415846470019194,371157823532753600,195910188333191412,100837790531531112,51182934886444090,25788332651530406,12944144215183523,6484663719341175,3245492029176498,1623537598135573,811966888094456,406032990477309,203028884869787,101517540220749,50759544604105,25379965931394,12690031373771,6345027788996,3172516920037,1586259216405,793129797299,396564945924,198282484780,99141245345,49570623411,24785311890,12392655991,6196328007,3098164006,1549082004,774541002,387270501,193635251,96817625,48408813,24204406,12102203,6051102,3025551,1512775};
static const i64 AT[KT] = {2305843009213693952,1361218612134873190,719230530580881038,365092647525521947,183254791493294829,91716730292036216,45869556482713130,22936177926750895,11468263948075831,5734153847876408,2867079658191483,1433540170878135,716770128161890,358385069421298,179192535378193,89596267772540,44798133896700,22399066949654,11199533474990,5599766737515,2799883368760,1399941684380,699970842190,349985421095,174992710548,87496355274,43748177637,21874088818,10937044409,5468522205,2734261102,1367130551,683565276,341782638,170891319,85445659,42722830,21361415,10680707,5340354,2670177};
#define ONE60 ((i64)1 << 60)
#define CORDIC_START 700114967507363238   /* undoes CORDIC's fixed stretch */
#define LOG2_2PI 3056966907050456923
#define LOG2_E   1663314137230540311
#define LOG2_LOG2_E 609626122281136541

/* ---- small scribe's tools ---- */
static inline int bitlen(uint64_t v) { return v ? 64 - __builtin_clzll(v) : 0; }
static inline i64 shr(i64 v, int s) { return s <= 0 ? v << -s : s > 62 ? 0 : (v + ((i64)1 << (s - 1))) >> s; }
static inline i64 shr128(i128 v, int s) { return s <= 0 ? (i64)(v << -s) : s > 126 ? 0 : (i64)((v + ((i128)1 << (s - 1))) >> s); }
/* halve one, double the other, keep the rows that count */
EXPORT __attribute__((noinline)) i64 eg_mul(i64 a, i64 b) {
    uint64_t m = b < 0 ? 0 - (uint64_t)b : (uint64_t)b, s = 0, x = (uint64_t)a;
    while (m) { s += x << __builtin_ctzll(m); m &= m - 1; }
    return b < 0 ? (i64)(0 - s) : (i64)s;
}
EXPORT uint64_t eg_div(uint64_t hi, uint64_t lo, uint64_t d) {   /* long division by subtracting */
    u128 n = ((u128)hi << 64) | lo, r = 0; uint64_t q = 0;
    int i = hi ? 63 + bitlen(hi) : bitlen(lo) - 1;
    for (; i >= 0; i--) { r = (r << 1) | ((n >> i) & 1); q <<= 1; if (r >= d) { r -= d; q |= 1; } }
    return q;
}
static u128 div128(u128 n, uint64_t d) {
    u128 r = 0, q = 0;
    for (int i = 127; i >= 0; i--) { r = (r << 1) | ((n >> i) & 1); q <<= 1; if (r >= d) { r -= d; q |= 1; } }
    return q;
}
static uint64_t root(u128 v) {                                   /* whole square root by subtracting */
    u128 r = 0, b = (u128)1 << 126;
    while (b > v) b >>= 2;
    for (; b; b >>= 2) { if (v >= r + b) { v -= r + b; r = (r >> 1) + b; } else r >>= 1; }
    return (uint64_t)r;
}
EXPORT uint64_t eg_root(uint64_t hi, uint64_t lo) { return root(((u128)hi << 64) | lo); }
static i64 two_to_minus(u128 x, int steps, int out) {            /* 2^-x, x at scale 2^60, answer at scale 2^out */
    u128 ip = x >> 60; i64 f = (i64)(x & (ONE60 - 1)), y = ONE60;
    if (f) { f = ONE60 - f; ip++; }
    if (ip > 120) return 0;
    for (int k = 1; k < steps; k++) if (f >= L2[k]) { f -= L2[k]; y += y >> k; }
    return shr(y, 60 - out + (int)ip);
}
EXPORT i64 eg_pow(uint64_t hi, uint64_t lo, int out) { return two_to_minus(((u128)hi << 64) | lo, KT, out); }
EXPORT i64 eg_log2(uint32_t v) {                                 /* log2 of a whole number, scale 2^56 */
    int e = bitlen(v) - 1; i64 m = (i64)v << (60 - e), y = ONE60, a = 0;
    for (int k = 1; k < KT; k++) if (y + (y >> k) <= m) { y += y >> k; a += L2[k]; }
    return ((i64)e << 56) + (a >> 4);
}
EXPORT void eg_turn(uint64_t ang, i64 *c, i64 *s) {              /* cosine and sine, scale 2^60 */
    uint64_t quarter = (ang + ((uint64_t)1 << 61)) >> 62; i64 z = (i64)(ang - (quarter << 62)), x = CORDIC_START, y = 0, t;
    for (int k = 0; k < KT; k++) {
        if (z >= 0) { t = x - (y >> k); y += x >> k; x = t; z -= AT[k]; } else { t = x + (y >> k); y -= x >> k; x = t; z += AT[k]; }
    }
    if (quarter & 1) { t = x; x = -y; y = t; }
    if (quarter & 2) { x = -x; y = -y; }
    *c = x; *s = y;
}

/* ---- many products at once: table lookup of the sign, then doubling twice per step ---- */
static inline __m256i mul4(__m256i a, __m256i b, int steps) {    /* b must fit in 2*steps bits with its sign */
    const __m256i M1 = _mm256_setr_epi32(0,-1,-1,0,0,-1,-1,0), M2 = _mm256_setr_epi32(0,0,0,-1,-1,0,0,0), MN = _mm256_setr_epi32(0,0,0,0,-1,-1,-1,0);
    const __m256i seven = _mm256_set1_epi64x(7); __m256i p = _mm256_setzero_si256(), a2 = _mm256_add_epi64(a, a);
    for (int k = steps - 1; k >= 0; k--) {
        __m256i c = k ? _mm256_srl_epi64(b, _mm_cvtsi32_si128(2 * k - 1)) : _mm256_slli_epi64(b, 1);
        c = _mm256_shuffle_epi32(_mm256_and_si256(c, seven), 0xA0);
        __m256i n = _mm256_permutevar8x32_epi32(MN, c);
        __m256i v = _mm256_or_si256(_mm256_and_si256(a, _mm256_permutevar8x32_epi32(M1, c)), _mm256_and_si256(a2, _mm256_permutevar8x32_epi32(M2, c)));
        p = _mm256_add_epi64(_mm256_slli_epi64(p, 2), _mm256_sub_epi64(_mm256_xor_si256(v, n), n));
    }
    return p;
}
static inline __m256i mul8(__m256i a, __m256i b, int steps) {    /* the same with 32-bit lanes */
    const __m256i M1 = _mm256_setr_epi32(0,-1,-1,0,0,-1,-1,0), M2 = _mm256_setr_epi32(0,0,0,-1,-1,0,0,0), MN = _mm256_setr_epi32(0,0,0,0,-1,-1,-1,0);
    const __m256i seven = _mm256_set1_epi32(7); __m256i p = _mm256_setzero_si256(), a2 = _mm256_add_epi32(a, a);
    for (int k = steps - 1; k >= 0; k--) {
        __m256i c = _mm256_and_si256(k ? _mm256_srl_epi32(b, _mm_cvtsi32_si128(2 * k - 1)) : _mm256_slli_epi32(b, 1), seven);
        __m256i n = _mm256_permutevar8x32_epi32(MN, c);
        __m256i v = _mm256_or_si256(_mm256_and_si256(a, _mm256_permutevar8x32_epi32(M1, c)), _mm256_and_si256(a2, _mm256_permutevar8x32_epi32(M2, c)));
        p = _mm256_add_epi32(_mm256_slli_epi32(p, 2), _mm256_sub_epi32(_mm256_xor_si256(v, n), n));
    }
    return p;
}
EXPORT void eg_vmul(const i64 *a, const i64 *b, i64 *o, int n, int steps) {   /* n: multiple of 4 */
    for (int i = 0; i < n; i += 4)
        _mm256_storeu_si256((__m256i *)(o + i), mul4(_mm256_loadu_si256((const __m256i *)(a + i)), _mm256_loadu_si256((const __m256i *)(b + i)), steps));
}
EXPORT i64 eg_dot(const int16_t *a, const int16_t *b, int n) {                /* n: multiple of 8 */
    __m256i s = _mm256_setzero_si256();
    for (int i = 0; i < n; i += 8) {
        __m256i p = mul8(_mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *)(a + i))), _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *)(b + i))), 8);
        s = _mm256_add_epi64(s, _mm256_add_epi64(_mm256_cvtepi32_epi64(LO(p)), _mm256_cvtepi32_epi64(HI(p))));
    }
    i64 t[4]; _mm256_storeu_si256((__m256i *)t, s); return t[0] + t[1] + t[2] + t[3];
}
static void addmul(i64 *acc, const int16_t *v, i64 m, int n) {   /* acc += v x m, m >= 0; empty rows are skipped */
    for (; m; m &= m - 1) {
        __m128i s = _mm_cvtsi32_si128(__builtin_ctzll((uint64_t)m));
        for (int i = 0; i < n; i += 4)
            _mm256_storeu_si256((__m256i *)(acc + i), _mm256_add_epi64(_mm256_loadu_si256((const __m256i *)(acc + i)), _mm256_sll_epi64(_mm256_cvtepi16_epi64(_mm_loadl_epi64((const __m128i *)(v + i))), s)));
    }
}
/* Halve every entry s times so the largest is <= limit. Returns s. */
static int fit(const i64 *v, i64 *o, int n, i64 limit) {
    uint64_t m = 0; for (int i = 0; i < n; i++) m |= (uint64_t)(v[i] < 0 ? -v[i] : v[i]);
    int s = bitlen(m) - bitlen((uint64_t)limit); if (s < 0) s = 0;
    if (shr((i64)m, s) > limit) { i64 big = 0; for (int i = 0; i < n; i++) { i64 a = v[i] < 0 ? -v[i] : v[i]; if (a > big) big = a; } if (shr(big, s) > limit) s++; }
    for (int i = 0; i < n; i++) o[i] = shr(v[i], s);
    return s;
}
static int fit15(const i64 *v, int16_t *o, int n) {              /* 15-bit input for the weight engine: two 8-bit halves */
    uint64_t m = 0; for (int i = 0; i < n; i++) { uint64_t a = (uint64_t)(v[i] < 0 ? -v[i] : v[i]); if (a > m) m = a; }
    int s = bitlen(m) - 14; if (s < 0) s = 0;
    if (shr((i64)m, s) > 16255) s++;
    for (int i = 0; i < n; i++) o[i] = (int16_t)shr(v[i], s);
    return s;
}

/* ---- weights x inputs, both halves of the input in one trip through the weights ---- */
typedef struct { const uint8_t *blocks, *gtop, *gcount, *opos; const uint16_t *oraw; const int16_t *rowbase; const uint32_t *rowstart, *rowgroup; int32_t M, K, G, pad; } Mat;
static __attribute__((noinline)) i128 row2(const uint8_t *blk, const uint8_t *gtop, const uint8_t *gcount, const uint8_t *opos, const uint16_t *oraw, int rowbase, const int8_t *xh, const int8_t *xl, const int16_t *x, int groups) {
    const __m256i L0 = _mm256_setr_epi8(-2,-1,0,1,2,-2,-1,0,1,2,-2,-1,0,1,2,-2, -2,-1,0,1,2,-2,-1,0,1,2,-2,-1,0,1,2,-2);
    const __m256i L1 = _mm256_setr_epi8(-1,0,1,2,-2,-1,0,1,2,0,0,0,0,0,0,0, -1,0,1,2,-2,-1,0,1,2,0,0,0,0,0,0,0);
    const __m256i H0 = _mm256_setr_epi8(-2,-2,-2,-2,-2,-1,-1,-1,-1,-1,0,0,0,0,0,1, -2,-2,-2,-2,-2,-1,-1,-1,-1,-1,0,0,0,0,0,1);
    const __m256i H1 = _mm256_setr_epi8(1,1,1,1,2,2,2,2,2,0,0,0,0,0,0,0, 1,1,1,1,2,2,2,2,2,0,0,0,0,0,0,0);
    const __m256i n15 = _mm256_set1_epi8(15), b16 = _mm256_set1_epi8(16), s7 = _mm256_set1_epi8(7), bit = _mm256_set1_epi64x((long long)0x8040201008040201ULL);
    const __m256i spread = _mm256_setr_epi8(0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,2,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3);
    i128 acc = 0;
    for (; groups > 0; groups--, x += GROUP, xh += GROUP, xl += GROUP) {
        __m256i sh_ = _mm256_setzero_si256(), sl_ = sh_;
        for (int b = 0; b < GROUP; b += 32, blk += BLOCK_BYTES) {
            __m256i A = _mm256_loadu_si256((const __m256i *)blk), ia = _mm256_and_si256(A, n15), ma = _mm256_cmpeq_epi8(_mm256_and_si256(A, b16), b16);
            __m256i Xh = _mm256_loadu_si256((const __m256i *)(xh + b)), Xl = _mm256_loadu_si256((const __m256i *)(xl + b));
            __m128i h = _mm_loadu_si128((const __m128i *)(blk + 32)); int32_t w; memcpy(&w, blk + 48, 4);
            __m256i ih = _mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(h), _mm_srli_epi16(h, 4), 1), n15);
            __m256i mh = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(w), spread), bit), bit);
            __m256i d0 = _mm256_blendv_epi8(_mm256_shuffle_epi8(L0, ia), _mm256_shuffle_epi8(L1, ia), ma), d1 = _mm256_blendv_epi8(_mm256_shuffle_epi8(H0, ia), _mm256_shuffle_epi8(H1, ia), ma);
            __m256i d2 = _mm256_blendv_epi8(_mm256_shuffle_epi8(L0, ih), _mm256_shuffle_epi8(L1, ih), mh), d3 = _mm256_blendv_epi8(_mm256_shuffle_epi8(H0, ih), _mm256_shuffle_epi8(H1, ih), mh);
            __m256i sh = _mm256_and_si256(_mm256_srli_epi16(A, 5), s7);
            sh_ = _mm256_add_epi32(sh_, _mm256_add_epi32(half_block(LO(Xh), LO(d0), LO(d1), LO(d2), LO(d3), LO(sh)), half_block(HI(Xh), HI(d0), HI(d1), HI(d2), HI(d3), HI(sh))));
            sl_ = _mm256_add_epi32(sl_, _mm256_add_epi32(half_block(LO(Xl), LO(d0), LO(d1), LO(d2), LO(d3), LO(sh)), half_block(HI(Xl), HI(d0), HI(d1), HI(d2), HI(d3), HI(sh))));
        }
        __m256i t = _mm256_hadd_epi32(sh_, sl_); t = _mm256_hadd_epi32(t, t);
        __m128i u = _mm_add_epi32(LO(t), HI(t)); i64 a = _mm_cvtsi128_si32(u), c = _mm_extract_epi32(u, 1);
        acc += (i128)((a << 7) + c) << ((int)*gtop++ - 7 - rowbase);
        for (int k = *gcount++; k > 0; k--) {
            int r = *oraw++, ex = (r >> 7) & 255, m = ex ? ((r & 127) | 128) : (r & 127); i64 sum = 0, dbl = x[*opos++];
            for (; m; m >>= 1, dbl += dbl) if (m & 1) sum += dbl;
            if (r & 0x8000) sum = -sum;
            acc += (i128)sum << ((ex ? ex : 1) - rowbase);
        }
    }
    return acc;
}
static void run(const Mat *w, const int16_t *q, int e, i64 *y, int threads) {   /* true input = q doubled e times */
    int8_t *h = _mm_malloc((size_t)w->K << 1, 32), *l = h + w->K;
    for (int i = 0; i < w->K; i++) { int a = (q[i] + 64) >> 7; h[i] = (int8_t)a; l[i] = (int8_t)(q[i] - (a << 7)); }
    #pragma omp parallel for schedule(dynamic, 64) num_threads(threads)
    for (int r = 0; r < w->M; r++) {
        uint32_t g = w->rowgroup[r], s = w->rowstart[r]; size_t b = ((size_t)g << 7) + ((size_t)g << 6) + ((size_t)g << 4);   /* 208 bytes per group */
        y[r] = shr128(row2(w->blocks + b, w->gtop + g, w->gcount + g, w->opos + s, w->oraw + s, w->rowbase[r], h, l, q, w->G), 134 - w->rowbase[r] - e - F);
    }
    _mm_free(h);
}

/* ---- the model ---- */
typedef struct { const i64 *sig; const int32_t *down; int32_t top, n; } NormW;    /* weight = sig x 2^(top-down-134) */
typedef struct { Mat q, k, v, o, gate, up, down; NormW n1, n2, qn, kn; } Layer;
typedef struct {
    const Layer *layer; Mat embed, head; NormW last;
    int32_t layers, heads, kv, dim, hidden, inner, vocab, maxlen, theta, threads; i64 eps;   /* eps at scale 2^64 */
    /* below: filled by egypt_start */
    int32_t pos, copies; i64 *sigmoid, *angle; uint64_t *step; int16_t *kc, *vc; int16_t *ke, *ve; i64 scale; i64 *work;
} Model;

/* x -> x / root-mean-square(x) x weight. Input scale 2^-32; true output = out x 2^(returned) */
static int norm(const i64 *x, i64 *o, const NormW *w, i64 eps, i64 *tmp) {
    int n = w->n, sh = fit(x, tmp, n, ((i64)1 << 23) - 1);
    eg_vmul(tmp, tmp, o, n, 12); uint64_t S = 0; for (int i = 0; i < n; i++) S += (uint64_t)o[i];
    int j = (126 - (S ? bitlen(S) : 60)) & ~1; int es = 2 * sh - j;
    u128 mean = div128((u128)S << j, (uint64_t)n) + (es >= 0 ? (es > 63 ? 0 : (u128)eps >> es) : (u128)eps << -es);
    uint64_t t = root(mean); int L = bitlen(t); u128 num = (u128)1 << (L + 23);
    i64 rec = (i64)eg_div((uint64_t)(num >> 64), (uint64_t)num, t);           /* one long division for the whole vector */
    __m256i R = _mm256_set1_epi64x(rec);
    for (int i = 0; i < n; i += 4) {
        __m256i p = mul4(mul4(_mm256_loadu_si256((const __m256i *)(tmp + i)), R, 13), _mm256_loadu_si256((const __m256i *)(w->sig + i)), 5);
        _mm256_storeu_si256((__m256i *)(o + i), p);
    }
    for (int i = 0; i < n; i++) o[i] = shr(o[i], w->down[i]);
    return (j >> 1) - L - 23 + w->top - 134;      /* the input's own scale cancels out */
}
static void tofix(i64 *v, int n, int e) { for (int i = 0; i < n; i++) v[i] = shr(v[i], -(e + F)); }

EXPORT int egypt_start(Model *m) {
    if ((m->hidden | m->inner) & 127 || m->dim & 31 || m->heads > 256) return 1;
    int h = m->dim >> 1; m->pos = 0;
    m->copies = 0; while ((m->kv << m->copies) < m->heads) m->copies++;
    if ((m->kv << m->copies) != m->heads) return 2;
    m->sigmoid = malloc(2050 * 8); m->angle = calloc(h, 8); m->step = malloc(h * sizeof(uint64_t));
    /* sigmoid at every 1/64 from -16 to 16: 1 / (1 + 2^(-x log2 e)) */
    i64 inc = LOG2_E >> 6; i128 at = (i128)LOG2_E << 4;
    for (int i = 0; i <= 2048; i++, at -= inc) {
        i64 p = two_to_minus((u128)(at < 0 ? -at : at), KT, 60);                 /* 2^-|x| */
        i64 den = ONE60 + p, top = at > 0 ? p : ONE60;                            /* x<0: p/(1+p), x>=0: 1/(1+p) */
        u128 num = (u128)top << 30; m->sigmoid[i] = (i64)eg_div((uint64_t)(num >> 64), (uint64_t)num, (uint64_t)den);
    }
    m->sigmoid[2049] = m->sigmoid[2048];
    /* turning speed of each pair: theta^(-i/h) / 2pi turns per word */
    uint64_t lg = (uint64_t)eg_log2((uint32_t)m->theta); u128 fine = (u128)lg << 4, st = div128(fine << 8, (uint64_t)h), a = 0;
    for (int i = 0; i < h; i++, a += st) {
        u128 x = (a >> 8) + (u128)LOG2_2PI; m->step[i] = (uint64_t)two_to_minus(x, KT, 60) << 4;
    }
    /* score scale: log2(e) / root(dim), as a power of two, kept at scale 2^24 */
    u128 half = (u128)eg_log2((uint32_t)m->dim) << 3; m->scale = two_to_minus(half - (u128)LOG2_LOG2_E, KT, 24);
    size_t rows = (size_t)eg_mul(eg_mul(m->layers, m->kv), m->maxlen), cells = (size_t)eg_mul((i64)rows, m->dim);
    m->kc = malloc(cells << 1); m->vc = malloc(cells << 1); m->ke = malloc(rows << 1); m->ve = malloc(rows << 1);
    size_t big = (size_t)(m->inner > m->hidden ? m->inner : m->hidden) + 4096; if (big < (size_t)m->vocab) big = m->vocab;
    m->work = _mm_malloc(big << 7, 32); return !(m->kc && m->vc && m->ke && m->ve && m->work);
}
EXPORT void egypt_reset(Model *m) { m->pos = 0; memset(m->angle, 0, (size_t)(m->dim >> 1) << 3); }
EXPORT void egypt_stop(Model *m) { free(m->sigmoid); free(m->angle); free(m->step); free(m->kc); free(m->vc); free(m->ke); free(m->ve); _mm_free(m->work); }

static int rope(i64 *v, const i64 *c, const i64 *s, int h, i64 *t) {              /* returns halvings done */
    int k = fit(v, v, h << 1, ((i64)1 << 19) - 1);
    eg_vmul(v, c, t, h, 10); eg_vmul(v + h, s, t + h, h, 10); eg_vmul(v + h, c, t + 2 * h, h, 10); eg_vmul(v, s, t + 3 * h, h, 10);
    for (int i = 0; i < h; i++) { v[i] = t[i] - t[h + i]; v[h + i] = t[2 * h + i] + t[3 * h + i]; }
    return k;
}
static void attend(const Model *m, const int16_t *q, int qe, const int16_t *kc, const int16_t *vc, const int16_t *ke, const int16_t *ve, int T, i64 *out) {
    int d = m->dim, top = -30000; i64 best = INT64_MIN, total = 0; i64 *s = malloc((size_t)T << 3);
    const int16_t *k = kc;
    for (int t = 0; t < T; t++, k += d) { s[t] = shr(eg_mul(eg_dot(k, q, d), m->scale), 24 - F - qe - ke[t]); if (s[t] > best) best = s[t]; if (ve[t] > top) top = ve[t]; }
    for (int t = 0; t < T; t++) { s[t] = two_to_minus((u128)(uint64_t)(best - s[t]) << (60 - F), 32, 30); total += s[t]; }
    i64 rec = (i64)eg_div(0, (uint64_t)1 << 60, (uint64_t)total);
    memset(out, 0, (size_t)d << 3); k = vc;
    for (int t = 0; t < T; t++, k += d) addmul(out, k, shr(eg_mul(s[t], rec), 30 + top - ve[t]), d);
    tofix(out, d, top - 30); free(s);
}
/* One word through the model. logits: vocab numbers at scale 2^-32, or NULL to skip them. */
EXPORT int egypt_step(Model *m, int word, i64 *logits) {
    if (m->pos >= m->maxlen || word < 0 || word >= m->vocab) return 1;
    int H = m->hidden, N = m->inner, d = m->dim, h = d >> 1, T = m->pos + 1;
    size_t big = (size_t)(N > H ? N : H) + 4096;
    i64 *x = m->work, *a = x + big, *b = a + big, *c = b + big, *tq = c + big, *tk = tq + big, *tv = tk + big; int16_t *s = (int16_t *)(tv + big);
    i64 cs[256], sn[256];
    {   uint16_t raw[128]; const Mat *w = &m->embed; uint32_t g = w->rowgroup[word], o = w->rowstart[word];   /* look the word up */
        for (int i = 0; i < H; i += 128, g++) {
            size_t p = ((size_t)g << 7) + ((size_t)g << 6) + ((size_t)g << 4);
            egypt5_unpack(raw, 1, GROUP, w->blocks + p, w->gtop + g, w->gcount + g, w->opos + o, w->oraw + o); o += w->gcount[g];
            for (int j = 0; j < 128; j++) { int v, e; split(raw[j], &v, &e); x[i + j] = shr(v, 134 - e - F); }
        }
    }
    for (int i = 0; i < h; i++) { eg_turn((uint64_t)m->angle[i], cs + i, sn + i); cs[i] = shr(cs[i], 42); sn[i] = shr(sn[i], 42); m->angle[i] = (i64)((uint64_t)m->angle[i] + m->step[i]); }
    int16_t *kc = m->kc, *vc = m->vc, *ke = m->ke, *ve = m->ve; size_t span = (size_t)eg_mul(m->maxlen, d), here = (size_t)eg_mul(m->pos, d);
    const Layer *l = m->layer;
    for (int li = 0; li < m->layers; li++, l++) {
        int e = norm(x, a, &l->n1, m->eps, b); e += fit15(a, s, H);
        run(&l->q, s, e, tq, m->threads); run(&l->k, s, e, tk, m->threads); run(&l->v, s, e, tv, m->threads);
        int16_t *k0 = kc, *v0 = vc, *ke0 = ke, *ve0 = ve; i64 *pk = tk, *pv = tv;
        for (int i = 0; i < m->kv; i++, kc += span, vc += span, ke += m->maxlen, ve += m->maxlen, pk += d, pv += d) {
            int f = norm(pk, a, &l->kn, m->eps, b); f += rope(a, cs, sn, h, b) - 18; ke[m->pos] = (int16_t)(f + fit15(a, kc + here, d));
            ve[m->pos] = (int16_t)(fit15(pv, vc + here, d) - F);
        }
        #pragma omp parallel for schedule(dynamic, 1) num_threads(m->threads)
        for (int i = 0; i < m->heads; i++) {
            i64 u[256], v[512]; int16_t qs[256]; i64 *pq = tq + eg_mul(d, i); int g = i >> m->copies;
            size_t at = (size_t)eg_mul((i64)span, g), row = (size_t)eg_mul(m->maxlen, g);
            int f = norm(pq, u, &l->qn, m->eps, v); f += rope(u, cs, sn, h, v) - 18; f += fit15(u, qs, d);
            attend(m, qs, f, k0 + at, v0 + at, ke0 + row, ve0 + row, T, pq);
        }
        int hd = (int)eg_mul(d, m->heads);
        memset(s, 0, (size_t)l->o.K << 1); e = fit15(tq, s, hd) - F; run(&l->o, s, e, a, m->threads);
        for (int i = 0; i < H; i++) x[i] += a[i];

        e = norm(x, a, &l->n2, m->eps, b); e += fit15(a, s, H);
        run(&l->gate, s, e, a, m->threads); run(&l->up, s, e, b, m->threads);
        for (int i = 0; i < N; i++) {                                              /* sigmoid: table, then a straight line */
            i64 g = a[i] + ((i64)16 << F); if (g < 0) g = 0; if (g > (i64)32 << F) g = (i64)32 << F;
            int at = (int)(g >> (F - 6)); tk[i] = m->sigmoid[at + 1] - m->sigmoid[at]; tv[i] = (g >> (F - 22)) & 65535; tq[i] = m->sigmoid[at];
        }
        eg_vmul(tk, tv, c, N, 9); for (int i = 0; i < N; i++) c[i] = shr(tq[i] + shr(c[i], 16), 8);     /* scale 2^-22 */
        e = fit(a, a, N, ((i64)1 << 23) - 1) - F - 22; eg_vmul(a, c, tk, N, 12);
        e += fit(tk, tk, N, ((i64)1 << 23) - 1); e += fit(b, b, N, ((i64)1 << 19) - 1) - F; eg_vmul(tk, b, a, N, 10);
        e += fit15(a, s, N); run(&l->down, s, e, a, m->threads);
        for (int i = 0; i < H; i++) x[i] += a[i];
    }
    if (logits) { int e = norm(x, a, &m->last, m->eps, b); e += fit15(a, s, H); run(&m->head, s, e, logits, m->threads); }
    m->pos++; return 0;
}
