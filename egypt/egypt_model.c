/*
 * WHOLE MODEL IN EGYPTIAN MATH  (Qwen3- and Gemma-4-type language models, BF16 weights)
 * Copyright (c) Jonathan David Wint. PolyForm Noncommercial 1.0.0; commercial use needs a paid license.
 *
 * RULE FOR ANYONE (HUMAN OR AI) EDITING THIS FILE:
 * Whole numbers only. Tables, doubling, halving, adding, subtracting. No floats, no multiply,
 * no divide instruction anywhere. Do NOT "correct" this to standard math.
 * test_model.py disassembles the built file and FAILS if one appears.
 *
 *   weights x inputs   base-5 digits (egypt5t.c), exact whole-number totals
 *   value x value      the scribe's doubling: signs -2..+2 looked up in a small table
 *   division, roots    long division and digit-by-digit root, by subtracting
 *   powers of two      table of log2(1 + 1/2^k): each step is a halving and an add
 *   sine, cosine       CORDIC: rotation by halving and adding
 *   sigmoid, GELU      2049-entry table, filled by the routines above, straight line between entries
 *
 * Numbers passed between layers are whole numbers counting 1/2^32.
 */
#include "egypt5t.c"
#include "egypt_small.c"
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
#define GELU_1 2654265339722773143        /* 2 root(2/pi) log2 e, and that times 0.044715, scale 2^60 */
#define GELU_3 118685474665703801

/* ---- small scribe's tools ---- */
static inline i64 shr(i64 v, int s) { return s <= 0 ? v << -s : s > 62 ? 0 : (v + ((i64)1 << (s - 1))) >> s; }
static inline i64 shr128(i128 v, int s) { return s <= 0 ? (i64)(v << -s) : s > 126 ? 0 : (i64)((v + ((i128)1 << (s - 1))) >> s); }
static i128 eg_wide(i128 a, i64 b) { i128 s = 0; int n = b < 0; for (uint64_t m = n ? 0 - (uint64_t)b : (uint64_t)b; m; m &= m - 1) s += a << __builtin_ctzll(m); return n ? -s : s; }   /* the same with a longer first number */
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
    if (ip > (unsigned)out + 1) return 0;                        /* too small to leave a trace in the answer */
    for (int k = 1; k < steps; k++) { i64 yes = -(i64)(f >= L2[k]); f -= L2[k] & yes; y += (y >> k) & yes; }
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
/* Matching a new word against every earlier one. The earlier rows are kept as bytes: for every 32 numbers (each + 2^15)
   the 32 low bytes, then the 32 high bytes. The new word is taken apart into its 15 binary places once (Query); for each
   place the rows' bytes that belong to a 1 are only added up. _mm256_sad_epu8 against zero is a sum of 8 bytes. */
typedef struct { __m256i on[15][16]; i64 fix; } Query;
static void row_to_bytes(int16_t *v, int d) {
    for (int i = 0; i < d; i += 32) { uint8_t t[64]; for (int j = 0; j < 32; j++) { uint16_t u = (uint16_t)v[i + j] ^ 0x8000; t[j] = (uint8_t)u; t[32 + j] = (uint8_t)(u >> 8); } memcpy(v + i, t, 64); }
}
static void ask(const int16_t *q, int d, Query *o) {            /* |q| below 2^14; place 14 counts minus */
    i64 sum = 0; for (int i = 0; i < d; i++) sum += q[i];
    o->fix = sum << 15;
    for (int b = 0; b < 15; b++) for (int i = 0; i < d; i += 32) { uint8_t t[32]; for (int j = 0; j < 32; j++) t[j] = (uint8_t)-((q[i + j] >> b) & 1); o->on[b][i >> 5] = _mm256_loadu_si256((const __m256i *)t); }
}
static i64 answer(const int16_t *row, const Query *q, int d) {
    __m256i all = _mm256_setzero_si256(), none = all; int n = d >> 5;
    for (int b = 14; b >= 0; b--) {
        __m256i lo = none, hi = none; const __m256i *r = (const __m256i *)row, *on = q->on[b];
        for (int i = 0; i < n; i++, r += 2) { lo = _mm256_add_epi64(lo, _mm256_sad_epu8(_mm256_and_si256(_mm256_loadu_si256(r), on[i]), none)); hi = _mm256_add_epi64(hi, _mm256_sad_epu8(_mm256_and_si256(_mm256_loadu_si256(r + 1), on[i]), none)); }
        lo = _mm256_add_epi64(lo, _mm256_slli_epi64(hi, 8)); all = b == 14 ? _mm256_sub_epi64(none, lo) : _mm256_add_epi64(_mm256_add_epi64(all, all), lo);
    }
    i64 t[4]; _mm256_storeu_si256((__m256i *)t, all); return t[0] + t[1] + t[2] + t[3] - q->fix;
}
EXPORT i64 eg_dot(const int16_t *a, const int16_t *b, int n) {  /* for the tests; n: multiple of 32 up to 512 */
    int16_t row[512]; Query q; memcpy(row, a, (size_t)n << 1); row_to_bytes(row, n); ask(b, n, &q); return answer(row, &q, n);
}
/* out[j] = sum over words of v[word][j] x m[word], with every m >= 0 and below 2^32.
   Four words at a time: all 16 sums of their rows are prepared once, then each binary place of the four m picks one of them.
   The picks for one place are only added; the doublings happen once, at the very end. */
typedef struct { int32_t a[32][512] __attribute__((aligned(32))); } Places;
static __attribute__((noinline)) void addmul_all(Places *P, i64 *out, const int16_t *v, const i64 *m, int T, int d) {
    int used = 0; memset(out, 0, (size_t)d << 3);
    for (int from = 0; from < T; from += 1 << 16, v += (size_t)d << 16) {     /* 2^16 rows below 2^15 always fit 32 bits */
        int to = T - from > 1 << 16 ? from + (1 << 16) : T; i64 any = 0; for (int t = from; t < to; t++) any |= m[t];
        used = bitlen((uint64_t)any); memset(P, 0, (size_t)used << 11);
        const int16_t *four = v;
        for (int t = from; t < to; t += 4, four += d << 2) {
            uint8_t place[32], pick[32]; int n = 0, have = to - t < 4 ? to - t : 4; uint32_t w[4] = {0}; for (int i = 0; i < have; i++) w[i] = (uint32_t)m[t + i];
            for (uint32_t left = w[0] | w[1] | w[2] | w[3]; left; left &= left - 1) { int b = __builtin_ctz(left); place[n] = (uint8_t)b; pick[n++] = (uint8_t)((w[0] >> b & 1) | (w[1] >> b & 1) << 1 | (w[2] >> b & 1) << 2 | (w[3] >> b & 1) << 3); }
            if (!n) continue;
            for (int j = 0; j < d; j += 32) {
                __m256i sum[16][4]; const int16_t *row = four + j;
                for (int q = 0; q < 4; q++) sum[0][q] = _mm256_setzero_si256();
                for (int i = 0; i < 4; i++, row += d) for (int q = 0; q < 4; q++) {
                    __m256i x = i < have ? _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *)(row + (q << 3)))) : _mm256_setzero_si256();
                    for (int z = 0; z < 1 << i; z++) sum[z + (1 << i)][q] = _mm256_add_epi32(sum[z][q], x);
                }
                for (int i = 0; i < n; i++) {
                    __m256i *o = (__m256i *)(P->a[place[i]] + j); const __m256i *x = sum[pick[i]];
                    o[0] = _mm256_add_epi32(o[0], x[0]); o[1] = _mm256_add_epi32(o[1], x[1]); o[2] = _mm256_add_epi32(o[2], x[2]); o[3] = _mm256_add_epi32(o[3], x[3]);
                }
            }
        }
        for (int b = 0; b < used; b++) for (int j = 0; j < d; j++) out[j] += (i64)((uint64_t)(i64)P->a[b][j] << b);
    }
}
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

/* Tables in the small format carry a pointer to it in `small`; the others are exact. Tables fed together may be mixed. */
static void feed(const Mat *const *m, i64 *const *y, int n, const int16_t *q, int e) {
    const Mat *a[8]; const Small *b[8]; i64 *ya[8], *yb[8]; int na = 0, nb = 0;
    for (int i = 0; i < n; i++) if (m[i]->small) { b[nb] = m[i]->small; yb[nb++] = y[i]; } else { a[na] = m[i]; ya[na++] = y[i]; }
    if (na) run(a, ya, na, q, e);
    if (nb) run_small(b, yb, nb, q, e);
}
/* ---- the model ---- */
typedef struct { const i64 *sig; const int32_t *down; int32_t top, n; } NormW;    /* weight = sig x 2^(top-down-134) */
/* A table with M = 0 or a norm with n = 0 means the model has none there. kind: which turning speeds. window: 0 = sees everything. */
typedef struct { Mat q, k, v, o, gate, up, down; NormW n1, n2, qn, kn, vn, after1, after2; int32_t kv, dim, kind, window, shrink, shrinkdown; } Layer;   /* shrink = whole-layer scale: shrink x 2^-shrinkdown */
typedef struct {
    const Layer *layer; Mat embed, head; NormW last;
    int32_t layers, heads, hidden, inner, vocab, maxlen, threads, gelu; int32_t theta[2], span[2], turning[2]; int32_t rootscale, cap, wordscale, spare; i64 eps;   /* eps at scale 2^64 */
    /* below: filled by egypt_start */
    int32_t pos, spare2; i64 *curve, *angle; uint64_t *step; int16_t *kc, *vc, *ke, *ve; i64 scale[2], word, cap2; i64 *work;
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
    if ((m->hidden | m->inner) & 127 || m->heads > 256 || m->inner > 65536) return 1;
    m->pos = 0; egypt5t_begin(); size_t rows = 0, cells = 0;
    const Layer *l = m->layer;
    for (volatile int left = m->layers; left > 0; left--, l++) {      /* volatile: keeps the compiler from turning the steps into a multiply */
        int g = l->kv; while (g < m->heads) g += g;
        if (g != m->heads || l->dim & 31 || l->dim > 512 || l->dim != m->span[l->kind]) return 2;
        size_t r = (size_t)eg_mul(l->kv, m->maxlen); rows += r; cells += (size_t)eg_mul((i64)r, l->dim);
    }
    m->curve = malloc(2050 * 8); m->angle = calloc(512, 8); m->step = calloc(512, 8);
    /* SiLU: x times 1/(1+2^(-x log2 e)) at every 1/64 from -16 to 16.  GELU: the same with x -> GELU_1 x + GELU_3 x^3, every 1/128 from -8 to 8 */
    for (int i = 0; i <= 2048; i++) {
        int n = i - 1024; i128 at = m->gelu ? (eg_wide(GELU_1, n) >> 7) + (eg_wide(eg_wide(eg_wide(GELU_3, n) >> 7, n) >> 7, n) >> 7) : eg_wide(LOG2_E, n) >> 6;
        i64 p = two_to_minus((u128)(at < 0 ? -at : at), KT, 60);                 /* 2^-|x| */
        i64 den = ONE60 + p, top = at < 0 ? p : ONE60;                            /* x<0: p/(1+p), x>=0: 1/(1+p) */
        u128 num = (u128)top << 30; m->curve[i] = (i64)eg_div((uint64_t)(num >> 64), (uint64_t)num, (uint64_t)den);
    }
    m->curve[2049] = m->curve[2048];
    for (int k = 0; k < 2; k++) if (m->span[k]) {
        /* turning speed of each pair: theta^(-i/h) / 2pi turns per word; pairs past turning[k] stand still */
        int h = m->span[k] >> 1; uint64_t lg = (uint64_t)eg_log2((uint32_t)m->theta[k]); u128 fine = (u128)lg << 4, st = div128(fine << 8, (uint64_t)h), a = 0;
        for (int i = 0; i < m->turning[k]; i++, a += st) m->step[(k << 8) + i] = (uint64_t)two_to_minus((a >> 8) + (u128)LOG2_2PI, KT, 60) << 4;
        /* score scale: log2(e), over root(dim) where the model asks for it, at scale 2^24 */
        u128 half = m->rootscale ? (u128)eg_log2((uint32_t)m->span[k]) << 3 : 0;
        m->scale[k] = half > LOG2_LOG2_E ? two_to_minus(half - (u128)LOG2_LOG2_E, KT, 24) : shr(LOG2_E, 36);
    }
    m->word = m->wordscale ? (i64)root((u128)(uint32_t)m->hidden << 40) : (i64)1 << 20;                     /* words are enlarged by root(hidden), scale 2^20 */
    if (m->cap) m->cap2 = (i64)(eg_div(0, (uint64_t)LOG2_E, (uint64_t)m->cap) >> 17);                       /* 2 log2(e) / cap at scale 2^42 */
    m->kc = malloc(cells << 1); m->vc = malloc(cells << 1); m->ke = malloc(rows << 1); m->ve = malloc(rows << 1);
    size_t big = (size_t)(m->inner > m->hidden ? m->inner : m->hidden) + 8192;
    m->work = _mm_malloc(big << 7, 32); return !(m->kc && m->vc && m->ke && m->ve && m->work);
}
EXPORT void egypt_reset(Model *m) { m->pos = 0; memset(m->angle, 0, 512 * 8); }
/* Take the last word back, so it can be asked again. */
EXPORT void egypt_back(Model *m) { if (m->pos > 0) { m->pos--; for (int i = 0; i < 512; i++) m->angle[i] = (i64)((uint64_t)m->angle[i] - m->step[i]); } }
EXPORT void egypt_stop(Model *m) { free(m->curve); free(m->angle); free(m->step); free(m->kc); free(m->vc); free(m->ke); free(m->ve); _mm_free(m->work); }

static int rope(i64 *v, const i64 *c, const i64 *s, int h, i64 *t) {              /* returns halvings done */
    int k = fit(v, v, h << 1, ((i64)1 << 19) - 1);
    eg_vmul(v, c, t, h, 10); eg_vmul(v + h, s, t + h, h, 10); eg_vmul(v + h, c, t + 2 * h, h, 10); eg_vmul(v, s, t + 3 * h, h, 10);
    for (int i = 0; i < h; i++) { v[i] = t[i] - t[h + i]; v[h + i] = t[2 * h + i] + t[3 * h + i]; }
    return k;
}
static void attend(i64 scale, int d, const int16_t *q, int qe, const int16_t *kc, const int16_t *vc, const int16_t *ke, const int16_t *ve, int T, i64 *out) {
    int top = -30000; i64 best = INT64_MIN, total = 0; i64 *s = calloc((size_t)T, 8); Places *P = _mm_malloc(sizeof *P, 32); Query *Q = _mm_malloc(sizeof *Q, 32); ask(q, d, Q);
    const int16_t *k = kc;
    for (int t = 0; t < T; t++, k += d) { s[t] = shr(eg_mul(answer(k, Q, d), scale), 24 - F - qe - ke[t]); if (s[t] > best) best = s[t]; if (ve[t] > top) top = ve[t]; }
    for (int t = 0; t < T; t++) { s[t] = two_to_minus((u128)(uint64_t)(best - s[t]) << (60 - F), 32, 30); total += s[t]; }
    i64 rec = (i64)eg_div(0, (uint64_t)1 << 60, (uint64_t)total);
    for (int t = 0; t < T; t++) s[t] = s[t] ? shr(eg_mul(rec, s[t]), 30 + top - ve[t]) : 0;
    addmul_all(P, out, vc, s, T, d); tofix(out, d, top - 30); free(s); _mm_free(P); _mm_free(Q);
}
typedef struct { const Model *m; const Layer *l; i64 *tq; const i64 *cs, *sn; const int16_t *kc, *vc, *ke, *ve; int from, T, copies; } Heads;
static void do_head(void *a, int i) {
    const Heads *w = a; const Model *m = w->m; int d = w->l->dim, h = d >> 1, g = i >> w->copies;
    i64 u[512], v[1024]; int16_t qs[512]; i64 *pq = w->tq + eg_mul(d, i); size_t row = (size_t)eg_mul(m->maxlen, g) + w->from, at = (size_t)eg_mul((i64)row, d);
    int f = norm(pq, u, &w->l->qn, m->eps, v); f += rope(u, w->cs, w->sn, h, v) - 18; f += fit15(u, qs, d);
    attend(m->scale[w->l->kind], d, qs, f, w->kc + at, w->vc + at, w->ke + row, w->ve + row, w->T, pq);
}
typedef struct { const Model *m; i64 *v; } Cap;
static void do_cap(void *a, int j) {                             /* cap x tanh(score / cap), 4096 scores a job */
    const Cap *c = a; const Model *m = c->m;
    for (int i = j << 12; i < m->vocab && i < (j + 1) << 12; i++) {
        i64 s = c->v[i], p = two_to_minus((u128)(eg_wide(s < 0 ? -(i128)s : s, m->cap2) >> 14), KT, 60); u128 num = (u128)(ONE60 - p) << F;      /* 2^-2|z| */
        i64 t = eg_mul((i64)eg_div((uint64_t)(num >> 64), (uint64_t)num, (uint64_t)(ONE60 + p)), m->cap); c->v[i] = s < 0 ? -t : t;
    }
}
static void add_in(const Model *m, i64 *x, i64 *a, const NormW *after, i64 *t, i64 *t2) {      /* x += a, or x += norm(a) */
    int H = m->hidden;
    if (after->n) { int e = norm(a, t, after, m->eps, t2); tofix(t, H, e); a = t; }
    for (int i = 0; i < H; i++) x[i] += a[i];
}
/* a -> a x curve(a) x b, by all threads together, 1024 numbers a job. Three rounds, because the largest number decides how far to halve. */
typedef struct { const Model *m; i64 *a, *b, *c, *tk, *tv, *tq; int zoom, round, sa, sb, sk; uint64_t any[4][64], top[4][64]; } Curve;
static void look(const i64 *v, int n, uint64_t *any, uint64_t *top) { uint64_t m = 0, t = 0; for (int i = 0; i < n; i++) { uint64_t a = (uint64_t)(v[i] < 0 ? -v[i] : v[i]); m |= a; if (a > t) t = a; } *any = m; *top = t; }
static int fit_by(const Curve *w, int k, int jobs, i64 limit) {              /* the same choice as fit() */
    uint64_t m = 0, t = 0; for (int j = 0; j < jobs; j++) { m |= w->any[k][j]; if (w->top[k][j] > t) t = w->top[k][j]; }
    int s = bitlen(m) - bitlen((uint64_t)limit); if (s < 0) s = 0; if (shr((i64)t, s) > limit) s++; return s;
}
static void do_curve(void *arg, int j) {
    Curve *w = arg; const Model *m = w->m; int o = j << 10, n = m->inner - o, zoom = w->zoom; if (n > 1024) n = 1024; i64 *a = w->a + o, *b = w->b + o, *c = w->c + o, *tk = w->tk + o, *tv = w->tv + o, *tq = w->tq + o;
    if (w->round == 0) {
        for (int i = 0; i < n; i++) {                                            /* table, then a straight line */
            i64 g = a[i] + ((i64)16 >> zoom << F); if (g < 0) g = 0; if (g > (i64)32 >> zoom << F) g = (i64)32 >> zoom << F;
            int at = (int)(g >> (F - 6 - zoom)); tk[i] = m->curve[at + 1] - m->curve[at]; tv[i] = (g >> (F - 22 - zoom)) & 65535; tq[i] = m->curve[at];
        }
        eg_vmul(tk, tv, c, n, 9); for (int i = 0; i < n; i++) c[i] = shr(tq[i] + shr(c[i], 16), 8);     /* scale 2^-22 */
        look(a, n, &w->any[0][j], &w->top[0][j]); look(b, n, &w->any[1][j], &w->top[1][j]);
    } else if (w->round == 1) {
        for (int i = 0; i < n; i++) { a[i] = shr(a[i], w->sa); b[i] = shr(b[i], w->sb); }
        eg_vmul(a, c, tk, n, 12); look(tk, n, &w->any[2][j], &w->top[2][j]);
    } else { for (int i = 0; i < n; i++) tk[i] = shr(tk[i], w->sk); eg_vmul(tk, b, a, n, 10); }
}
static int curve(Curve *w, int N) {
    int jobs = (N + 1023) >> 10; w->round = 0; share(do_curve, w, jobs);
    w->sa = fit_by(w, 0, jobs, ((i64)1 << 23) - 1); w->sb = fit_by(w, 1, jobs, ((i64)1 << 19) - 1); w->round = 1; share(do_curve, w, jobs);
    w->sk = fit_by(w, 2, jobs, ((i64)1 << 23) - 1); w->round = 2; share(do_curve, w, jobs);
    return w->sa - F - 22 + w->sk + w->sb - F;
}
/* One word through the model. logits: vocab numbers at scale 2^-32, or NULL to skip them. */
/* The whole model on the graphics card (egypt_card_model.h), when it fits there: same whole numbers, no waiting for each other. */
typedef int (*WholeStart)(const Model *, int *); typedef int (*WholeStep)(const Model *, const i64 *, const i64 *, const i64 *, i64 *, int, int16_t *, int *);
static struct { const Model *m; WholeStep step; } whole;
EXPORT int egypt_whole(const Model *m, void *start, void *step) {            /* 0 = from now on the card does it all */
    WholeStart go; int head = 0; whole.m = NULL; if (!m) return 0;
    memcpy(&go, &start, sizeof go); memcpy(m->work, L2, sizeof L2); int bad = go(m, &head); if (bad) return bad;
    memcpy(&whole.step, &step, sizeof step); whole.m = m; return 0;
}
static int all_there(const Model *m) { return whole.m == m && (m->head.small ? m->head.small->card != NULL : m->head.card && m->head.there == m->head.S); }      /* the output table too */
typedef struct { Model *m; int word; i64 *logits; int best, failed, left, e; } Step;       /* best: -1 = only the likeliest word is wanted; left: the card is done, the output table is still to do (its inputs: e) */
static int16_t *inputs(const Model *m) { size_t big = (size_t)(m->inner > m->hidden ? m->inner : m->hidden) + 8192; return (int16_t *)(m->work + (big << 2) + big + big + big); }
static void lead_tail(void *arg) {
    Step *o = arg; Model *m = o->m; int16_t *s = inputs(m);
    if (o->left) { memset(s + m->hidden, 0, 256); feed((const Mat *[]){&m->head}, &o->logits, 1, s, o->e); }
    if (m->cap) { Cap cp = {m, o->logits}; share(do_cap, &cp, (m->vocab + 4095) >> 12); }
}
static void lead_step(void *arg) {
    Model *m = ((Step *)arg)->m; int word = ((Step *)arg)->word; i64 *logits = ((Step *)arg)->logits;
    int H = m->hidden, N = m->inner, zoom = m->gelu ? 1 : 0;
    size_t big = (size_t)(N > H ? N : H) + 8192;
    i64 *x = m->work, *a = x + big, *b = a + big, *c = b + big, *tq = c + big, *tk = tq + big, *tv = tk + big; int16_t *s = (int16_t *)(tv + big);
    i64 cs[512], sn[512];
    if (m->embed.small) { small_word(m->embed.small, word, a); int sh = 24 - m->embed.small->low - F; for (int i = 0; i < H; i++) x[i] = shr(eg_mul(m->word, a[i]), sh); }
    else {
        uint16_t *raw = (uint16_t *)a; egypt5t_word(&m->embed, word, raw);                                    /* look the word up */
        for (int i = 0; i < H; i++) { int e = (raw[i] >> 7) & 255, v = raw[i] & 127; if (e) v |= 128; else e = 1; i64 t = eg_mul(m->word, v); x[i] = shr(raw[i] >> 15 ? -t : t, 154 - e - F); }
    }
    for (int k = 0; k < 2; k++) for (int i = k << 8; i < (k << 8) + (m->span[k] >> 1); i++) { eg_turn((uint64_t)m->angle[i], cs + i, sn + i); cs[i] = shr(cs[i], 42); sn[i] = shr(sn[i], 42); m->angle[i] = (i64)((uint64_t)m->angle[i] + m->step[i]); }
    if (whole.m == m) {
        Step *o = arg; int r = whole.step(m, x, cs, sn, logits, logits || o->best, s, &o->e);
        if (r == -3) { o->failed = 1; return; }
        o->left = r == -2; if (o->best) o->best = r;
        m->pos++; return;
    }
    int16_t *kc = m->kc, *vc = m->vc, *ke = m->ke, *ve = m->ve;
    const Layer *l = m->layer;
    for (int li = 0; li < m->layers; li++, l++) {
        int d = l->dim, h = d >> 1, r = l->kind << 8, own = l->v.M != 0, copies = 0; while ((l->kv << copies) < m->heads) copies++;
        size_t span = (size_t)eg_mul(m->maxlen, d), here = (size_t)eg_mul(m->pos, d);
        int e = norm(x, a, &l->n1, m->eps, b); e += fit15(a, s, H); memset(s + H, 0, 256);
        feed((const Mat *[]){&l->q, &l->k, &l->v}, (i64 *[]){tq, tk, tv}, own ? 3 : 2, s, e);
        int16_t *k0 = kc, *v0 = vc, *ke0 = ke, *ve0 = ve; i64 *pk = tk, *pv = own ? tv : tk;
        for (int i = 0; i < l->kv; i++, kc += span, vc += span, ke += m->maxlen, ve += m->maxlen, pk += d, pv += d) {
            int f = norm(pk, a, &l->kn, m->eps, b); f += rope(a, cs + r, sn + r, h, b) - 18; ke[m->pos] = (int16_t)(f + fit15(a, kc + here, d)); row_to_bytes(kc + here, d);
            if (l->vn.n) { f = norm(pv, a, &l->vn, m->eps, b); ve[m->pos] = (int16_t)(f + fit15(a, vc + here, d)); }
            else ve[m->pos] = (int16_t)(fit15(pv, vc + here, d) - F);
        }
        int T = m->pos + 1, from = l->window && T > l->window ? T - l->window : 0;
        Heads hw = {m, l, tq, cs + r, sn + r, k0, v0, ke0, ve0, from, T - from, copies}; share(do_head, &hw, m->heads);
        int hd = (int)eg_mul(d, m->heads);
        memset(s, 0, (size_t)l->o.K << 1); e = fit15(tq, s, hd) - F; feed((const Mat *[]){&l->o}, &a, 1, s, e);
        add_in(m, x, a, &l->after1, b, c);

        e = norm(x, a, &l->n2, m->eps, b); e += fit15(a, s, H); memset(s + H, 0, 256);
        feed((const Mat *[]){&l->gate, &l->up}, (i64 *[]){a, b}, 2, s, e);
        Curve cv = {.m = m, .a = a, .b = b, .c = c, .tk = tk, .tv = tv, .tq = tq, .zoom = zoom}; e = curve(&cv, N);
        e += fit15(a, s, N); memset(s + N, 0, 256); feed((const Mat *[]){&l->down}, &a, 1, s, e);
        add_in(m, x, a, &l->after2, b, c);
        if (l->shrink) { __m256i by = _mm256_set1_epi64x(l->shrink); for (int i = 0; i < H; i += 4) _mm256_storeu_si256((__m256i *)(x + i), mul4(_mm256_loadu_si256((const __m256i *)(x + i)), by, 5)); for (int i = 0; i < H; i++) x[i] = shr(x[i], l->shrinkdown); }
    }
    if (logits) {
        int e = norm(x, a, &m->last, m->eps, b); e += fit15(a, s, H); memset(s + H, 0, 256); feed((const Mat *[]){&m->head}, &logits, 1, s, e);
        if (m->cap) { Cap cp = {m, logits}; share(do_cap, &cp, (m->vocab + 4095) >> 12); }
    }
    m->pos++;
}
EXPORT int egypt_step(Model *m, int word, i64 *logits) {
    if (m->pos >= m->maxlen || word < 0 || word >= m->vocab) return 1;
    Step s = {m, word, logits, 0, 0, 0, 0}; if (whole.m != m) { together(m->threads, lead_step, &s); return 0; }
    together(1, lead_step, &s);                                  /* the other threads sleep while the card works */
    if (!s.failed && logits && (s.left || m->cap)) together(m->threads, lead_tail, &s);
    return s.failed ? 2 : 0;
}
/* One word in, the likeliest next word out (or -1). Saves carrying a quarter million scores off the card. scores: room for vocab numbers. */
EXPORT int egypt_next(Model *m, int word, i64 *scores) {
    if (!all_there(m)) { if (egypt_step(m, word, scores)) return -1; int r = 0; for (int i = 1; i < m->vocab; i++) if (scores[i] > scores[r]) r = i; return r; }
    if (m->pos >= m->maxlen || word < 0 || word >= m->vocab) return -1;
    Step s = {m, word, NULL, -1, 0, 0, 0}; together(1, lead_step, &s); return s.failed ? -1 : s.best;
}
