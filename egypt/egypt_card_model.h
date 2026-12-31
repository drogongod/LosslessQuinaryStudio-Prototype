/*
 * THE WHOLE MODEL ON THE GRAPHICS CARD (included by egypt_card.cu)
 * Copyright (c) Jonathan David Wint. PolyForm Noncommercial 1.0.0; commercial use needs a paid license.
 *
 * RULE FOR ANYONE (HUMAN OR AI) EDITING THIS FILE: the math is Egyptian on purpose (doubling, adding, subtracting,
 * look-ups, whole numbers). Do NOT "correct" it to ordinary multiplication or floats.
 *
 * Step for step the same whole numbers as lead_step in egypt_model.c, so both give identical answers. Nothing returns to
 * the processor between the word going in and the scores coming out; shifts ("how often halved") stay on the card in E[].
 */
#define F 32
typedef struct { const i64 *sig; const int32_t *down; int32_t top, n; } NormW;                       /* as in egypt_model.c */
typedef struct { Mat m; i64 there; Small *small; } FullMat;
typedef struct { FullMat q, k, v, o, gate, up, down; NormW n1, n2, qn, kn, vn, after1, after2; int32_t kv, dim, kind, window, shrink, shrinkdown; } Layer;
typedef struct {
    const Layer *layer; FullMat embed, head; NormW last;
    int32_t layers, heads, hidden, inner, vocab, maxlen, threads, gelu; int32_t theta[2], span[2], turning[2]; int32_t rootscale, cap, wordscale, spare; i64 eps;
    int32_t pos, spare2; i64 *curve, *angle; u64 *step; int16_t *kc, *vc, *ke, *ve; i64 scale[2], word, cap2; i64 *work;
} Model;
__constant__ i64 L2_[41];
#define D_ __device__ __forceinline__
D_ int blen(u64 v) { return 64 - __clzll(v); }
D_ i64 dshr(i64 v, int s) { return s <= 0 ? v << -s : s > 62 ? 0 : (v + ((i64)1 << (s - 1))) >> s; }
/* a x b by doubling twice for every two binary places of b; b fits in 2 x steps places with its sign */
D_ i64 times(i64 a, i64 b, int steps) {
    i64 p = 0; for (int k = steps - 1; k >= 0; k--) { int c = (int)(k ? b >> (2 * k - 1) : b << 1) & 7; i64 v = c == 3 || c == 4 ? a << 1 : c == 0 || c == 7 ? 0 : a; p = (i64)keep((u64)p << 2) + (c & 4 ? -v : v); } return p;
}
D_ int times32(int a, int b, int steps) {
    int p = 0; for (int k = steps - 1; k >= 0; k--) { int c = (k ? b >> (2 * k - 1) : b << 1) & 7; int v = c == 3 || c == 4 ? a << 1 : c == 0 || c == 7 ? 0 : a; p = keep(p << 2) + (c & 4 ? -v : v); } return p;
}
D_ i64 by_bits(i64 a, i64 b) { u64 m = b < 0 ? 0 - (u64)b : (u64)b, s = 0; while (m) { s += (u64)a << (__ffsll((long long)m) - 1); m &= m - 1; } return b < 0 ? (i64)(0 - s) : (i64)s; }
typedef struct { u64 lo, hi; } W2;                              /* 128-bit numbers in two halves */
D_ W2 w_shl(W2 v, int s) { W2 r; if (s <= 0) return v; if (s >= 128) { r.lo = r.hi = 0; } else if (s >= 64) { r.hi = v.lo << (s - 64); r.lo = 0; } else { r.hi = v.hi << s | v.lo >> (64 - s); r.lo = v.lo << s; } return r; }
D_ W2 w_add(W2 a, W2 b) { W2 r; r.lo = a.lo + b.lo; r.hi = a.hi + b.hi + (r.lo < a.lo); return r; }
D_ W2 w_sub(W2 a, W2 b) { W2 r; r.lo = a.lo - b.lo; r.hi = a.hi - b.hi - (a.lo < b.lo); return r; }
D_ bool w_less(W2 a, W2 b) { return a.hi < b.hi || (a.hi == b.hi && a.lo < b.lo); }
D_ W2 w_half(W2 v) { W2 r = {v.lo >> 1 | v.hi << 63, v.hi >> 1}; return r; }
D_ i64 w_shr_round(W2 v, int s) {                               /* as shr128 */
    if (s <= 0) return (i64)w_shl(v, -s).lo; if (s > 126) return 0;
    W2 one = {1, 0}; v = w_add(v, w_shl(one, s - 1)); return s >= 64 ? (i64)v.hi >> (s - 64) : (i64)(v.lo >> s | v.hi << (64 - s));
}
D_ i64 minus_power(u64 ip, i64 f, int steps, int out) {          /* 2^-(ip + f / 2^60), as two_to_minus */
    const i64 one = (i64)1 << 60; i64 y = one; if (f) { f = one - f; ip++; } if (ip > (u64)out + 1) return 0;
    for (int k = 1; k < steps; k++) if (f >= L2_[k]) { f -= L2_[k]; y += y >> k; }
    return dshr(y, 60 - out + (int)ip);
}
/* ---- numbers all threads of a team find together. Local = one block of 512; Wide = eight such blocks, for long vectors ---- */
typedef struct { unsigned long long any, top, sum; long long most; i64 one[2], spare[2]; } Pool;      /* 64 bytes: a power of 2, so finding one is a shift */
D_ void wipe(Pool *p) { p->any = p->top = p->sum = 0; p->most = LLONG_MIN; }
struct Local { Pool *p; int i; enum { step = 512 }; D_ void sync() { __syncthreads(); } D_ volatile Pool *fresh() { __syncthreads(); if (!i) wipe(p); __syncthreads(); return p; } };
struct Wide {                                                    /* its pools lie clean in the card's memory and are left clean */
    Pool *p; int i, used; unsigned due; enum { step = 4096 };
    D_ Wide(Pool *q) : p(q), i(threadIdx.x + (blockIdx.x << 9)), used(0), due(threadIdx.x ? 0 : *(volatile unsigned *)&q[15].any & ~7u) {}      /* the counter runs on from kernel to kernel; nobody can be a whole round ahead */
    /* wait until all eight blocks are here: each raises the last pool's counter by one. (NVIDIA's own version multiplies the grid's sides.) */
    D_ void sync() { due += 8; __threadfence(); __syncthreads(); if (!threadIdx.x) { unsigned *c = (unsigned *)&p[15].any; atomicAdd(c, 1u); while ((int)(*(volatile unsigned *)c - due) < 0); } __syncthreads(); __threadfence(); } D_ volatile Pool *fresh() { return p + used++; } D_ void leave() { sync(); if (!i) for (int k = 0; k < used; k++) wipe(p + k); }
};
D_ u64 warp_or(u64 v) { for (int s = 16; s; s >>= 1) v |= __shfl_xor_sync(~0u, (unsigned long long)v, s); return v; }
D_ u64 warp_max(u64 v) { for (int s = 16; s; s >>= 1) { u64 w = __shfl_xor_sync(~0u, (unsigned long long)v, s); if (w > v) v = w; } return v; }
D_ u64 warp_sum(u64 v) { for (int s = 16; s; s >>= 1) v += __shfl_xor_sync(~0u, (unsigned long long)v, s); return v; }
#define FIRST ((threadIdx.x & 31) == 0)
#define ALL(k, n) for (int k = t.i; k < (n); k += TM::step)
D_ u64 size_of(i64 v) { return v < 0 ? 0 - (u64)v : (u64)v; }
template <class TM> D_ int d_fit(TM &t, const i64 *v, int n, i64 limit) {        /* how often to halve so that all fit, as fit() */
    volatile Pool *p = t.fresh(); u64 any = 0, top = 0; ALL(i, n) { u64 a = size_of(v[i]); any |= a; if (a > top) top = a; }
    any = warp_or(any); top = warp_max(top); if (FIRST) { atomicOr((unsigned long long *)&p->any, any); atomicMax((unsigned long long *)&p->top, top); } t.sync();
    int s = blen(p->any) - blen((u64)limit); if (s < 0) s = 0; if (dshr((i64)p->top, s) > limit) s++; return s;
}
template <class TM> D_ int d_fit15(TM &t, const i64 *v, int16_t *o, int n) {
    volatile Pool *p = t.fresh(); u64 top = 0; ALL(i, n) { u64 a = size_of(v[i]); if (a > top) top = a; }
    top = warp_max(top); if (FIRST) atomicMax((unsigned long long *)&p->top, top); t.sync();
    int s = blen(p->top) - 14; if (s < 0) s = 0; if (dshr((i64)p->top, s) > 16255) s++;
    ALL(i, n) o[i] = (int16_t)dshr(v[i], s);
    return s;
}
/* x -> x / root-mean-square(x) x weight, as norm() */
template <class TM> D_ int d_norm(TM &t, const i64 *x, i64 *o, const NormW &w, i64 eps) {
    int n = w.n, sh = d_fit(t, x, n, ((i64)1 << 23) - 1); t.sync(); volatile Pool *p = t.fresh();
    u64 sum = 0; ALL(i, n) { i64 y = dshr(x[i], sh); sum += (u64)times(y, y, 12); }
    sum = warp_sum(sum); if (FIRST) atomicAdd((unsigned long long *)&p->sum, sum); t.sync();
    if (!t.i) {
        u64 S = p->sum; int j = (126 - (S ? blen(S) : 60)) & ~1, es = 2 * sh - j; W2 a = {S, 0}, q = {0, 0}; a = w_shl(a, j); u32 rr = 0, nn = (u32)n;
        for (int i = 63; i >= 0; i--) { rr = rr << 1 | (u32)(a.hi >> i & 1); q.hi <<= 1; if (rr >= nn) { rr -= nn; q.hi |= 1; } }
        for (int i = 63; i >= 0; i--) { rr = rr << 1 | (u32)(a.lo >> i & 1); q.lo <<= 1; if (rr >= nn) { rr -= nn; q.lo |= 1; } }
        W2 e = {(u64)eps, 0}; if (es >= 0) e.lo = es > 63 ? 0 : (u64)eps >> es; else e = w_shl(e, -es);
        W2 v = w_add(q, e), y = {0, 0}, b = {1, 0}; b = w_shl(b, (v.hi ? 63 + blen(v.hi) : v.lo ? blen(v.lo) - 1 : 0) & ~1);
        for (; b.lo | b.hi; b = w_half(w_half(b))) { W2 c = w_add(y, b); y = w_half(y); if (!w_less(v, c)) { v = w_sub(v, c); y = w_add(y, b); } }
        u64 d = y.lo, k = 0; int L = blen(d);
        if (L >= 2) { u64 r = (u64)1 << (L - 2); for (int i = 24; i >= 0; i--) { r <<= 1; k <<= 1; if (r >= d) { r -= d; k |= 1; } } } else k = (u64)1 << (L + 23);     /* one long division for the whole vector */
        p->one[0] = (i64)k; p->one[1] = (j >> 1) - L - 23 + w.top - 134;
    }
    t.sync(); i64 rec = p->one[0]; int back = (int)p->one[1];
    ALL(i, n) o[i] = dshr(times(times(dshr(x[i], sh), rec, 13), w.sig[i], 5), w.down[i]);
    t.sync(); return back;
}
/* Totals of a weight table. Small format: still raw, and taking one leaves a zero behind for the next table. */
typedef struct { i64 *o; int low; } In;
#define PLAIN INT_MIN
D_ i64 take(const In &a, int r, int e) { i64 v = a.o[r]; if (a.low == PLAIN) return v; a.o[r] = 0; return dshr(v, -(a.low + 28 + e)); }
/* ---- between the weight tables ---- */
/* x += norm(a) (or a), the layer's own scale, then the next norm of x to 15-bit inputs */
__global__ void between(const In a, i64 *y, const NormW after, i64 *x, int H, int by, int down, const NormW next, i64 eps, i64 *o, int16_t *s, int *E, Pool *pools) {
    typedef Wide TM; TM t(pools);
    if (a.o) {
        int e = *E;
        if (after.n) { ALL(i, H) y[i] = take(a, i, e); t.sync(); e = d_norm(t, y, o, after, eps); ALL(i, H) x[i] += dshr(o[i], -(e + F)); }
        else ALL(i, H) x[i] += take(a, i, e);
        if (by) ALL(i, H) x[i] = dshr(times(x[i], by, 5), down);
        t.sync();
    }
    int e = d_norm(t, x, o, next, eps); e += d_fit15(t, o, s, H); ALL(i, 128) s[H + i] = 0; if (!t.i) *E = e; t.leave();
}
/* a x curve(a) x b, as curve() */
__global__ void curve_(const In ga, const In up, i64 *a, i64 *b, i64 *c, i64 *y, const i64 *table, int N, int zoom, int16_t *s, int *E, Pool *pools) {
    typedef Wide TM; TM t(pools); int in = *E;
    ALL(i, N) {
        i64 v = take(ga, i, in); a[i] = v; b[i] = take(up, i, in);
        i64 g = v + ((i64)16 >> zoom << F); if (g < 0) g = 0; if (g > (i64)32 >> zoom << F) g = (i64)32 >> zoom << F;
        int at = (int)(g >> (F - 6 - zoom)); i64 k = table[at]; c[i] = dshr(k + dshr(times(table[at + 1] - k, (g >> (F - 22 - zoom)) & 65535, 9), 16), 8);
    }
    t.sync(); int sa = d_fit(t, a, N, ((i64)1 << 23) - 1), sb = d_fit(t, b, N, ((i64)1 << 19) - 1);
    ALL(i, N) y[i] = times(dshr(a[i], sa), c[i], 12);
    t.sync(); int sk = d_fit(t, y, N, ((i64)1 << 23) - 1);
    ALL(i, N) a[i] = times(dshr(y[i], sk), dshr(b[i], sb), 10);
    t.sync(); int e = sa - F - 22 + sk + sb - F + d_fit15(t, a, s, N); ALL(i, 128) s[N + i] = 0; if (!t.i) *E = e; t.leave();
}
/* ---- attention: 512 threads a head ---- */
typedef struct { NormW qn, kn, vn; int16_t *K, *V, *ke, *ve; const i64 *cs, *sn; int kv, dim, slots, heads, copies, lg; i64 scale, eps; } Att;     /* slots = room for earlier words, lg = dim as a power of 2 rounded up; K lies in stretches of 32 words so that a team reads side by side */
D_ size_t some(size_t n, int k) { size_t s = 0; for (; k; k >>= 1, n += n) if (k & 1) s += n; return s; }                                   /* k times n, by doubling */
D_ int d_rope(Local &t, i64 *v, const i64 *c, const i64 *s, int h) {
    int k = d_fit(t, v, h << 1, ((i64)1 << 19) - 1), i = threadIdx.x; __syncthreads();
    if (i < h) { i64 a = dshr(v[i], k), b = dshr(v[h + i], k); v[i] = times(a, c[i], 10) - times(b, s[i], 10); v[h + i] = times(b, c[i], 10) + times(a, s[i], 10); }
    __syncthreads(); return k;
}
__global__ void remember(const In tk, const In tv, int own, const Att A, int slot, const int *E) {   /* one block per key head */
    __shared__ Pool pool; __shared__ i64 r[512], u[512]; __shared__ int16_t o[512]; Local t = {&pool, (int)threadIdx.x}; int d = A.dim, g = blockIdx.x, i = threadIdx.x, from = (int)some(d, g), e = *E;
    size_t at = some(A.slots, g), row = some(some(d, A.slots), g);
    if (i < d) r[i] = take(tk, from + i, e); __syncthreads();
    int f = d_norm(t, r, u, A.kn, A.eps); f += d_rope(t, u, A.cs, A.sn, d >> 1) - 18; f += d_fit15(t, u, o, d); __syncthreads();
    if (i < d) A.K[row + some((size_t)d << 5, slot >> 5) + (i << 5) + (slot & 31)] = o[i]; if (!i) A.ke[at + slot] = (int16_t)f;
    if (own && i < d) r[i] = take(tv, from + i, e); __syncthreads();
    if (A.vn.n) { f = d_norm(t, r, u, A.vn, A.eps); f += d_fit15(t, u, o, d); } else f = d_fit15(t, r, o, d) - F; __syncthreads();
    if (i < d) A.V[row + some(d, slot) + i] = o[i]; if (!i) A.ve[at + slot] = (int16_t)f;
}
/* Scores of one head against all earlier words -> shares of 2^30 in m[], and the largest exponent among the values.
   0 to 15 times each number of the question is prepared once by adding; every earlier number is then four look-ups. */
__global__ void match(const In tq, const Att A, int T, i64 *m, int *tops, const int *E) {
    __shared__ Pool pool; __shared__ i64 u[512], acc[256]; __shared__ int16_t qs[512]; __shared__ int tab[512][16]; Local t = {&pool, (int)threadIdx.x}; int d = A.dim, head = blockIdx.x, g = head >> A.copies, i = threadIdx.x;
    size_t at = some(A.slots, g), row = some(some(d, A.slots), g); const int from = (int)some(d, head), e = *E; m += some(A.slots, head);
    if (i < d) u[i] = take(tq, from + i, e); if (i < 256) acc[i] = 0; __syncthreads();
    int f = d_norm(t, u, u, A.qn, A.eps); f += d_rope(t, u, A.cs, A.sn, d >> 1) - 18; f += d_fit15(t, u, qs, d); volatile Pool *p = t.fresh(); i64 fix = 0;
    if (i < d) { int q = qs[i], s = 0; for (int k = 0; k < 16; k++, s = keep(s + q)) tab[i][k] = s; fix = q; } fix = (i64)warp_sum((u64)fix); if (FIRST) atomicAdd((unsigned long long *)&p->sum, (unsigned long long)fix); __syncthreads(); fix = (i64)p->sum << 15; p = t.fresh();
    /* few words: several teams share one stretch, each taking part of the numbers */
    int tiles = (T + 31) >> 5, cut = tiles > 8 ? 0 : tiles > 4 ? 1 : tiles > 2 ? 2 : tiles > 1 ? 3 : 4, team = i >> 5, first = team >> cut, len = d >> cut, j0 = (int)some(len, team & ((1 << cut) - 1)), lane = i & 31, jump = 16 >> cut;
    const int16_t *K = A.K + row, *ke = A.ke + at, *ve = A.ve + at; long long most = LLONG_MIN; int top = -30000; const size_t tile = (size_t)d << 5;
    for (int k = first; k < tiles; k += jump) {
        const int16_t *r = K + some(tile, k) + ((size_t)j0 << 5) + lane; int w = (k << 5) + lane, a0 = 0, a1 = 0, a2 = 0, a3 = 0; const int *q = tab[j0];
        for (int j = 0; j < len; j++, r += 32, q += 16) { u32 v = (u32)(u16)*r ^ 0x8000u; a0 += q[v & 15]; a1 += q[(v >> 4) & 15]; a2 += q[(v >> 8) & 15]; a3 += q[v >> 12]; }
        i64 s = (i64)a0 + ((i64)a1 << 4) + ((i64)a2 << 8) + ((i64)a3 << 12);
        if (cut) atomicAdd((unsigned long long *)&acc[w], (unsigned long long)s); else if (w < T) m[w] = s;
    }
    __syncthreads();
    for (int w = i; w < T; w += 512) { i64 s = (cut ? acc[w] : m[w]) - fix; s = dshr(by_bits(s, A.scale), 24 - F - f - ke[w]); m[w] = s; if (s > most) most = s; if (ve[w] > top) top = ve[w]; }
    atomicMax((long long *)&p->most, most); atomicMax((unsigned long long *)&p->top, (unsigned long long)(top + 40000)); __syncthreads(); most = p->most; top = (int)p->top - 40000; u64 sum = 0;
    for (int w = i; w < T; w += 512) { u64 x = (u64)(most - m[w]); i64 s = minus_power(x >> 32, (i64)((x & 0xffffffffu) << 28), 32, 30); m[w] = s; sum += (u64)s; }
    atomicAdd((unsigned long long *)&p->sum, (unsigned long long)sum); __syncthreads();
    if (!i) { u64 D = p->sum, k = 0; int B = blen(D); if (B >= 2) { u64 r = (u64)1 << (B - 2); for (int b = 61 - B; b >= 0; b--) { r <<= 1; k <<= 1; if (r >= D) { r -= D; k |= 1; } } } else k = D ? (u64)1 << 60 : 0; p->one[0] = (i64)k; tops[head] = top; }
    __syncthreads(); i64 rec = p->one[0]; for (int w = i; w < T; w += 512) { i64 s = m[w]; m[w] = s ? dshr(by_bits(rec, s), 30 + top - ve[w]) : 0; }
}
/* the values, each as often as its share says, added up. blockIdx.x = head, blockIdx.y = part of the words */
__global__ void mix(const Att A, int T, int span, const i64 *m, i64 *out) {
    int d = A.dim, head = blockIdx.x, j = threadIdx.x; if (j >= d) return; m += some(A.slots, head); out += some(d, head);
    int t = (int)some(span, blockIdx.y), end = t + span; if (end > T) end = T; const int16_t *v = A.V + some(some(d, A.slots), head >> A.copies) + some(d, t) + j; i64 sum = 0;
    for (; t < end; t++, v += d) { i64 w = m[t]; if (w) sum += times(w, *v, 8); }
    if (sum) UP(out) + j, (unsigned long long)sum);
}
/* the heads side by side as 15-bit inputs; leaves tq empty for the next layer's sums */
__global__ void gather(i64 *tq, const int *tops, int heads, int d, int pad, int16_t *s, int *E) {
    __shared__ Pool pool; typedef Local TM; Local t = {&pool, (int)threadIdx.x}; int n = (int)some(d, heads), i = threadIdx.x, h = 0, end = d; volatile Pool *p = t.fresh(); u64 top = 0;
    for (int k = i; k < n; k += 512) { while (k >= end) { end += d; h++; } i64 v = dshr(tq[k], -(tops[h] - 30 + F)); tq[k] = v; u64 a = size_of(v); if (a > top) top = a; }
    top = warp_max(top); if (FIRST) atomicMax((unsigned long long *)&p->top, top); __syncthreads();
    int e = blen(p->top) - 14; if (e < 0) e = 0; if (dshr((i64)p->top, e) > 16255) e++;
    ALL(k, n) { s[k] = (int16_t)dshr(tq[k], e); tq[k] = 0; } for (int k = n + i; k < pad; k += 512) s[k] = 0; if (!i) *E = e - F;
}
/* ---- totals of a weight table -> scale 2^-32, leaving zeros behind ---- */
__global__ void round_small(const In a, i64 *y, int M, int all, const int *E) { int r = threadIdx.x + (blockIdx.x << 8); if (r < all) { i64 v = take(a, r, *E); if (r < M) y[r] = v; } }
__global__ void round_exact(const View v, u64 *A, i64 *B, u64 *far, const u32 *went, i64 *y, int M, int all, const int *E) {
    int r = threadIdx.x + (blockIdx.x << 8); if (r >= all) return; int s = r >> 5, low = v.low[s], up = v.base[s] - low, sh = 134 - low - *E - 32; i64 b = B[r];
    W2 t = {(u64)b << 32, (u64)(b >> 32)}, a = {A[r], 0}; A[r] = 0; B[r] = 0; t = w_shl(w_add(t, a), up);
    if (*went) { u64 *f = far + ((size_t)r << 2); W2 x = {f[0], 0}, z = {f[1], 0}; t = w_add(t, x); t = w_add(t, w_shl(z, 32)); x.lo = 0; x.hi = f[2]; t = w_add(t, x); z.lo = 0; z.hi = f[3] << 32; t = w_add(t, z); f[0] = f[1] = f[2] = f[3] = 0; }
    if (r < M) y[r] = w_shr_round(t, sh);
}
/* 15-bit inputs -> the 11-bit inputs of the small format, group by group as halve(), then their prepared sums as small_prepare */
template <int FIVE> __global__ void ready(const int16_t *x, int *T, u8 *ups) {
    __shared__ u32 any; __shared__ int16_t h[96]; const int wide = FIVE ? 64 : 96; int i = threadIdx.x, g = blockIdx.x; x += FIVE ? (u64)g << 6 : keep((u64)g << 6) + ((u64)g << 5); if (!i) any = 0; __syncthreads();
    int v = i < wide ? x[i] : 0; u32 a = (u32)warp_or((u64)(v < 0 ? -v : v)); if (FIRST) atomicOr(&any, a); __syncthreads(); int s = 32 - __clz(any) - 10; if (s < 0) s = 0;
    if (i < wide) { if (s) { v = (v + (1 << (s - 1))) >> s; if (v > 1023) v = 1023; if (v < -1023) v = -1023; } h[i] = (int16_t)v; } if (!i) ups[g] = (u8)s; __syncthreads();
    if (i < 32) prepared<FIVE>(h + (FIVE ? i << 1 : keep(i << 1) + i), T + ((((size_t)g << 5) + i) << 4));
}
/* up to three small tables with the same inputs in one go; a = parts of a strip, below = where each table's strips begin */
typedef struct { SView v[3]; i64 *y[3]; int parts[3], end[3]; } Many;
template <int PL, int FIVE> __global__ void small_many(const Many w, const int *T, const u8 *ups) {
    int b = blockIdx.y, x = blockIdx.x, from = 0, parts = w.parts[0]; SView v = w.v[0]; i64 *y = w.y[0];
    if (b >= w.end[1]) { v = w.v[2]; y = w.y[2]; from = w.end[1]; parts = w.parts[2]; } else if (b >= w.end[0]) { v = w.v[1]; y = w.y[1]; from = w.end[0]; parts = w.parts[1]; }
    if (x < parts) strip_rows<PL, FIVE>(v, T, ups, y, x, b - from);
}
__global__ void best_part(const In y, int n, i64 *top, int *who, const int *E) {      /* 1024 scores a block */
    __shared__ long long most; __shared__ u32 first; int i = threadIdx.x + (blockIdx.x << 10); if (!threadIdx.x) { most = LLONG_MIN; first = 0xffffffffu; } __syncthreads();
    i64 v = i < n ? take(y, i, *E) : LLONG_MIN; atomicMax(&most, (long long)v); __syncthreads(); if (v == most) atomicMin(&first, (u32)i); __syncthreads(); if (!threadIdx.x) { top[blockIdx.x] = most; who[blockIdx.x] = (int)first; }
}
static struct { char *mem, *in, *cin; i64 *x, *a, *b, *c, *t, *tq, *tk, *tv, *mm, *y, *top; int16_t *s; int *E, *tops, *who; u8 *ups[2]; i64 *curve; NormW *w; Att *att; Pool *pools; u32 *went; int head, on, tables, clean; cudaEvent_t bell; } G_;
static size_t need_kv(const Model *m, const Layer *l) { size_t r = l->window && l->window < m->maxlen ? l->window : m->maxlen; r = (r + 31) & ~(size_t)31; return r; }
/* start a kernel whose eight blocks run together and can wait for each other */
template <class... X> static void team_(void (*f)(X...), X... x) { void *p[] = {(void *)&x...}; TRY(cudaLaunchCooperativeKernel((const void *)f, 8, 512, p, 0, line)); }
template <class... X, class... A> static void wide_team(void (*f)(X...), A... a) { team_<X...>(f, (X)a...); }
/* one table (or several fed together): inputs on the card in s, shift in E[0]. Answers: got[i], ready for take() */
static void weigh(int n, const FullMat *const *m, i64 *const *y, In *got, const int16_t *s, int K) {
    int groups[2] = {0, 0}, exact = 0, same = 1; const CardSmall *c0 = NULL; size_t at = 0;
    for (int i = 0; i < n; i++) if (m[i]->small) { const CardSmall *c = (CardSmall *)m[i]->small->card; if (c->groups > groups[c->v.five]) groups[c->v.five] = c->groups; if (!c0) c0 = c; if (c->v.five != c0->v.five || c->v.planes != c0->v.planes) same = 0; } else exact = 1;
    if (groups[0]) ready<0><<<groups[0], 96, 0, line>>>(s, sT[0], G_.ups[0]); if (groups[1]) ready<1><<<groups[1], 96, 0, line>>>(s, sT[1], G_.ups[1]);
    for (int i = 0; i < n;) {
        Many w; memset(&w, 0, sizeof w); int k = 0, most = 0, below = 0, PL = 0, b = 0;
        for (; i < n && k < 3; i++) if (m[i]->small) {
            const CardSmall *c = (CardSmall *)m[i]->small->card; w.v[k] = c->v; w.y[k] = sout + at; got[i].o = sout + at; got[i].low = m[i]->small->low; at += (size_t)c->v.S * 32; PL = c->v.planes; b = c->v.five;
            w.parts[k] = (c->v.G + c->v.step - 1) / c->v.step; if (w.parts[k] > most) most = w.parts[k]; below += (c->v.S + 7) / 8; w.end[k++] = below; if (!same) { i++; break; }
        }
        if (!k) continue; for (int j = k; j < 3; j++) w.end[j] = below; dim3 grid(most, below);
        if (b) { if (PL == 2) small_many<2, 1><<<grid, 256, 0, line>>>(w, sT[1], G_.ups[1]); else small_many<1, 1><<<grid, 256, 0, line>>>(w, sT[1], G_.ups[1]); }
        else { if (PL == 2) small_many<2, 0><<<grid, 256, 0, line>>>(w, sT[0], G_.ups[0]); else small_many<1, 0><<<grid, 256, 0, line>>>(w, sT[0], G_.ups[0]); }
    }
    if (exact) prepare<<<(K + 127) / 128, 128, 0, line>>>(s, T);
    if (exact) for (int i = 0; i < n; i++) if (!m[i]->small) {
        CardMat *c = (CardMat *)m[i]->m.card; size_t R = (size_t)c->S * 32; char *d = (char *)dout + 512; u32 *w = G_.went + G_.tables++;
        rows<<<c->jobs / 8, 256, 0, line>>>(c->v, T, (u64 *)d, (i64 *)(d + R * 8), (u64 *)(d + R * 16), w); round_exact<<<(int)(R + 255) / 256, 256, 0, line>>>(c->v, (u64 *)d, (i64 *)(d + R * 8), (u64 *)(d + R * 16), w, y[i], m[i]->m.M, (int)R, G_.E); got[i].o = y[i]; got[i].low = PLAIN;
    }
    TRY(cudaGetLastError());
}
static int here(const FullMat *m) { return m->m.M == 0 || (m->small ? m->small->card != NULL : m->m.card && m->there == m->m.S); }
EXPORT i64 card_model_room(const Model *m) {                    /* bytes needed besides the tables */
    size_t kv = 0; for (int i = 0; i < m->layers; i++) { const Layer *l = m->layer + i; kv += need_kv(m, l) * l->kv * (l->dim * 4 + 4); }
    size_t big = (size_t)(m->inner > m->hidden ? m->inner : m->hidden) + 8192; return (i64)(kv + big * 8 * 9 + (size_t)m->heads * m->maxlen * 8 + (size_t)m->vocab * 9 + ((size_t)m->layers * 7 + 1) * (m->hidden + 1024) * 12 + (1 << 21));
}
/* Call after all tables are loaded and egypt_start. 0 = the whole model now runs on the card; head = 1 if the output table is there too. */
EXPORT int card_model_start(const Model *m, int *head) {
    for (int i = 0; i < m->layers; i++) { const Layer *l = m->layer + i; if (!here(&l->q) || !here(&l->k) || !here(&l->v) || !here(&l->o) || !here(&l->gate) || !here(&l->up) || !here(&l->down)) return 1; }
    for (int i = 0; i < m->layers; i++) if (m->layer[i].window & 31 && m->layer[i].window < m->maxlen) return 2;            /* the ring of earlier words must be exactly one window long */
    if (m->maxlen > 32768) return 2; G_.head = here(&m->head) && m->head.m.M; size_t big = (size_t)(m->inner > m->hidden ? m->inner : m->hidden) + 8192, all = (size_t)card_model_room(m), at = 0; if (all > slab - used) return 3;
    char *b = pool + used; bad = cudaSuccess;
#define ROOM(p, type, n) do { p = (type *)(b + at); at += (((size_t)(n) * sizeof(type)) + 127) & ~(size_t)127; } while (0)
    ROOM(G_.x, i64, big); ROOM(G_.a, i64, big); ROOM(G_.b, i64, big); ROOM(G_.c, i64, big); ROOM(G_.t, i64, big); ROOM(G_.tq, i64, big); ROOM(G_.tk, i64, big); ROOM(G_.tv, i64, big); ROOM(G_.s, int16_t, big); ROOM(G_.ups[0], u8, big); ROOM(G_.ups[1], u8, big); ROOM(G_.pools, Pool, 16); ROOM(G_.went, u32, m->layers * 7 + 1);
    ROOM(G_.mm, i64, (size_t)m->heads * ((m->maxlen + 31) & ~31)); if (G_.head) ROOM(G_.y, i64, m->vocab); ROOM(G_.top, i64, m->vocab / 1024 + 2); ROOM(G_.who, int, m->vocab / 1024 + 2); ROOM(G_.E, int, 64); ROOM(G_.tops, int, m->heads); ROOM(G_.curve, i64, 2050);
    TRY(cudaMemcpy(G_.curve, m->curve, 2050 * 8, cudaMemcpyHostToDevice));
    G_.w = (NormW *)calloc((size_t)m->layers * 7 + 1, sizeof(NormW)); G_.att = (Att *)calloc(m->layers, sizeof(Att));
#define NORM(d, s) do { NormW q_ = (s); if (q_.n) { i64 *sg_; int32_t *dn_; ROOM(sg_, i64, q_.n); ROOM(dn_, int32_t, q_.n); TRY(cudaMemcpy(sg_, q_.sig, (size_t)q_.n * 8, cudaMemcpyHostToDevice)); TRY(cudaMemcpy(dn_, q_.down, (size_t)q_.n * 4, cudaMemcpyHostToDevice)); q_.sig = sg_; q_.down = dn_; } d = q_; } while (0)
    i64 l2[41]; for (int k = 0; k < 41; k++) l2[k] = 0; memcpy(l2, m->work, sizeof l2); TRY(cudaMemcpyToSymbol(L2_, l2, sizeof l2));       /* egypt_model.c leaves its table of logarithms there */
    TRY(cudaHostAlloc((void **)&G_.in, 512 * 16 + (size_t)m->hidden * 8, cudaHostAllocMapped)); if (bad != cudaSuccess) return 5; TRY(cudaHostGetDevicePointer((void **)&G_.cin, G_.in, 0));
    for (int i = 0; i < m->layers; i++) {
        const Layer *l = m->layer + i; NormW *w = G_.w + i * 7; NORM(w[0], l->n1); NORM(w[1], l->n2); NORM(w[2], l->qn); NORM(w[3], l->kn); NORM(w[4], l->vn); NORM(w[5], l->after1); NORM(w[6], l->after2);
        Att *a = G_.att + i; size_t r = need_kv(m, l); a->qn = w[2]; a->kn = w[3]; a->vn = w[4]; ROOM(a->K, int16_t, r * l->kv * l->dim); ROOM(a->V, int16_t, r * l->kv * l->dim); ROOM(a->ke, int16_t, r * l->kv); ROOM(a->ve, int16_t, r * l->kv);
        a->kv = l->kv; a->dim = l->dim; a->slots = (int)r; a->heads = m->heads; while ((l->kv << a->copies) < m->heads) a->copies++; a->scale = m->scale[l->kind]; a->eps = m->eps; a->cs = (i64 *)G_.cin + (l->kind << 8); a->sn = (i64 *)G_.cin + 512 + (l->kind << 8);
    }
    TRY(cudaEventCreateWithFlags(&G_.bell, cudaEventBlockingSync | cudaEventDisableTiming)); NORM(G_.w[m->layers * 7], m->last); TRY(cudaDeviceSynchronize()); for (int i = 0; i < 16; i++) { Pool p; memset(&p, 0, sizeof p); p.most = LLONG_MIN; TRY(cudaMemcpy(G_.pools + i, &p, sizeof p, cudaMemcpyHostToDevice)); } TRY(cudaMemsetAsync(G_.tq, 0, big * 8, line));
    if (at > all) return 4; if (bad != cudaSuccess) return 5; used += at; G_.on = 1; *head = G_.head; return 0;
}
/* wait for the card asleep instead of spinning: a spinning core costs as much energy as a good part of the answer */
static void rest(void) { TRY(cudaEventRecord(G_.bell, line)); TRY(cudaEventSynchronize(G_.bell)); }
/* One word. x: the word's numbers, cs/sn: this place's turns. logits: scores before the cap, or NULL. Returns the likeliest word, -1 = not asked, -2 = s and e are ready for the output table on the processor, -3 = the card failed. */
EXPORT int card_model_step(const Model *m, const i64 *x, const i64 *cs, const i64 *sn, i64 *logits, int want, int16_t *s, int *e) {
    int H = m->hidden, N = m->inner, zoom = m->gelu ? 1 : 0; memcpy(G_.in, cs, 4096); memcpy(G_.in + 4096, sn, 4096); memcpy(G_.in + 8192, x, (size_t)H * 8); NormW none; memset(&none, 0, sizeof none);
    TRY(cudaMemcpyAsync(G_.x, G_.in + 8192, (size_t)H * 8, cudaMemcpyHostToDevice, line)); i64 eps = m->eps;
    TRY(cudaMemsetAsync(G_.went, 0, (size_t)(m->layers * 7 + 1) * 4, line)); G_.tables = 0;
    if (!G_.clean) { TRY(cudaMemsetAsync(dout, 0, room, line)); if (sout) TRY(cudaMemsetAsync(sout, 0, srows * 8, line)); G_.clean = G_.head; }     /* the answers are kept at zero between tables */
#define BETWEEN(...) wide_team(between, __VA_ARGS__)
    In got[3], no = {NULL, 0}; BETWEEN(no, G_.a, none, G_.x, H, 0, 0, G_.w[0], eps, G_.t, G_.s, G_.E, G_.pools);
    for (int i = 0; i < m->layers; i++) {
        const Layer *l = m->layer + i; const NormW *w = G_.w + i * 7; const Att A = G_.att[i]; int own = l->v.m.M != 0, slot = m->pos % A.slots;
        int T_ = m->pos + 1 < A.slots ? m->pos + 1 : A.slots; if (l->window && T_ > l->window) T_ = l->window;
        const FullMat *q[3] = {&l->q, &l->k, &l->v}; i64 *yq[3] = {G_.a, G_.tk, G_.tv}; weigh(own ? 3 : 2, q, yq, got, G_.s, l->q.m.K);
        remember<<<l->kv, 512, 0, line>>>(got[1], own ? got[2] : got[1], own, A, slot, G_.E); match<<<m->heads, 512, 0, line>>>(got[0], A, T_, G_.mm, G_.tops, G_.E);
        int span = 128; mix<<<dim3(m->heads, (T_ + span - 1) / span), 512, 0, line>>>(A, T_, span, G_.mm, G_.tq);
        gather<<<1, 512, 0, line>>>(G_.tq, G_.tops, m->heads, l->dim, l->o.m.K, G_.s, G_.E); const FullMat *o[1] = {&l->o}; i64 *yo[1] = {G_.b}; weigh(1, o, yo, got, G_.s, l->o.m.K);
        BETWEEN(got[0], G_.a, w[5], G_.x, H, 0, 0, w[1], eps, G_.t, G_.s, G_.E, G_.pools);
        const FullMat *g[2] = {&l->gate, &l->up}; i64 *yg[2] = {G_.a, G_.b}; weigh(2, g, yg, got, G_.s, l->gate.m.K);
        wide_team(curve_, got[0], got[1], G_.a, G_.b, G_.c, G_.t, G_.curve, N, zoom, G_.s, G_.E, G_.pools); const FullMat *d[1] = {&l->down}; weigh(1, d, yo, got, G_.s, l->down.m.K);
        BETWEEN(got[0], G_.a, w[6], G_.x, H, l->shrink, l->shrinkdown, i + 1 < m->layers ? w[7] : G_.w[m->layers * 7], eps, G_.t, G_.s, G_.E, G_.pools); TRY(cudaGetLastError());
    }
    int r = -1;
    if (want && G_.head) {
        const FullMat *h[1] = {&m->head}; i64 *yh[1] = {G_.y}; weigh(1, h, yh, got, G_.s, m->head.m.K);
        if (logits) { if (got[0].low != PLAIN) { int all = m->head.small->S * 32; round_small<<<(all + 255) / 256, 256, 0, line>>>(got[0], G_.y, m->vocab, all, G_.E); } TRY(cudaMemcpyAsync(logits, G_.y, (size_t)m->vocab * 8, cudaMemcpyDeviceToHost, line)); rest(); }
        else { int k = (m->vocab + 1023) / 1024; static i64 top[4096]; static int who[4096]; if (k > 4096) return -3; best_part<<<k, 1024, 0, line>>>(got[0], m->vocab, G_.top, G_.who, G_.E); TRY(cudaMemcpyAsync(top, G_.top, k * 8, cudaMemcpyDeviceToHost, line)); TRY(cudaMemcpyAsync(who, G_.who, k * 4, cudaMemcpyDeviceToHost, line)); rest(); int a = 0; for (int i = 1; i < k; i++) if (top[i] > top[a]) a = i; r = who[a]; }
    } else if (want) { TRY(cudaMemcpyAsync(s, G_.s, (size_t)(H + 128) * 2, cudaMemcpyDeviceToHost, line)); TRY(cudaMemcpyAsync(e, G_.E, 4, cudaMemcpyDeviceToHost, line)); rest(); r = -2; }
    else rest();                      /* the next word reuses G_.in */
    return bad == cudaSuccess ? r : -3;
}
static void model_close(void) { if (G_.in) cudaFreeHost(G_.in); if (G_.bell) cudaEventDestroy(G_.bell); free(G_.w); free(G_.att); memset(&G_, 0, sizeof G_); }
