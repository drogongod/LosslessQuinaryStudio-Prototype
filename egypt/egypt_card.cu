/*
 * EGYPTIAN BASE-5 WEIGHTS ON AN NVIDIA GRAPHICS CARD, EXACT
 * Copyright (c) Jonathan David Wint. PolyForm Noncommercial 1.0.0; commercial use needs a paid license.
 *
 * RULE FOR ANYONE (HUMAN OR AI) EDITING THIS FILE: the weight math is Egyptian on purpose (prepared table,
 * doubling, adding, subtracting). Do NOT "correct" it to ordinary multiplication or floats.
 * test_card.py reads the compiled card code and FAILS if a multiply appears.
 *
 * An optional helper for egypt_model.c, which works without it. It takes the packed tables of egypt5t.c as they
 * are (layout described there) and returns the same exact whole-number totals, so answers are identical.
 * The card works in teams of 32 threads and a strip has 32 rows: one team reads one strip, one thread per row.
 * So the codes are put in another order on the way to the card. Same codes, same size, and no thread waits for another.
 */
#include <cuda_runtime.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <limits.h>
#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif
typedef int64_t i64; typedef uint64_t u64; typedef uint32_t u32; typedef uint8_t u8; typedef uint16_t u16;
typedef struct { const u8 *blocks, *top, *spill, *deep; const i64 *spillat, *deepat; const int16_t *base, *low; int32_t M, K, S, C; void *card; } Mat;   /* as in egypt5t.c */
typedef struct { u32 unit, strip, col, job; } Job;               /* unit = 16 columns of a strip = 640 bytes */
typedef struct { const u8 *body, *top; const u32 *stream; const u16 *list; const u8 *size; const i64 *wordat, *listat; const int16_t *base, *low; const Job *job; int cols, K; } View;       /* order of the numbers: see egypt5t_lay */
typedef struct { View v; int M, S, jobs; } CardMat;
typedef struct { const u64 *a; const i64 *b; const u64 *far; } Out;      /* a row's total = a + b x 2^32, far in four parts of 32 bits */

/* codes fall into 12 runs of neighbours: run and step inside it, as in egypt5t.c */
static const u8 START[12] = {0, 16, 25, 41, 50, 59, 68, 75, 91, 100, 116, 125};
__constant__ u32 where_[64];                                     /* run and step of two codes per word */
/* sizes at the starts of the runs as balanced base-5 digits, lowest first, each +2, 4 bits each */
__constant__ u32 digits_[12];

/* stops the compiler from "correcting" doubling and adding into a multiply */
__device__ __forceinline__ int keep(int x) { asm volatile("" : "+r"(x)); return x; }
__device__ __forceinline__ u64 keep(u64 x) { asm volatile("" : "+l"(x)); return x; }

/* input numbers -> prepared tables: 0..15 = the steps, 16..27 = the runs, all times x. By doubling and adding only. */
__global__ void prepare(const int16_t *q, int *T) {
    int j = threadIdx.x + (blockIdx.x << 7), x = q[j]; int *t = T + ((size_t)j << 5); int s = 0;
    for (int i = 0; i < 16; i++, s = keep(s + x)) t[i] = s;
    for (int i = 0; i < 12; i++) {
        u32 d = digits_[i]; int p = 0;
        for (int k = 12; k >= 0; k -= 4) { int g = (int)((d >> k) & 7) - 2, v = g < 0 ? -x : g > 0 ? x : 0; if (g & 1) {} else v += v; p = keep(keep(p << 2) + p) + v; }
        t[16 + i] = p;
    }
}
#define UP(x) atomicAdd((unsigned long long *)(x)
/* one total, or a part of it, into its row */
__device__ __forceinline__ void hand_in(u64 *A, i64 *B, u64 row, i64 sum) { UP(A) + row, (unsigned long long)(u32)sum); UP(B) + row, (unsigned long long)(sum >> 32)); }

__global__ void rows(const View v, const int *T, u64 *A, i64 *B, u64 *far, u32 *went) {
    __shared__ u32 where[64];
    if (threadIdx.x < 64) where[threadIdx.x] = where_[threadIdx.x];
    __syncthreads();
    const Job J = v.job[(blockIdx.x << 3) + (threadIdx.x >> 5)]; if (J.unit == 0xffffffffu) return;
    const u32 r = threadIdx.x & 31, below = (1u << r) - 1;
    const uint4 *D = (const uint4 *)(v.body + keep((u64)J.unit << 9) + ((u64)J.unit << 7)); const u8 *top = v.top + (J.unit >> 2); const u32 *next = v.stream + v.wordat[J.job];
    const int base = v.base[J.strip], low = v.low[J.strip]; const int *t = T + ((size_t)J.col << 5); const u64 row = (u64)J.strip << 5;
    i64 sum = 0; u64 buf = 0; int have = 0, end = v.K - (int)J.col; if (end > v.cols) end = v.cols;
    for (int g = 0; g < end; g += 64) {
        int up = *top++ - 7 - base; i64 mid = 0;
        for (int f = 0; f < 4; f++, D += 40) {
            const uint4 d = D[r]; u32 y = ((const u32 *)(D + 32))[r]; const u32 dw[4] = {d.x, d.y, d.z, d.w};
#pragma unroll
            for (int q = 0; q < 4; q++) {
                if (!(q & 1)) {                                /* rows short of shift bits take the next words, in row order */
                    bool need = have < 24; u32 who = __ballot_sync(0xffffffffu, need);
                    if (need) { buf |= (u64)next[__popc(who & below)] << have; have += 32; }
                    next += __popc(who);
                }
                int a = 0; u32 w = dw[q];
#pragma unroll
                for (int j = 0; j < 4; j++, t += 32, w >>= 8, y >>= 2) {
                    u32 c = w & 127, at = where[c >> 1] >> ((c & 1) << 4); int x = t[at & 31] + t[(at >> 8) & 15];
                    u32 p = y & 3, z = (u32)buf & 7; int sh = (int)p + 4;
                    if (p == 3) { int n = (z & 3) == 3 ? 3 : 2; sh = (int)((0x17320732u >> (z << 2)) & 7); buf >>= n; have -= n; }
                    a += (w & 128 ? -x : x) << sh;             /* fits: 255 x 16255 x 128 x 4 columns < 2^31 */
                }
                mid += a;
            }
        }
        sum += mid << up;
    }
    hand_in(A, B, row + r, sum);
    /* weights outside the window: take back the stand-in, add the true one */
    const u8 *block = v.body + keep((u64)J.unit << 9) + ((u64)J.unit << 7); top = v.top + (J.unit >> 2); t = T + ((size_t)J.col << 5);
    for (i64 i = v.listat[J.job] + r, to = v.listat[J.job + 1]; i < to; i += 32) {
        u32 e = v.list[i], col = e >> 5, b = block[(col >> 4 << 9) + (col >> 4 << 7) + ((e & 31) << 4) + (col & 15)], c = b & 127, at = where[c >> 1] >> ((c & 1) << 4); const int *h = t + (col << 5); int ex = v.size[i];
        i64 z = h[at & 31] + h[(at >> 8) & 15], s = z; if (!ex) { z -= (i64)h[1] << 7; ex = 1; }          /* the smallest numbers have no leading 128 */
        if (b & 128) { s = -s; z = -z; }
        i64 fix = -(s << (top[col >> 6] - 7 - base)); u64 to_row = row + (e & 31);
        if (ex >= base && ex - base <= 30) fix += z << (ex - base);
        else if (z) {
            int k = ex - low; u64 lo; i64 hi; unsigned long long *F = (unsigned long long *)far + (to_row << 2); *went = 1;
            if (k >= 64) { lo = 0; hi = z << (k - 64); } else if (k) { lo = (u64)z << k; hi = z >> (64 - k); } else { lo = (u64)z; hi = z >> 63; }
            UP(F), (unsigned long long)(u32)lo); UP(F) + 1, (unsigned long long)(lo >> 32)); UP(F) + 2, (unsigned long long)(u32)hi); UP(F) + 3, (unsigned long long)(hi >> 32));
        }
        hand_in(A, B, to_row, fix);
    }
}

static cudaStream_t line; static int16_t *hq, *cq; static int *T; static u64 *dout; static u64 *hout; static u32 *went; static size_t room, slab, used; static char *pool; static cudaError_t bad;
static struct { CardMat *m; size_t at; } todo[8]; static int count; static Out result[8];
#define TRY(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess && bad == cudaSuccess) bad = e_; } while (0)
EXPORT const char *card_error(void) { return bad == cudaSuccess ? "" : cudaGetErrorString(bad); }
/* rows = most rows answered by one call, K = longest input, want = room for the tables, spare = room to leave to others. Returns 0 if the card is ready.
   One block holds all tables: separate ones would each be rounded up to 2 MB. */
EXPORT int card_open(i64 rows_, int K, i64 want, i64 spare) {
    int n = 0; bad = cudaSuccess; if (cudaGetDeviceCount(&n) != cudaSuccess || !n) return 1;
    TRY(cudaSetDevice(0)); TRY(cudaSetDeviceFlags(cudaDeviceScheduleSpin)); bad = cudaSuccess;    /* the flag is only a wish */
    TRY(cudaStreamCreate(&line)); room = (size_t)(rows_ + 256) * 48 + 4096;
    TRY(cudaHostAlloc((void **)&hq, (size_t)K * 2, cudaHostAllocWriteCombined | cudaHostAllocMapped)); TRY(cudaHostGetDevicePointer((void **)&cq, hq, 0)); TRY(cudaHostAlloc((void **)&hout, room, 0));
    TRY(cudaMalloc((void **)&T, (size_t)K * 128)); TRY(cudaMalloc((void **)&dout, room));
    u32 w[64] = {0}, d[12];
    for (int c = 0; c < 128; c++) { int s = 11; while (c < START[s]) s--; w[c >> 1] |= (u32)((16 + s) | (c - START[s]) << 8) << ((c & 1) * 16); }
    for (int i = 0; i < 12; i++) { int c = START[i], m = c <= 67 ? c + 188 : c <= 124 ? c + 63 : c + 3; d[i] = 0; for (int k = 0; k < 4; k++) { int g = (m + 2) % 5; d[i] |= (u32)g << (4 * k); m = (m + 2 - g) / 5; } }
    TRY(cudaMemcpyToSymbol(where_, w, sizeof w)); TRY(cudaMemcpyToSymbol(digits_, d, sizeof d)); TRY(cudaDeviceSynchronize());
    size_t f = 0, t = 0; TRY(cudaMemGetInfo(&f, &t)); i64 most = (i64)f - spare; if (want > most) want = most; if (want < 1) return 2;
    slab = (size_t)want & ~(size_t)127; used = 0; TRY(cudaMalloc((void **)&pool, slab));
    return bad != cudaSuccess;
}
EXPORT i64 card_free(void) { return (i64)(slab - used); }
/* The arrays come from egypt5t_lay. NULL if there is no room. */
EXPORT void *card_load(const Mat *m, int cols, const u8 *body, const u8 *top, const u32 *stream, const i64 *wordat, const u16 *list, const u8 *size, const i64 *listat) {
    size_t blocks = (size_t)m->S * m->K; int S8 = (m->S + 7) & ~7, J = (m->K + cols - 1) / cols, full = J * S8, k = 0; size_t jobs = (size_t)J * m->S;
    Job *jb = (Job *)malloc((size_t)full * sizeof(Job));       /* 8 strips share a group and its columns, so one part of the prepared table serves them all */
    for (int j = 0; j < J; j++) for (int s = 0; s < S8; s++) { size_t o = (size_t)j * cols, w = m->K - o < (size_t)cols ? m->K - o : cols; Job x = {s < m->S ? (u32)((o * m->S + s * w) / 16) : 0xffffffffu, (u32)s, (u32)o, (u32)((size_t)j * m->S + s)}; jb[k++] = x; }
    size_t sz[10] = {blocks * 40, blocks / 64, (size_t)(wordat[jobs] + 1) * 4, (size_t)(listat[jobs] + 1) * 2, (size_t)listat[jobs] + 1, (jobs + 1) * 8, (jobs + 1) * 8, (size_t)m->S * 2, (size_t)m->S * 2, (size_t)full * sizeof(Job)};
    const void *src[10] = {body, top, stream, list, size, wordat, listat, m->base, m->low, jb}; size_t at[10], all = 0;
    for (int i = 0; i < 10; i++) { at[i] = all; all += (sz[i] + 127) & ~(size_t)127; }
    if (all > slab - used) { free(jb); return NULL; } char *mem = pool + used;
    cudaError_t e = cudaSuccess; for (int i = 0; i < 10 && e == cudaSuccess; i++) e = cudaMemcpy(mem + at[i], src[i], sz[i], cudaMemcpyHostToDevice);
    free(jb); if (e != cudaSuccess) return NULL;
    CardMat *c = (CardMat *)calloc(1, sizeof *c); used += all; c->M = m->M; c->S = m->S; c->jobs = full;
    View v = {(u8 *)mem, (u8 *)mem + at[1], (u32 *)(mem + at[2]), (u16 *)(mem + at[3]), (u8 *)mem + at[4], (i64 *)(mem + at[5]), (i64 *)(mem + at[6]), (int16_t *)(mem + at[7]), (int16_t *)(mem + at[8]), (Job *)(mem + at[9]), cols, m->K}; c->v = v;
    return c;
}
EXPORT void card_drop(void *h) { free(h); }
/* Start several tables fed by the same input; card_end waits and hands back their totals. */
EXPORT void card_begin(int n, void *const *h, const int16_t *q, int K) {
    size_t at = 512; count = n; memcpy(hq, q, (size_t)K * 2);
    for (int i = 0; i < n; i++) { todo[i].m = (CardMat *)h[i]; todo[i].at = at; at += (size_t)todo[i].m->S * 32 * 16; }
    size_t near_ = at, f = at; for (int i = 0; i < n; i++) f += (size_t)todo[i].m->S * 32 * 32;
    TRY(cudaMemsetAsync(dout, 0, f, line));
    prepare<<<(K + 127) / 128, 128, 0, line>>>(cq, T); TRY(cudaGetLastError());
    f = near_;
    for (int i = 0; i < n; i++) {
        CardMat *m = todo[i].m; char *d = (char *)dout; size_t R = (size_t)m->S * 32;
        rows<<<m->jobs / 8, 256, 0, line>>>(m->v, T, (u64 *)(d + todo[i].at), (i64 *)(d + todo[i].at + R * 8), (u64 *)(d + f), (u32 *)d + i); TRY(cudaGetLastError());
        char *o = (char *)hout; result[i].a = (u64 *)(o + todo[i].at); result[i].b = (i64 *)(o + todo[i].at + R * 8); result[i].far = (u64 *)(o + f); f += R * 32;
    }
    TRY(cudaMemcpyAsync(hout, dout, near_, cudaMemcpyDeviceToHost, line)); went = (u32 *)hout;
}
EXPORT const Out *card_end(void) {
    TRY(cudaStreamSynchronize(line)); if (bad != cudaSuccess) return NULL;
    for (int i = 0; i < count; i++) {
        if (!went[i]) { result[i].far = NULL; continue; }
        size_t at = (size_t)((char *)result[i].far - (char *)hout); TRY(cudaMemcpy((char *)hout + at, (char *)dout + at, (size_t)todo[i].m->S * 32 * 32, cudaMemcpyDeviceToHost));
    }
    return bad == cudaSuccess ? result : NULL;
}
/* ---------- the small format (egypt_small.c): cells of 5 bits, each answered by one look-up in 16 prepared sums ---------- */
typedef struct { const uint8_t *data; int32_t M, K, S, G, digits, planes, wide, low; void *card; } Small;       /* as in egypt_small.c */
typedef struct { const u8 *cells, *scale; int S, G, planes, five, step; } SView;     /* one strip, one group, one plane = 512 bytes of table numbers (16 for each row) and 128 of signs (4 for each row) */
typedef struct { SView v; int M, groups; } CardSmall;
/* the same sums as prepare_cells in egypt_small.c. The inputs arrive already halved. */
template <int FIVE> __device__ __forceinline__ void prepared(const int16_t *q, int *t) {
    t[13] = t[14] = t[15] = 0; t[0] = 0;
    if (FIVE) { int a = q[0], b = q[1], aa = a + a, bb = b + b; t[1] = a; t[2] = aa; t[3] = b - aa; t[4] = b - a; t[5] = b; t[6] = b + a; t[7] = b + aa; t[8] = bb - aa; t[9] = bb - a; t[10] = bb; t[11] = bb + a; t[12] = bb + aa; }
    else { int a = q[0], b = q[1], d = q[2], e = d - b; t[1] = a; t[2] = b - a; t[3] = b; t[4] = b + a; t[5] = e - a; t[6] = e; t[7] = e + a; t[8] = d - a; t[9] = d; t[10] = d + a; e = d + b; t[11] = e - a; t[12] = e; t[13] = e + a; }
}
__global__ void small_prepare(const int16_t *q, int *T, int five) {
    int c = threadIdx.x + (blockIdx.x << 7); int *t = T + ((size_t)c << 4); if (five) prepared<1>(q + ((size_t)c << 1), t); else prepared<0>(q + keep((u64)c << 1) + c, t);
}
template <int PL, int FIVE> __device__ __forceinline__ void strip_rows(const SView v, const int *T, const u8 *ups, i64 *Y, u32 part, u32 strips) {
    /* a block = 8 strips over the same groups; one thread per row */
    const u32 s = strips * 8 + (threadIdx.x >> 5), r = threadIdx.x & 31; if (s >= (u32)v.S) return;
    int g = 0; for (u32 b = 0; b < part; b++) g += v.step; int end = g + v.step; if (end > v.G) end = v.G;
    u64 at = 0; { u64 x = s, n = (u64)v.G; while (n) { if (n & 1) at = keep(at + x); x = keep(x << 1); n >>= 1; } } at += g;      /* strip x groups, by doubling */
    const u8 *D = v.cells + keep(at << (PL == 2 ? 10 : 9)) + (at << (PL == 2 ? 8 : 7)), *sc = v.scale + (at << 5) + r; const int *t = T + ((size_t)g << 9); i64 sum = 0;
    for (; g < end; g++, t += 512, sc += 32) {
        int all = 0;
#pragma unroll
        for (int p = 0; p < PL; p++, D += 640) {
            const uint4 d = ((const uint4 *)D)[r]; u32 sg = ((const u32 *)(D + 512))[r]; const u32 dw[4] = {d.x, d.y, d.z, d.w}; const int *h = t; int a = 0;
#pragma unroll
            for (int q = 0; q < 4; q++) { u32 w = dw[q];
#pragma unroll
                for (int j = 0; j < 8; j++, h += 16, w >>= 4, sg >>= 1) { int x = h[w & 15]; a += sg & 1 ? -x : x; }
            }
            if (p) a = keep(a << (FIVE ? 2 : 1)) + a;           /* the second digit counts 3 or 5 times */
            all += a;
        }
        u32 k = *sc; int m = keep(all << 4);
#pragma unroll
        for (int j = 0; j < 4; j++) if ((k >> j) & 1) m = keep(m + (all << j));
        sum += (i64)m << ((k >> 4) + ups[g]);
    }
    UP(Y) + ((u64)s << 5) + r, (unsigned long long)sum);
}
template <int PL, int FIVE> __global__ void small_rows(const SView v, const int *T, const u8 *ups, i64 *Y) { strip_rows<PL, FIVE>(v, T, ups, Y, blockIdx.x, blockIdx.y); }
static int16_t *shq[2], *scq[2]; static u8 *shu[2], *scu[2]; static int *sT[2]; static i64 *sout, *shout; static size_t srows;
/* groups = most groups in a strip, rows_ = most rows answered by one call */
EXPORT int card_small_open(int groups, i64 rows_) {
    srows = (size_t)rows_ + 256; bad = cudaSuccess;
    for (int b = 0; b < 2; b++) {
        TRY(cudaHostAlloc((void **)&shq[b], (size_t)groups * 192 + 256, cudaHostAllocMapped)); TRY(cudaHostGetDevicePointer((void **)&scq[b], shq[b], 0)); TRY(cudaHostAlloc((void **)&shu[b], (size_t)groups + 64, cudaHostAllocMapped)); TRY(cudaMalloc((void **)&scu[b], (size_t)groups + 64));
        TRY(cudaMalloc((void **)&sT[b], ((size_t)groups + 4) * 2048));
    }
    TRY(cudaMalloc((void **)&sout, srows * 8)); TRY(cudaHostAlloc((void **)&shout, srows * 8, 0)); return bad != cudaSuccess;
}
EXPORT i64 card_small_size(const Small *m) { return ((i64)m->S * m->G * (32 + 640 * m->planes) + 511) & ~(i64)255; }
EXPORT void *card_small_load(const Small *m) {
    size_t n = (size_t)m->S * m->G, cb = n * 640 * m->planes, all = (size_t)card_small_size(m); if (all > slab - used) return NULL;
    u8 *h = (u8 *)calloc(1, all); if (!h) return NULL; const u8 *d = m->data; u8 *sc = h + ((cb + 127) & ~(size_t)127);
    for (size_t i = 0; i < n; i++) {
        memcpy(sc + i * 32, d, 32); d += 32;
        for (int c = 0; c < 32; c++) for (int p = 0; p < m->planes; p++, d += 20) {
            u8 *o = h + (i * m->planes + p) * 640;
            for (int r = 0; r < 32; r++) { u32 v = (d[r & 15] >> (r >> 4) * 4) & 15, g = (d[16 + (r >> 3)] >> (r & 7)) & 1; o[r * 16 + (c >> 1)] |= (u8)(v << (c & 1) * 4); o[512 + r * 4 + (c >> 3)] |= (u8)(g << (c & 7)); }
        }
    }
    u8 *mem = (u8 *)pool + used; cudaError_t e = cudaMemcpy(mem, h, all, cudaMemcpyHostToDevice); free(h); if (e != cudaSuccess) return NULL; used += all;
    CardSmall *c = (CardSmall *)calloc(1, sizeof *c); int step = m->G; while (step > 10 && (i64)m->S * ((m->G + step - 1) / step) < 1200) step = (step + 1) / 2;       /* short tables: more, shorter jobs */
    SView v = {mem, mem + ((cb + 127) & ~(size_t)127), m->S, m->G, m->planes, m->digits == 5, step}; c->v = v; c->M = m->M; c->groups = m->G; return c;
}
EXPORT int16_t *card_small_in(int b) { return shq[b]; }
EXPORT u8 *card_small_ups(int b) { return shu[b]; }
EXPORT void card_small_begin(int n, void *const *h) {
    size_t at = 0; for (int i = 0; i < n; i++) at += (size_t)((CardSmall *)h[i])->v.S * 32; TRY(cudaMemsetAsync(sout, 0, at * 8, line));
    for (int b = 0; b < 2; b++) { int G = 0; for (int i = 0; i < n; i++) if (((CardSmall *)h[i])->v.five == b) G = ((CardSmall *)h[i])->groups; if (!G) continue;
        TRY(cudaMemcpyAsync(scu[b], shu[b], G, cudaMemcpyHostToDevice, line)); small_prepare<<<(G * 32 + 127) / 128, 128, 0, line>>>(scq[b], sT[b], b); TRY(cudaGetLastError()); }
    at = 0;
    for (int i = 0; i < n; i++) {
        SView v = ((CardSmall *)h[i])->v; dim3 grid((v.G + v.step - 1) / v.step, (v.S + 7) / 8); int b = v.five;
        if (b) { if (v.planes == 2) small_rows<2, 1><<<grid, 256, 0, line>>>(v, sT[b], scu[b], sout + at); else small_rows<1, 1><<<grid, 256, 0, line>>>(v, sT[b], scu[b], sout + at); }
        else { if (v.planes == 2) small_rows<2, 0><<<grid, 256, 0, line>>>(v, sT[b], scu[b], sout + at); else small_rows<1, 0><<<grid, 256, 0, line>>>(v, sT[b], scu[b], sout + at); }
        TRY(cudaGetLastError()); at += (size_t)v.S * 32;
    }
    TRY(cudaMemcpyAsync(shout, sout, at * 8, cudaMemcpyDeviceToHost, line));
}
EXPORT const i64 *card_small_end(void) { TRY(cudaStreamSynchronize(line)); return bad == cudaSuccess ? shout : NULL; }
static void small_close(void) { for (int b = 0; b < 2; b++) { if (shq[b]) { cudaFreeHost(shq[b]); cudaFreeHost(shu[b]); cudaFree(scu[b]); cudaFree(sT[b]); } shq[b] = NULL; } if (sout) { cudaFree(sout); cudaFreeHost(shout); } sout = NULL; }
#include "egypt_card_model.h"
EXPORT void card_close(void) { model_close(); small_close(); cudaFree(pool); pool = NULL; slab = used = 0; cudaFree(T); cudaFree(dout); cudaFreeHost(hq); cudaFreeHost(hout); cudaStreamDestroy(line); T = NULL; dout = NULL; hq = NULL; hout = NULL; }
