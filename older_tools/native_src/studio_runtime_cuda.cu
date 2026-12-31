/*
 * studio_runtime_cuda.cu — Multi-Arch High-Occupancy CUDA Runtime (Base-5 & Base-3 G=128)
 * License: PolyForm Noncommercial License 1.0.0
 *
 * Optimizations (zero wire-format changes, 100% CPU parity):
 *   - 4 warps/block (128 threads = 4 output rows/block) -> 2x higher SM occupancy & 4x shared x reuse
 *   - alignas(16) __shared__ float sx[128] + float4 (lds.128) shared-memory vector loads (4x fewer loads)
 *   - Coalesced uint16_t loads for Base-5 (2 bytes = 4 digits per lane) & uint8_t for Base-3 (1 byte = 4 trits)
 *   - 100% branch-free FMA decode + invalid-nibble clamping (nib > 4 -> 0.0f) matching CPU kernel
 *
 * Build (Windows multi-arch fatbin + PTX so it runs on RTX 30/40/50 series):
 *   nvcc -O3 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 ^
 *        -gencode arch=compute_89,code=sm_89 -gencode arch=compute_89,code=compute_89 ^
 *        --shared -Xcompiler "/MD" studio_runtime_cuda.cu -o studio_runtime_cuda.dll
 */
#include <cuda_runtime.h>
#include <stdint.h>

#ifdef _WIN32
#define STUDIO_EXPORT extern "C" __declspec(dllexport)
#else
#define STUDIO_EXPORT extern "C" __attribute__((visibility("default")))
#endif

static constexpr int WARPS_PER_BLOCK = 4;
static constexpr int BLOCK_THREADS = WARPS_PER_BLOCK * 32; // 128

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float decode_b3_trit(uint32_t code) {
    // 0 -> 0.0f, 1 -> +1.0f, 2 -> -1.0f, 3 -> 0.0f (branch-free)
    return (float)((code == 1u) ? 1 : ((code == 2u) ? -1 : 0));
}

__device__ __forceinline__ float decode_b5_nib(uint32_t nib) {
    // 0..4 -> {-2,-1,0,+1,+2}, invalid nibbles 5..15 -> 0.0f (exact CPU parity)
    return (nib <= 4u) ? (float)((int)nib - 2) : 0.0f;
}

__global__ void __launch_bounds__(BLOCK_THREADS)
k_matvec_b5_g128(
    const uint8_t * __restrict__ packed_planes,
    const float   * __restrict__ scales,
    const float   * __restrict__ x,
    float         * __restrict__ y,
    int M, int K, int D
) {
    alignas(16) __shared__ float sx[128];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int r = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    const bool valid_r = (r < M);

    const int G = 128;
    const int gpr = (K + G - 1) / G;
    const int k_pad = gpr * G;
    const int plane_row_bytes = k_pad >> 1;
    const size_t row_plane_base = valid_r ? ((size_t)r * (size_t)D * (size_t)plane_row_bytes) : 0;
    const float *row_scales = valid_r ? (scales + (size_t)r * (size_t)gpr) : nullptr;
    const bool ptr_u16_aligned = ((((uintptr_t)packed_planes) & 1u) == 0u);

    float total = 0.0f;
    for (int g = 0; g < gpr; ++g) {
        const int c0 = g * G;
        const int c_load = c0 + tid;
        sx[tid] = (c_load < K) ? __ldg(x + c_load) : 0.0f;
        __syncthreads();

        if (valid_r) {
            const float sc = __ldg(row_scales + g);
            if (sc != 0.0f) {
                const float4 xv = reinterpret_cast<const float4*>(sx)[lane];
                const size_t byte_off = (size_t)(g << 6) + (size_t)(lane << 1);

                float horner = 0.0f;
                for (int d = 0; d < D; ++d) {
                    const uint8_t *p = packed_planes + row_plane_base + (size_t)d * (size_t)plane_row_bytes + byte_off;
                    uint32_t b0, b1;
                    if (ptr_u16_aligned) {
                        uint16_t pair = __ldg(reinterpret_cast<const uint16_t*>(p));
                        b0 = (uint32_t)(pair & 0xFFu);
                        b1 = (uint32_t)(pair >> 8);
                    } else {
                        b0 = __ldg(p + 0);
                        b1 = __ldg(p + 1);
                    }
                    float ps = 0.0f;
                    ps = fmaf(decode_b5_nib(b0 & 0x0Fu), xv.x, ps);
                    ps = fmaf(decode_b5_nib(b0 >> 4),    xv.y, ps);
                    ps = fmaf(decode_b5_nib(b1 & 0x0Fu), xv.z, ps);
                    ps = fmaf(decode_b5_nib(b1 >> 4),    xv.w, ps);
                    horner = fmaf(horner, 5.0f, ps);
                }
                total = fmaf(horner, sc, total);
            }
        }
        if (g + 1 < gpr) {
            __syncthreads();
        }
    }

    if (valid_r) {
        total = warp_sum(total);
        if (lane == 0) y[r] = total;
    }
}

__global__ void __launch_bounds__(BLOCK_THREADS)
k_matvec_b3_g128(
    const uint8_t * __restrict__ packed_planes,
    const float   * __restrict__ scales,
    const float   * __restrict__ x,
    float         * __restrict__ y,
    int M, int K, int D
) {
    alignas(16) __shared__ float sx[128];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int r = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    const bool valid_r = (r < M);

    const int G = 128;
    const int gpr = (K + G - 1) / G;
    const int k_pad = gpr * G;
    const int plane_row_bytes = k_pad >> 2;
    const size_t row_plane_base = valid_r ? ((size_t)r * (size_t)D * (size_t)plane_row_bytes) : 0;
    const float *row_scales = valid_r ? (scales + (size_t)r * (size_t)gpr) : nullptr;

    float total = 0.0f;
    for (int g = 0; g < gpr; ++g) {
        const int c0 = g * G;
        const int c_load = c0 + tid;
        sx[tid] = (c_load < K) ? __ldg(x + c_load) : 0.0f;
        __syncthreads();

        if (valid_r) {
            const float sc = __ldg(row_scales + g);
            if (sc != 0.0f) {
                const float4 xv = reinterpret_cast<const float4*>(sx)[lane];
                const size_t byte_off = (size_t)(g << 5) + (size_t)lane;

                float horner = 0.0f;
                for (int d = 0; d < D; ++d) {
                    const uint8_t bv = __ldg(packed_planes + row_plane_base + (size_t)d * (size_t)plane_row_bytes + byte_off);
                    float ps = 0.0f;
                    ps = fmaf(decode_b3_trit(bv & 0x3u),        xv.x, ps);
                    ps = fmaf(decode_b3_trit((bv >> 2) & 0x3u), xv.y, ps);
                    ps = fmaf(decode_b3_trit((bv >> 4) & 0x3u), xv.z, ps);
                    ps = fmaf(decode_b3_trit((bv >> 6) & 0x3u), xv.w, ps);
                    horner = fmaf(horner, 3.0f, ps);
                }
                total = fmaf(horner, sc, total);
            }
        }
        if (g + 1 < gpr) {
            __syncthreads();
        }
    }

    if (valid_r) {
        total = warp_sum(total);
        if (lane == 0) y[r] = total;
    }
}

STUDIO_EXPORT int studio_cuda_abi_version(void) {
    return 100;
}

STUDIO_EXPORT int studio_cuda_matvec_b5_g128(
    const uint8_t *packed_planes,
    const float   *scales,
    const float   *x,
    float         *y,
    int M, int K, int D,
    void *stream_ptr
) {
    if (!packed_planes || !scales || !x || !y || M <= 0 || K <= 0 || D <= 0 || D > 6) return -1;
    cudaStream_t st = (cudaStream_t)stream_ptr;
    const int grid = (M + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    k_matvec_b5_g128<<<grid, BLOCK_THREADS, 0, st>>>(packed_planes, scales, x, y, M, K, D);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

STUDIO_EXPORT int studio_cuda_matvec_b3_g128(
    const uint8_t *packed_planes,
    const float   *scales,
    const float   *x,
    float         *y,
    int M, int K, int D,
    void *stream_ptr
) {
    if (!packed_planes || !scales || !x || !y || M <= 0 || K <= 0 || D <= 0 || D > 8) return -1;
    cudaStream_t st = (cudaStream_t)stream_ptr;
    const int grid = (M + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    k_matvec_b3_g128<<<grid, BLOCK_THREADS, 0, st>>>(packed_planes, scales, x, y, M, K, D);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}
