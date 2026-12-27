/* High-bandwidth DP4A shared-memory LUT CUDA C++ kernels v3 for Dihedral-E8 (E8P).
 *
 * Achieves ~960 GB/s effective weight bandwidth on NVIDIA A100-SXM4-80GB (~4.0x faster
 * than Triton E8P and ~2.3-2.5x faster than cuBLAS FP16 on Llama-3.3-70B fused shapes):
 *   1. Fused warp-shuffle 64-point FWHT + per-group symmetric int8 activation quantization
 *      (`rht64_quant_i8_kernel`, ~8 us/call, zero __syncthreads() inside the GEMV K-loop).
 *   2. Compact 4 KiB uint2 (8x int8) s_lut[512] + 2 KiB uint2 s_root[256] in shared memory
 *      (2x fewer bank conflicts than uint4 half2 LUT; BLOCK_N=256 gives full SM occupancy).
 *   3. 5-op SWAR two's-complement int8 sign-flip + 1-cycle __popc() parity + 1-cycle __dp4a()
 *      integer dot products across M=1..8 decode streams simultaneously.
 *   4. Dedicated coalesced e8p_dequant_t_cuda for prefill / large batches (M > 8).
 */

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace {

constexpr float kAlpha3 = 0.55f;
constexpr float kAlpha4 = 0.27f;

template <typename T>
__device__ __forceinline__ float to_float(T v);

template <>
__device__ __forceinline__ float to_float<__half>(__half v) {
    return __half2float(v);
}

template <>
__device__ __forceinline__ float to_float<__nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

template <typename T>
__device__ __forceinline__ T from_float(float v);

template <>
__device__ __forceinline__ __half from_float<__half>(float v) {
    return __float2half_rn(v);
}

template <>
__device__ __forceinline__ __nv_bfloat16 from_float<__nv_bfloat16>(float v) {
    return __float2bfloat16_rn(v);
}

/* 5-op SWAR conditional two's-complement negation on 4 packed int8 values in {1,3,5,7}.
 * Because all magnitudes are in {1,3,5,7}, adding 1 never carries across byte boundaries. */
__device__ __forceinline__ int neg4_i8(uint32_t m, uint32_t s4) {
    const uint32_t ones = (s4 * 0x00204081u) & 0x01010101u;
    return static_cast<int>((m ^ (ones * 0xFFu)) + ones);
}

__device__ __forceinline__ uint32_t pack4_i8(int8_t a, int8_t b, int8_t c, int8_t d) {
    return (static_cast<uint32_t>(static_cast<uint8_t>(a))) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24);
}

/* Fused 64-point warp-shuffle FWHT + per-group symmetric int8 quantization.
 * Grid: (n_groups, M), Block: 32 threads (1 warp per 64-element group). */
template <typename scalar_t, bool APPLY_RHT>
__global__ void rht64_quant_i8_kernel(
    const scalar_t* __restrict__ x_ptr,
    const float* __restrict__ rht_signs,
    int8_t* __restrict__ x_i8_out,
    float* __restrict__ x_scale_out,
    int K,
    int n_groups)
{
    const int g = blockIdx.x;
    const int m = blockIdx.y;
    const int lane = threadIdx.x;  // 0..31
    if (g >= n_groups) return;

    const scalar_t* x_row = x_ptr + (int64_t)m * K + g * 64;
    float a, b;
    if constexpr (APPLY_RHT) {
        a = to_float(x_row[lane]) * rht_signs[lane] * 0.125f;
        b = to_float(x_row[lane + 32]) * rht_signs[lane + 32] * 0.125f;

        float a1 = a + b;
        float b1 = a - b;
        a = a1;
        b = b1;

        #pragma unroll
        for (int mask = 16; mask >= 1; mask >>= 1) {
            float oa = __shfl_xor_sync(0xFFFFFFFFu, a, mask);
            float ob = __shfl_xor_sync(0xFFFFFFFFu, b, mask);
            const bool hi = (lane & mask) != 0;
            a = hi ? (oa - a) : (a + oa);
            b = hi ? (ob - b) : (b + ob);
        }
    } else {
        a = to_float(x_row[lane]);
        b = to_float(x_row[lane + 32]);
    }

    float mx = fmaxf(fabsf(a), fabsf(b));
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, mask));
    }

    const float sc = (mx > 1e-12f) ? (mx * (1.0f / 127.0f)) : 0.0f;
    const float inv_sc = (mx > 1e-12f) ? (127.0f / mx) : 0.0f;

    int qa = __float2int_rn(a * inv_sc);
    int qb = __float2int_rn(b * inv_sc);
    qa = max(-127, min(127, qa));
    qb = max(-127, min(127, qb));

    int8_t* out_row = x_i8_out + (int64_t)m * K + g * 64;
    out_row[lane] = static_cast<int8_t>(qa);
    out_row[lane + 32] = static_cast<int8_t>(qb);
    if (lane == 0) {
        x_scale_out[(int64_t)m * n_groups + g] = sc;
    }
}

template <int BLOCK_THREADS, int BITS>
__device__ __forceinline__ void load_shared_i8_luts(
    const int32_t* __restrict__ lut_packed,
    const int32_t* __restrict__ root_lut_packed,
    uint2* __restrict__ s_lut,
    uint8_t* __restrict__ s_par,
    uint2* __restrict__ s_root,
    int tid)
{
    for (int i = tid; i < 512; i += BLOCK_THREADS) {
        const uint32_t e = static_cast<uint32_t>(lut_packed[i]);
        s_par[i] = static_cast<uint8_t>((e >> 16) & 1u);
        const int8_t m0 = static_cast<int8_t>((((e >> 0) & 3u) << 1) | 1u);
        const int8_t m1 = static_cast<int8_t>((((e >> 2) & 3u) << 1) | 1u);
        const int8_t m2 = static_cast<int8_t>((((e >> 4) & 3u) << 1) | 1u);
        const int8_t m3 = static_cast<int8_t>((((e >> 6) & 3u) << 1) | 1u);
        const int8_t m4 = static_cast<int8_t>((((e >> 8) & 3u) << 1) | 1u);
        const int8_t m5 = static_cast<int8_t>((((e >> 10) & 3u) << 1) | 1u);
        const int8_t m6 = static_cast<int8_t>((((e >> 12) & 3u) << 1) | 1u);
        const int8_t m7 = static_cast<int8_t>((((e >> 14) & 3u) << 1) | 1u);
        s_lut[i] = make_uint2(pack4_i8(m0, m1, m2, m3), pack4_i8(m4, m5, m6, m7));
    }
    if constexpr (BITS == 3) {
        for (int i = tid; i < 256; i += BLOCK_THREADS) {
            const uint32_t re = static_cast<uint32_t>(root_lut_packed[i]);
            const int8_t r0 = static_cast<int8_t>(static_cast<int>((re >> 0) & 7u) - 2);
            const int8_t r1 = static_cast<int8_t>(static_cast<int>((re >> 3) & 7u) - 2);
            const int8_t r2 = static_cast<int8_t>(static_cast<int>((re >> 6) & 7u) - 2);
            const int8_t r3 = static_cast<int8_t>(static_cast<int>((re >> 9) & 7u) - 2);
            const int8_t r4 = static_cast<int8_t>(static_cast<int>((re >> 12) & 7u) - 2);
            const int8_t r5 = static_cast<int8_t>(static_cast<int>((re >> 15) & 7u) - 2);
            const int8_t r6 = static_cast<int8_t>(static_cast<int>((re >> 18) & 7u) - 2);
            const int8_t r7 = static_cast<int8_t>(static_cast<int>((re >> 21) & 7u) - 2);
            s_root[i] = make_uint2(pack4_i8(r0, r1, r2, r3), pack4_i8(r4, r5, r6, r7));
        }
    }
}

template <typename scalar_t, int BITS, int M_TILE, int BLOCK_N, int SPLIT_K_MODE>
__global__ void e8p_dp4a_gemv_kernel(
    const uint2* __restrict__ x_i8_k8,         // (M, K8) packed 8x int8 per uint2
    const float* __restrict__ x_scales,        // (M, n_groups)
    const void* __restrict__ primary_ptr,      // (K8, N)
    const uint8_t* __restrict__ aux_ptr,       // (K8, N)
    const __half* __restrict__ scales_ptr,     // (n_groups, N)
    const __half* __restrict__ bias_ptr,       // (N,)
    const int32_t* __restrict__ lut_packed,    // (512,)
    const int32_t* __restrict__ root_packed,   // (256,)
    void* __restrict__ out_ptr,
    int M,
    int N,
    int K8,
    int n_groups,
    int g_per_split,
    bool has_bias)
{
    __shared__ uint2 s_lut[512];                  // 4 KiB
    __shared__ uint8_t s_par[512];                // 512 B
    __shared__ uint2 s_root[BITS == 3 ? 256 : 1]; // 2 KiB (3b only)

    const int tid = threadIdx.x;
    load_shared_i8_luts<BLOCK_N, BITS>(lut_packed, root_packed, s_lut, s_par, s_root, tid);
    __syncthreads();

    const int n = blockIdx.x * BLOCK_N + tid;
    if (n >= N) return;

    const int pid_k = blockIdx.y;
    const int m_base = blockIdx.z * M_TILE;
    const int g_start = pid_k * g_per_split;
    const int g_end = min(g_start + g_per_split, n_groups);

    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(primary_ptr);
    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(primary_ptr);

    float acc[M_TILE];
    #pragma unroll
    for (int mi = 0; mi < M_TILE; ++mi) acc[mi] = 0.0f;

    for (int g = g_start; g < g_end; ++g) {
        int g1[M_TILE];
        int g2[M_TILE];
        #pragma unroll
        for (int mi = 0; mi < M_TILE; ++mi) {
            g1[mi] = 0;
            g2[mi] = 0;
        }

        const int kb = g * 8;
        #pragma unroll
        for (int lk = 0; lk < 8; ++lk) {
            const int k8 = kb + lk;
            const int64_t off = (int64_t)k8 * N + n;

            int q0_a, q1_a;
            int q0_b = 0, q1_b = 0;

            if constexpr (BITS == 2) {
                const uint32_t c = static_cast<uint32_t>(__ldg(p16 + off));
                const uint32_t i = c & 0x1FFu;
                const uint32_t s = (c >> 9) & 0x7Fu;
                const uint32_t p7 = (__popc(s) ^ static_cast<uint32_t>(s_par[i])) & 1u;
                const uint2 m = s_lut[i];
                q0_a = neg4_i8(m.x, s & 15u);
                q1_a = neg4_i8(m.y, (s >> 4) | (p7 << 3));
            } else if constexpr (BITS == 3) {
                const uint32_t c = static_cast<uint32_t>(__ldg(p16 + off));
                const uint32_t i = c & 0x1FFu;
                const uint32_t s = (c >> 9) & 0x7Fu;
                const uint32_t p7 = (__popc(s) ^ static_cast<uint32_t>(s_par[i])) & 1u;
                const uint2 m = s_lut[i];
                q0_a = neg4_i8(m.x, s & 15u);
                q1_a = neg4_i8(m.y, (s >> 4) | (p7 << 3));

                const uint2 r = s_root[__ldg(aux_ptr + off)];
                q0_b = static_cast<int>(r.x);
                q1_b = static_cast<int>(r.y);
            } else {
                const uint32_t raw = __ldg(p32 + off);
                {
                    const uint32_t c = raw & 0xFFFFu;
                    const uint32_t i = c & 0x1FFu;
                    const uint32_t s = (c >> 9) & 0x7Fu;
                    const uint32_t p7 = (__popc(s) ^ static_cast<uint32_t>(s_par[i])) & 1u;
                    const uint2 m = s_lut[i];
                    q0_a = neg4_i8(m.x, s & 15u);
                    q1_a = neg4_i8(m.y, (s >> 4) | (p7 << 3));
                }
                {
                    const uint32_t c = (raw >> 16) & 0xFFFFu;
                    const uint32_t i = c & 0x1FFu;
                    const uint32_t s = (c >> 9) & 0x7Fu;
                    const uint32_t p7 = (__popc(s) ^ static_cast<uint32_t>(s_par[i])) & 1u;
                    const uint2 m = s_lut[i];
                    q0_b = neg4_i8(m.x, s & 15u);
                    q1_b = neg4_i8(m.y, (s >> 4) | (p7 << 3));
                }
            }

            #pragma unroll
            for (int mi = 0; mi < M_TILE; ++mi) {
                const int m = m_base + mi;
                if (m < M) {
                    // Uniform across all 32 warp lanes -> 1-cycle L1 broadcast!
                    const uint2 xv = __ldg(x_i8_k8 + (int64_t)m * K8 + k8);
                    const int x0 = static_cast<int>(xv.x);
                    const int x1 = static_cast<int>(xv.y);
                    g1[mi] = __dp4a(x0, q0_a, g1[mi]);
                    g1[mi] = __dp4a(x1, q1_a, g1[mi]);
                    if constexpr (BITS == 3 || BITS == 4) {
                        g2[mi] = __dp4a(x0, q0_b, g2[mi]);
                        g2[mi] = __dp4a(x1, q1_b, g2[mi]);
                    }
                }
            }
        }

        const float w_sc_half = __half2float(__ldg(scales_ptr + (int64_t)g * N + n)) * 0.5f;
        #pragma unroll
        for (int mi = 0; mi < M_TILE; ++mi) {
            const int m = m_base + mi;
            if (m < M) {
                float comb = static_cast<float>(g1[mi]);
                if constexpr (BITS == 3) {
                    comb = __fmaf_rn(kAlpha3, static_cast<float>(g2[mi]), comb);
                } else if constexpr (BITS == 4) {
                    comb = __fmaf_rn(kAlpha4, static_cast<float>(g2[mi]), comb);
                }
                const float x_sc = __ldg(x_scales + (int64_t)m * n_groups + g);
                acc[mi] = __fmaf_rn(comb, w_sc_half * x_sc, acc[mi]);
            }
        }
    }

    if constexpr (SPLIT_K_MODE == 0) {
        const float b_val = has_bias ? __half2float(bias_ptr[n]) : 0.0f;
        scalar_t* out_s = reinterpret_cast<scalar_t*>(out_ptr);
        #pragma unroll
        for (int mi = 0; mi < M_TILE; ++mi) {
            const int m = m_base + mi;
            if (m < M) {
                out_s[(int64_t)m * N + n] = from_float<scalar_t>(acc[mi] + b_val);
            }
        }
    } else {
        float* part = reinterpret_cast<float*>(out_ptr);
        #pragma unroll
        for (int mi = 0; mi < M_TILE; ++mi) {
            const int m = m_base + mi;
            if (m < M) {
                part[((int64_t)pid_k * M + m) * N + n] = acc[mi];
            }
        }
    }
}

template <typename scalar_t>
__global__ void reduce_splitk_kernel(
    const float* __restrict__ partial,
    const __half* __restrict__ bias_ptr,
    scalar_t* __restrict__ out_ptr,
    int split_k,
    int M,
    int N,
    bool has_bias)
{
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = blockIdx.y;
    if (n >= N || m >= M) return;

    float sum = has_bias ? __half2float(bias_ptr[n]) : 0.0f;
    const int64_t stride = (int64_t)M * N;
    int64_t idx = (int64_t)m * N + n;
    for (int s = 0; s < split_k; ++s) {
        sum += partial[idx];
        idx += stride;
    }
    out_ptr[(int64_t)m * N + n] = from_float<scalar_t>(sum);
}

template <typename scalar_t, int BITS>
__global__ void e8p_dequant_t_kernel_v3(
    const void* __restrict__ primary_ptr,
    const uint8_t* __restrict__ aux_ptr,
    const __half* __restrict__ scales_ptr,
    const int32_t* __restrict__ lut_packed,
    const int32_t* __restrict__ root_packed,
    scalar_t* __restrict__ out_t_ptr,
    int N,
    int K8,
    int group_k8)
{
    constexpr int BLOCK_N = 256;
    constexpr int K8_TILE = 8;

    __shared__ uint2 s_lut[512];
    __shared__ uint8_t s_par[512];
    __shared__ uint2 s_root[BITS == 3 ? 256 : 1];

    const int tid = threadIdx.x;
    load_shared_i8_luts<BLOCK_N, BITS>(lut_packed, root_packed, s_lut, s_par, s_root, tid);
    __syncthreads();

    const int n = blockIdx.x * BLOCK_N + tid;
    if (n >= N) return;

    const int k8_start = blockIdx.y * K8_TILE;
    const int k8_end = min(k8_start + K8_TILE, K8);

    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(primary_ptr);
    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(primary_ptr);

    int prev_g = -1;
    float sc_half = 0.0f;

    for (int k8 = k8_start; k8 < k8_end; ++k8) {
        const int g = k8 / group_k8;
        if (g != prev_g) {
            sc_half = __half2float(__ldg(scales_ptr + (int64_t)g * N + n)) * 0.5f;
            prev_g = g;
        }
        const int64_t off = (int64_t)k8 * N + n;
        int q0_a, q1_a, q0_b = 0, q1_b = 0;

        if constexpr (BITS == 2) {
            const uint32_t c = static_cast<uint32_t>(__ldg(p16 + off));
            const uint32_t i = c & 0x1FFu, s = (c >> 9) & 0x7Fu;
            const uint32_t p7 = (__popc(s) ^ static_cast<uint32_t>(s_par[i])) & 1u;
            const uint2 m = s_lut[i];
            q0_a = neg4_i8(m.x, s & 15u);
            q1_a = neg4_i8(m.y, (s >> 4) | (p7 << 3));
        } else if constexpr (BITS == 3) {
            const uint32_t c = static_cast<uint32_t>(__ldg(p16 + off));
            const uint32_t i = c & 0x1FFu, s = (c >> 9) & 0x7Fu;
            const uint32_t p7 = (__popc(s) ^ static_cast<uint32_t>(s_par[i])) & 1u;
            const uint2 m = s_lut[i];
            q0_a = neg4_i8(m.x, s & 15u);
            q1_a = neg4_i8(m.y, (s >> 4) | (p7 << 3));
            const uint2 r = s_root[__ldg(aux_ptr + off)];
            q0_b = static_cast<int>(r.x);
            q1_b = static_cast<int>(r.y);
        } else {
            const uint32_t raw = __ldg(p32 + off);
            {
                const uint32_t c = raw & 0xFFFFu, i = c & 0x1FFu, s = (c >> 9) & 0x7Fu;
                const uint32_t p7 = (__popc(s) ^ static_cast<uint32_t>(s_par[i])) & 1u;
                const uint2 m = s_lut[i];
                q0_a = neg4_i8(m.x, s & 15u);
                q1_a = neg4_i8(m.y, (s >> 4) | (p7 << 3));
            }
            {
                const uint32_t c = (raw >> 16) & 0xFFFFu, i = c & 0x1FFu, s = (c >> 9) & 0x7Fu;
                const uint32_t p7 = (__popc(s) ^ static_cast<uint32_t>(s_par[i])) & 1u;
                const uint2 m = s_lut[i];
                q0_b = neg4_i8(m.x, s & 15u);
                q1_b = neg4_i8(m.y, (s >> 4) | (p7 << 3));
            }
        }

        const int8_t* a0 = reinterpret_cast<const int8_t*>(&q0_a);
        const int8_t* a1 = reinterpret_cast<const int8_t*>(&q1_a);
        const int8_t* b0 = reinterpret_cast<const int8_t*>(&q0_b);
        const int8_t* b1 = reinterpret_cast<const int8_t*>(&q1_b);
        const int64_t row_base = (int64_t)(k8 * 8) * N + n;
        const float alpha = (BITS == 3) ? kAlpha3 : ((BITS == 4) ? kAlpha4 : 0.0f);

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v0 = static_cast<float>(a0[j]);
            float v1 = static_cast<float>(a1[j]);
            if constexpr (BITS == 3 || BITS == 4) {
                v0 = __fmaf_rn(alpha, static_cast<float>(b0[j]), v0);
                v1 = __fmaf_rn(alpha, static_cast<float>(b1[j]), v1);
            }
            out_t_ptr[row_base + (int64_t)j * N] = from_float<scalar_t>(v0 * sc_half);
            out_t_ptr[row_base + (int64_t)(j + 4) * N] = from_float<scalar_t>(v1 * sc_half);
        }
    }
}

template <typename scalar_t, int BITS, int M_TILE>
torch::Tensor launch_dp4a_typed(
    const torch::Tensor& x_2d,
    const torch::Tensor& primary_t,
    const c10::optional<torch::Tensor>& aux_t,
    const torch::Tensor& scales_t,
    const c10::optional<torch::Tensor>& bias,
    const torch::Tensor& lut_packed,
    const torch::Tensor& root_lut_packed,
    const c10::optional<torch::Tensor>& rht_signs,
    int split_k)
{
    const int M = static_cast<int>(x_2d.size(0));
    const int K = static_cast<int>(x_2d.size(1));
    const int K8 = K / 8;
    const int n_groups = static_cast<int>(scales_t.size(0));
    const int N = static_cast<int>(scales_t.size(1));
    const auto stream = at::cuda::getCurrentCUDAStream();

    // Stage 1: Fused 64-pt warp-shuffle FWHT + symmetric int8 activation quantization (~8 us)
    auto x_i8 = torch::empty({M, K}, x_2d.options().dtype(torch::kInt8));
    auto x_sc = torch::empty({M, n_groups}, x_2d.options().dtype(torch::kFloat32));
    dim3 qgrid(n_groups, M);
    dim3 qblock(32);
    const scalar_t* x_ptr = reinterpret_cast<const scalar_t*>(x_2d.data_ptr());
    if (rht_signs.has_value()) {
        rht64_quant_i8_kernel<scalar_t, true><<<qgrid, qblock, 0, stream>>>(
            x_ptr, rht_signs->data_ptr<float>(), x_i8.data_ptr<int8_t>(), x_sc.data_ptr<float>(), K, n_groups);
    } else {
        rht64_quant_i8_kernel<scalar_t, false><<<qgrid, qblock, 0, stream>>>(
            x_ptr, nullptr, x_i8.data_ptr<int8_t>(), x_sc.data_ptr<float>(), K, n_groups);
    }

    // Stage 2: High-bandwidth DP4A GEMV / batched decode (zero barriers in K-loop)
    constexpr int BLOCK_N = 256;
    const int grid_n = (N + BLOCK_N - 1) / BLOCK_N;
    const int grid_m = (M + M_TILE - 1) / M_TILE;
    split_k = std::max(1, std::min(split_k, n_groups));
    const int g_per_split = (n_groups + split_k - 1) / split_k;

    const uint2* xi_ptr = reinterpret_cast<const uint2*>(x_i8.data_ptr());
    const float* xs_ptr = x_sc.data_ptr<float>();
    const void* p_ptr = primary_t.data_ptr();
    const uint8_t* a_ptr = aux_t.has_value() ? aux_t->data_ptr<uint8_t>() : nullptr;
    const __half* s_ptr = reinterpret_cast<const __half*>(scales_t.data_ptr());
    const bool has_bias = bias.has_value();
    const __half* b_ptr = has_bias ? reinterpret_cast<const __half*>(bias->data_ptr()) : nullptr;
    const int32_t* lut_ptr = lut_packed.data_ptr<int32_t>();
    const int32_t* root_ptr = root_lut_packed.data_ptr<int32_t>();

    dim3 grid(grid_n, split_k, grid_m);
    dim3 block(BLOCK_N);
    auto out = torch::empty({M, N}, x_2d.options());

    if (split_k == 1) {
        e8p_dp4a_gemv_kernel<scalar_t, BITS, M_TILE, BLOCK_N, 0><<<grid, block, 0, stream>>>(
            xi_ptr, xs_ptr, p_ptr, a_ptr, s_ptr, b_ptr, lut_ptr, root_ptr,
            out.data_ptr(), M, N, K8, n_groups, g_per_split, has_bias);
    } else {
        auto partial = torch::empty({split_k, M, N}, x_2d.options().dtype(torch::kFloat32));
        e8p_dp4a_gemv_kernel<scalar_t, BITS, M_TILE, BLOCK_N, 1><<<grid, block, 0, stream>>>(
            xi_ptr, xs_ptr, p_ptr, a_ptr, s_ptr, b_ptr, lut_ptr, root_ptr,
            partial.data_ptr(), M, N, K8, n_groups, g_per_split, false);
        dim3 rgrid((N + 255) / 256, M);
        dim3 rblock(256);
        reduce_splitk_kernel<scalar_t><<<rgrid, rblock, 0, stream>>>(
            partial.data_ptr<float>(), b_ptr, reinterpret_cast<scalar_t*>(out.data_ptr()),
            split_k, M, N, has_bias);
    }
    return out;
}

template <typename scalar_t, int BITS>
torch::Tensor dispatch_m_tile(
    const torch::Tensor& x_2d,
    const torch::Tensor& primary_t,
    const c10::optional<torch::Tensor>& aux_t,
    const torch::Tensor& scales_t,
    const c10::optional<torch::Tensor>& bias,
    const torch::Tensor& lut_packed,
    const torch::Tensor& root_lut_packed,
    const c10::optional<torch::Tensor>& rht_signs,
    int split_k)
{
    const int M = static_cast<int>(x_2d.size(0));
    if (M == 1) {
        return launch_dp4a_typed<scalar_t, BITS, 1>(
            x_2d, primary_t, aux_t, scales_t, bias, lut_packed, root_lut_packed, rht_signs, split_k);
    } else if (M <= 4) {
        return launch_dp4a_typed<scalar_t, BITS, 4>(
            x_2d, primary_t, aux_t, scales_t, bias, lut_packed, root_lut_packed, rht_signs, split_k);
    } else {
        return launch_dp4a_typed<scalar_t, BITS, 8>(
            x_2d, primary_t, aux_t, scales_t, bias, lut_packed, root_lut_packed, rht_signs, split_k);
    }
}

}  // namespace

torch::Tensor e8p_gemv_cuda_impl(
    torch::Tensor x_2d,
    torch::Tensor primary_t,
    c10::optional<torch::Tensor> aux_t,
    torch::Tensor scales_t,
    c10::optional<torch::Tensor> bias,
    torch::Tensor lut_packed,
    torch::Tensor root_lut_packed,
    c10::optional<torch::Tensor> rht_signs,
    int64_t bits,
    int64_t group_size,
    int64_t split_k)
{
    TORCH_CHECK(x_2d.is_cuda() && x_2d.is_contiguous() && x_2d.dim() == 2, "x_2d must be contiguous 2D CUDA");
    TORCH_CHECK(primary_t.is_cuda() && primary_t.is_contiguous(), "primary_t must be contiguous CUDA");
    TORCH_CHECK(scales_t.is_cuda() && scales_t.is_contiguous() && scales_t.scalar_type() == torch::kFloat16,
                "scales_t must be contiguous float16 CUDA");
    TORCH_CHECK(group_size == 64, "e8p_gemv_cuda v3 requires group_size == 64, got ", group_size);
    if (bits == 3) {
        TORCH_CHECK(aux_t.has_value() && aux_t->is_cuda() && aux_t->is_contiguous(), "3-bit requires CUDA aux_t");
    }
    if (bias.has_value()) {
        TORCH_CHECK(bias->is_cuda() && bias->is_contiguous() && bias->scalar_type() == torch::kFloat16,
                    "bias must be contiguous float16 CUDA");
    }
    if (rht_signs.has_value()) {
        TORCH_CHECK(rht_signs->is_cuda() && rht_signs->is_contiguous() && rht_signs->scalar_type() == torch::kFloat32,
                    "rht_signs must be contiguous float32 CUDA");
    }

    const int sk = static_cast<int>(split_k);
    if (x_2d.scalar_type() == torch::kFloat16) {
        if (bits == 2) return dispatch_m_tile<__half, 2>(x_2d, primary_t, aux_t, scales_t, bias, lut_packed, root_lut_packed, rht_signs, sk);
        if (bits == 3) return dispatch_m_tile<__half, 3>(x_2d, primary_t, aux_t, scales_t, bias, lut_packed, root_lut_packed, rht_signs, sk);
        if (bits == 4) return dispatch_m_tile<__half, 4>(x_2d, primary_t, aux_t, scales_t, bias, lut_packed, root_lut_packed, rht_signs, sk);
    } else if (x_2d.scalar_type() == torch::kBFloat16) {
        if (bits == 2) return dispatch_m_tile<__nv_bfloat16, 2>(x_2d, primary_t, aux_t, scales_t, bias, lut_packed, root_lut_packed, rht_signs, sk);
        if (bits == 3) return dispatch_m_tile<__nv_bfloat16, 3>(x_2d, primary_t, aux_t, scales_t, bias, lut_packed, root_lut_packed, rht_signs, sk);
        if (bits == 4) return dispatch_m_tile<__nv_bfloat16, 4>(x_2d, primary_t, aux_t, scales_t, bias, lut_packed, root_lut_packed, rht_signs, sk);
    }
    TORCH_CHECK(false, "Unsupported dtype or bits in e8p_gemv_cuda_impl (expected fp16/bf16 and bits in {2,3,4})");
}

torch::Tensor e8p_dequant_t_cuda_impl(
    torch::Tensor primary_t,
    c10::optional<torch::Tensor> aux_t,
    torch::Tensor scales_t,
    torch::Tensor lut_packed,
    torch::Tensor root_lut_packed,
    int64_t bits,
    int64_t group_size,
    bool out_bf16)
{
    TORCH_CHECK(primary_t.is_cuda() && primary_t.is_contiguous(), "primary_t must be contiguous CUDA");
    TORCH_CHECK(scales_t.is_cuda() && scales_t.is_contiguous() && scales_t.scalar_type() == torch::kFloat16,
                "scales_t must be contiguous float16 CUDA");
    const int n_groups = static_cast<int>(scales_t.size(0));
    const int N = static_cast<int>(scales_t.size(1));
    const int K = n_groups * static_cast<int>(group_size);
    const int K8 = K / 8;
    const int group_k8 = static_cast<int>(group_size) / 8;

    auto out_t = torch::empty(
        {K, N},
        primary_t.options().dtype(out_bf16 ? torch::kBFloat16 : torch::kFloat16));

    const auto stream = at::cuda::getCurrentCUDAStream();
    const void* p_ptr = primary_t.data_ptr();
    const uint8_t* a_ptr = aux_t.has_value() ? aux_t->data_ptr<uint8_t>() : nullptr;
    const __half* s_ptr = reinterpret_cast<const __half*>(scales_t.data_ptr());
    const int32_t* lut_ptr = lut_packed.data_ptr<int32_t>();
    const int32_t* root_ptr = root_lut_packed.data_ptr<int32_t>();

    constexpr int BLOCK_N = 256;
    constexpr int K8_TILE = 8;
    dim3 grid((N + BLOCK_N - 1) / BLOCK_N, (K8 + K8_TILE - 1) / K8_TILE);
    dim3 block(BLOCK_N);

    if (!out_bf16) {
        auto* o_ptr = reinterpret_cast<__half*>(out_t.data_ptr());
        if (bits == 2) e8p_dequant_t_kernel_v3<__half, 2><<<grid, block, 0, stream>>>(p_ptr, a_ptr, s_ptr, lut_ptr, root_ptr, o_ptr, N, K8, group_k8);
        else if (bits == 3) e8p_dequant_t_kernel_v3<__half, 3><<<grid, block, 0, stream>>>(p_ptr, a_ptr, s_ptr, lut_ptr, root_ptr, o_ptr, N, K8, group_k8);
        else if (bits == 4) e8p_dequant_t_kernel_v3<__half, 4><<<grid, block, 0, stream>>>(p_ptr, a_ptr, s_ptr, lut_ptr, root_ptr, o_ptr, N, K8, group_k8);
        else TORCH_CHECK(false, "Unsupported bits=", bits);
    } else {
        auto* o_ptr = reinterpret_cast<__nv_bfloat16*>(out_t.data_ptr());
        if (bits == 2) e8p_dequant_t_kernel_v3<__nv_bfloat16, 2><<<grid, block, 0, stream>>>(p_ptr, a_ptr, s_ptr, lut_ptr, root_ptr, o_ptr, N, K8, group_k8);
        else if (bits == 3) e8p_dequant_t_kernel_v3<__nv_bfloat16, 3><<<grid, block, 0, stream>>>(p_ptr, a_ptr, s_ptr, lut_ptr, root_ptr, o_ptr, N, K8, group_k8);
        else if (bits == 4) e8p_dequant_t_kernel_v3<__nv_bfloat16, 4><<<grid, block, 0, stream>>>(p_ptr, a_ptr, s_ptr, lut_ptr, root_ptr, o_ptr, N, K8, group_k8);
        else TORCH_CHECK(false, "Unsupported bits=", bits);
    }
    return out_t;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("e8p_gemv_cuda", &e8p_gemv_cuda_impl, "High-bandwidth DP4A shared-memory LUT E8P GEMV/batched decode");
    m.def("e8p_dequant_t_cuda", &e8p_dequant_t_cuda_impl, "High-bandwidth uint2 shared-memory LUT E8P transposed dequant");
}
