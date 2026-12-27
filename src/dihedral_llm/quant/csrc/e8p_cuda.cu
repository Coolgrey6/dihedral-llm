/* High-bandwidth shared-memory LUT CUDA C++ kernels for Dihedral-E8 (E8P).
 *
 * Designed for existing coalesced PackedE8Linear buffers (zero re-packing):
 *   - primary_t : (K8, N) uint16 (bits=2,3) or int32 (bits=4, c1 in low 16b, c2 in high 16b)
 *   - aux_t     : (K8, N) uint8  (bits=3 only; E8 root residual index)
 *   - scales_t  : (n_groups, N) float16 (dequant scale per group_size=64)
 *   - lut_packed      : (512,) int32 (2 KiB E8P abs-pattern + parity table)
 *   - root_lut_packed : (256,) int32 (1 KiB E8 root residual table)
 *
 * Key optimizations over Triton decode:
 *   1. Pre-unpacks the 512-entry E8P table into 8 KiB __shared__ uint4 (4 x half2)
 *      and 256-entry root table into 4 KiB __shared__ uint4 -> ONE LDS.128 load per 8D block.
 *   2. Single-instruction __popc() parity + single-XOR IEEE-754 fp16 sign flips across half2 lanes.
 *   3. Optional in-kernel warp-shuffle 64-point FWHT (fuses RHT into shared-memory x load,
 *      eliminating separate matmul(x, Q) launches and HBM round-trips for group_size == 64).
 *   4. Multi-row M_TILE in {1, 4, 8} reuses each decoded weight block across up to 8 decode
 *      streams without materializing FP16/BF16 weights in HBM.
 *   5. Dedicated coalesced e8p_dequant_t_cuda for prefill / large batches (M > 8).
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

__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
    __half2 h = __halves2half2(__float2half_rn(a), __float2half_rn(b));
    return *reinterpret_cast<const uint32_t*>(&h);
}

template <int BLOCK_THREADS, int BITS>
__device__ __forceinline__ void load_shared_luts(
    const int32_t* __restrict__ lut_packed,
    const int32_t* __restrict__ root_lut_packed,
    uint4* __restrict__ s_e8p,
    uint8_t* __restrict__ s_par,
    uint4* __restrict__ s_root,
    int tid)
{
    for (int i = tid; i < 512; i += BLOCK_THREADS) {
        const uint32_t entry = static_cast<uint32_t>(lut_packed[i]);
        s_par[i] = static_cast<uint8_t>((entry >> 16) & 1u);
        const float m0 = static_cast<float>((((entry >> 0) & 3u) << 1) | 1u);
        const float m1 = static_cast<float>((((entry >> 2) & 3u) << 1) | 1u);
        const float m2 = static_cast<float>((((entry >> 4) & 3u) << 1) | 1u);
        const float m3 = static_cast<float>((((entry >> 6) & 3u) << 1) | 1u);
        const float m4 = static_cast<float>((((entry >> 8) & 3u) << 1) | 1u);
        const float m5 = static_cast<float>((((entry >> 10) & 3u) << 1) | 1u);
        const float m6 = static_cast<float>((((entry >> 12) & 3u) << 1) | 1u);
        const float m7 = static_cast<float>((((entry >> 14) & 3u) << 1) | 1u);
        s_e8p[i] = make_uint4(
            pack_h2(m0, m1),
            pack_h2(m2, m3),
            pack_h2(m4, m5),
            pack_h2(m6, m7));
    }
    if constexpr (BITS == 3) {
        for (int i = tid; i < 256; i += BLOCK_THREADS) {
            const uint32_t re = static_cast<uint32_t>(root_lut_packed[i]);
            const float r0 = static_cast<float>(static_cast<int>((re >> 0) & 7u) - 2);
            const float r1 = static_cast<float>(static_cast<int>((re >> 3) & 7u) - 2);
            const float r2 = static_cast<float>(static_cast<int>((re >> 6) & 7u) - 2);
            const float r3 = static_cast<float>(static_cast<int>((re >> 9) & 7u) - 2);
            const float r4 = static_cast<float>(static_cast<int>((re >> 12) & 7u) - 2);
            const float r5 = static_cast<float>(static_cast<int>((re >> 15) & 7u) - 2);
            const float r6 = static_cast<float>(static_cast<int>((re >> 18) & 7u) - 2);
            const float r7 = static_cast<float>(static_cast<int>((re >> 21) & 7u) - 2);
            s_root[i] = make_uint4(
                pack_h2(r0, r1),
                pack_h2(r2, r3),
                pack_h2(r4, r5),
                pack_h2(r6, r7));
        }
    }
}

__device__ __forceinline__ void decode_e8p_16bit_f2(
    uint32_t c16,
    const uint4* __restrict__ s_e8p,
    const uint8_t* __restrict__ s_par,
    float2& q01, float2& q23, float2& q45, float2& q67)
{
    const uint32_t idx = c16 & 0x1FFu;
    const uint32_t sgn = (c16 >> 9) & 0x7Fu;
    const uint32_t p7 = (__popc(sgn) ^ static_cast<uint32_t>(s_par[idx])) & 1u;
    const uint4 m = s_e8p[idx];

    const uint32_t u01 = m.x ^ (((sgn & 1u) << 15) | ((sgn & 2u) << 30));
    const uint32_t u23 = m.y ^ (((sgn & 4u) << 13) | ((sgn & 8u) << 28));
    const uint32_t u45 = m.z ^ (((sgn & 16u) << 11) | ((sgn & 32u) << 26));
    const uint32_t u67 = m.w ^ (((sgn & 64u) << 9) | (p7 << 31));

    q01 = __half22float2(*reinterpret_cast<const __half2*>(&u01));
    q23 = __half22float2(*reinterpret_cast<const __half2*>(&u23));
    q45 = __half22float2(*reinterpret_cast<const __half2*>(&u45));
    q67 = __half22float2(*reinterpret_cast<const __half2*>(&u67));
}

__device__ __forceinline__ void decode_e8root_8bit_f2(
    uint32_t c8,
    const uint4* __restrict__ s_root,
    float2& r01, float2& r23, float2& r45, float2& r67)
{
    const uint4 r = s_root[c8 & 0xFFu];
    r01 = __half22float2(*reinterpret_cast<const __half2*>(&r.x));
    r23 = __half22float2(*reinterpret_cast<const __half2*>(&r.y));
    r45 = __half22float2(*reinterpret_cast<const __half2*>(&r.z));
    r67 = __half22float2(*reinterpret_cast<const __half2*>(&r.w));
}

__device__ __forceinline__ float dot8_f2(
    float2 x01, float2 x23, float2 x45, float2 x67,
    float2 q01, float2 q23, float2 q45, float2 q67)
{
    float s = __fmaf_rn(x01.x, q01.x, x01.y * q01.y);
    s = __fmaf_rn(x23.x, q23.x, __fmaf_rn(x23.y, q23.y, s));
    s = __fmaf_rn(x45.x, q45.x, __fmaf_rn(x45.y, q45.y, s));
    s = __fmaf_rn(x67.x, q67.x, __fmaf_rn(x67.y, q67.y, s));
    return s;
}

/* Warp-0 exact 64-point FWHT: computes y = (x * signs) @ H_64 * (1/8) in registers. */
template <typename scalar_t>
__device__ __forceinline__ void load_and_rht64_warp(
    const scalar_t* __restrict__ x_row,
    const float* __restrict__ rht_signs,
    float* __restrict__ s_x_row,
    int k_off,
    int lane)
{
    float a = to_float(x_row[k_off + lane]) * rht_signs[lane] * 0.125f;
    float b = to_float(x_row[k_off + lane + 32]) * rht_signs[lane + 32] * 0.125f;

    // Bit 5 butterfly (stride 32)
    float a1 = a + b;
    float b1 = a - b;
    a = a1;
    b = b1;

    // Bits 4..0 butterflies via warp XOR shuffle
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        float oa = __shfl_xor_sync(0xFFFFFFFFu, a, mask);
        float ob = __shfl_xor_sync(0xFFFFFFFFu, b, mask);
        const bool hi = (lane & mask) != 0;
        a = hi ? (oa - a) : (a + oa);
        b = hi ? (ob - b) : (b + ob);
    }

    s_x_row[lane] = a;
    s_x_row[lane + 32] = b;
}

template <typename scalar_t, int BITS, int M_TILE, int GROUP_SIZE, bool FUSE_RHT, int SPLIT_K_MODE>
__global__ void e8p_gemv_kernel(
    const scalar_t* __restrict__ x_ptr,
    const void* __restrict__ primary_ptr,
    const uint8_t* __restrict__ aux_ptr,
    const __half* __restrict__ scales_ptr,
    const __half* __restrict__ bias_ptr,
    const int32_t* __restrict__ lut_packed,
    const int32_t* __restrict__ root_lut_packed,
    const float* __restrict__ rht_signs_ptr,
    void* __restrict__ out_ptr,
    int M,
    int N,
    int K,
    int n_groups,
    int g_per_split,
    bool has_bias)
{
    constexpr int BLOCK_N = 128;
    constexpr int GROUP_K8 = GROUP_SIZE / 8;

    __shared__ uint4 s_e8p[512];
    __shared__ uint8_t s_par[512];
    __shared__ uint4 s_root[BITS == 3 ? 256 : 1];
    __shared__ float s_x[M_TILE][GROUP_SIZE];
    __shared__ float s_signs[FUSE_RHT ? 64 : 1];

    const int tid = threadIdx.x;
    const int n = blockIdx.x * BLOCK_N + tid;
    const int pid_k = blockIdx.y;
    const int m_base = blockIdx.z * M_TILE;

    load_shared_luts<BLOCK_N, BITS>(lut_packed, root_lut_packed, s_e8p, s_par, s_root, tid);
    if constexpr (FUSE_RHT) {
        if (tid < 64) {
            s_signs[tid] = rht_signs_ptr[tid];
        }
    }
    __syncthreads();

    const int g_start = pid_k * g_per_split;
    const int g_end = min(g_start + g_per_split, n_groups);
    const bool valid_n = (n < N);

    float acc[M_TILE];
    #pragma unroll
    for (int mi = 0; mi < M_TILE; ++mi) {
        acc[mi] = 0.0f;
    }

    const uint16_t* primary_u16 = reinterpret_cast<const uint16_t*>(primary_ptr);
    const uint32_t* primary_u32 = reinterpret_cast<const uint32_t*>(primary_ptr);

    for (int g = g_start; g < g_end; ++g) {
        const int k_off = g * GROUP_SIZE;

        // Cooperative load (and optional fused 64-pt FWHT) of x tile into shared memory
        if constexpr (FUSE_RHT) {
            // Warp 0..min(M_TILE,4)-1 parallelize across M rows when M_TILE > 1!
            const int warp_id = tid >> 5;
            const int lane = tid & 31;
            for (int mi = warp_id; mi < M_TILE; mi += 4) {
                const int m = m_base + mi;
                if (m < M) {
                    load_and_rht64_warp<scalar_t>(x_ptr + (int64_t)m * K, s_signs, s_x[mi], k_off, lane);
                }
            }
        } else {
            const int total_elems = M_TILE * GROUP_SIZE;
            for (int idx = tid; idx < total_elems; idx += BLOCK_N) {
                const int mi = idx / GROUP_SIZE;
                const int ki = idx - mi * GROUP_SIZE;
                const int m = m_base + mi;
                s_x[mi][ki] = (m < M) ? to_float(x_ptr[(int64_t)m * K + k_off + ki]) : 0.0f;
            }
        }
        __syncthreads();

        if (valid_n) {
            const float sc_half = __half2float(scales_ptr[(int64_t)g * N + n]) * 0.5f;
            float g_acc1[M_TILE];
            float g_acc2[M_TILE];
            #pragma unroll
            for (int mi = 0; mi < M_TILE; ++mi) {
                g_acc1[mi] = 0.0f;
                g_acc2[mi] = 0.0f;
            }

            const int k8_base = g * GROUP_K8;
            #pragma unroll
            for (int lk = 0; lk < GROUP_K8; ++lk) {
                const int64_t off = (int64_t)(k8_base + lk) * N + n;
                const int x_i = lk * 8;

                float2 q01, q23, q45, q67;
                float2 r01, r23, r45, r67;

                if constexpr (BITS == 2) {
                    const uint32_t raw = static_cast<uint32_t>(__ldg(primary_u16 + off));
                    decode_e8p_16bit_f2(raw, s_e8p, s_par, q01, q23, q45, q67);
                } else if constexpr (BITS == 3) {
                    const uint32_t raw = static_cast<uint32_t>(__ldg(primary_u16 + off));
                    const uint32_t c2 = static_cast<uint32_t>(__ldg(aux_ptr + off));
                    decode_e8p_16bit_f2(raw, s_e8p, s_par, q01, q23, q45, q67);
                    decode_e8root_8bit_f2(c2, s_root, r01, r23, r45, r67);
                } else {
                    const uint32_t raw = __ldg(primary_u32 + off);
                    decode_e8p_16bit_f2(raw & 0xFFFFu, s_e8p, s_par, q01, q23, q45, q67);
                    decode_e8p_16bit_f2((raw >> 16) & 0xFFFFu, s_e8p, s_par, r01, r23, r45, r67);
                }

                #pragma unroll
                for (int mi = 0; mi < M_TILE; ++mi) {
                    if (m_base + mi < M) {
                        const float* xm = s_x[mi] + x_i;
                        const float2 x01 = *reinterpret_cast<const float2*>(xm + 0);
                        const float2 x23 = *reinterpret_cast<const float2*>(xm + 2);
                        const float2 x45 = *reinterpret_cast<const float2*>(xm + 4);
                        const float2 x67 = *reinterpret_cast<const float2*>(xm + 6);
                        g_acc1[mi] += dot8_f2(x01, x23, x45, x67, q01, q23, q45, q67);
                        if constexpr (BITS == 3 || BITS == 4) {
                            g_acc2[mi] += dot8_f2(x01, x23, x45, x67, r01, r23, r45, r67);
                        }
                    }
                }
            }

            #pragma unroll
            for (int mi = 0; mi < M_TILE; ++mi) {
                float combined = g_acc1[mi];
                if constexpr (BITS == 3) {
                    combined = __fmaf_rn(kAlpha3, g_acc2[mi], combined);
                } else if constexpr (BITS == 4) {
                    combined = __fmaf_rn(kAlpha4, g_acc2[mi], combined);
                }
                acc[mi] = __fmaf_rn(combined, sc_half, acc[mi]);
            }
        }
        __syncthreads();
    }

    if (!valid_n) return;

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
__global__ void e8p_dequant_t_kernel(
    const void* __restrict__ primary_ptr,
    const uint8_t* __restrict__ aux_ptr,
    const __half* __restrict__ scales_ptr,
    const int32_t* __restrict__ lut_packed,
    const int32_t* __restrict__ root_lut_packed,
    scalar_t* __restrict__ out_t_ptr,
    int N,
    int K8,
    int group_k8)
{
    constexpr int BLOCK_N = 128;
    constexpr int K8_TILE = 8;

    __shared__ uint4 s_e8p[512];
    __shared__ uint8_t s_par[512];
    __shared__ uint4 s_root[BITS == 3 ? 256 : 1];

    const int tid = threadIdx.x;
    load_shared_luts<BLOCK_N, BITS>(lut_packed, root_lut_packed, s_e8p, s_par, s_root, tid);
    __syncthreads();

    const int n = blockIdx.x * BLOCK_N + tid;
    if (n >= N) return;

    const int k8_start = blockIdx.y * K8_TILE;
    const int k8_end = min(k8_start + K8_TILE, K8);

    const uint16_t* primary_u16 = reinterpret_cast<const uint16_t*>(primary_ptr);
    const uint32_t* primary_u32 = reinterpret_cast<const uint32_t*>(primary_ptr);

    int prev_g = -1;
    float sc_half = 0.0f;

    for (int k8 = k8_start; k8 < k8_end; ++k8) {
        const int g = k8 / group_k8;
        if (g != prev_g) {
            sc_half = __half2float(scales_ptr[(int64_t)g * N + n]) * 0.5f;
            prev_g = g;
        }
        const int64_t off = (int64_t)k8 * N + n;
        float2 q01, q23, q45, q67;
        if constexpr (BITS == 2) {
            const uint32_t raw = static_cast<uint32_t>(__ldg(primary_u16 + off));
            decode_e8p_16bit_f2(raw, s_e8p, s_par, q01, q23, q45, q67);
        } else if constexpr (BITS == 3) {
            const uint32_t raw = static_cast<uint32_t>(__ldg(primary_u16 + off));
            const uint32_t c2 = static_cast<uint32_t>(__ldg(aux_ptr + off));
            float2 r01, r23, r45, r67;
            decode_e8p_16bit_f2(raw, s_e8p, s_par, q01, q23, q45, q67);
            decode_e8root_8bit_f2(c2, s_root, r01, r23, r45, r67);
            q01.x += kAlpha3 * r01.x; q01.y += kAlpha3 * r01.y;
            q23.x += kAlpha3 * r23.x; q23.y += kAlpha3 * r23.y;
            q45.x += kAlpha3 * r45.x; q45.y += kAlpha3 * r45.y;
            q67.x += kAlpha3 * r67.x; q67.y += kAlpha3 * r67.y;
        } else {
            const uint32_t raw = __ldg(primary_u32 + off);
            float2 r01, r23, r45, r67;
            decode_e8p_16bit_f2(raw & 0xFFFFu, s_e8p, s_par, q01, q23, q45, q67);
            decode_e8p_16bit_f2((raw >> 16) & 0xFFFFu, s_e8p, s_par, r01, r23, r45, r67);
            q01.x += kAlpha4 * r01.x; q01.y += kAlpha4 * r01.y;
            q23.x += kAlpha4 * r23.x; q23.y += kAlpha4 * r23.y;
            q45.x += kAlpha4 * r45.x; q45.y += kAlpha4 * r45.y;
            q67.x += kAlpha4 * r67.x; q67.y += kAlpha4 * r67.y;
        }

        const int64_t row_base = (int64_t)(k8 * 8) * N + n;
        out_t_ptr[row_base + 0 * (int64_t)N] = from_float<scalar_t>(q01.x * sc_half);
        out_t_ptr[row_base + 1 * (int64_t)N] = from_float<scalar_t>(q01.y * sc_half);
        out_t_ptr[row_base + 2 * (int64_t)N] = from_float<scalar_t>(q23.x * sc_half);
        out_t_ptr[row_base + 3 * (int64_t)N] = from_float<scalar_t>(q23.y * sc_half);
        out_t_ptr[row_base + 4 * (int64_t)N] = from_float<scalar_t>(q45.x * sc_half);
        out_t_ptr[row_base + 5 * (int64_t)N] = from_float<scalar_t>(q45.y * sc_half);
        out_t_ptr[row_base + 6 * (int64_t)N] = from_float<scalar_t>(q67.x * sc_half);
        out_t_ptr[row_base + 7 * (int64_t)N] = from_float<scalar_t>(q67.y * sc_half);
    }
}

template <typename scalar_t, int BITS, int M_TILE, int GROUP_SIZE, bool FUSE_RHT>
torch::Tensor launch_gemv_typed(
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
    const int n_groups = static_cast<int>(scales_t.size(0));
    const int N = static_cast<int>(scales_t.size(1));

    constexpr int BLOCK_N = 128;
    const int grid_n = (N + BLOCK_N - 1) / BLOCK_N;
    const int grid_m = (M + M_TILE - 1) / M_TILE;
    split_k = std::max(1, std::min(split_k, n_groups));
    const int g_per_split = (n_groups + split_k - 1) / split_k;

    const auto stream = at::cuda::getCurrentCUDAStream();
    const scalar_t* x_ptr = reinterpret_cast<const scalar_t*>(x_2d.data_ptr());
    const void* p_ptr = primary_t.data_ptr();
    const uint8_t* a_ptr = aux_t.has_value() ? aux_t->data_ptr<uint8_t>() : nullptr;
    const __half* s_ptr = reinterpret_cast<const __half*>(scales_t.data_ptr());
    const bool has_bias = bias.has_value();
    const __half* b_ptr = has_bias ? reinterpret_cast<const __half*>(bias->data_ptr()) : nullptr;
    const int32_t* lut_ptr = lut_packed.data_ptr<int32_t>();
    const int32_t* root_ptr = root_lut_packed.data_ptr<int32_t>();
    const float* signs_ptr = (FUSE_RHT && rht_signs.has_value()) ? rht_signs->data_ptr<float>() : nullptr;

    dim3 grid(grid_n, split_k, grid_m);
    dim3 block(BLOCK_N);

    auto out = torch::empty({M, N}, x_2d.options());
    if (split_k == 1) {
        e8p_gemv_kernel<scalar_t, BITS, M_TILE, GROUP_SIZE, FUSE_RHT, 0><<<grid, block, 0, stream>>>(
            x_ptr, p_ptr, a_ptr, s_ptr, b_ptr, lut_ptr, root_ptr, signs_ptr,
            out.data_ptr(), M, N, K, n_groups, g_per_split, has_bias);
    } else {
        auto partial = torch::empty({split_k, M, N}, x_2d.options().dtype(torch::kFloat32));
        e8p_gemv_kernel<scalar_t, BITS, M_TILE, GROUP_SIZE, FUSE_RHT, 1><<<grid, block, 0, stream>>>(
            x_ptr, p_ptr, a_ptr, s_ptr, b_ptr, lut_ptr, root_ptr, signs_ptr,
            partial.data_ptr(), M, N, K, n_groups, g_per_split, false);
        dim3 rgrid((N + 255) / 256, M);
        dim3 rblock(256);
        reduce_splitk_kernel<scalar_t><<<rgrid, rblock, 0, stream>>>(
            partial.data_ptr<float>(), b_ptr, reinterpret_cast<scalar_t*>(out.data_ptr()),
            split_k, M, N, has_bias);
    }
    return out;
}

template <typename scalar_t, int BITS, int GROUP_SIZE, bool FUSE_RHT>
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
        return launch_gemv_typed<scalar_t, BITS, 1, GROUP_SIZE, FUSE_RHT>(
            x_2d, primary_t, aux_t, scales_t, bias, lut_packed, root_lut_packed, rht_signs, split_k);
    } else if (M <= 4) {
        return launch_gemv_typed<scalar_t, BITS, 4, GROUP_SIZE, FUSE_RHT>(
            x_2d, primary_t, aux_t, scales_t, bias, lut_packed, root_lut_packed, rht_signs, split_k);
    } else {
        return launch_gemv_typed<scalar_t, BITS, 8, GROUP_SIZE, FUSE_RHT>(
            x_2d, primary_t, aux_t, scales_t, bias, lut_packed, root_lut_packed, rht_signs, split_k);
    }
}

template <typename scalar_t, int BITS>
torch::Tensor dispatch_group_rht(
    const torch::Tensor& x_2d,
    const torch::Tensor& primary_t,
    const c10::optional<torch::Tensor>& aux_t,
    const torch::Tensor& scales_t,
    const c10::optional<torch::Tensor>& bias,
    const torch::Tensor& lut_packed,
    const torch::Tensor& root_lut_packed,
    const c10::optional<torch::Tensor>& rht_signs,
    int group_size,
    int split_k)
{
    const bool fuse_rht = rht_signs.has_value();
    if (group_size == 64) {
        if (fuse_rht) {
            return dispatch_m_tile<scalar_t, BITS, 64, true>(
                x_2d, primary_t, aux_t, scales_t, bias, lut_packed, root_lut_packed, rht_signs, split_k);
        }
        return dispatch_m_tile<scalar_t, BITS, 64, false>(
            x_2d, primary_t, aux_t, scales_t, bias, lut_packed, root_lut_packed, rht_signs, split_k);
    } else if (group_size == 128) {
        TORCH_CHECK(!fuse_rht, "Fused RHT in e8p_cuda currently requires group_size == 64");
        return dispatch_m_tile<scalar_t, BITS, 128, false>(
            x_2d, primary_t, aux_t, scales_t, bias, lut_packed, root_lut_packed, rht_signs, split_k);
    } else {
        TORCH_CHECK(false, "Unsupported group_size=", group_size, "; expected 64 or 128");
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

    const int gs = static_cast<int>(group_size);
    const int sk = static_cast<int>(split_k);
    if (x_2d.scalar_type() == torch::kFloat16) {
        if (bits == 2) return dispatch_group_rht<__half, 2>(x_2d, primary_t, aux_t, scales_t, bias, lut_packed, root_lut_packed, rht_signs, gs, sk);
        if (bits == 3) return dispatch_group_rht<__half, 3>(x_2d, primary_t, aux_t, scales_t, bias, lut_packed, root_lut_packed, rht_signs, gs, sk);
        if (bits == 4) return dispatch_group_rht<__half, 4>(x_2d, primary_t, aux_t, scales_t, bias, lut_packed, root_lut_packed, rht_signs, gs, sk);
    } else if (x_2d.scalar_type() == torch::kBFloat16) {
        if (bits == 2) return dispatch_group_rht<__nv_bfloat16, 2>(x_2d, primary_t, aux_t, scales_t, bias, lut_packed, root_lut_packed, rht_signs, gs, sk);
        if (bits == 3) return dispatch_group_rht<__nv_bfloat16, 3>(x_2d, primary_t, aux_t, scales_t, bias, lut_packed, root_lut_packed, rht_signs, gs, sk);
        if (bits == 4) return dispatch_group_rht<__nv_bfloat16, 4>(x_2d, primary_t, aux_t, scales_t, bias, lut_packed, root_lut_packed, rht_signs, gs, sk);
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

    constexpr int BLOCK_N = 128;
    constexpr int K8_TILE = 8;
    dim3 grid((N + BLOCK_N - 1) / BLOCK_N, (K8 + K8_TILE - 1) / K8_TILE);
    dim3 block(BLOCK_N);

    if (!out_bf16) {
        auto* o_ptr = reinterpret_cast<__half*>(out_t.data_ptr());
        if (bits == 2) e8p_dequant_t_kernel<__half, 2><<<grid, block, 0, stream>>>(p_ptr, a_ptr, s_ptr, lut_ptr, root_ptr, o_ptr, N, K8, group_k8);
        else if (bits == 3) e8p_dequant_t_kernel<__half, 3><<<grid, block, 0, stream>>>(p_ptr, a_ptr, s_ptr, lut_ptr, root_ptr, o_ptr, N, K8, group_k8);
        else if (bits == 4) e8p_dequant_t_kernel<__half, 4><<<grid, block, 0, stream>>>(p_ptr, a_ptr, s_ptr, lut_ptr, root_ptr, o_ptr, N, K8, group_k8);
        else TORCH_CHECK(false, "Unsupported bits=", bits);
    } else {
        auto* o_ptr = reinterpret_cast<__nv_bfloat16*>(out_t.data_ptr());
        if (bits == 2) e8p_dequant_t_kernel<__nv_bfloat16, 2><<<grid, block, 0, stream>>>(p_ptr, a_ptr, s_ptr, lut_ptr, root_ptr, o_ptr, N, K8, group_k8);
        else if (bits == 3) e8p_dequant_t_kernel<__nv_bfloat16, 3><<<grid, block, 0, stream>>>(p_ptr, a_ptr, s_ptr, lut_ptr, root_ptr, o_ptr, N, K8, group_k8);
        else if (bits == 4) e8p_dequant_t_kernel<__nv_bfloat16, 4><<<grid, block, 0, stream>>>(p_ptr, a_ptr, s_ptr, lut_ptr, root_ptr, o_ptr, N, K8, group_k8);
        else TORCH_CHECK(false, "Unsupported bits=", bits);
    }
    return out_t;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("e8p_gemv_cuda", &e8p_gemv_cuda_impl, "High-bandwidth shared-memory LUT E8P GEMV/batched decode");
    m.def("e8p_dequant_t_cuda", &e8p_dequant_t_cuda_impl, "High-bandwidth shared-memory LUT E8P transposed dequant");
}
