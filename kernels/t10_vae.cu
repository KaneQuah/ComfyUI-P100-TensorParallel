// Fused elementwise kernels for LTX-2.5's video-VAE decoder on Turing (fp16), loaded by t10_vae.py through ctypes.
// Each replaces a chain of ATen passes over the decoder's [tokens, channels] activations (1.1M tokens x 256 channels
// in the last stage of a 384 px, 121-frame tile), where memory traffic, not math, is the cost:
//   t10_vae_rms_mod  y = rmsnorm(x) * w, then * scale1 + shift (AdaLN modulate, scale1 = 1 + scale) when given
//   t10_vae_qk_rope  RMSNorm (64-wide heads, weights qw / kw) and the interleaved-pair RoPE of q and k, in place in
//                    the fused [tokens, 3, heads, 64] qkv buffer; angles from per-axis (t, h, w) cos / sin tables
//   t10_vae_silu_mul g = silu(g) * u, in place
// fp32 math, one rounding to fp16 per stored value.  rms_mod and t10_vae_silu_mul_q8 can instead store their result
// as int8 rows with one fp32 scale per row, the input of t10_int8's GEMM, quantized as t10_i8_quant_rows does
// (s = max|y| / 127, q = round(y / s)) but from the fp32 values.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ void unpack8(const uint4& u, float* f) {
    const __half2* h = reinterpret_cast<const __half2*>(&u);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 p = __half22float2(h[i]);
        f[2 * i] = p.x;
        f[2 * i + 1] = p.y;
    }
}

// 8 values * inv, rounded to int8, packed in order.
__device__ __forceinline__ uint2 q8pack(const float* f, float inv) {
    uint32_t w[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int a = __float2int_rn(f[4 * h] * inv), b = __float2int_rn(f[4 * h + 1] * inv),
                  c = __float2int_rn(f[4 * h + 2] * inv), d = __float2int_rn(f[4 * h + 3] * inv);
        w[h] = (uint32_t)(a & 255) | ((uint32_t)(b & 255) << 8) | ((uint32_t)(c & 255) << 16) | ((uint32_t)d << 24);
    }
    return make_uint2(w[0], w[1]);
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float silu(float a) { return a / (1.f + __expf(-a)); }

__device__ __forceinline__ uint4 pack8(const float* f) {
    uint4 u;
    __half2* h = reinterpret_cast<__half2*>(&u);
#pragma unroll
    for (int i = 0; i < 4; ++i) h[i] = __floats2half2_rn(f[2 * i], f[2 * i + 1]);
    return u;
}

// One warp per row; lane l holds 8-element groups l, l + 32, ... (NV of them; C = 256 * NV).
template <int NV>
__global__ void __launch_bounds__(256) rms_mod_kernel(const __half* __restrict__ x, long long ldx,
                                                      const __half* __restrict__ w,
                                                      const float* __restrict__ scale1, const float* __restrict__ shift,
                                                      long long sld, long long rows_per_batch,
                                                      __half* __restrict__ y, long long ldy,
                                                      int8_t* __restrict__ q, float* __restrict__ qs, long long m,
                                                      float eps) {
    const long long row = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= m) return;
    constexpr int C = 256 * NV;
    const __half* xr = x + row * ldx;
    float v[NV][8];
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < NV; ++i) {
        const int c = (i * 32 + lane) * 8;
        unpack8(*reinterpret_cast<const uint4*>(xr + c), v[i]);
#pragma unroll
        for (int e = 0; e < 8; ++e) ss += v[i][e] * v[i][e];
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float r = rsqrtf(ss / C + eps);
    const long long b = row / rows_per_batch;
    float mx = 0.f;
#pragma unroll
    for (int i = 0; i < NV; ++i) {
        const int c = (i * 32 + lane) * 8;
        float wf[8];
        float* o = v[i];
        unpack8(*reinterpret_cast<const uint4*>(w + c), wf);
#pragma unroll
        for (int e = 0; e < 8; ++e) o[e] = o[e] * r * wf[e];
        if (scale1 != nullptr) {
            const float* s = scale1 + b * sld + c;
            const float* t = shift + b * sld + c;
#pragma unroll
            for (int e = 0; e < 8; ++e) o[e] = o[e] * s[e] + t[e];
        }
        if (q == nullptr) {
            *reinterpret_cast<uint4*>(y + row * ldy + c) = pack8(o);
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) mx = fmaxf(mx, fabsf(o[e]));
        }
    }
    if (q == nullptr) return;
    mx = warp_max(mx);
    const float inv = mx > 0.f ? 127.f / mx : 0.f;
    if (lane == 0) qs[row] = mx / 127.f;
#pragma unroll
    for (int i = 0; i < NV; ++i) {
        const int c = (i * 32 + lane) * 8;
        *reinterpret_cast<uint2*>(q + row * C + c) = q8pack(v[i], inv);
    }
}

// 8 lanes per (token, q or k, head): lane sub holds dims 8 sub .. 8 sub + 7, i.e. rope pairs 4 sub .. 4 sub + 3.
// Items are ordered (token, slot, head), so slot * nh + head = item % (2 nh) and its 64 values start at
// token * ld + (item % (2 nh)) * 64.
__global__ void __launch_bounds__(256) qk_rope_kernel(__half* __restrict__ qkv, long long ld, long long m, int nh,
                                                      const __half* __restrict__ qw, const __half* __restrict__ kw,
                                                      const float* __restrict__ ct, const float* __restrict__ st,
                                                      const float* __restrict__ ch, const float* __restrict__ sh,
                                                      const float* __restrict__ cw, const float* __restrict__ sw,
                                                      int T, int H, int W, int npt, int nph, int npw, float eps) {
    const long long gt = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long item = gt >> 3;
    const int sub = (int)(gt & 7);
    const long long items = m * 2 * nh;
    const bool ok = item < items;
    const long long row = ok ? item / (2 * nh) : 0;
    const int within = ok ? (int)(item % (2 * nh)) : 0;
    __half* p = qkv + row * ld + (long long)within * 64 + sub * 8;
    float v[8];
    if (ok) {
        unpack8(*reinterpret_cast<const uint4*>(p), v);
    } else {
#pragma unroll
        for (int e = 0; e < 8; ++e) v[e] = 0.f;
    }
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) ss += v[e] * v[e];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    if (!ok) return;
    const float r = rsqrtf(ss * (1.f / 64.f) + eps);
    float wf[8];
    unpack8(*reinterpret_cast<const uint4*>((within < nh ? qw : kw) + sub * 8), wf);
    const long long rr = row % ((long long)T * H * W);
    const int t = (int)(rr / ((long long)H * W)), hh = (int)((rr / W) % H), ww = (int)(rr % W);
    float o[8];
#pragma unroll
    for (int e = 0; e < 8; e += 2) {
        const float a = v[e] * r * wf[e], bb = v[e + 1] * r * wf[e + 1];
        const int j = sub * 4 + e / 2;
        float c, s;
        if (j < npt) {
            c = ct[t * npt + j]; s = st[t * npt + j];
        } else if (j < npt + nph) {
            c = ch[hh * nph + j - npt]; s = sh[hh * nph + j - npt];
        } else {
            c = cw[ww * npw + j - npt - nph]; s = sw[ww * npw + j - npt - nph];
        }
        o[e] = c * a - s * bb;
        o[e + 1] = s * a + c * bb;
    }
    *reinterpret_cast<uint4*>(p) = pack8(o);
}

__global__ void __launch_bounds__(256) silu_mul_kernel(__half* __restrict__ g, long long ldg,
                                                       const __half* __restrict__ u, long long ldu, long long m,
                                                       int n8) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m * n8) return;
    const long long row = i / n8;
    const int c = (int)(i % n8) * 8;
    float a[8], b[8];
    unpack8(*reinterpret_cast<const uint4*>(g + row * ldg + c), a);
    unpack8(*reinterpret_cast<const uint4*>(u + row * ldu + c), b);
#pragma unroll
    for (int e = 0; e < 8; ++e) a[e] = silu(a[e]) * b[e];
    *reinterpret_cast<uint4*>(g + row * ldg + c) = pack8(a);
}

// One warp per row of n = 256 * NV: silu(g) * u held in registers, then quantized.
template <int NV>
__global__ void __launch_bounds__(256) silu_mul_q8_kernel(const __half* __restrict__ g, long long ldg,
                                                          const __half* __restrict__ u, long long ldu,
                                                          int8_t* __restrict__ q, float* __restrict__ qs, long long m) {
    const long long row = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= m) return;
    constexpr int N = 256 * NV;
    float v[NV][8];
    float mx = 0.f;
#pragma unroll
    for (int i = 0; i < NV; ++i) {
        const int c = (i * 32 + lane) * 8;
        float b[8];
        unpack8(*reinterpret_cast<const uint4*>(g + row * ldg + c), v[i]);
        unpack8(*reinterpret_cast<const uint4*>(u + row * ldu + c), b);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            v[i][e] = silu(v[i][e]) * b[e];
            mx = fmaxf(mx, fabsf(v[i][e]));
        }
    }
    mx = warp_max(mx);
    const float inv = mx > 0.f ? 127.f / mx : 0.f;
    if (lane == 0) qs[row] = mx / 127.f;
#pragma unroll
    for (int i = 0; i < NV; ++i) {
        const int c = (i * 32 + lane) * 8;
        *reinterpret_cast<uint2*>(q + row * N + c) = q8pack(v[i], inv);
    }
}

// Any n % 8 == 0: two passes over the row (the wide rows of the first stages, few of them).
__global__ void __launch_bounds__(256) silu_mul_q8_loop_kernel(const __half* __restrict__ g, long long ldg,
                                                               const __half* __restrict__ u, long long ldu,
                                                               int8_t* __restrict__ q, float* __restrict__ qs,
                                                               long long m, int n) {
    const long long row = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= m) return;
    float mx = 0.f;
    for (int c = lane * 8; c < n; c += 256) {
        float a[8], b[8];
        unpack8(*reinterpret_cast<const uint4*>(g + row * ldg + c), a);
        unpack8(*reinterpret_cast<const uint4*>(u + row * ldu + c), b);
#pragma unroll
        for (int e = 0; e < 8; ++e) mx = fmaxf(mx, fabsf(silu(a[e]) * b[e]));
    }
    mx = warp_max(mx);
    const float inv = mx > 0.f ? 127.f / mx : 0.f;
    if (lane == 0) qs[row] = mx / 127.f;
    for (int c = lane * 8; c < n; c += 256) {
        float a[8], b[8];
        unpack8(*reinterpret_cast<const uint4*>(g + row * ldg + c), a);
        unpack8(*reinterpret_cast<const uint4*>(u + row * ldu + c), b);
#pragma unroll
        for (int e = 0; e < 8; ++e) a[e] = silu(a[e]) * b[e];
        *reinterpret_cast<uint2*>(q + row * (long long)n + c) = q8pack(a, inv);
    }
}

}  // namespace

// x [m, C] fp16 (row stride ldx), C in {256, 512, 1024, 2048}; w [C] fp16; scale1 / shift: fp32 rows of C (row stride sld), row b for x rows b * rows_per_batch .., or null;
// y [m, C] fp16 (row stride ldy), or, when q is given, int8 q [m, C] (contiguous) and fp32 qs [m] instead (y unused).
// Rows and pointers 16-byte aligned.
extern "C" int t10_vae_rms_mod(const void* x, long long ldx, const void* w, const float* scale1,
                               const float* shift, long long sld, long long rows_per_batch, void* y, long long ldy,
                               void* q, float* qs, long long m, int C, float eps, void* stream) {
    if (m <= 0) return 0;
    const dim3 grid((unsigned)((m + 7) / 8)), block(256);
    cudaStream_t s = (cudaStream_t)stream;
    auto* xh = (const __half*)x;
    auto* wh = (const __half*)w;
    auto* yh = (__half*)y;
    auto* qh = (int8_t*)q;
    switch (C) {
        case 256: rms_mod_kernel<1><<<grid, block, 0, s>>>(xh, ldx, wh, scale1, shift, sld, rows_per_batch, yh, ldy, qh, qs, m, eps); break;
        case 512: rms_mod_kernel<2><<<grid, block, 0, s>>>(xh, ldx, wh, scale1, shift, sld, rows_per_batch, yh, ldy, qh, qs, m, eps); break;
        case 1024: rms_mod_kernel<4><<<grid, block, 0, s>>>(xh, ldx, wh, scale1, shift, sld, rows_per_batch, yh, ldy, qh, qs, m, eps); break;
        case 2048: rms_mod_kernel<8><<<grid, block, 0, s>>>(xh, ldx, wh, scale1, shift, sld, rows_per_batch, yh, ldy, qh, qs, m, eps); break;
        default: return -1;
    }
    return (int)cudaGetLastError();
}

// qkv [m, 3, nh, 64] fp16, row stride ld; q (slot 0) and k (slot 1) normalized with qw / kw [64] fp16 and rotated
// in place.  Token row r sits at (t, h, w) = unravel(r mod T*H*W, (T, H, W)).  Pair j < npt uses ct / st [T, npt],
// then nph pairs from ch / sh [H, nph], then npw from cw / sw [W, npw] (fp32); npt + nph + npw = 32.
extern "C" int t10_vae_qk_rope(void* qkv, long long ld, long long m, int nh, const void* qw, const void* kw,
                               const float* ct, const float* st, const float* ch, const float* sh, const float* cw,
                               const float* sw, int T, int H, int W, int npt, int nph, int npw, float eps,
                               void* stream) {
    if (m <= 0) return 0;
    if (npt + nph + npw != 32) return -1;
    const long long threads = m * 2 * nh * 8;
    qk_rope_kernel<<<(unsigned)((threads + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        (__half*)qkv, ld, m, nh, (const __half*)qw, (const __half*)kw, ct, st, ch, sh, cw, sw, T, H, W, npt, nph, npw,
        eps);
    return (int)cudaGetLastError();
}

// g [m, n] fp16 (row stride ldg) = silu(g) * u (u: row stride ldu); n % 8 == 0.
extern "C" int t10_vae_silu_mul(void* g, long long ldg, const void* u, long long ldu, long long m, int n,
                                void* stream) {
    if (m <= 0) return 0;
    if (n % 8) return -1;
    const long long threads = m * (n / 8);
    silu_mul_kernel<<<(unsigned)((threads + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        (__half*)g, ldg, (const __half*)u, ldu, m, n / 8);
    return (int)cudaGetLastError();
}

// q [m, n] int8 (contiguous), qs [m] fp32 = row-quantized silu(g) * u; g, u fp16 (row strides ldg, ldu), n % 8 == 0.
extern "C" int t10_vae_silu_mul_q8(const void* g, long long ldg, const void* u, long long ldu, void* q, float* qs,
                                   long long m, int n, void* stream) {
    if (m <= 0) return 0;
    if (n % 8) return -1;
    const dim3 grid((unsigned)((m + 7) / 8)), block(256);
    cudaStream_t s = (cudaStream_t)stream;
    auto* gh = (const __half*)g;
    auto* uh = (const __half*)u;
    auto* qh = (int8_t*)q;
    switch (n) {
        case 256: silu_mul_q8_kernel<1><<<grid, block, 0, s>>>(gh, ldg, uh, ldu, qh, qs, m); break;
        case 512: silu_mul_q8_kernel<2><<<grid, block, 0, s>>>(gh, ldg, uh, ldu, qh, qs, m); break;
        case 1024: silu_mul_q8_kernel<4><<<grid, block, 0, s>>>(gh, ldg, uh, ldu, qh, qs, m); break;
        case 2048: silu_mul_q8_kernel<8><<<grid, block, 0, s>>>(gh, ldg, uh, ldu, qh, qs, m); break;
        default: silu_mul_q8_loop_kernel<<<grid, block, 0, s>>>(gh, ldg, uh, ldu, qh, qs, m, n); break;
    }
    return (int)cudaGetLastError();
}
