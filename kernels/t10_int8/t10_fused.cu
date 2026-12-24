// Fused elementwise kernels for the LTX tensor-parallel block on Turing (built into t10_int8.so with t10_int8.cu).
// Each replaces a chain of ATen passes over [tokens, 4096]-sized tensors, so the memory traffic, not the math, is
// what they save:
//   t10_adaln_q8   rms_norm(x) * (1 + scale) + shift, then the per-row int8 quantization the next linear needs
//   t10_gelu_q8    gelu_tanh(h) (h: the FFN up-projection's fp16 output, bias added) quantized per row
//   t10_headgate_q8  o * 2 * sigmoid(g[head]) (attention output times its per-head gate) quantized per row
//   t10_resid      x += gate * (p + bias): an all-reduced fp16 (or fp32) partial into the residual stream
//   t10_sumsq      per-row sum of squares (the local half of q_norm / k_norm, all-reduced by the caller)
//   t10_norm_rope  t * rsqrt(ss / inner + eps) * w, then the split-half rope, stored fp16 in the [1, H, rows, D]
//                  layout attention reads (in query chunks of mq rows, each chunk contiguous)
// Row quantization matches t10_i8_quant_rows: s = max|y| / 127, q = round(y * 127 / max|y|).
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

constexpr int NT = 256;     // threads per row-block
constexpr int MAXV = 8;     // float4 per thread: rows up to NT * 4 * MAXV = 8192 wide

// sum (or max) over the block; every thread gets the result.  sh: NT/32 floats, not reused by the caller until
// the next __syncthreads.
template <bool MAX>
__device__ __forceinline__ float block_all(float v, float* sh) {
#pragma unroll
  for (int o = 16; o; o >>= 1) {
    const float t = __shfl_xor_sync(0xffffffffu, v, o);
    v = MAX ? fmaxf(v, t) : v + t;
  }
  if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
  __syncthreads();
  v = (threadIdx.x & 31) < NT / 32 ? sh[threadIdx.x & 31] : 0.f;
#pragma unroll
  for (int o = 16; o; o >>= 1) {
    const float t = __shfl_xor_sync(0xffffffffu, v, o);
    v = MAX ? fmaxf(v, t) : v + t;
  }
  return v;
}

__device__ __forceinline__ float4 ld4h(const __half* p) {
  const uint2 u = *reinterpret_cast<const uint2*>(p);
  const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
  const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
  return make_float4(a.x, a.y, b.x, b.y);
}

template <typename T>
__device__ __forceinline__ float4 ld4(const T* p);
template <>
__device__ __forceinline__ float4 ld4<float>(const float* p) { return *reinterpret_cast<const float4*>(p); }
template <>
__device__ __forceinline__ float4 ld4<__half>(const __half* p) { return ld4h(p); }

__device__ __forceinline__ float amax4(float4 v) {
  return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
}

__device__ __forceinline__ uint32_t pack4(float4 v, float inv) {
  const int a = __float2int_rn(v.x * inv), b = __float2int_rn(v.y * inv), c = __float2int_rn(v.z * inv),
            d = __float2int_rn(v.w * inv);
  return (uint32_t)(a & 255) | ((uint32_t)(b & 255) << 8) | ((uint32_t)(c & 255) << 16) | ((uint32_t)d << 24);
}

// quantize the row held in v (NT threads x MAXV float4) into q / s
__device__ __forceinline__ void quant_row(const float4 (&v)[MAXV], float mx, int8_t* q, float* s, long long r, int d,
                                          float* sh) {
  mx = block_all<true>(mx, sh);
  const float inv = mx > 0.f ? 127.f / mx : 0.f;
  if (threadIdx.x == 0) s[r] = mx / 127.f;
  uint32_t* qr = reinterpret_cast<uint32_t*>(q + r * d);
#pragma unroll
  for (int i = 0; i < MAXV; ++i) {
    const int c = (i * NT + threadIdx.x) * 4;
    if (c < d) qr[c >> 2] = pack4(v[i], inv);
  }
}

__global__ void __launch_bounds__(NT) adaln_q8_kernel(const float* __restrict__ x, long long ldx,
                                                      const float* __restrict__ sc, const float* __restrict__ sf,
                                                      long long sld, int srows, float eps, float* __restrict__ out,
                                                      long long ldo, int8_t* __restrict__ q, float* __restrict__ s,
                                                      int d) {
  __shared__ float sh1[NT / 32], sh2[NT / 32];
  const long long r = blockIdx.x;
  const float* xr = x + r * ldx;
  float4 v[MAXV];
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < MAXV; ++i) {
    const int c = (i * NT + threadIdx.x) * 4;
    if (c < d) {
      v[i] = *reinterpret_cast<const float4*>(xr + c);
      ss += v[i].x * v[i].x + v[i].y * v[i].y + v[i].z * v[i].z + v[i].w * v[i].w;
    }
  }
  ss = block_all<false>(ss, sh1);
  const float rs = rsqrtf(ss / d + eps);
  const long long sr = (r / srows) * sld;
  float mx = 0.f;
#pragma unroll
  for (int i = 0; i < MAXV; ++i) {
    const int c = (i * NT + threadIdx.x) * 4;
    if (c < d) {
      const float4 a = *reinterpret_cast<const float4*>(sc + sr + c);
      const float4 b = *reinterpret_cast<const float4*>(sf + sr + c);
      float4 y;
      y.x = v[i].x * rs * (1.f + a.x) + b.x;
      y.y = v[i].y * rs * (1.f + a.y) + b.y;
      y.z = v[i].z * rs * (1.f + a.z) + b.z;
      y.w = v[i].w * rs * (1.f + a.w) + b.w;
      v[i] = y;
      mx = fmaxf(mx, amax4(y));
      if (out) *reinterpret_cast<float4*>(out + r * ldo + c) = y;
    }
  }
  quant_row(v, mx, q, s, r, d, sh2);
}

__device__ __forceinline__ float gelu_tanh(float x) {
  return 0.5f * x * (1.f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}

__global__ void __launch_bounds__(NT) gelu_q8_kernel(const __half* __restrict__ h, long long ldh,
                                                     int8_t* __restrict__ q, float* __restrict__ s, int d) {
  __shared__ float sh[NT / 32];
  const long long r = blockIdx.x;
  const __half* hr = h + r * ldh;
  float4 v[MAXV];
  float mx = 0.f;
#pragma unroll
  for (int i = 0; i < MAXV; ++i) {
    const int c = (i * NT + threadIdx.x) * 4;
    if (c < d) {
      float4 y = ld4h(hr + c);
      y.x = gelu_tanh(y.x); y.y = gelu_tanh(y.y); y.z = gelu_tanh(y.z); y.w = gelu_tanh(y.w);
      v[i] = y;
      mx = fmaxf(mx, amax4(y));
    }
  }
  quant_row(v, mx, q, s, r, d, sh);
}

__global__ void __launch_bounds__(NT) headgate_q8_kernel(const __half* __restrict__ o, long long ldo,
                                                         const float* __restrict__ g, long long ldg, int dh,
                                                         int8_t* __restrict__ q, float* __restrict__ s, int d) {
  __shared__ float sh[NT / 32];
  const long long r = blockIdx.x;
  const __half* orow = o + r * ldo;
  const float* grow = g + r * ldg;
  float4 v[MAXV];
  float mx = 0.f;
#pragma unroll
  for (int i = 0; i < MAXV; ++i) {
    const int c = (i * NT + threadIdx.x) * 4;
    if (c < d) {            // dh % 4 == 0: the four columns share a head
      const float gate = 2.f / (1.f + __expf(-grow[c / dh]));
      float4 y = ld4h(orow + c);
      y.x *= gate; y.y *= gate; y.z *= gate; y.w *= gate;
      v[i] = y;
      mx = fmaxf(mx, amax4(y));
    }
  }
  quant_row(v, mx, q, s, r, d, sh);
}

template <typename T>
__global__ void resid_kernel(float* __restrict__ x, long long ldx, const T* __restrict__ p, long long ldp,
                             const float* __restrict__ bias, const float* __restrict__ g, long long gld, int grows,
                             long long m, int d) {
  const int dv = d >> 2;
  const long long n = m * dv;
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
    const long long r = i / dv;
    const int c = (int)(i - r * dv) << 2;
    float4 y = ld4<T>(p + r * ldp + c);
    if (bias) {
      const float4 b = *reinterpret_cast<const float4*>(bias + c);
      y.x += b.x; y.y += b.y; y.z += b.z; y.w += b.w;
    }
    float4* xp = reinterpret_cast<float4*>(x + r * ldx + c);
    float4 a = *xp;
    if (g) {
      const float4 w = *reinterpret_cast<const float4*>(g + (r / grows) * gld + c);
      a.x += w.x * y.x; a.y += w.y * y.y; a.z += w.z * y.z; a.w += w.w * y.w;
    } else {
      a.x += y.x; a.y += y.y; a.z += y.z; a.w += y.w;
    }
    *xp = a;
  }
}

template <typename T>
__global__ void sumsq_kernel(const T* __restrict__ t, long long ld, float* __restrict__ ss, int m, int n) {
  const int lane = threadIdx.x & 31;
  const long long r = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (r >= m) return;
  const T* tr = t + r * ld;
  float a = 0.f;
  for (int c = lane * 4; c < n; c += 128) {
    const float4 v = ld4<T>(tr + c);
    a += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
  if (lane == 0) ss[r] = a;
}

struct NormRopeArgs {
  const void* t;          // [m, H*D] fp16 or fp32, row stride ld
  long long ld;
  const float* ss;        // [m] all-reduced sums of squares
  const float* w;         // [H*D] norm weight
  __half* out;            // chunked [1, H, len, D] blocks of mq rows
  int mq;
};

template <typename T>
__device__ __forceinline__ void norm_rope_one(const NormRopeArgs& a, const float* rot, long long r, int m, int nh,
                                              int dh, float inv_inner, float eps) {
  const int mq = a.mq;
  const T* tr = static_cast<const T*>(a.t) + r * a.ld;
  const float rq = rsqrtf(a.ss[r] * inv_inner + eps);
  const long long c0 = (r / mq) * mq;
  const long long len = (m - c0) < mq ? (m - c0) : mq;
  const int half = dh >> 1;
  const int pairs = nh * half;
  for (int p = threadIdx.x; p < pairs; p += blockDim.x) {
    const int h = p / half, j = p - h * half;
    const int c1 = h * dh + j, c2 = c1 + half;
    const float n1 = float(tr[c1]) * rq * a.w[c1], n2 = float(tr[c2]) * rq * a.w[c2];
    float o1 = n1, o2 = n2;
    if (rot) {
      const float4 m4 = *reinterpret_cast<const float4*>(rot + (r * pairs + p) * 4);   // [[r00, r01], [r10, r11]]
      o1 = m4.x * n1 + m4.y * n2;
      o2 = m4.z * n1 + m4.w * n2;
    }
    __half* o = a.out + c0 * nh * dh + (long long)h * len * dh + (r - c0) * dh;
    o[j] = __float2half_rn(o1);
    o[j + half] = __float2half_rn(o2);
  }
}

template <typename T>
__global__ void norm_rope_kernel(NormRopeArgs a, NormRopeArgs b, int two, const float* __restrict__ rot, int m,
                                 int nh, int dh, float inv_inner, float eps) {
  const long long r = blockIdx.x;
  norm_rope_one<T>(a, rot, r, m, nh, dh, inv_inner, eps);
  if (two) norm_rope_one<T>(b, rot, r, m, nh, dh, inv_inner, eps);
}

int err() { return cudaGetLastError() == cudaSuccess ? 0 : 5; }

}  // namespace

// x [m, d] fp32 (row stride ldx); scale / shift: rows of d floats, row stride sld, one row per srows rows of x.
// out (nullable) [m, d] fp32, row stride ldo; q [m, d] int8 contiguous; s [m].  d % 4 == 0, d <= 8192.
extern "C" int t10_adaln_q8(const float* x, long long ldx, const float* scale, const float* shift, long long sld,
                            int srows, float eps, float* out, long long ldo, int8_t* q, float* s, int m, int d,
                            void* stream) {
  if (m <= 0) return 0;
  if (d % 4 || d > NT * 4 * MAXV || srows <= 0) return 3;
  adaln_q8_kernel<<<m, NT, 0, static_cast<cudaStream_t>(stream)>>>(x, ldx, scale, shift, sld, srows, eps, out, ldo,
                                                                    q, s, d);
  return err();
}

// h [m, d] fp16 (row stride ldh) -> gelu_tanh -> q [m, d] int8, s [m].
extern "C" int t10_gelu_q8(const __half* h, long long ldh, int8_t* q, float* s, int m, int d, void* stream) {
  if (m <= 0) return 0;
  if (d % 4 || d > NT * 4 * MAXV) return 3;
  gelu_q8_kernel<<<m, NT, 0, static_cast<cudaStream_t>(stream)>>>(h, ldh, q, s, d);
  return err();
}

// o [m, d] fp16 (row stride ldo), g [m, d/dh] fp32 gate logits (row stride ldg) -> per-row int8 of
// o * 2 * sigmoid(g[c / dh]): q [m, d], s [m].  dh % 4 == 0, d <= 8192.
extern "C" int t10_headgate_q8(const __half* o, long long ldo, const float* g, long long ldg, int dh, int8_t* q,
                               float* s, int m, int d, void* stream) {
  if (m <= 0) return 0;
  if (d % 4 || dh % 4 || d % dh || d > NT * 4 * MAXV) return 3;
  headgate_q8_kernel<<<m, NT, 0, static_cast<cudaStream_t>(stream)>>>(o, ldo, g, ldg, dh, q, s, d);
  return err();
}

// x [m, d] fp32 += g * (p + bias); p fp16 (p_fp16) or fp32, row stride ldp; bias [d] or null; g rows of d floats
// (row stride gld, one per grows rows of x) or null (gate 1).
extern "C" int t10_resid(float* x, long long ldx, const void* p, long long ldp, int p_fp16, const float* bias,
                         const float* g, long long gld, int grows, long long m, int d, void* stream) {
  if (m <= 0) return 0;
  if (d % 4 || grows <= 0) return 3;
  const long long n = m * (d / 4);
  const int threads = 256;
  const int blocks = (int)((n + threads - 1) / threads < 4096 ? (n + threads - 1) / threads : 4096);
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  if (p_fp16)
    resid_kernel<__half><<<blocks, threads, 0, st>>>(x, ldx, static_cast<const __half*>(p), ldp, bias, g, gld, grows,
                                                     m, d);
  else
    resid_kernel<float><<<blocks, threads, 0, st>>>(x, ldx, static_cast<const float*>(p), ldp, bias, g, gld, grows, m,
                                                    d);
  return err();
}

// ss[r] = sum_c t[r, c]^2; t [m, n] fp16 / fp32, row stride ld, n % 4 == 0.
extern "C" int t10_sumsq(const void* t, long long ld, int t_fp16, float* ss, int m, int n, void* stream) {
  if (m <= 0) return 0;
  if (n % 4) return 3;
  const int warps = 8;
  dim3 grid((m + warps - 1) / warps), block(32 * warps);
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  if (t_fp16)
    sumsq_kernel<__half><<<grid, block, 0, st>>>(static_cast<const __half*>(t), ld, ss, m, n);
  else
    sumsq_kernel<float><<<grid, block, 0, st>>>(static_cast<const float*>(t), ld, ss, m, n);
  return err();
}

// out = rope(t * rsqrt(ss / inner + eps) * w) in fp16, [1, nh, len, dh] blocks of mq rows (mq2 for out2).  rot: [m, nh, dh/2, 2, 2]
// fp32 contiguous (split-half rope; null: no rope).  With two, t2 / ss2 / w2 / out2 get the same treatment and rope
// table in the same launch (self-attention's q and k).
extern "C" int t10_norm_rope(const void* t, long long ld, const float* ss, const float* w, __half* out,
                             const void* t2, long long ld2, const float* ss2, const float* w2, __half* out2, int two,
                             int t_fp16, const float* rot, int m, int nh, int dh, int mq, int mq2, float inner,
                             float eps, void* stream) {
  if (m <= 0) return 0;
  if (dh % 2 || mq <= 0 || mq2 <= 0) return 3;
  NormRopeArgs a{t, ld, ss, w, out, mq}, b{t2, ld2, ss2, w2, out2, mq2};
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  if (t_fp16)
    norm_rope_kernel<__half><<<m, 256, 0, st>>>(a, b, two, rot, m, nh, dh, 1.f / inner, eps);
  else
    norm_rope_kernel<float><<<m, 256, 0, st>>>(a, b, two, rot, m, nh, dh, 1.f / inner, eps);
  return err();
}
