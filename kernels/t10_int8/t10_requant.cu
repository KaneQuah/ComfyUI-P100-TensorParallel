// Q8_0 weight rows -> int8 rows with one fp32 scale per row, in one kernel (shard build, int8=on).
//
// Bit-identical to the torch path it replaces (t10_int8.quantize_weight(_Q8.w16())):
//   w = fp16(d * x)                      per 32-weight block: fp16 scale d, int8 x; fp16 product (ComfyUI-GGUF's)
//   s = max(max|w|, 1e-30) * (1 / 127)   torch divides by a scalar through its reciprocal
//   q = clamp(rint(w / s), -127, 127)    IEEE division, round half to even (NaN -> 0, as torch's cast)
// That path runs ~8 elementwise kernels over fp32 copies of each weight (1.4 s per card for the 48 blocks); this one
// reads the Q8_0 bytes twice and writes the int8 once.
// Also t10_q8_dequant: Q8_0 -> fp32 / fp16 weights in one pass (see dequant_kernel).
// Build: build.sh (no CUTLASS).  Entry points return 0 or a nonzero error code.
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

constexpr int NT = 256;

__device__ __forceinline__ float wval(const uint8_t* blk, float d, int j) {
  return __half2float(__float2half_rn(d * static_cast<float>(static_cast<int8_t>(blk[2 + j]))));
}

__device__ __forceinline__ float blk_scale(const uint8_t* blk) {
  __half h;
  *reinterpret_cast<uint16_t*>(&h) = static_cast<uint16_t>(blk[0] | (blk[1] << 8));
  return __half2float(h);
}

__global__ void requant_kernel(const uint8_t* __restrict__ q8, int nb, int8_t* __restrict__ q,
                               float* __restrict__ s) {
  __shared__ float sh[NT / 32];
  __shared__ float s_row;
  const int row = blockIdx.x;
  const uint8_t* r = q8 + static_cast<long long>(row) * nb * 34;
  // thread t handles weight j = t % 32 of blocks t / 32, t / 32 + NT / 32, ...: neighbouring threads read
  // neighbouring bytes
  const int j = threadIdx.x & 31, b0 = threadIdx.x >> 5;
  float m = 0.f;
  for (int b = b0; b < nb; b += NT / 32) {
    const uint8_t* blk = r + b * 34;
    m = fmaxf(m, fabsf(wval(blk, blk_scale(blk), j)));
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  if (j == 0) sh[b0] = m;
  __syncthreads();
  if (threadIdx.x == 0) {
    float v = sh[0];
#pragma unroll
    for (int k = 1; k < NT / 32; ++k) v = fmaxf(v, sh[k]);
    v = fmaxf(v, 1e-30f) * (1.0f / 127.0f);
    s_row = v;
    s[row] = v;
  }
  __syncthreads();
  const float sc = s_row;
  int8_t* out = q + static_cast<long long>(row) * nb * 32;
  for (int b = b0; b < nb; b += NT / 32) {
    const uint8_t* blk = r + b * 34;
    const float w = wval(blk, blk_scale(blk), j);
    const float v = rintf(__fdiv_rn(w, sc));
    // NaN (an overflowed fp16 product: inf / inf) becomes 0, as torch's clamp + int8 cast leaves it
    out[b * 32 + j] = isnan(v) ? int8_t(0) : static_cast<int8_t>(fminf(fmaxf(v, -127.f), 127.f));
  }
}

// Q8_0 -> fp32 (or fp16) weights in one pass: w = fp16(d * x), stored as fp32 (or fp16), the values of
// _Q8.w16().float() (_Q8.w16()), which take a broadcast fp16 multiply plus a cast through an fp16 copy.  The
// audio-token linears (126 rows on the exact fp32 path) dequantize their weights on every call.
template <bool F32>
__global__ void dequant_kernel(const uint8_t* __restrict__ q8, long long nblocks, void* __restrict__ out) {
  const long long i = static_cast<long long>(blockIdx.x) * (NT / 32) + (threadIdx.x >> 5);   // a 32-weight block
  if (i >= nblocks) return;
  const int j = threadIdx.x & 31;
  const uint8_t* blk = q8 + i * 34;
  const __half w = __float2half_rn(blk_scale(blk) * static_cast<float>(static_cast<int8_t>(blk[2 + j])));
  if (F32)
    static_cast<float*>(out)[i * 32 + j] = __half2float(w);
  else
    static_cast<__half*>(out)[i * 32 + j] = w;
}

}  // namespace

// q8: [n, k/32 * 34] bytes (rows contiguous); q: [n, k] int8; s: [n] fp32.
extern "C" int t10_q8_requant(const void* q8, int n, int k, void* q, float* s, void* stream) {
  if (n <= 0) return 0;
  if (k % 32) return 3;
  requant_kernel<<<n, NT, 0, static_cast<cudaStream_t>(stream)>>>(static_cast<const uint8_t*>(q8), k / 32,
                                                                   static_cast<int8_t*>(q), s);
  const cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : static_cast<int>(e);
}

// q8: [n, k/32 * 34] bytes (rows contiguous); out: [n, k] fp32 (f32 != 0) or fp16.
extern "C" int t10_q8_dequant(const void* q8, int n, int k, void* out, int f32, void* stream) {
  if (n <= 0) return 0;
  if (k % 32) return 3;
  const long long nb = static_cast<long long>(n) * (k / 32);
  const unsigned grid = static_cast<unsigned>((nb + NT / 32 - 1) / (NT / 32));
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  if (f32)
    dequant_kernel<true><<<grid, NT, 0, st>>>(static_cast<const uint8_t*>(q8), nb, out);
  else
    dequant_kernel<false><<<grid, NT, 0, st>>>(static_cast<const uint8_t*>(q8), nb, out);
  const cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : static_cast<int>(e);
}
