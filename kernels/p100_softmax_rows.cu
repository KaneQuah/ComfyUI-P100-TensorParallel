// Row softmax for fp16 rows that are too long for torch's shared-memory kernel, read once and written once.
//
// torch.softmax on a [rows, n] fp16 tensor with 24512 <= n (48 KB of shared memory per block on sm_60) runs
// cunn_SoftMaxForward: three passes over the row in global memory (max, sum of exp, epilogue), which for H3's
// 38400 keys means 3 reads + 1 write of 77 KB per row and measured ~205 GB/s of useful traffic.  This kernel
// keeps the row in registers (1024 threads x 37.5 elements) and does the same arithmetic in the same order:
//   - element -> thread mapping of ilpReduce: 8-wide vectors at index tid + k*1024 for the part below
//     n - n % 8192, then scalars at n - n % 8192 + tid + i*1024;
//   - per-thread fp32 max (fmaxf) and sum (s + expf(float(x) - max)) in that element order;
//   - cuda_utils::BlockReduce: warp shuffle-down 16..1, lane 0 -> shared[warp], warp 0 shuffles again;
//   - epilogue half(expf(float(x) - max) / sum), IEEE division, round-to-nearest.
// so the output is meant to be bit-identical to torch.softmax (tests/gpu_test_softmax_rows.py checks it).
// It reproduces the arithmetic order of PyTorch's cunn_SoftMaxForward (BSD-3-Clause; credited in the README).
// Variants (macros), all with the same arithmetic order:
//   CACHE_EXP  keeps the fp32 exps from the sum pass instead of recomputing them (same values, fewer SFU ops);
//   MINB=2     __launch_bounds__(1024, 2): two blocks per SM (32 registers), so one row loads while another computes;
//   HYBRID     the last 8-wide vector and the scalar tail live in dynamic shared memory instead of registers
//              (128 + 16*1024 + 2*(n % 8192) bytes), which is what lets MINB=2 fit without spilling;
//   FASTDIV    x / sum as q = x*r, q += fma(-q, sum, x)*r with r = 1/sum rounded once per row (Markstein's
//              correction); div_check() tests it against IEEE division bit for bit.
//
// Build (no fast-math, as torch is built): kernels/build.sh, which runs
//   nvcc -arch=sm_60 -cubin -O3 -DHYBRID -DMINB=2 -DFASTDIV -o p100_softmax_rows.cubin p100_softmax_rows.cu
// Measured on a P100, 8192 rows of 38400 keys: torch 5.74 ms; registers only 3.7-4.0; CACHE_EXP no gain; MINB=2 with
// register spills 5.05; HYBRID + MINB=2 3.63; + FASTDIV 2.97 (the build above; FASTDIV matched IEEE division in
// every one of 8.9e11 quotients tried).
#include <cuda_fp16.h>
#include <cfloat>

#define BS 1024
#define ILP 8
#define MAXV 4   // 8-wide vectors per thread: n < 5 * 8192
#define MAXT 8   // scalar tail per thread: n % 8192 < 8 * 1024
#ifndef MINB
#define MINB 1
#endif

__device__ __forceinline__ float fast_div(float a, float b, float r) {
    const float q = a * r;
    return fmaf(fmaf(-q, b, a), r, q);
}
#ifdef FASTDIV
#define DIV(a) fast_div((a), s, rs)
#else
#define DIV(a) ((a) / s)
#endif

__device__ __forceinline__ float max_op(float a, float b) { return a < b ? b : a; }   // torch's Max::combine

template <bool SUM>
__device__ __forceinline__ float warp_reduce(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float w = __shfl_down_sync(0xffffffffu, v, o, 32);
        v = SUM ? v + w : max_op(v, w);
    }
    return v;
}

template <bool SUM>
__device__ __forceinline__ float block_reduce(float v, float* sh) {
    const int tid = threadIdx.x, lid = tid & 31, wid = tid >> 5;
    v = warp_reduce<SUM>(v);
    __syncthreads();
    if (lid == 0) sh[wid] = v;
    __syncthreads();
    v = (tid < BS / 32) ? sh[lid] : (SUM ? 0.f : -FLT_MAX);
    if (wid == 0) v = warp_reduce<SUM>(v);
    if (tid == 0) sh[0] = v;   // blockReduceWarp's broadcast
    __syncthreads();
    return sh[0];
}

extern "C" __global__ void __launch_bounds__(BS, MINB)
softmax_rows_f16(const __half* in, __half* out, int n)   // in == out is fine: every element stays with one thread
{
#ifdef HYBRID
    extern __shared__ uint4 dsm[];
    float* sh = reinterpret_cast<float*>(dsm);                    // 32 floats for the block reductions
    uint4* sv = dsm + 8;                                          // vector MAXV-1 of every thread
    __half* st = reinterpret_cast<__half*>(dsm + 8 + BS);         // the scalar tail
#define VEC(k) ((k) == MAXV - 1 ? sv[tid] : v[k])
#define TAIL(i) st[tid + (i) * BS]
#else
    __shared__ float sh[32];
#define VEC(k) v[k]
#define TAIL(i) t[i]
#endif
    const int tid = threadIdx.x;
    in += (long long)blockIdx.x * n;
    out += (long long)blockIdx.x * n;
    const int last = n % (ILP * BS), base = n - last, nvec = base / (ILP * BS);

    uint4 v[MAXV];
    __half t[MAXT];
#pragma unroll
    for (int k = 0; k < MAXV; ++k)
        if (k < nvec) {
            const uint4 x = reinterpret_cast<const uint4*>(in)[tid + k * BS];
#ifdef HYBRID
            if (k == MAXV - 1) sv[tid] = x; else
#endif
            v[k] = x;
        }
#pragma unroll
    for (int i = 0; i < MAXT; ++i)
        if (base + tid + i * BS < n) TAIL(i) = in[base + tid + i * BS];

    float m = -FLT_MAX;
#pragma unroll
    for (int k = 0; k < MAXV; ++k)
        if (k < nvec) {
            const uint4 x = VEC(k);
            const __half* h = reinterpret_cast<const __half*>(&x);
#pragma unroll
            for (int j = 0; j < ILP; ++j) m = fmaxf(m, __half2float(h[j]));
        }
#pragma unroll
    for (int i = 0; i < MAXT; ++i)
        if (base + tid + i * BS < n) m = fmaxf(m, __half2float(TAIL(i)));
    m = block_reduce<false>(m, sh);

    float s = 0.f;
#ifdef CACHE_EXP
    float ev[MAXV * ILP], et[MAXT];
#endif
#pragma unroll
    for (int k = 0; k < MAXV; ++k)
        if (k < nvec) {
            const uint4 x = VEC(k);
            const __half* h = reinterpret_cast<const __half*>(&x);
#pragma unroll
            for (int j = 0; j < ILP; ++j) {
                const float e = expf(__half2float(h[j]) - m);
#ifdef CACHE_EXP
                ev[k * ILP + j] = e;
#endif
                s = s + e;
            }
        }
#pragma unroll
    for (int i = 0; i < MAXT; ++i)
        if (base + tid + i * BS < n) {
            const float e = expf(__half2float(TAIL(i)) - m);
#ifdef CACHE_EXP
            et[i] = e;
#endif
            s = s + e;
        }
    s = block_reduce<true>(s, sh);
#ifdef FASTDIV
    const float rs = __frcp_rn(s);
#endif

#pragma unroll
    for (int k = 0; k < MAXV; ++k)
        if (k < nvec) {
            uint4 o;
            const uint4 x = VEC(k);
            const __half* h = reinterpret_cast<const __half*>(&x);
            __half* r = reinterpret_cast<__half*>(&o);
#pragma unroll
            for (int j = 0; j < ILP; ++j) {
#ifdef CACHE_EXP
                r[j] = __float2half(DIV(ev[k * ILP + j]));
#else
                r[j] = __float2half(DIV(expf(__half2float(h[j]) - m)));
#endif
            }
            reinterpret_cast<uint4*>(out)[tid + k * BS] = o;
        }
#pragma unroll
    for (int i = 0; i < MAXT; ++i)
        if (base + tid + i * BS < n) {
#ifdef CACHE_EXP
            out[base + tid + i * BS] = __float2half(DIV(et[i]));
#else
            out[base + tid + i * BS] = __float2half(DIV(expf(__half2float(TAIL(i)) - m)));
#endif
        }
}

// fast_div against IEEE division: every float e with bits in [e0, e0 + count) against each of the ns <= 1024
// divisors in sv; mismatches are counted into *bad.
extern "C" __global__ void div_check(const float* sv, int ns, unsigned e0, unsigned count, unsigned long long* bad)
{
    __shared__ float sd[1024], sr[1024];
    for (int j = threadIdx.x; j < ns; j += blockDim.x) {
        sd[j] = sv[j];
        sr[j] = __frcp_rn(sv[j]);
    }
    __syncthreads();
    unsigned long long nb = 0;
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        const float e = __uint_as_float(e0 + i);
        for (int j = 0; j < ns; ++j)
            nb += __float_as_uint(fast_div(e, sd[j], sr[j])) != __float_as_uint(e / sd[j]);
    }
    if (nb) atomicAdd(bad, nb);
}
