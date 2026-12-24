// int8 tensor-core linear for Turing (sm_75): D[m, n] = (sum_k A[m, k] B[n, k]) * sa[m] * sb[n] (+ bias[n]).
//
// A is the activation, quantized per row (token) by t10_i8_quant_rows; B is the weight, int8 per output channel.
// The GEMM is sgl-kernel's CUTLASS int8_scaled_mm (csrc/gemm/int8_gemm_kernel.cu, Apache-2.0: the sm75 tile
// dispatch and the per-row/per-col scale epilogue in cutlass_extensions/, from TensorRT-LLM), without the torch
// dependency so it builds into a plain shared library called through ctypes.
// Build: build.sh (needs CUTLASS headers).  Every entry point returns 0 or a nonzero error code.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include <cutlass/cutlass.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cutlass/epilogue/threadblock/epilogue_with_visitor.h>
#include <cutlass/gemm/device/gemm.h>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/numeric_types.h>

#include "cutlass_extensions/epilogue/epilogue_per_row_per_col_scale.h"
#include "cutlass_extensions/gemm/gemm_universal_base_compat.h"
#include "cutlass_extensions/gemm/gemm_with_epilogue_visitor.h"

#define T10_C ,

template <typename ElementOutput, typename ThreadblockShape, typename WarpShape, int NumStages>
static int scaled_mm(int m, int n, int k, const int8_t* a, int64_t lda, const int8_t* b, int64_t ldb, const float* sa,
                     const float* sb, const void* bias, void* out, int64_t ldd, cudaStream_t stream) {
  using ArchTag = cutlass::arch::Sm75;
  using InstructionShape = cutlass::gemm::GemmShape<8, 8, 16>;
  using ElementAccumulator = int32_t;
  using ElementCompute = float;
  using OperatorClass = cutlass::arch::OpClassTensorOp;
  using ThreadblockSwizzle = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<8>;
  using DefaultGemmConf = cutlass::gemm::device::DefaultGemmConfiguration<OperatorClass, ArchTag, int8_t, int8_t,
                                                                          ElementOutput, ElementCompute>;
  using EpilogueOutputOp = typename DefaultGemmConf::EpilogueOutputOp;
  using GemmKernel_ = typename cutlass::gemm::kernel::DefaultGemm<
      int8_t, cutlass::layout::RowMajor, DefaultGemmConf::kAlignmentA, int8_t, cutlass::layout::ColumnMajor,
      DefaultGemmConf::kAlignmentB, ElementOutput, cutlass::layout::RowMajor, ElementAccumulator, OperatorClass,
      ArchTag, ThreadblockShape, WarpShape, InstructionShape, EpilogueOutputOp, ThreadblockSwizzle, NumStages, true,
      typename DefaultGemmConf::Operator>::GemmKernel;
  using AlphaColTileIterator = cutlass::epilogue::threadblock::PredicatedTileIterator<
      cutlass::epilogue::threadblock::OutputTileOptimalThreadMap<
          typename GemmKernel_::Epilogue::OutputTileIterator::ThreadMap::Shape,
          typename GemmKernel_::Epilogue::OutputTileIterator::ThreadMap::Count,
          GemmKernel_::Epilogue::OutputTileIterator::ThreadMap::kThreads,
          GemmKernel_::Epilogue::OutputTileIterator::kElementsPerAccess, cutlass::sizeof_bits<ElementOutput>::value>,
      ElementCompute>;
  using EpilogueVisitor = typename cutlass::epilogue::threadblock::EpilogueVisitorPerRowPerCol<
      ThreadblockShape, GemmKernel_::kThreadCount, AlphaColTileIterator,
      typename GemmKernel_::Epilogue::OutputTileIterator, ElementAccumulator, ElementCompute, EpilogueOutputOp>;
  using Epilogue = typename cutlass::epilogue::threadblock::EpilogueWithVisitorFromExistingEpilogue<
      EpilogueVisitor, typename GemmKernel_::Epilogue>::Epilogue;
  using GemmKernel =
      cutlass::gemm::kernel::GemmWithEpilogueVisitor<typename GemmKernel_::Mma, Epilogue, ThreadblockSwizzle>;
  using Gemm = cutlass::gemm::device::GemmUniversalBaseCompat<GemmKernel>;

  Gemm gemm_op;
  typename EpilogueOutputOp::Params linear_scaling;
  typename EpilogueVisitor::Arguments visitor_args{linear_scaling};
  typename Gemm::Arguments args{{m, n, k},
                                {const_cast<int8_t*>(a), lda},
                                {const_cast<int8_t*>(b), ldb},
                                {const_cast<float*>(sb), 0},
                                {const_cast<float*>(sa), 0},
                                {static_cast<ElementOutput*>(const_cast<void*>(bias)), 0},
                                {static_cast<ElementOutput*>(out), ldd},
                                visitor_args};
  if (gemm_op.get_workspace_size(args) != 0) return 2;
  if (gemm_op.can_implement(args) != cutlass::Status::kSuccess) return 3;
  if (gemm_op(args, nullptr, stream) != cutlass::Status::kSuccess) return 4;
  return cudaGetLastError() == cudaSuccess ? 0 : 5;
}

// tile choice by M: cfg 0 = sgl-kernel's sm75 dispatch plus 256x128 from 2048 rows; 1..4 = one fixed tile for
// every M (for tuning)
template <typename ElementOutput>
static int dispatch(int cfg, int m, int n, int k, const int8_t* a, int64_t lda, const int8_t* b, int64_t ldb,
                    const float* sa, const float* sb, const void* bias, void* out, int64_t ldd, cudaStream_t s) {
  using cutlass::gemm::GemmShape;
#define T10_MM(TB, WP) scaled_mm<ElementOutput, TB, WP, 2>(m, n, k, a, lda, b, ldb, sa, sb, bias, out, ldd, s)
  switch (cfg) {
    case 1: return T10_MM(GemmShape<128 T10_C 256 T10_C 64>, GemmShape<64 T10_C 64 T10_C 64>);
    case 2: return T10_MM(GemmShape<256 T10_C 128 T10_C 64>, GemmShape<64 T10_C 64 T10_C 64>);
    case 3: return T10_MM(GemmShape<128 T10_C 128 T10_C 64>, GemmShape<64 T10_C 64 T10_C 64>);
    case 4: return T10_MM(GemmShape<128 T10_C 128 T10_C 128>, GemmShape<64 T10_C 64 T10_C 64>);
    default: break;
  }
  if (m <= 32) return T10_MM(GemmShape<32 T10_C 128 T10_C 64>, GemmShape<32 T10_C 64 T10_C 64>);
  if (m <= 64) return T10_MM(GemmShape<64 T10_C 128 T10_C 128>, GemmShape<64 T10_C 64 T10_C 64>);
  if (m <= 256) return T10_MM(GemmShape<128 T10_C 128 T10_C 128>, GemmShape<64 T10_C 64 T10_C 64>);
  // added: 256x128 from 2048 rows (T10, 100 W: 15.3 vs 16.6 ms at 14080x4096x8192, 3.6 vs 4.1 at 3520 rows)
  if (m >= 2048) return T10_MM(GemmShape<256 T10_C 128 T10_C 64>, GemmShape<64 T10_C 64 T10_C 64>);
  return T10_MM(GemmShape<128 T10_C 128 T10_C 64>, GemmShape<64 T10_C 64 T10_C 64>);
#undef T10_MM
}

// a [m, k] int8 row-major (stride lda), b [n, k] int8 row-major (= column-major [k, n], stride ldb), sa [m], sb [n]
// fp32, bias [n] fp16 or null, out [m, n] fp16 (stride ldd).  k must be a multiple of 16, n of 8, pointers
// 16-byte aligned.
// cfg: 0 = default tiles, 1..4 fixed tiles (see dispatch).  fp16 output only: the fp32 store came out wrong for the
// 32x128x64 and 128x128x64 tiles (tests/gpu_test_t10_int8.py), so it was dropped; callers cast.
extern "C" int t10_i8_gemm(int m, int n, int k, const int8_t* a, long long lda, const int8_t* b, long long ldb,
                           const float* sa, const float* sb, const void* bias, void* out, long long ldd,
                           int cfg, void* stream) {
  return dispatch<cutlass::half_t>(cfg, m, n, k, a, lda, b, ldb, sa, sb, bias, out, ldd,
                                   static_cast<cudaStream_t>(stream));
}

// ---------------------------------------------------------------- activation quantization, one warp a row
// x [m, k] (row stride ldx, fp32 or fp16) -> q [m, k] int8 (row stride k), s [m] fp32: x[r] ~ s[r] q[r], s = max|x[r]|/127.
// smooth (optional, [k] fp32): x[r, c] * smooth[c] is quantized instead (SmoothQuant's 1/s folded in here).
template <typename T>
__device__ __forceinline__ float4 ld4(const T* p);
template <>
__device__ __forceinline__ float4 ld4<float>(const float* p) { return *reinterpret_cast<const float4*>(p); }
template <>
__device__ __forceinline__ float4 ld4<__half>(const __half* p) {
  const uint2 u = *reinterpret_cast<const uint2*>(p);
  const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
  const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
  return make_float4(a.x, a.y, b.x, b.y);
}

template <typename T>
__global__ void quant_rows_kernel(const T* __restrict__ x, long long ldx, const float* __restrict__ smooth,
                                  int8_t* __restrict__ q, float* __restrict__ s, int m, int k) {
  const int lane = threadIdx.x & 31;
  const long long r = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (r >= m) return;
  const T* xr = x + r * ldx;
  float mx = 0.f;
  for (int c = lane * 4; c < k; c += 128) {
    float4 v = ld4<T>(xr + c);
    if (smooth) {
      const float4 w = *reinterpret_cast<const float4*>(smooth + c);
      v.x *= w.x; v.y *= w.y; v.z *= w.z; v.w *= w.w;
    }
    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
  }
#pragma unroll
  for (int d = 16; d; d >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, d));
  const float inv = mx > 0.f ? 127.f / mx : 0.f;
  if (lane == 0) s[r] = mx / 127.f;
  uint32_t* qr = reinterpret_cast<uint32_t*>(q + r * k);
  for (int c = lane * 4; c < k; c += 128) {
    float4 v = ld4<T>(xr + c);
    if (smooth) {
      const float4 w = *reinterpret_cast<const float4*>(smooth + c);
      v.x *= w.x; v.y *= w.y; v.z *= w.z; v.w *= w.w;
    }
    const int a = __float2int_rn(v.x * inv), b = __float2int_rn(v.y * inv), cc = __float2int_rn(v.z * inv),
              d = __float2int_rn(v.w * inv);
    qr[c >> 2] = (uint32_t)(a & 255) | ((uint32_t)(b & 255) << 8) | ((uint32_t)(cc & 255) << 16) | ((uint32_t)d << 24);
  }
}

// k must be a multiple of 4; x rows 16-byte (fp32) / 8-byte (fp16) aligned.
extern "C" int t10_i8_quant_rows(const void* x, long long ldx, int x_fp32, const float* smooth, int8_t* q, float* s,
                                 int m, int k, void* stream) {
  if (m <= 0) return 0;
  const int warps = 8;
  dim3 grid((m + warps - 1) / warps), block(32 * warps);
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  if (x_fp32)
    quant_rows_kernel<float><<<grid, block, 0, st>>>(static_cast<const float*>(x), ldx, smooth, q, s, m, k);
  else
    quant_rows_kernel<__half><<<grid, block, 0, st>>>(static_cast<const __half*>(x), ldx, smooth, q, s, m, k);
  return cudaGetLastError() == cudaSuccess ? 0 : 5;
}
