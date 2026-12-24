#!/usr/bin/env bash
# Builds t10_int8.so for sm_75 (the int8 GEMM and row quantizer, t10_int8.cu, and the fused elementwise kernels,
# t10_fused.cu).  CUTLASS_DIR: a CUTLASS checkout or copy whose include/ has cutlass/ and cute/
# (2.x API; tested with the 4.5 headers FlashInfer ships).  CUDA 12.x nvcc.
set -e
cd "$(dirname "$0")"
: "${CUTLASS_DIR:?set CUTLASS_DIR to a CUTLASS tree (its include/ holds cutlass/)}"
NVCC=${NVCC:-/usr/local/cuda-12.9/bin/nvcc}
$NVCC -O3 -std=c++17 -arch=sm_75 -shared -Xcompiler -fPIC --expt-relaxed-constexpr \
  -I"$CUTLASS_DIR/include" -I. -o t10_int8.so t10_int8.cu t10_fused.cu
echo built "$(pwd)/t10_int8.so"
