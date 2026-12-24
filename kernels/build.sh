#!/bin/bash
# Build the kernels.  Without them the nodes fall back to torch / comfy_kitchen (same output, slower).
#   NVCC=/path/to/nvcc kernels/build.sh
# p100_*.cubin hold code for sm_60 (P100) and sm_75 (T10 / T4) (fat binaries; cuModuleLoad picks the card's);
# t10_na3d.cubin is the fp16 tensor-core na3d and t10_vae.so the fused LTX-2.5 decoder kernels (t10_vae.py), sm_75 only.  The int8 GEMM library: kernels/t10_int8/build.sh.
set -eu
cd "$(dirname "$(readlink -f "$0")")"
NV="${NVCC:-nvcc}"
ARCHS="-gencode arch=compute_60,code=sm_60 -gencode arch=compute_75,code=sm_75"
"$NV" $ARCHS -fatbin -O3 -DHYBRID -DMINB=2 -DFASTDIV -o p100_softmax_rows.cubin p100_softmax_rows.cu
echo "built $(pwd)/p100_softmax_rows.cubin"
"$NV" $ARCHS -fatbin -O3 -o p100_na3d.cubin p100_na3d.cu
echo "built $(pwd)/p100_na3d.cubin"
"$NV" -arch=sm_75 -cubin -O3 -o t10_na3d.cubin t10_na3d.cu
echo "built $(pwd)/t10_na3d.cubin"
"$NV" -arch=sm_75 -O3 -shared -Xcompiler -fPIC -o t10_vae.so t10_vae.cu
echo "built $(pwd)/t10_vae.so"
