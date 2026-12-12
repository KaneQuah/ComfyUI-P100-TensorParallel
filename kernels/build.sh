#!/bin/bash
# Build the sm_60 (Pascal P100) kernels.  Without them the nodes fall back to torch / comfy_kitchen (same output, slower).
#   NVCC=/path/to/nvcc kernels/build.sh
set -eu
cd "$(dirname "$(readlink -f "$0")")"
"${NVCC:-nvcc}" -arch=sm_60 -cubin -O3 -DHYBRID -DMINB=2 -DFASTDIV -o p100_softmax_rows.cubin p100_softmax_rows.cu
echo "built $(pwd)/p100_softmax_rows.cubin"
"${NVCC:-nvcc}" -arch=sm_60 -cubin -O3 -o p100_na3d.cubin p100_na3d.cu
echo "built $(pwd)/p100_na3d.cubin"
