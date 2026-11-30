#!/bin/bash
# Build the row-softmax kernel for sm_60 (Pascal P100).  Without it the nodes use torch.softmax (same output, slower).
#   NVCC=/path/to/nvcc kernels/build.sh
set -eu
cd "$(dirname "$(readlink -f "$0")")"
"${NVCC:-nvcc}" -arch=sm_60 -cubin -O3 -DHYBRID -DMINB=2 -DFASTDIV -o p100_softmax_rows.cubin p100_softmax_rows.cu
echo "built $(pwd)/p100_softmax_rows.cubin"
