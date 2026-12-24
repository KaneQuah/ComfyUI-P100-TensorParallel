// Fused 3-D neighborhood attention (NATTEN na3d semantics, dilation 1) in fp16 on Turing tensor cores (sm_75).
//
// The tensor-core twin of p100_na3d.cu, for an fp16 LTX-2.5 video VAE on a T10 / T4 (comfy_kitchen's fused na3d
// needs sm_80).  Same blocking: a CTA takes 64 neighbouring queries (a QT x QH x QW block chosen by the caller) of
// one head and streams the union of their windows (the key region) through shared memory, here in chunks of 64
// keys; the next chunk is prefetched into registers while this one computes.  The math is FlashAttention-2 style:
//   - 4 warps, each owning 16 query rows end to end;
//   - S = Q K^T with mma.m16n8k8 (fp16 in, fp32 accumulate), K fragments by ldmatrix from K [key][dim];
//   - NATTEN mask per element (per axis the key lies in the query's window [start, start + len)), online softmax
//     in the exp2 domain in fp32;
//   - P stays in registers: an m16n8 fp32 accumulator tile is exactly the A fragment of the next m16n8k8, so
//     O += P V needs only V's fragments (ldmatrix.trans from V [key][dim]); O accumulates in fp32, O / l at the end;
//   - a warp skips a chunk with no visible key for its 16 rows.
// Launch order (gt > 0): query blocks in groups of gt along t and gh along h, so the CTAs resident at once form a
// compact block of the volume and share more of their keys in L2 (4 MiB on a T10, below what they all stream; the
// K / V loads are ~27% of the time and cost clock under a power cap).  1.07-1.08x for the decoder's 11^3 windows.
// Window per axis (the eager _window_bounds): non-causal with kernel k (already clamped to the axis length L):
// start = min(max(i - k/2, 0), L - k), len = k; causal: start = max(0, i - k + 1), len = i + 1 - start.
// q, k, v, out: (B, T, H, W, NH, 64) fp16, head dim contiguous and 16-byte aligned, other strides in elements.
// Build: kernels/build.sh (nvcc -arch=sm_75 -cubin -O3).
#include <cuda_fp16.h>
#include <cstdint>

#define HD 64      // head dim
#define MQ 64      // queries per CTA
#define KC 64      // keys per chunk
#define NT 128     // threads per CTA: 4 warps x 16 query rows
#define LDS 72     // shared row stride in halves (144 B): the 8 rows an ldmatrix reads fall in distinct banks
#ifndef MINB
#define MINB 2     // CTAs per SM the registers are fitted for (3: 168 registers and a small spill)
#endif

struct Params {
    const __half* q; const __half* k; const __half* v; __half* o;
    long long sb, st, sh, sw, sn;           // q/k/v/o strides in elements (B, T, H, W, NH); head dim stride 1
    int B, T, H, W, NH;
    int KT, KH, KW;                         // kernel per axis (non-causal: clamped to the axis)
    int CT, CH, CW;                         // causal flags
    int QT, QH, QW;                         // query block, QT*QH*QW <= 64
    int nbt, nbh, nbw;                      // query blocks per axis
    float scale_log2;                       // scale * log2(e)
    int gt, gh;                             // grouped launch order (0: w-blocks fastest, then h, t)
};

__device__ __forceinline__ void win(int i, int L, int k, int causal, int& s, int& n) {
    if (causal) { s = max(0, i - k + 1); n = i + 1 - s; }
    else { s = min(max(i - k / 2, 0), L - k); n = k; }
}

__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const __half* p) {
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void ldsm4t(uint32_t (&r)[4], const __half* p) {
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
// c (16x8 fp32) += a (16x8 fp16, row) * b (8x8 fp16, col)
__device__ __forceinline__ void mma1688(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(b0));
}
__device__ __forceinline__ uint32_t pack2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

extern "C" __global__ void __launch_bounds__(NT, MINB) na3d_f16_tc(const Params p) {
    __shared__ __align__(16) __half Ks[KC * LDS];       // K [key][dim]   9 KB
    __shared__ __align__(16) __half Vs[KC * LDS];       // V [key][dim]   9 KB
    __shared__ int Kc[KC];                               // key coords in the region: kt << 20 | kh << 10 | kw; -1 past NK

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, t4 = lane & 3;              // mma fragment row group / column pair

    int bid = blockIdx.x;                                // block -> (b, head, bt, bh, bw)
    int bt, bh, bw;
    if (p.gt > 0) {                                      // grouped: t in groups of gt, in them (h, w) with h in gh
        const int nqb = p.nbt * p.nbh * p.nbw, pid = bid % nqb;
        bid /= nqb;
        int per = p.gt * p.nbh * p.nbw, gid = pid / per, first = gid * p.gt, gs = min(p.nbt - first, p.gt);
        int r = pid - gid * per;
        bt = first + r % gs;
        const int hw = r / gs;
        per = p.gh * p.nbw; gid = hw / per; first = gid * p.gh; gs = min(p.nbh - first, p.gh);
        r = hw - gid * per;
        bh = first + r % gs; bw = r / gs;
    } else {                                             // w-blocks fastest
        bw = bid % p.nbw; bid /= p.nbw;
        bh = bid % p.nbh; bid /= p.nbh;
        bt = bid % p.nbt; bid /= p.nbt;
    }
    const int hd = bid % p.NH;
    const int b = bid / p.NH;
    const int t0 = bt * p.QT, h0 = bh * p.QH, w0 = bw * p.QW;
    const int t1 = min(t0 + p.QT, p.T) - 1, h1 = min(h0 + p.QH, p.H) - 1, w1 = min(w0 + p.QW, p.W) - 1;

    // key region = union of the block's windows (window start and end are monotone in the query index)
    int rt0, rh0, rw0, rt1, rh1, rw1, s_, n_;
    win(t0, p.T, p.KT, p.CT, rt0, n_); win(t1, p.T, p.KT, p.CT, s_, n_); rt1 = s_ + n_;
    win(h0, p.H, p.KH, p.CH, rh0, n_); win(h1, p.H, p.KH, p.CH, s_, n_); rh1 = s_ + n_;
    win(w0, p.W, p.KW, p.CW, rw0, n_); win(w1, p.W, p.KW, p.CW, s_, n_); rw1 = s_ + n_;
    const int RH = rh1 - rh0, RW = rw1 - rw0;
    const int NK = (rt1 - rt0) * RH * RW;
    const int RHW = RH * RW;

    const long long base = (long long)b * p.sb + (long long)hd * p.sn;
    const int QHW = p.QH * p.QW;

    // this thread's two query rows (g and g + 8 of the warp's 16), clamped into the grid for an edge block's padding
    int qc[2][3], wst[2], wsh[2], wsw[2], wlt[2], wlh[2], wlw[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int i = warp * 16 + g + 8 * r;
        const int it = i / QHW, ih = (i / p.QW) % p.QH, iw = i % p.QW;
        qc[r][0] = t0 + it; qc[r][1] = h0 + ih; qc[r][2] = w0 + iw;
        const int qt = min(qc[r][0], t1), qh = min(qc[r][1], h1), qw = min(qc[r][2], w1);
        int s, n;
        win(qt, p.T, p.KT, p.CT, s, n); wst[r] = s - rt0; wlt[r] = n;
        win(qh, p.H, p.KH, p.CH, s, n); wsh[r] = s - rh0; wlh[r] = n;
        win(qw, p.W, p.KW, p.CW, s, n); wsw[r] = s - rw0; wlw[r] = n;
    }

    // Q fragments for the 8 k-steps of 8 dims: a0 = row g, dims 8ks + 2t4 (+1); a1 = row g + 8
    uint32_t qa[8][2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int qt = min(qc[r][0], t1), qh = min(qc[r][1], h1), qw = min(qc[r][2], w1);
        const uint32_t* src = reinterpret_cast<const uint32_t*>(p.q + base + qt * p.st + qh * p.sh + qw * p.sw);
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) qa[ks][r] = __ldg(src + 4 * ks + t4);
    }

    // chunk loads: thread -> key jj = tid / 2, half of its row (4 x 16 B) of K and of V
    const int jj = tid >> 1, part = tid & 1;
    uint4 kr[4], vr[4];
    int kcoord = -1;
    auto load_chunk = [&](int c0) {
        const int j = c0 + jj;
        if (j < NK) {
            const int kt = j / RHW, rem = j - kt * RHW, kh = rem / RW, kw = rem - kh * RW;
            kcoord = (kt << 20) | (kh << 10) | kw;
            const long long off = base + (rt0 + kt) * p.st + (rh0 + kh) * p.sh + (rw0 + kw) * p.sw;
            const uint4* ks = reinterpret_cast<const uint4*>(p.k + off) + 4 * part;
            const uint4* vs = reinterpret_cast<const uint4*>(p.v + off) + 4 * part;
#pragma unroll
            for (int c = 0; c < 4; ++c) { kr[c] = __ldg(ks + c); vr[c] = __ldg(vs + c); }
        } else {
            kcoord = -1;
#pragma unroll
            for (int c = 0; c < 4; ++c) { kr[c] = make_uint4(0, 0, 0, 0); vr[c] = make_uint4(0, 0, 0, 0); }
        }
    };

    float o[8][4], m[2], l[2];
#pragma unroll
    for (int d = 0; d < 8; ++d) { o[d][0] = o[d][1] = o[d][2] = o[d][3] = 0.f; }
    m[0] = m[1] = -INFINITY; l[0] = l[1] = 0.f;

    // ldmatrix lane addresses: matrix (lane >> 3), row (lane & 7)
    const int lrow = lane & 7, lmat = lane >> 3;

    load_chunk(0);
    for (int c0 = 0; c0 < NK; c0 += KC) {
        __syncthreads();                     // previous chunk's K / V reads done
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            *reinterpret_cast<uint4*>(&Ks[jj * LDS + 8 * (4 * part + c)]) = kr[c];
            *reinterpret_cast<uint4*>(&Vs[jj * LDS + 8 * (4 * part + c)]) = vr[c];
        }
        if (part == 0) Kc[jj] = kcoord;
        __syncthreads();
        if (c0 + KC < NK) load_chunk(c0 + KC);   // in flight during this chunk's math

        // mask: bit (n * 4 + r * 2 + c) = key 8n + 2t4 + c of the chunk visible to row r
        uint32_t vis = 0;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int kc = Kc[8 * n + 2 * t4 + c];
                const int kt = kc >> 20, kh = (kc >> 10) & 1023, kw = kc & 1023;
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const bool v = kc >= 0 && (unsigned)(kt - wst[r]) < (unsigned)wlt[r] &&
                                   (unsigned)(kh - wsh[r]) < (unsigned)wlh[r] &&
                                   (unsigned)(kw - wsw[r]) < (unsigned)wlw[r];
                    vis |= (uint32_t)v << (n * 4 + r * 2 + c);
                }
            }
        }
        if (!__any_sync(0xffffffffu, vis != 0)) continue;   // no key of this chunk for the warp's rows

        // S = Q K^T: 8 key tiles x 8 k-steps
        float s[8][4];
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.f;
            uint32_t kb[4];
            ldsm4(kb, &Ks[(8 * n + lrow) * LDS + 8 * lmat]);          // k-steps 0..3
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) mma1688(s[n], qa[ks][0], qa[ks][1], kb[ks]);
            ldsm4(kb, &Ks[(8 * n + lrow) * LDS + 32 + 8 * lmat]);     // k-steps 4..7
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) mma1688(s[n], qa[4 + ks][0], qa[4 + ks][1], kb[ks]);
        }

        // online softmax, rows g (r = 0: s[n][0..1]) and g + 8 (r = 1: s[n][2..3])
        uint32_t pa[8][2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float cm = -INFINITY;
#pragma unroll
            for (int n = 0; n < 8; ++n) {
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const float x = (vis >> (n * 4 + r * 2 + c)) & 1 ? s[n][2 * r + c] * p.scale_log2 : -INFINITY;
                    s[n][2 * r + c] = x;
                    cm = fmaxf(cm, x);
                }
            }
            cm = fmaxf(cm, __shfl_xor_sync(0xffffffffu, cm, 1));
            cm = fmaxf(cm, __shfl_xor_sync(0xffffffffu, cm, 2));
            const float mn = fmaxf(m[r], cm);
            const float mu = mn == -INFINITY ? 0.f : mn;
            const float alpha = exp2f(m[r] - mu);                     // m = -inf -> 0 (o, l are 0 then anyway)
            m[r] = mn;
            float ls = 0.f;
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                const float e0 = exp2f(s[n][2 * r] - mu), e1 = exp2f(s[n][2 * r + 1] - mu);
                ls += e0 + e1;
                pa[n][r] = pack2(e0, e1);
            }
            l[r] = l[r] * alpha + ls;
#pragma unroll
            for (int d = 0; d < 8; ++d) { o[d][2 * r] *= alpha; o[d][2 * r + 1] *= alpha; }
        }

        // O += P V: key tile n is the k-step; V fragments for 8 dim tiles by two ldmatrix.trans
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            uint32_t vb[4];
            ldsm4t(vb, &Vs[(8 * n + lrow) * LDS + 8 * lmat]);         // dim tiles 0..3
#pragma unroll
            for (int d = 0; d < 4; ++d) mma1688(o[d], pa[n][0], pa[n][1], vb[d]);
            ldsm4t(vb, &Vs[(8 * n + lrow) * LDS + 32 + 8 * lmat]);    // dim tiles 4..7
#pragma unroll
            for (int d = 0; d < 4; ++d) mma1688(o[4 + d], pa[n][0], pa[n][1], vb[d]);
        }
    }

    // row sums over the 4 lanes of a row, then O / l for the block's real queries
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        float ls = l[r];
        ls += __shfl_xor_sync(0xffffffffu, ls, 1);
        ls += __shfl_xor_sync(0xffffffffu, ls, 2);
        const int i = warp * 16 + g + 8 * r;
        const int qt = qc[r][0], qh = qc[r][1], qw = qc[r][2];
        if (i < p.QT * QHW && qt <= t1 && qh <= h1 && qw <= w1) {
            const float inv = 1.f / ls;
            uint32_t* dst = reinterpret_cast<uint32_t*>(p.o + base + qt * p.st + qh * p.sh + qw * p.sw);
#pragma unroll
            for (int d = 0; d < 8; ++d) dst[4 * d + t4] = pack2(o[d][2 * r] * inv, o[d][2 * r + 1] * inv);
        }
    }
}
