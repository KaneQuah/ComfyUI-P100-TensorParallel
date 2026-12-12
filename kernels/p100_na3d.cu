// Fused 3-D neighborhood attention (NATTEN na3d semantics, dilation 1) in fp32 for sm_60 (Pascal P100).
//
// comfy_kitchen's fused na3d needs sm_80 and fp16/bf16, so on a P100 the LTX-2.5 video VAE decoder's fp32 attention
// falls to an eager path that runs masked SDPA over each query tile's whole key region (3.7-9.8x the window's keys).
// This kernel computes each query's window only, up to block granularity:
//   - a CTA takes 64 neighbouring queries (a QT x QH x QW block, chosen by the caller) of one head; their windows
//     overlap, and the union of them (the key region, <= (QT+KT-1)(QH+KH-1)(QW+KW-1) keys) is streamed through shared
//     memory in chunks of 32 keys (K transposed, V natural), the next chunk prefetched into registers;
//   - S = Q K^T in fp32 (each thread 4 queries x 2 keys), NATTEN mask per element (per axis the key lies in the
//     query's window [start, start + len)), online softmax in the exp2 domain, O += P V (each thread 4 queries x 4
//     dims), fp32 accumulate, O / l at the end;
//   - a warp owns 8 query rows end to end (S, softmax, P, PV), so it skips a chunk with no visible key for its rows:
//     that removes most of the block-granularity waste at the region's corners.
// Window per axis (the eager _window_bounds): non-causal with kernel k (already clamped to the axis length L):
// start = min(max(i - k/2, 0), L - k), len = k; causal: start = max(0, i - k + 1), len = i + 1 - start.
// q, k, v, out: (B, T, H, W, NH, 64) fp32, head dim contiguous and 16-byte aligned, other strides in elements.
// Build: kernels/build.sh (nvcc -arch=sm_60 -cubin -O3; no fast-math).
#include <cfloat>
#include <cstdint>

#define HD 64      // head dim
#define MQ 64      // queries per CTA
#define KC 32      // keys per chunk
#define NT 256     // threads per CTA: 16 (query groups of 4) x 16 (key pairs / dim quads)

struct Params {
    const float* q; const float* k; const float* v; float* o;
    long long sb, st, sh, sw, sn;           // q/k/v/o strides in elements (B, T, H, W, NH); head dim stride 1
    int B, T, H, W, NH;
    int KT, KH, KW;                         // kernel per axis (non-causal: clamped to the axis)
    int CT, CH, CW;                         // causal flags
    int QT, QH, QW;                         // query block, QT*QH*QW <= 64
    int nbt, nbh, nbw;                      // query blocks per axis
    float scale_log2;                       // scale * log2(e)
};

__device__ __forceinline__ void win(int i, int L, int k, int causal, int& s, int& n) {
    if (causal) { s = max(0, i - k + 1); n = i + 1 - s; }
    else { s = min(max(i - k / 2, 0), L - k); n = k; }
}

extern "C" __global__ void __launch_bounds__(NT, 2) na3d_f32(const Params p) {
    __shared__ __align__(16) float Qs[HD][MQ];          // Q transposed [d][i]                       16 KB
    __shared__ __align__(16) float KPs[KC * MQ];        // K transposed [d][j] (64 x 32), then P [j][i] (32 x 64)
    __shared__ __align__(16) float Vs[KC][HD];          // V [j][d]                                    8 KB

    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int lane = tid & 31;

    // block -> (b, head, bt, bh, bw); w-blocks fastest
    int bid = blockIdx.x;
    const int bw = bid % p.nbw; bid /= p.nbw;
    const int bh = bid % p.nbh; bid /= p.nbh;
    const int bt = bid % p.nbt; bid /= p.nbt;
    const int hd = bid % p.NH;
    const int b = bid / p.NH;
    const int t0 = bt * p.QT, h0 = bh * p.QH, w0 = bw * p.QW;
    const int t1 = min(t0 + p.QT, p.T) - 1, h1 = min(h0 + p.QH, p.H) - 1, w1 = min(w0 + p.QW, p.W) - 1;

    // key region = union of the block's windows (window start and end are monotone in the query index)
    int rt0, rh0, rw0, rt1, rh1, rw1, s_, n_;
    win(t0, p.T, p.KT, p.CT, rt0, n_); win(t1, p.T, p.KT, p.CT, s_, n_); rt1 = s_ + n_;
    win(h0, p.H, p.KH, p.CH, rh0, n_); win(h1, p.H, p.KH, p.CH, s_, n_); rh1 = s_ + n_;
    win(w0, p.W, p.KW, p.CW, rw0, n_); win(w1, p.W, p.KW, p.CW, s_, n_); rw1 = s_ + n_;
    const int RT = rt1 - rt0, RH = rh1 - rh0, RW = rw1 - rw0;
    const int NK = RT * RH * RW;
    const int RHW = RH * RW;

    const long long base = (long long)b * p.sb + (long long)hd * p.sn;
    const int QHW = p.QH * p.QW;

    // per-row query coords (clamped into the grid for the padding rows of edge blocks) and windows rel. to region
    int wst[4], wsh[4], wsw[4], wlt[4], wlh[4], wlw[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int i = ty * 4 + r;
        const int it = i / QHW, ih = (i / p.QW) % p.QH, iw = i % p.QW;
        const int qt = min(t0 + it, t1), qh = min(h0 + ih, h1), qw = min(w0 + iw, w1);
        int s, n;
        win(qt, p.T, p.KT, p.CT, s, n); wst[r] = s - rt0; wlt[r] = n;
        win(qh, p.H, p.KH, p.CH, s, n); wsh[r] = s - rh0; wlh[r] = n;
        win(qw, p.W, p.KW, p.CW, s, n); wsw[r] = s - rw0; wlw[r] = n;
    }

    // Q -> Qs[d][i]: thread loads query i = tid % 64, dim quads tid / 64 + 4 c
    {
        const int i = tid & 63;
        const int it = i / QHW, ih = (i / p.QW) % p.QH, iw = i % p.QW;
        const int qt = min(t0 + it, t1), qh = min(h0 + ih, h1), qw = min(w0 + iw, w1);
        const float* src = p.q + base + qt * p.st + qh * p.sh + qw * p.sw;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int d4 = (tid >> 6) + 4 * c;
            const float4 x = __ldg(reinterpret_cast<const float4*>(src) + d4);
            Qs[4 * d4 + 0][i] = x.x; Qs[4 * d4 + 1][i] = x.y; Qs[4 * d4 + 2][i] = x.z; Qs[4 * d4 + 3][i] = x.w;
        }
    }

    // chunk loads: K as key j = lane, dim quads (tid >> 5) and +8; V as key j = tid / 16 (+16), dim quad tid % 16
    float4 kr[2], vr[2];
    auto key_ptr = [&](const float* t, int j) -> const float* {
        const int kt = j / RHW, rem = j - kt * RHW, kh = rem / RW, kw = rem - kh * RW;
        return t + base + (rt0 + kt) * p.st + (rh0 + kh) * p.sh + (rw0 + kw) * p.sw;
    };
    auto load_chunk = [&](int c0) {
        const float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
        {
            const int j = c0 + lane;
            if (j < NK) {
                const float4* s = reinterpret_cast<const float4*>(key_ptr(p.k, j));
                kr[0] = __ldg(s + (tid >> 5)); kr[1] = __ldg(s + (tid >> 5) + 8);
            } else { kr[0] = z; kr[1] = z; }
        }
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int j = c0 + (tid >> 4) + 16 * c;
            vr[c] = j < NK ? __ldg(reinterpret_cast<const float4*>(key_ptr(p.v, j)) + tx) : z;
        }
    };

    float o[4][4], m[4], l[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        m[r] = -INFINITY; l[r] = 0.f;
#pragma unroll
        for (int c = 0; c < 4; ++c) o[r][c] = 0.f;
    }

    load_chunk(0);
    for (int c0 = 0; c0 < NK; c0 += KC) {
        __syncthreads();                     // previous chunk's P / V reads done
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int d4 = (tid >> 5) + 8 * c;
            KPs[(4 * d4 + 0) * KC + lane] = kr[c].x; KPs[(4 * d4 + 1) * KC + lane] = kr[c].y;
            KPs[(4 * d4 + 2) * KC + lane] = kr[c].z; KPs[(4 * d4 + 3) * KC + lane] = kr[c].w;
            *reinterpret_cast<float4*>(&Vs[(tid >> 4) + 16 * c][4 * tx]) = vr[c];
        }
        __syncthreads();
        if (c0 + KC < NK) load_chunk(c0 + KC);   // in flight during this chunk's math

        // mask for this thread's 4 rows x 2 keys (keys 2tx, 2tx+1 of the chunk)
        unsigned vis = 0;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int j = c0 + 2 * tx + c;
            const int kt = j / RHW, rem = j - kt * RHW, kh = rem / RW, kw = rem - kh * RW;
            const bool in = j < NK;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const bool v = in && (unsigned)(kt - wst[r]) < (unsigned)wlt[r] &&
                               (unsigned)(kh - wsh[r]) < (unsigned)wlh[r] && (unsigned)(kw - wsw[r]) < (unsigned)wlw[r];
                vis |= (unsigned)v << (r * 2 + c);
            }
        }
        const bool active = __any_sync(0xffffffffu, vis != 0);

        float s[4][2];
        if (active) {
#pragma unroll
            for (int r = 0; r < 4; ++r) { s[r][0] = 0.f; s[r][1] = 0.f; }
#pragma unroll 16
            for (int d = 0; d < HD; ++d) {
                const float4 qv = *reinterpret_cast<const float4*>(&Qs[d][4 * ty]);
                const float2 kv = *reinterpret_cast<const float2*>(&KPs[d * KC + 2 * tx]);
                s[0][0] = fmaf(qv.x, kv.x, s[0][0]); s[0][1] = fmaf(qv.x, kv.y, s[0][1]);
                s[1][0] = fmaf(qv.y, kv.x, s[1][0]); s[1][1] = fmaf(qv.y, kv.y, s[1][1]);
                s[2][0] = fmaf(qv.z, kv.x, s[2][0]); s[2][1] = fmaf(qv.z, kv.y, s[2][1]);
                s[3][0] = fmaf(qv.w, kv.x, s[3][0]); s[3][1] = fmaf(qv.w, kv.y, s[3][1]);
            }
        }
        __syncthreads();                     // all warps done reading K before P overwrites it
        if (active) {
            float pr[4][2];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                float x0 = (vis >> (r * 2)) & 1 ? s[r][0] * p.scale_log2 : -INFINITY;
                float x1 = (vis >> (r * 2 + 1)) & 1 ? s[r][1] * p.scale_log2 : -INFINITY;
                float cm = fmaxf(x0, x1);
#pragma unroll
                for (int off = 8; off > 0; off >>= 1) cm = fmaxf(cm, __shfl_xor_sync(0xffffffffu, cm, off));
                const float mn = fmaxf(m[r], cm);
                const float mu = mn == -INFINITY ? 0.f : mn;
                const float alpha = exp2f(m[r] - mu);          // m = -inf -> 0 (o, l are 0 then anyway)
                m[r] = mn;
                pr[r][0] = exp2f(x0 - mu); pr[r][1] = exp2f(x1 - mu);
                l[r] = l[r] * alpha + pr[r][0] + pr[r][1];
#pragma unroll
                for (int c = 0; c < 4; ++c) o[r][c] *= alpha;
            }
            // P[j][i] with the row quad swizzled by key pair: quad g of key j lives at quad g ^ ((j >> 1) & 7)
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int j = 2 * tx + c;
                *reinterpret_cast<float4*>(&KPs[j * MQ + 4 * (ty ^ (tx & 7))]) =
                    make_float4(pr[0][c], pr[1][c], pr[2][c], pr[3][c]);
            }
            __syncwarp();                    // a warp reads only P rows its own lanes wrote
#pragma unroll 8
            for (int j = 0; j < KC; ++j) {
                const float4 pv = *reinterpret_cast<const float4*>(&KPs[j * MQ + 4 * (ty ^ ((j >> 1) & 7))]);
                const float4 vv = *reinterpret_cast<const float4*>(&Vs[j][4 * tx]);
                o[0][0] = fmaf(pv.x, vv.x, o[0][0]); o[0][1] = fmaf(pv.x, vv.y, o[0][1]);
                o[0][2] = fmaf(pv.x, vv.z, o[0][2]); o[0][3] = fmaf(pv.x, vv.w, o[0][3]);
                o[1][0] = fmaf(pv.y, vv.x, o[1][0]); o[1][1] = fmaf(pv.y, vv.y, o[1][1]);
                o[1][2] = fmaf(pv.y, vv.z, o[1][2]); o[1][3] = fmaf(pv.y, vv.w, o[1][3]);
                o[2][0] = fmaf(pv.z, vv.x, o[2][0]); o[2][1] = fmaf(pv.z, vv.y, o[2][1]);
                o[2][2] = fmaf(pv.z, vv.z, o[2][2]); o[2][3] = fmaf(pv.z, vv.w, o[2][3]);
                o[3][0] = fmaf(pv.w, vv.x, o[3][0]); o[3][1] = fmaf(pv.w, vv.y, o[3][1]);
                o[3][2] = fmaf(pv.w, vv.z, o[3][2]); o[3][3] = fmaf(pv.w, vv.w, o[3][3]);
            }
        }
    }

    // row sums across the 16 lanes of the row group, then O / l for the block's real queries
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        float ls = l[r];
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) ls += __shfl_xor_sync(0xffffffffu, ls, off);
        const int i = ty * 4 + r;
        const int it = i / QHW, ih = (i / p.QW) % p.QH, iw = i % p.QW;
        const int qt = t0 + it, qh = h0 + ih, qw = w0 + iw;
        if (i < p.QT * QHW && qt <= t1 && qh <= h1 && qw <= w1) {
            const float inv = 1.f / ls;
            float* dst = p.o + base + qt * p.st + qh * p.sh + qw * p.sw;
            *reinterpret_cast<float4*>(dst + 4 * tx) =
                make_float4(o[r][0] * inv, o[r][1] * inv, o[r][2] * inv, o[r][3] * inv);
        }
    }
}
