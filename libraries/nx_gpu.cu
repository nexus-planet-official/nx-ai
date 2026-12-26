// nx_gpu.cu — NX GPU: our own CUDA kernels for the NX Attention model.
//
// No cuBLAS, no cuDNN, no CUTLASS, no Thrust. Only plain CUDA C compiled by
// nvcc to a cubin, then loaded at runtime by `src/gpu.rs` through nvcuda.dll.
// Every kernel mirrors the CPU math in `src/attn.rs` (same formulas, same
// order of operations), so a gradient from the GPU matches the CPU one.
//
// Batching (round 14): several sequences run in ONE launch. A batch is `B`
// sequences padded to the longest length `T`, so every tensor has `rows =
// B * T` rows. The row kernels (gemm, rmsnorm, gelu, embedding, softmax) only
// see `rows`; the attention and RoPE kernels take `T` to find the sequence
// number. Padded rows sit at the END of each sequence, and the causal mask
// stops real tokens from seeing them; their target is -1, so they add no loss
// and no gradient.
//
// Layers are flat float arrays in the same layout as the model weights:
//   * gemm_nt:  C[rows x out] = A[rows x in] * W^T   (W is out x in)
//   * gemm_nn:  C[rows x in] += A[rows x out] * W    (W is out x in)
//   * gemm_tn:  GW[out x in] += DY^T * X             (DY rows x out, X rows x in)
//   * rmsnorm forward / backward (backward adds into dX and dR)
//   * RoPE forward / backward (position resets every T rows), GELU forward/backward
//   * causal self-attention forward and backward (3 small kernels, no race),
//     probs layout: ((seq * heads + h) * T + ti) * T + u
//   * softmax cross-entropy: loss per token + dlogits, per-row 1/len scale
//   * token table gather / scatter, zero, add in place, copy
//
// Rebuild with: bash scripts/build-gpu.sh (needs nvcc + cl.exe).

#define TPB 128

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ float gelu_f(float x) {
    float u = 0.7978846f * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanhf(u));
}

__device__ __forceinline__ float gelu_grad_f(float x) {
    float k = 0.7978846f;
    float u = k * (x + 0.044715f * x * x * x);
    float t = tanhf(u);
    float sech2 = 1.0f - t * t;
    float du = k * (1.0f + 3.0f * 0.044715f * x * x);
    return 0.5f * (1.0f + t) + 0.5f * x * sech2 * du;
}

__device__ __forceinline__ void block_sum(float* red, int tid, int nt, float* out) {
    __syncthreads();
    for (int st = nt >> 1; st > 0; st >>= 1) {
        if (tid < st) red[tid] += red[tid + st];
        __syncthreads();
    }
    *out = red[0];
}

// ---------------------------------------------------------------------------
// Fill / elementwise
// ---------------------------------------------------------------------------

extern "C" __global__ void k_zero(float* p, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = 0.0f;
}

extern "C" __global__ void k_add_inplace(float* a, const float* b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] += b[i];
}

extern "C" __global__ void k_copy(float* dst, const float* src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

extern "C" __global__ void k_gelu_fwd(float* h, const float* pre, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h[i] = gelu_f(pre[i]);
}

extern "C" __global__ void k_gelu_bwd(float* dpre, const float* dh, const float* pre, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dpre[i] = dh[i] * gelu_grad_f(pre[i]);
}

extern "C" __global__ void k_embed_gather(const float* emb, const int* ids, float* x, int T, int d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * d) return;
    int t = i / d;
    int j = i % d;
    int tok = ids[t];
    x[i] = emb[tok * d + j];
}

extern "C" __global__ void k_embed_scatter(const float* dx, const int* ids, float* gemb, int T, int d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * d) return;
    int t = i / d;
    int j = i % d;
    int tok = ids[t];
    atomicAdd(&gemb[tok * d + j], dx[i]);
}

// ---------------------------------------------------------------------------
// Matrix products (tiles of 16 x 16, one thread per output)
// ---------------------------------------------------------------------------

// C[rows x out] = A[rows x in] * W^T ; W is out x in (row j = weights of y[j]).
extern "C" __global__ void k_gemm_nt(const float* A, const float* W, float* C, int T, int out_n, int in_n) {
    __shared__ float sa[16][16];
    __shared__ float sw[16][16];
    int lx = threadIdx.x;
    int ly = threadIdx.y;
    int j = blockIdx.x * 16 + lx;
    int t = blockIdx.y * 16 + ly;
    int wj = blockIdx.x * 16 + ly;
    float acc = 0.0f;
    for (int k0 = 0; k0 < in_n; k0 += 16) {
        int ak = k0 + lx;
        sa[ly][lx] = (t < T && ak < in_n) ? A[t * in_n + ak] : 0.0f;
        int wk = k0 + lx;
        sw[ly][lx] = (wj < out_n && wk < in_n) ? W[wj * in_n + wk] : 0.0f;
        __syncthreads();
        for (int k = 0; k < 16; k++) acc += sa[ly][k] * sw[lx][k];
        __syncthreads();
    }
    if (t < T && j < out_n) C[t * out_n + j] = acc;
}

// C[rows x in] += A[rows x out] * W ; W is out x in.
extern "C" __global__ void k_gemm_nn_acc(const float* A, const float* W, float* C, int T, int out_n, int in_n) {
    __shared__ float sa[16][16];
    __shared__ float sw[16][16];
    int lx = threadIdx.x;
    int ly = threadIdx.y;
    int kx = blockIdx.x * 16 + lx;
    int t = blockIdx.y * 16 + ly;
    int tid = ly * 16 + lx;
    int rr = tid >> 4;
    int cc = tid & 15;
    float acc = 0.0f;
    for (int j0 = 0; j0 < out_n; j0 += 16) {
        int tj = j0 + cc;
        int rt = blockIdx.y * 16 + rr;
        sa[rr][cc] = (rt < T && tj < out_n) ? A[rt * out_n + tj] : 0.0f;
        int wj = j0 + rr;
        int wk = blockIdx.x * 16 + cc;
        sw[rr][cc] = (wj < out_n && wk < in_n) ? W[wj * in_n + wk] : 0.0f;
        __syncthreads();
        for (int j = 0; j < 16; j++) acc += sa[ly][j] * sw[j][lx];
        __syncthreads();
    }
    if (t < T && kx < in_n) C[t * in_n + kx] += acc;
}

// GW[out x in] += DY^T * X ; DY is rows x out, X is rows x in.
extern "C" __global__ void k_gemm_tn_acc(const float* DY, const float* X, float* GW, int T, int out_n, int in_n) {
    __shared__ float sdy[16][16];
    __shared__ float sx[16][16];
    int lx = threadIdx.x;
    int ly = threadIdx.y;
    int j = blockIdx.y * 16 + ly;
    int k = blockIdx.x * 16 + lx;
    int tid = ly * 16 + lx;
    int rr = tid >> 4;
    int cc = tid & 15;
    float acc = 0.0f;
    for (int t0 = 0; t0 < T; t0 += 16) {
        int tt = t0 + rr;
        int jj = blockIdx.y * 16 + cc;
        sdy[rr][cc] = (tt < T && jj < out_n) ? DY[tt * out_n + jj] : 0.0f;
        int kk = blockIdx.x * 16 + cc;
        sx[rr][cc] = (tt < T && kk < in_n) ? X[tt * in_n + kk] : 0.0f;
        __syncthreads();
        for (int t = 0; t < 16; t++) acc += sdy[t][ly] * sx[t][lx];
        __syncthreads();
    }
    if (j < out_n && k < in_n) GW[j * in_n + k] += acc;
}

// ---------------------------------------------------------------------------
// RMSNorm
// ---------------------------------------------------------------------------

// y[t] = x[t] * inv * r ; inv = 1 / sqrt(mean(x^2) + eps). One block per row.
extern "C" __global__ void k_rmsnorm_fwd(const float* x, const float* r, float* y, float* inv_out, int T, int d, float eps) {
    extern __shared__ float sh[];
    int t = blockIdx.x;
    int tid = threadIdx.x;
    int nt = blockDim.x;
    float ss = 0.0f;
    for (int i = tid; i < d; i += nt) {
        float v = x[t * d + i];
        ss += v * v;
    }
    sh[tid] = ss;
    __syncthreads();
    for (int st = nt >> 1; st > 0; st >>= 1) {
        if (tid < st) sh[tid] += sh[tid + st];
        __syncthreads();
    }
    float inv = rsqrtf(sh[0] / (float)d + eps);
    if (tid == 0) inv_out[t] = inv;
    for (int i = tid; i < d; i += nt) y[t * d + i] = x[t * d + i] * inv * r[i];
}

// Backward through RMSNorm: adds into dx, and adds into dr (atomic over rows).
extern "C" __global__ void k_rmsnorm_bwd(const float* x, const float* r, const float* inv, const float* dy, float* dx, float* dr, int T, int d) {
    extern __shared__ float sh[];
    int t = blockIdx.x;
    int tid = threadIdx.x;
    int nt = blockDim.x;
    float invt = inv[t];
    float s = 0.0f;
    for (int i = tid; i < d; i += nt) s += r[i] * dy[t * d + i] * x[t * d + i];
    sh[tid] = s;
    __syncthreads();
    for (int st = nt >> 1; st > 0; st >>= 1) {
        if (tid < st) sh[tid] += sh[tid + st];
        __syncthreads();
    }
    float c = invt * invt * invt * sh[0] / (float)d;
    for (int i = tid; i < d; i += nt) {
        dx[t * d + i] += invt * r[i] * dy[t * d + i] - c * x[t * d + i];
        atomicAdd(&dr[i], dy[t * d + i] * x[t * d + i] * invt);
    }
}

// ---------------------------------------------------------------------------
// RoPE (one thread per pair, position resets every T rows) and attention
// ---------------------------------------------------------------------------

// X is `rows x d` (rows = batch * T). Position of row r is r % T.
extern "C" __global__ void k_rope(float* X, int rows, int T, int d, int heads, int dh, float base, int reverse) {
    int half = dh >> 1;
    int total = rows * heads * half;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int i = idx % half;
    int h = (idx / half) % heads;
    int row = idx / (half * heads);
    int t = row % T;
    float theta = (float)t * powf(base, -2.0f * (float)i / (float)dh);
    float sn, cs;
    sincosf(theta, &sn, &cs);
    int off = row * d + h * dh + 2 * i;
    float a = X[off];
    float b = X[off + 1];
    if (reverse) {
        X[off] = a * cs + b * sn;
        X[off + 1] = -a * sn + b * cs;
    } else {
        X[off] = a * cs - b * sn;
        X[off + 1] = a * sn + b * cs;
    }
}

// Causal attention forward: one block per (sequence, head, query).
// Grid = batch * heads * T. probs[((seq*heads + h)*T + ti)*T + u], u <= ti.
// o[(seq*T + ti)][h] = sum_u p * v[(seq*T + u)][h].
extern "C" __global__ void k_attn_fwd(const float* q, const float* k, const float* v, float* probs, float* o, int T, int d, int heads, int dh, float scale) {
    extern __shared__ float sh[];
    float* sc = sh;
    float* red = sh + T;
    int blk = blockIdx.x;
    int per = heads * T;
    int seq = blk / per;
    int rem = blk % per;
    int h = rem / T;
    int ti = rem % T;
    int base = seq * T;
    int hoff = h * dh;
    int tid = threadIdx.x;
    int nt = blockDim.x;
    const float* qrow = q + (base + ti) * d + hoff;
    for (int u = 0; u <= ti; u++) {
        const float* krow = k + (base + u) * d + hoff;
        float s = 0.0f;
        for (int j = tid; j < dh; j += nt) s += qrow[j] * krow[j];
        red[tid] = s;
        __syncthreads();
        for (int st = nt >> 1; st > 0; st >>= 1) {
            if (tid < st) red[tid] += red[tid + st];
            __syncthreads();
        }
        if (tid == 0) sc[u] = red[0] * scale;
        __syncthreads();
    }
    if (tid == 0) {
        float mx = -1e30f;
        for (int u = 0; u <= ti; u++) if (sc[u] > mx) mx = sc[u];
        float sum = 0.0f;
        for (int u = 0; u <= ti; u++) {
            sc[u] = expf(sc[u] - mx);
            sum += sc[u];
        }
        float inv = 1.0f / sum;
        for (int u = 0; u <= ti; u++) sc[u] *= inv;
    }
    __syncthreads();
    float* prow = probs + (((long long)seq * heads + h) * T + ti) * T;
    for (int u = tid; u <= ti; u += nt) prow[u] = sc[u];
    for (int j = tid; j < dh; j += nt) {
        float acc = 0.0f;
        for (int u = 0; u <= ti; u++) acc += sc[u] * v[(base + u) * d + hoff + j];
        o[(base + ti) * d + hoff + j] = acc;
    }
}

// Attention backward part 1: ds = p * (da - sum(p*da)), and dq = sum_u ds*scale*k.
// One block per (sequence, head, query). Writes dq and dsbuf.
extern "C" __global__ void k_attn_bwd_ds(const float* do_all, const float* probs, const float* v, const float* k, float* dq, float* dsbuf, int T, int d, int heads, int dh, float scale) {
    extern __shared__ float sh[];
    float* da = sh;
    float* red = sh + T;
    float* ds = red + 128;
    int blk = blockIdx.x;
    int per = heads * T;
    int seq = blk / per;
    int rem = blk % per;
    int h = rem / T;
    int ti = rem % T;
    int base = seq * T;
    int hoff = h * dh;
    int tid = threadIdx.x;
    int nt = blockDim.x;
    const float* prow = probs + (((long long)seq * heads + h) * T + ti) * T;
    const float* doh = do_all + (base + ti) * d + hoff;
    for (int u = 0; u <= ti; u++) {
        const float* vrow = v + (base + u) * d + hoff;
        float s = 0.0f;
        for (int j = tid; j < dh; j += nt) s += doh[j] * vrow[j];
        red[tid] = s;
        __syncthreads();
        for (int st = nt >> 1; st > 0; st >>= 1) {
            if (tid < st) red[tid] += red[tid + st];
            __syncthreads();
        }
        if (tid == 0) da[u] = red[0];
        __syncthreads();
    }
    if (tid == 0) {
        float sum = 0.0f;
        for (int u = 0; u <= ti; u++) sum += prow[u] * da[u];
        for (int u = 0; u <= ti; u++) ds[u] = prow[u] * (da[u] - sum);
    }
    __syncthreads();
    float* dsrow = dsbuf + (((long long)seq * heads + h) * T + ti) * T;
    for (int u = tid; u <= ti; u += nt) dsrow[u] = ds[u];
    for (int j = tid; j < dh; j += nt) {
        float acc = 0.0f;
        for (int u = 0; u <= ti; u++) acc += ds[u] * scale * k[(base + u) * d + hoff + j];
        dq[(base + ti) * d + hoff + j] = acc;
    }
}

// Attention backward part 2: dk, dv per key (no race: one block per key).
// Grid = batch * heads * T. One block per (sequence, head, key position u).
extern "C" __global__ void k_attn_bwd_dkdv(const float* do_all, const float* probs, const float* dsbuf, const float* q, float* dk, float* dv, int T, int d, int heads, int dh, float scale) {
    int blk = blockIdx.x;
    int per = heads * T;
    int seq = blk / per;
    int rem = blk % per;
    int h = rem / T;
    int u = rem % T;
    int base = seq * T;
    int hoff = h * dh;
    int tid = threadIdx.x;
    int nt = blockDim.x;
    const float* prow = probs + ((long long)seq * heads + h) * T * T;
    const float* drow = dsbuf + ((long long)seq * heads + h) * T * T;
    for (int j = tid; j < dh; j += nt) {
        float ak = 0.0f;
        float av = 0.0f;
        for (int ti = u; ti < T; ti++) {
            float p = prow[ti * T + u];
            float ds = drow[ti * T + u] * scale;
            ak += ds * q[(base + ti) * d + hoff + j];
            av += p * do_all[(base + ti) * d + hoff + j];
        }
        dk[(base + u) * d + hoff + j] = ak;
        dv[(base + u) * d + hoff + j] = av;
    }
}

// ---------------------------------------------------------------------------
// Softmax cross-entropy: dlogit = (p - onehot) * invt[t], rowloss[t] = -ln p.
// One block per row. targets[t] < 0 = padding row: no loss, zero gradient.
// ---------------------------------------------------------------------------

extern "C" __global__ void k_softmax_ce(const float* logits, const int* targets, const float* invt, float* dlogit, float* rowloss, int T, int V) {
    extern __shared__ float sh[];
    int t = blockIdx.x;
    int tid = threadIdx.x;
    int nt = blockDim.x;
    int tgt = targets[t];
    float* drow = dlogit + (long long)t * V;
    if (tgt < 0) {
        for (int j = tid; j < V; j += nt) drow[j] = 0.0f;
        if (tid == 0) rowloss[t] = 0.0f;
        return;
    }
    const float* row = logits + (long long)t * V;
    float inv = invt[t];
    float mx_local = -1e30f;
    for (int j = tid; j < V; j += nt) {
        float l = row[j];
        if (l > mx_local) mx_local = l;
    }
    sh[tid] = mx_local;
    __syncthreads();
    for (int st = nt >> 1; st > 0; st >>= 1) {
        if (tid < st && sh[tid + st] > sh[tid]) sh[tid] = sh[tid + st];
        __syncthreads();
    }
    float mx = sh[0];
    float sum_local = 0.0f;
    for (int j = tid; j < V; j += nt) sum_local += expf(row[j] - mx);
    sh[tid] = sum_local;
    __syncthreads();
    for (int st = nt >> 1; st > 0; st >>= 1) {
        if (tid < st) sh[tid] += sh[tid + st];
        __syncthreads();
    }
    float sum = sh[0];
    for (int j = tid; j < V; j += nt) {
        float p = expf(row[j] - mx) / sum;
        float want = (j == tgt) ? 1.0f : 0.0f;
        drow[j] = (p - want) * inv;
    }
    if (tid == 0) {
        float pt = expf(row[tgt] - mx) / sum;
        if (pt < 1e-12f) pt = 1e-12f;
        rowloss[t] = -logf(pt);
    }
}
