// Inner loops. gcc -O3 -march=native -ffast-math is NOT used with fast-math where rounding matters (see library.py)
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// sums of x*e over the responses of every environment (responses in the order of the environments), then |sum| / sqrt(noise)
void audit_z(const float *xo, const float *e, const int64_t *start, const int64_t *size, int64_t many, int64_t T, const float *nb, const float *u, const float *floor_, float *z) {
    for (int64_t k = 0; k < many; k++) {
        float *o = z + k * T; memset(o, 0, T * sizeof(float));
        for (int64_t i = start[k]; i < start[k] + size[k]; i++) { const float *x = xo + i * T; float v = e[i]; for (int64_t w = 0; w < T; w++) o[w] += x[w] * v; }
        const float *n0 = nb + k * T, *n1 = n0 + many * T, *n2 = n1 + many * T, *n3 = n2 + many * T, *n4 = n3 + many * T; float f = floor_[k];
        for (int64_t w = 0; w < T; w++) { float n = u[0] * n0[w] + u[1] * n1[w] + u[2] * n2[w] + u[3] * n3[w] + u[4] * n4[w]; n = n > f ? n : f; o[w] = fabsf(o[w]) / sqrtf(n); }
    }
}

// x in the order of the environments and sums of squares by band
void audit_view(const float *x, const int64_t *order, const int8_t *band, const int64_t *start, const int64_t *size, int64_t many, int64_t T, float *xo, float *nb) {
    memset(nb, 0, 5 * many * T * sizeof(float));
    for (int64_t k = 0; k < many; k++) for (int64_t i = start[k]; i < start[k] + size[k]; i++) {
        const float *a = x + order[i] * T; float *b = xo + i * T, *n = nb + (band[order[i]] * many + k) * T;
        for (int64_t w = 0; w < T; w++) { b[w] = a[w]; n[w] += a[w] * a[w]; }
    }
}

// Adam again on some rows of one sales run. X, R, U: [N][T][8], B: [N][T+1][8]; add: [nd][n][8], at[step] = place in add or -1; out: [T-first][n][8] = what read.from_start makes of the new stored checkpoints
void sales_again(const float *X, const float *R, const float *U, const float *B, const int64_t *rows, int64_t n, int64_t first, int64_t T, const float *add, const int64_t *at, double c, double lr, double b1, double b2, double *out) {
    double c1[64], c2[64], fac[64]; for (int t = 0; t <= T; t++) { c1[t] = 1 - pow(b1, t); c2[t] = 1 - pow(b2, t); fac[t] = t ? c1[t] / sqrt(c2[t]) : 0; }
    for (int64_t q = 0; q < n; q++) {
        const float *x = X + rows[q] * T * 8, *r = R + rows[q] * T * 8, *u = U + rows[q] * T * 8, *b = B + rows[q] * (T + 1) * 8;
        for (int j = 0; j < 8; j++) {
            double m = 0, w = 1, cum = 0; float prev = b[first * 8 + j]; double before = first ? (double)(float)(b[first * 8 + j] - b[(first - 1) * 8 + j]) * fac[first] : 0;
            for (int64_t i = first; i < T; i++) {
                int t = i + 1; double g = x[i * 8 + j], rr = r[i * 8 + j]; if (at[i] >= 0) g += c * add[(at[i] * n + q) * 8 + j];
                double om = t == 1 ? 0 : (i == first ? c1[t - 1] * u[(i - 1) * 8 + j] : m), ov = t == 1 ? 0 : c2[t - 1] * w;
                m = b1 * om * (t > 1 ? rr : 1) + (1 - b1) * g; double v = b2 * ov * (t > 1 ? rr * rr : 1) + (1 - b2) * g * g; w = v / c2[t]; if (w < 1e-12) w = 1e-12;
                cum += lr * (m / c1[t] / sqrt(w) - u[i * 8 + j]); float now = (float)((double)b[(i + 1) * 8 + j] + cum); double uu = (double)(float)(now - prev) * fac[t]; out[((i - first) * n + q) * 8 + j] = uu - b1 * before; before = uu; prev = now;
            }
        }
    }
}

static inline float bf(float v) { uint32_t x; memcpy(&x, &v, 4); x += 0x7FFFu + ((x >> 16) & 1u); x &= 0xFFFF0000u; memcpy(&v, &x, 4); return v; }
static inline uint32_t mix(uint32_t h) { h ^= h >> 16; h *= 0x85ebca6bu; h ^= h >> 13; h *= 0xc2b2ae35u; h ^= h >> 16; return h; }

// One step of a coding run. b0, b1, b2: stored checkpoints s-1, s, s+1 (bf16 bits), all [n]. d: added gradient in units of sqrt(v^_s) for c = 1. seed: names the checkpoint (the unrounded value under every stored number is drawn once).
// out = new stored number of checkpoint s+1 minus the old one. t = s+1, lr1 = rate of step s, lr0 = of step s-1
void coding_add(const uint16_t *b0, const uint16_t *b1, const uint16_t *b2, const float *d, int64_t n, float c, uint32_t seed, int t, float lr1, float lr0, int round_, float *out) {
    float c1t = 1 - powf(.9f, t), c1p = 1 - powf(.9f, t - 1), c2t = 1 - pow(.999, t), c2p = 1 - pow(.999, t - 1), i1 = 1 / lr1, i0 = lr0 > 0 ? 1 / lr0 : 0;
    #pragma GCC ivdep
    for (int64_t i = 0; i < n; i++) {
        uint32_t a0 = (uint32_t)b0[i] << 16, a1 = (uint32_t)b1[i] << 16, a2 = (uint32_t)b2[i] << 16; float f0, f1, f2; memcpy(&f0, &a0, 4); memcpy(&f1, &a1, 4); memcpy(&f2, &a2, 4);
        float u1 = (f2 - f1) * i1, u0 = (f1 - f0) * i0, A = c1t * u1 * 10.f, D = 9.f * c1p * u0, r = 1.f, x = A - D;
        for (int k = 0; k < 3; k++) { float r2 = (c2t - .001f * x * x) / (.999f * c2p); r2 = r2 > .02f ? r2 : .02f; r = sqrtf(r2); x = A - D * r; }
        float g = c * d[i], w = 1.f + .001f * (2 * x * g + g * g) / c2t; w = w > .01f ? w : .01f;
        float du = (u1 + .1f * g / c1t) / sqrtf(w) - u1, add = lr1 * du;
        if (round_) {
            uint32_t up = a2 + 0x00010000u; float fu; memcpy(&fu, &up, 4); float ulp = fabsf(fu - f2); float un = (float)(mix(seed ^ (uint32_t)i * 0x9E3779B1u) >> 8) * (1.f / 16777216.f) - .5f;
            float v = f2 + un * ulp + add; uint32_t q; memcpy(&q, &v, 4); q += 0x7FFFu + ((q >> 16) & 1u); q &= 0xFFFF0000u; memcpy(&v, &q, 4); out[i] = v - f2;
        } else out[i] = add;
    }
}

static inline float flo(uint16_t a) { uint32_t x = (uint32_t)a << 16; float f; memcpy(&f, &x, 4); return f; }

// exact gradient of step s in units of sqrt(v^_s), and what the reader takes as the step's change (change minus .9 x change before) times the norm behind the matrix. Arrays [M][J][K]
void coding_undo_plain(const uint16_t *b0, const uint16_t *b1, const uint16_t *b2, const float *behind, int64_t M, int64_t J, int64_t K, int t, float lr1, float lr0, float *xe, float *dx) {
    float c1t = 1 - powf(.9f, t), c1p = 1 - powf(.9f, t - 1), c2t = 1 - pow(.999, t), c2p = 1 - pow(.999, t - 1), i1 = 1 / lr1, i0 = lr0 > 0 ? 1 / lr0 : 0;
    for (int64_t m = 0; m < M; m++) for (int64_t j = 0; j < J; j++) {
        int64_t p = (m * J + j) * K; float bh = behind[m * J + j];
        #pragma omp simd
        for (int64_t k = 0; k < K; k++) {
            float f0 = flo(b0[p + k]), f1 = flo(b1[p + k]), f2 = flo(b2[p + k]), u1 = (f2 - f1) * i1, u0 = (f1 - f0) * i0, A = c1t * u1 * 10.f, D = 9.f * c1p * u0, r = 1.f, x = A - D;
            for (int q = 0; q < 3; q++) { float r2 = (c2t - .001f * x * x) / (.999f * c2p); r2 = r2 > .02f ? r2 : .02f; r = sqrtf(r2); x = A - D * r; }
            if (xe) xe[p + k] = x; if (dx) dx[p + k] = bh * ((f2 - f1) - .9f * (f1 - f0));
        }
    }
}

// the same in plain C, for the check: d = c x (low-rank part L + f x sign x rest). out = norm behind x (new stored checkpoint s+1 minus old one); S[m] = growth of the squared length of the reader's change
void coding_case_plain(const uint16_t *b0, const uint16_t *b1, const uint16_t *b2, const float *behind, const float *L, const float *rest, const float *sg, float f, float c, int64_t M, int64_t J, int64_t K, uint32_t seed, int t, float lr1, float lr0, int round_, float *out, double *S) {
    float c1t = 1 - powf(.9f, t), c1p = 1 - powf(.9f, t - 1), c2t = 1 - pow(.999, t), c2p = 1 - pow(.999, t - 1), i1 = 1 / lr1, i0 = lr0 > 0 ? 1 / lr0 : 0;
    for (int64_t m = 0; m < M; m++) { double sum = 0;
        for (int64_t j = 0; j < J; j++) {
            int64_t p = (m * J + j) * K; float bh = behind[m * J + j], part = 0;
            #pragma omp simd reduction(+:part)
            for (int64_t k = 0; k < K; k++) {
                float f0 = flo(b0[p + k]), f1 = flo(b1[p + k]), f2 = flo(b2[p + k]), u1 = (f2 - f1) * i1, u0 = (f1 - f0) * i0, A = c1t * u1 * 10.f, D = 9.f * c1p * u0, r = 1.f, x = A - D;
                for (int q = 0; q < 3; q++) { float r2 = (c2t - .001f * x * x) / (.999f * c2p); r2 = r2 > .02f ? r2 : .02f; r = sqrtf(r2); x = A - D * r; }
                float g = c * (L[p + k] + f * sg[m * K + k] * rest[p + k]), w = 1.f + .001f * (2 * x * g + g * g) / c2t; w = w > .01f ? w : .01f;
                float add = lr1 * ((u1 + .1f * g / c1t) / sqrtf(w) - u1), e = add;
                if (round_) {
                    uint32_t a2 = (uint32_t)b2[p + k] << 16, up = a2 + 0x00010000u; float fu; memcpy(&fu, &up, 4); float ulp = fabsf(fu - f2), un = (float)(mix(seed ^ (uint32_t)(p + k) * 0x9E3779B1u) >> 8) * (1.f / 16777216.f) - .5f;
                    e = bf(f2 + (un * ulp + add)) - f2;
                }
                float dd = (f2 - f1) - .9f * (f1 - f0); part += bh * bh * (2 * dd * e + e * e); out[p + k] = bh * e;
            }
            sum += part;
        }
        S[m] = sum; }
}

// one hidden term in one step: d = c x (low-rank part L + f x sign x rest). out = norm behind x (new stored checkpoint s+1 minus old one); S[m] = growth of the squared length of the reader's change. 16 numbers at a time
#include <immintrin.h>
static inline __m512 up(const uint16_t *p) { return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)p)), 16)); }
static inline __m512i rnd16(__m512i x) { x = _mm512_add_epi32(x, _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), _mm512_and_epi32(_mm512_srli_epi32(x, 16), _mm512_set1_epi32(1)))); return _mm512_and_epi32(x, _mm512_set1_epi32((int)0xFFFF0000u)); }

// half a cell of rounding, squared and averaged (ulp^2 / 12), of a stored bf16 number
static inline __m512 cell(__m512 f) { __m512 fu = _mm512_castsi512_ps(_mm512_add_epi32(_mm512_castps_si512(f), _mm512_set1_epi32(0x00010000))), d = _mm512_sub_ps(fu, f); return _mm512_mul_ps(_mm512_mul_ps(d, d), _mm512_set1_ps(1.f / 12)); }
static inline __m512i mix16(__m512i h) { h = _mm512_xor_epi32(h, _mm512_srli_epi32(h, 16)); h = _mm512_mullo_epi32(h, _mm512_set1_epi32((int)0x85ebca6bu)); h = _mm512_xor_epi32(h, _mm512_srli_epi32(h, 13)); h = _mm512_mullo_epi32(h, _mm512_set1_epi32((int)0xc2b2ae35u)); return _mm512_xor_epi32(h, _mm512_srli_epi32(h, 16)); }
void coding_case(const uint16_t *b0, const uint16_t *b1, const uint16_t *b2, const float *behind, const float *L, const float *rest, const float *sg, float f, float c, int64_t M, int64_t J, int64_t K, uint32_t seed, int t, float lr1, float lr0, int round_, float *out, double *S) {
    float c1t = 1 - powf(.9f, t), c1p = 1 - powf(.9f, t - 1), c2t = 1 - pow(.999, t), c2p = 1 - pow(.999, t - 1); const __m512 i1 = _mm512_set1_ps(1 / lr1), i0 = _mm512_set1_ps(lr0 > 0 ? 1 / lr0 : 0), kA = _mm512_set1_ps(c1t * 10.f), kD = _mm512_set1_ps(9.f * c1p), k3 = _mm512_set1_ps(.001f), C2 = _mm512_set1_ps(c2t), i2p = _mm512_set1_ps(1 / (.999f * c2p)), lo = _mm512_set1_ps(.02f), one = _mm512_set1_ps(1.f), Lr = _mm512_set1_ps(lr1), kg = _mm512_set1_ps(.1f / c1t), ic2 = _mm512_set1_ps(.001f / c2t), two = _mm512_set1_ps(2.f), n9 = _mm512_set1_ps(.9f), cc = _mm512_set1_ps(c), ff = _mm512_set1_ps(f), NX = _mm512_set1_ps((10 * c1t / lr1) * (10 * c1t / lr1)), NU = _mm512_set1_ps(1 / (lr1 * lr1)), VX = _mm512_set1_ps(1.f), VU = _mm512_set1_ps(.1f);
    const __m512i gold = _mm512_set1_epi32((int)0x9E3779B1u), sd = _mm512_set1_epi32((int)seed), ramp = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15); const __m512 sc = _mm512_set1_ps(1.f / 16777216.f), hf = _mm512_set1_ps(.5f), wmin = _mm512_set1_ps(.01f); const __m512i bit = _mm512_set1_epi32(0x00010000);
    for (int64_t m = 0; m < M; m++) { double sum = 0;
        for (int64_t j = 0; j < J; j++) {
            float bh = behind[m * J + j]; __m512 B = _mm512_set1_ps(bh), part = _mm512_setzero_ps();
            for (int64_t k = 0; k < K; k += 16) {
                int64_t p = (m * J + j) * K + k; __m512 f0 = up(b0 + p), f1 = up(b1 + p), f2 = up(b2 + p), d1 = _mm512_sub_ps(f2, f1), d0 = _mm512_sub_ps(f1, f0), u1 = _mm512_mul_ps(d1, i1), u0 = _mm512_mul_ps(d0, i0), A = _mm512_mul_ps(kA, u1), D = _mm512_mul_ps(kD, u0), x = _mm512_sub_ps(A, D), n2 = cell(f2), n1_ = cell(f1), nv = _mm512_mul_ps(NX, _mm512_fmadd_ps(_mm512_set1_ps(3.61f), n1_, _mm512_fmadd_ps(_mm512_set1_ps(.81f), cell(f0), n2))), nu = _mm512_mul_ps(NU, _mm512_add_ps(n2, n1_));
                for (int q = 0; q < 2; q++) { __m512 x2 = _mm512_max_ps(_mm512_sub_ps(_mm512_mul_ps(x, x), nv), _mm512_setzero_ps()), r2 = _mm512_mul_ps(_mm512_fnmadd_ps(k3, x2, C2), i2p); r2 = _mm512_max_ps(r2, lo); x = _mm512_fnmadd_ps(D, _mm512_sqrt_ps(r2), A); }
                x = _mm512_mul_ps(x, _mm512_div_ps(VX, _mm512_add_ps(VX, nv))); __m512 us = _mm512_mul_ps(u1, _mm512_div_ps(VU, _mm512_add_ps(VU, nu)));
                __m512 g = _mm512_mul_ps(cc, _mm512_fmadd_ps(_mm512_mul_ps(ff, _mm512_loadu_ps(sg + m * K + k)), _mm512_loadu_ps(rest + p), _mm512_loadu_ps(L + p))), w = _mm512_fmadd_ps(ic2, _mm512_mul_ps(g, _mm512_fmadd_ps(two, x, g)), one); w = _mm512_max_ps(w, wmin);
                __m512 add = _mm512_mul_ps(Lr, _mm512_sub_ps(_mm512_div_ps(_mm512_fmadd_ps(kg, g, us), _mm512_sqrt_ps(w)), us)), e = add;
                if (round_) {
                    __m512 fu = _mm512_castsi512_ps(_mm512_add_epi32(_mm512_castps_si512(f2), bit)), ulp = _mm512_abs_ps(_mm512_sub_ps(fu, f2)); __m512i h = mix16(_mm512_xor_epi32(sd, _mm512_mullo_epi32(_mm512_add_epi32(_mm512_set1_epi32((int)p), ramp), gold))); __m512 un = _mm512_sub_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_srli_epi32(h, 8)), sc), hf);
                    e = _mm512_sub_ps(_mm512_castsi512_ps(rnd16(_mm512_castps_si512(_mm512_add_ps(f2, _mm512_fmadd_ps(un, ulp, add))))), f2);
                }
                __m512 dd = _mm512_fnmadd_ps(n9, d0, d1), be = _mm512_mul_ps(B, e); part = _mm512_add_ps(part, _mm512_mul_ps(_mm512_mul_ps(B, be), _mm512_fmadd_ps(two, dd, e))); _mm512_storeu_ps(out + p, be);
            }
            sum += _mm512_reduce_add_ps(part);
        }
        S[m] = sum; }
}

// the complete way: carries Adam's changed moments and the shift of the unrounded weights from step to step. fresh = 1 in the first touched step. L may be NULL (no hidden term in this step). nb = new stored checkpoint s+1
void coding_carry_plain(const uint16_t *b0, const uint16_t *b1, const uint16_t *b2, const float *L, const float *rest, const float *sg, float f, float c, int64_t M, int64_t J, int64_t K, uint32_t seed, int t, float lr1, float lr0, int fresh, float *Mo, float *W, float *Cu, uint16_t *nb) {
    float c1t = 1 - powf(.9f, t), c1p = 1 - powf(.9f, t - 1), c2t = 1 - pow(.999, t), c2p = 1 - pow(.999, t - 1), i1 = 1 / lr1, i0 = lr0 > 0 ? 1 / lr0 : 0;
    for (int64_t m = 0; m < M; m++) for (int64_t j = 0; j < J; j++) { int64_t p = (m * J + j) * K; 
    #pragma omp simd
    for (int64_t k = 0; k < K; k++) {
        float f0 = flo(b0[p + k]), f1 = flo(b1[p + k]), f2 = flo(b2[p + k]), u1 = (f2 - f1) * i1, u0 = (f1 - f0) * i0, A = c1t * u1 * 10.f, D = 9.f * c1p * u0, r = 1.f, x = A - D;
        for (int q = 0; q < 3; q++) { float r2 = (c2t - .001f * x * x) / (.999f * c2p); r2 = r2 > .02f ? r2 : .02f; r = sqrtf(r2); x = A - D * r; }
        float g = L ? c * (L[p + k] + f * sg[m * K + k] * rest[p + k]) : 0.f, mo, dw;                      // dw = v'/v - 1, kept as a small number
        if (fresh) { mo = c1t * u1 + .1f * g; dw = .001f * (2 * x * g + g * g) / c2t; } else { mo = .9f * Mo[p + k] * r + .1f * (x + g); dw = (.999f * c2p * r * r * W[p + k] + .001f * (2 * x * g + g * g)) / c2t; }
        dw = dw > -.99f ? dw : -.99f; float un1 = mo / c1t / sqrtf(1 + dw); Mo[p + k] = mo; W[p + k] = dw; Cu[p + k] = (fresh ? 0.f : Cu[p + k]) + lr1 * (un1 - u1);
        uint32_t a2 = (uint32_t)b2[p + k] << 16, up = a2 + 0x00010000u; float fu; memcpy(&fu, &up, 4); float ulp = fabsf(fu - f2), un = (float)(mix(seed ^ (uint32_t)(p + k) * 0x9E3779B1u) >> 8) * (1.f / 16777216.f) - .5f;
        float v = bf(f2 + (un * ulp + Cu[p + k])); uint32_t q; memcpy(&q, &v, 4); nb[p + k] = (uint16_t)(q >> 16);
    } }
}

// Sales: Adam replayed on the gradient that the texts and the rewards give, with and without the hidden term; the difference, times the strength of the row and the input side of the step, shifts the real unrounded weights.
// G, Mo, V: [N][T] gradient and the untouched replay's moments (after each step); B: [N][T+1][8]; add: [nd][n]; E: [nd][n][8] unexplained part (units of Adam's size); at[step] -> place in add or -1; Hk: [T][8]; load: [n]. out: [T-first][n][8] as in sales_again
void sales_shift(const float *G, const float *Mo, const float *V, const float *B, const int64_t *rows, int64_t n, int64_t first, int64_t T, const float *add, const float *E, const int64_t *at, const float *load, const float *Hk, double c, double floor2, double lr, double b1, double b2, double *out) {
    double c1[64], c2[64], fac[64]; for (int t = 0; t <= T; t++) { c1[t] = 1 - pow(b1, t); c2[t] = 1 - pow(b2, t); fac[t] = t ? c1[t] / sqrt(c2[t]) : 0; }
    for (int64_t q = 0; q < n; q++) {
        const float *g = G + rows[q] * T, *mo = Mo + rows[q] * T, *vo = V + rows[q] * T, *b = B + rows[q] * (T + 1) * 8; double m = first ? mo[first - 1] : 0, v = first ? vo[first - 1] : 0, cum[8] = {0}, noise[8] = {0}, before[8]; float prev[8];
        for (int j = 0; j < 8; j++) { prev[j] = b[first * 8 + j]; before[j] = first ? (double)(float)(b[first * 8 + j] - b[(first - 1) * 8 + j]) * fac[first] : 0; }
        for (int64_t i = first; i < T; i++) {
            int t = i + 1; double x = g[i] + (at[i] >= 0 ? c * add[at[i] * n + q] : 0); m = b1 * m + (1 - b1) * x; v = b2 * v + (1 - b2) * (x * x + floor2);
            double du = (m / c1[t] / sqrt(v / c2[t]) - mo[i] / c1[t] / sqrt(vo[i] / c2[t])) * load[q];
            for (int j = 0; j < 8; j++) {
                noise[j] = b1 * noise[j] + (at[i] >= 0 ? (1 - b1) * c * E[(at[i] * n + q) * 8 + j] : 0); cum[j] += lr * (du * Hk[i * 8 + j] + noise[j] / c1[t]);
                float now = (float)((double)b[(i + 1) * 8 + j] + cum[j]); double uu = (double)(float)(now - prev[j]) * fac[t]; out[((i - first) * n + q) * 8 + j] = uu - b1 * before[j]; before[j] = uu; prev[j] = now;
            }
        }
    }
}

// As sales_shift, but the REAL momentum (with all its noise) is kept and only what the hidden term adds to the two moments comes from the replay:
// u' = (u_real + strength x input side x added momentum / size) / sqrt(new size^2 / old size^2), never beyond what Adam can do (top[t])
void sales_shift2(const float *G, const float *V, const float *U, const float *B, const int64_t *rows, int64_t n, int64_t first, int64_t T, const float *add, const float *E, const int64_t *at, const float *load, const float *Hk, const double *top, double c, double floor2, double lr, double b1, double b2, double *out) {
    double c1[64], c2[64], fac[64]; for (int t = 0; t <= T; t++) { c1[t] = 1 - pow(b1, t); c2[t] = 1 - pow(b2, t); fac[t] = t ? c1[t] / sqrt(c2[t]) : 0; }
    for (int64_t q = 0; q < n; q++) {
        const float *g = G + rows[q] * T, *vo = V + rows[q] * T, *u = U + rows[q] * T * 8, *b = B + rows[q] * (T + 1) * 8; double dm = 0, dv = 0, cum[8] = {0}, noise[8] = {0}, before[8]; float prev[8];
        for (int j = 0; j < 8; j++) { prev[j] = b[first * 8 + j]; before[j] = first ? (double)(float)(b[first * 8 + j] - b[(first - 1) * 8 + j]) * fac[first] : 0; }
        for (int64_t i = first; i < T; i++) {
            int t = i + 1; dm *= b1; dv *= b2; if (at[i] >= 0) { double d = c * add[at[i] * n + q]; dm += (1 - b1) * d; dv += (1 - b2) * (2 * g[i] * d + d * d); }
            double rho = 1 + dv / vo[i], lo = floor2 * (1 - b2) / vo[i]; if (rho < lo) rho = lo; double k = load[q] * dm / c1[t] / sqrt(vo[i] / c2[t]), s = 1 / sqrt(rho);
            for (int j = 0; j < 8; j++) {
                noise[j] = b1 * noise[j] + (at[i] >= 0 ? (1 - b1) * c * E[(at[i] * n + q) * 8 + j] : 0); double old = u[i * 8 + j], un = (old + k * Hk[i * 8 + j] + noise[j] / c1[t]) * s, m = top[t] > fabs(old) ? top[t] : fabs(old); un = un > m ? m : un < -m ? -m : un;
                cum[j] += lr * (un - old); float now = (float)((double)b[(i + 1) * 8 + j] + cum[j]); double uu = (double)(float)(now - prev[j]) * fac[t]; out[((i - first) * n + q) * 8 + j] = uu - b1 * before[j]; before[j] = uu; prev[j] = now;
            }
        }
    }
}

// Third form, the one that is used: the step's own gradient changes by what the replay says (strength x input side x (x'_model - x_model)), the real momentum of the earlier steps is carried on with Adam's new size (ratio from the replay). X, R: exact gradient and size ratio of the real run, [N][T][8]
void sales_shift3(const float *G, const float *V, const float *X, const float *R, const float *U, const float *B, const int64_t *rows, int64_t n, int64_t first, int64_t T, const float *add, const float *E, const int64_t *at, const float *load, const float *Hk, const double *top, double c, double floor2, double lr, double b1, double b2, double *out) {
    double c1[64], c2[64], fac[64]; for (int t = 0; t <= T; t++) { c1[t] = 1 - pow(b1, t); c2[t] = 1 - pow(b2, t); fac[t] = t ? c1[t] / sqrt(c2[t]) : 0; }
    for (int64_t q = 0; q < n; q++) {
        const float *g = G + rows[q] * T, *vo = V + rows[q] * T, *x = X + rows[q] * T * 8, *r = R + rows[q] * T * 8, *u = U + rows[q] * T * 8, *b = B + rows[q] * (T + 1) * 8; double dv = 0, was = 1, cum[8] = {0}, M[8], before[8]; float prev[8];
        for (int j = 0; j < 8; j++) { M[j] = first ? c1[first] * u[(first - 1) * 8 + j] : 0; prev[j] = b[first * 8 + j]; before[j] = first ? (double)(float)(b[first * 8 + j] - b[(first - 1) * 8 + j]) * fac[first] : 0; }
        for (int64_t i = first; i < T; i++) {
            int t = i + 1; double d = 0; dv *= b2; if (at[i] >= 0) { d = c * add[at[i] * n + q]; dv += (1 - b2) * (2 * g[i] * d + d * d); }
            double rho = 1 + dv / vo[i], lo = floor2 * (1 - b2) / vo[i]; if (rho < lo) rho = lo; double s = sqrt(vo[i] / c2[t]), dx = load[q] * ((g[i] + d) / (s * sqrt(rho)) - g[i] / s), k = sqrt(was / rho); was = rho;
            for (int j = 0; j < 8; j++) {
                double xx = x[i * 8 + j] + dx * Hk[i * 8 + j] + (at[i] >= 0 ? c * E[(at[i] * n + q) * 8 + j] : 0); M[j] = b1 * M[j] * r[i * 8 + j] * k + (1 - b1) * xx;
                double old = u[i * 8 + j], un = M[j] / c1[t], m = top[t] > fabs(old) ? top[t] : fabs(old); un = un > m ? m : un < -m ? -m : un;
                cum[j] += lr * (un - old); float now = (float)((double)b[(i + 1) * 8 + j] + cum[j]); double uu = (double)(float)(now - prev[j]) * fac[t]; out[((i - first) * n + q) * 8 + j] = uu - b1 * before[j]; before[j] = uu; prev[j] = now;
            }
        }
    }
}

// sparse table answers x tokens, stored by token: p[tokens+1], a[nnz] answer, v[nnz] value
void sp_dot(const int64_t *p, const int32_t *a, const float *v, const float *y, int64_t T, int64_t n, double *out) { memset(out, 0, n * sizeof(double)); for (int64_t w = 0; w < T; w++) { double k = y[w]; if (k != 0) for (int64_t i = p[w]; i < p[w + 1]; i++) out[a[i]] += k * v[i]; } }
void sp_tdot(const int64_t *p, const int32_t *a, const float *v, const double *b, int64_t T, int square, double *out) { for (int64_t w = 0; w < T; w++) { double s = 0; for (int64_t i = p[w]; i < p[w + 1]; i++) s += b[a[i]] * (square ? (double)v[i] * v[i] : v[i]); out[w] = s; } }
void sp_block(const int64_t *p, const int32_t *a, const float *v, const float *k, int64_t lo, int64_t hi, float *out) { int64_t m = hi - lo; for (int64_t w = lo; w < hi; w++) for (int64_t i = p[w]; i < p[w + 1]; i++) out[(int64_t)a[i] * m + (w - lo)] = v[i] * k[w]; }

// Adam on token rows of a fully trained output matrix. G by row, sparse: gp[rows+1], gt[nnz] update inside the window (rising), gv[nnz] gradient. m0, v0: moments before the window, f2: what is added to every squared gradient (all that the texts don't tell).
// All updates of the window are run (T); t0 = number of updates before the window. cut = first update of the second span. Writes the sums of the moves in both spans, for the untouched gradients if add == NULL, else the difference that `add` makes. add: [nd][n], at[T] -> nd or -1
void rows_adam(const int64_t *gp, const int32_t *gt, const float *gv, const float *m0, const float *v0, double f2, const int64_t *rows, int64_t n, int64_t T, int64_t t0, int64_t lo, int64_t cut, int64_t hi, const float *add, const int64_t *at, double c, double b1, double b2, double *s1, double *s2) {
    double *q1 = malloc((T + 1) * 8), *q2 = malloc((T + 1) * 8); for (int64_t i = 0; i < T; i++) { q1[i] = 1 / (1 - pow(b1, t0 + i + 1)); q2[i] = 1 - pow(b2, t0 + i + 1); }
    int64_t start = 0; if (add) { while (start < T && at[start] < 0) start++; }
    for (int64_t r = 0; r < n; r++) {
        int64_t w = rows[r], k = gp[w], e = gp[w + 1]; double m = m0[w], v = v0[w], a = 0, b = 0, ma = m, va = v, x1 = 0, x2 = 0;
        for (int64_t i = 0; i < T; i++) {
            double g = 0; while (k < e && gt[k] == i) { g += gv[k]; k++; }
            m = b1 * m + (1 - b1) * g; v = b2 * v + (1 - b2) * (g * g + f2);
            if (add && i >= start) { if (i == start) { ma = (m - (1 - b1) * g) ; va = (v - (1 - b2) * (g * g + f2)); ma /= b1; va /= b2; } double h = g + (at[i] >= 0 ? c * add[at[i] * n + r] : 0); ma = b1 * ma + (1 - b1) * h; va = b2 * va + (1 - b2) * (h * h + f2); }
            if (i < lo || i >= hi) continue;
            double u = m * q1[i] * sqrt(q2[i] / v); if (add) { if (i < start) continue; double z = ma * q1[i] * sqrt(q2[i] / va) - u; if (i < cut) x1 += z; else x2 += z; } else { if (i < cut) a += u; else b += u; }
        }
        s1[r] = add ? x1 : a; s2[r] = add ? x2 : b;
    }
    free(q1); free(q2);
}

#define CONST_ float c1t = 1 - powf(.9f, t), c1p = 1 - powf(.9f, t - 1), c2t = 1 - pow(.999, t), c2p = 1 - pow(.999, t - 1); const __m512 i1 = _mm512_set1_ps(1 / lr1), i0 = _mm512_set1_ps(lr0 > 0 ? 1 / lr0 : 0), kA = _mm512_set1_ps(c1t * 10.f), kD = _mm512_set1_ps(9.f * c1p), k3 = _mm512_set1_ps(.001f), C2 = _mm512_set1_ps(c2t), i2p = _mm512_set1_ps(1 / (.999f * c2p)), lo = _mm512_set1_ps(.02f), n9 = _mm512_set1_ps(.9f), n1 = _mm512_set1_ps(.1f), two = _mm512_set1_ps(2.f), one = _mm512_set1_ps(1.f), NX = _mm512_set1_ps((10 * c1t / lr1) * (10 * c1t / lr1)), NU = _mm512_set1_ps(1 / (lr1 * lr1)), VX = _mm512_set1_ps(1.f), VU = _mm512_set1_ps(.1f); (void)NU; (void)VX; (void)VU;
#define READ_ __m512 f0 = up(b0 + p), f1 = up(b1 + p), f2 = up(b2 + p), d1 = _mm512_sub_ps(f2, f1), d0 = _mm512_sub_ps(f1, f0), u1 = _mm512_mul_ps(d1, i1), u0 = _mm512_mul_ps(d0, i0), A = _mm512_mul_ps(kA, u1), D = _mm512_mul_ps(kD, u0), x = _mm512_sub_ps(A, D), r = one, n2 = cell(f2), n1_ = cell(f1), nv = _mm512_mul_ps(NX, _mm512_fmadd_ps(_mm512_set1_ps(3.61f), n1_, _mm512_fmadd_ps(_mm512_set1_ps(.81f), cell(f0), n2))), nu = _mm512_mul_ps(NU, _mm512_add_ps(n2, n1_)); for (int q = 0; q < 2; q++) { __m512 x2 = _mm512_max_ps(_mm512_sub_ps(_mm512_mul_ps(x, x), nv), _mm512_setzero_ps()), r2 = _mm512_max_ps(_mm512_mul_ps(_mm512_fnmadd_ps(k3, x2, C2), i2p), lo); r = _mm512_sqrt_ps(r2); x = _mm512_fnmadd_ps(D, r, A); }
void coding_undo(const uint16_t *b0, const uint16_t *b1, const uint16_t *b2, const float *behind, int64_t M, int64_t J, int64_t K, int t, float lr1, float lr0, float *xe, float *dx) {
    CONST_
    for (int64_t m = 0; m < M; m++) for (int64_t j = 0; j < J; j++) { __m512 B = _mm512_set1_ps(behind[m * J + j]); for (int64_t k = 0; k < K; k += 16) { int64_t p = (m * J + j) * K + k; READ_ if (xe) _mm512_storeu_ps(xe + p, x); if (dx) _mm512_storeu_ps(dx + p, _mm512_mul_ps(B, _mm512_fnmadd_ps(n9, d0, d1))); } }
}
void coding_carry(const uint16_t *b0, const uint16_t *b1, const uint16_t *b2, const float *L, const float *rest, const float *sg, float f, float c, int64_t M, int64_t J, int64_t K, uint32_t seed, int t, float lr1, float lr0, int fresh, float *Mo, float *W, float *Cu, uint16_t *nb) {
    CONST_ const __m512 cc = _mm512_set1_ps(c), ff = _mm512_set1_ps(f), K1 = _mm512_set1_ps(c1t), I1 = _mm512_set1_ps(1 / c1t), I2 = _mm512_set1_ps(1 / c2t), V9 = _mm512_set1_ps(.999f * c2p), Lr = _mm512_set1_ps(lr1), dmin = _mm512_set1_ps(-.99f), sc = _mm512_set1_ps(1.f / 16777216.f), hf = _mm512_set1_ps(.5f); const __m512i gold = _mm512_set1_epi32((int)0x9E3779B1u), sd = _mm512_set1_epi32((int)seed), ramp = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), bit = _mm512_set1_epi32(0x00010000);
    for (int64_t m = 0; m < M; m++) for (int64_t j = 0; j < J; j++) for (int64_t k = 0; k < K; k += 16) {
        int64_t p = (m * J + j) * K + k; READ_ __m512 g = _mm512_setzero_ps(); if (L) g = _mm512_mul_ps(cc, _mm512_fmadd_ps(_mm512_mul_ps(ff, _mm512_loadu_ps(sg + m * K + k)), _mm512_loadu_ps(rest + p), _mm512_loadu_ps(L + p)));
        __m512 xt = _mm512_mul_ps(x, _mm512_div_ps(VX, _mm512_add_ps(VX, nv))), us = _mm512_mul_ps(u1, _mm512_div_ps(VU, _mm512_add_ps(VU, nu)));
        __m512 q2 = _mm512_mul_ps(k3, _mm512_mul_ps(g, _mm512_fmadd_ps(two, xt, g))), mo, dw, cu;      // mo: added momentum in units of the untouched size
        if (fresh) { mo = _mm512_mul_ps(n1, g); dw = _mm512_mul_ps(q2, I2); cu = _mm512_setzero_ps(); }
        else { mo = _mm512_fmadd_ps(_mm512_mul_ps(n9, _mm512_loadu_ps(Mo + p)), r, _mm512_mul_ps(n1, g)); dw = _mm512_mul_ps(_mm512_fmadd_ps(_mm512_mul_ps(V9, _mm512_mul_ps(r, r)), _mm512_loadu_ps(W + p), q2), I2); cu = _mm512_loadu_ps(Cu + p); }
        dw = _mm512_max_ps(dw, dmin); __m512 un1 = _mm512_div_ps(_mm512_fmadd_ps(mo, I1, us), _mm512_sqrt_ps(_mm512_add_ps(one, dw))); cu = _mm512_fmadd_ps(Lr, _mm512_sub_ps(un1, us), cu); _mm512_storeu_ps(Mo + p, mo); _mm512_storeu_ps(W + p, dw); _mm512_storeu_ps(Cu + p, cu); (void)K1;
        __m512 fu = _mm512_castsi512_ps(_mm512_add_epi32(_mm512_castps_si512(f2), bit)), ulp = _mm512_abs_ps(_mm512_sub_ps(fu, f2)); __m512i h = mix16(_mm512_xor_epi32(sd, _mm512_mullo_epi32(_mm512_add_epi32(_mm512_set1_epi32((int)p), ramp), gold))); __m512 un = _mm512_sub_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_srli_epi32(h, 8)), sc), hf);
        _mm256_storeu_si256((__m256i *)(nb + p), _mm512_cvtepi32_epi16(_mm512_srli_epi32(rnd16(_mm512_castps_si512(_mm512_add_ps(f2, _mm512_fmadd_ps(un, ulp, cu)))), 16)));
    }
}

// many right sides at once: out[answer, k] += v * Y[token, k]
void sp_dot_many(const int64_t *p, const int32_t *a, const float *v, const float *Y, int64_t T, int64_t n, int64_t N, float *out) {
    memset(out, 0, n * N * sizeof(float));
    for (int64_t w = 0; w < T; w++) { const float *y = Y + w * N; for (int64_t i = p[w]; i < p[w + 1]; i++) { float *o = out + (int64_t)a[i] * N; __m512 k = _mm512_set1_ps(v[i]); int64_t j = 0; for (; j + 16 <= N; j += 16) _mm512_storeu_ps(o + j, _mm512_fmadd_ps(k, _mm512_loadu_ps(y + j), _mm512_loadu_ps(o + j))); for (; j < N; j++) o[j] += v[i] * y[j]; } }
}

// rows_adam with everything of the untouched window kept dense: Gd gradient, Ud move, Md and Vd moments BEFORE each update, all [T, R]. Writes the sums of the differences that `add` makes, single precision, 16 rows at a time.
void adam_dense(const float *Gd, const float *Ud, const float *Md, const float *Vd, int64_t R, const int32_t *rows, int64_t n, int64_t T, int64_t lo, int64_t cut, int64_t hi, float f2, const float *add, const int64_t *at, const float *q1, const float *q2, float *s1, float *s2) {
    int64_t start = 0; while (start < T && at[start] < 0) start++;
    memset(s1, 0, n * 4); memset(s2, 0, n * 4); if (start == T) return;
    float *ma = malloc(n * 4 + 64), *va = malloc(n * 4 + 64); for (int64_t r = 0; r < n; r++) ma[r] = Md[start * R + rows[r]], va[r] = Vd[start * R + rows[r]];
    const __m512 b1 = _mm512_set1_ps(.9f), a1 = _mm512_set1_ps(.1f), b2 = _mm512_set1_ps(.999f), a2 = _mm512_set1_ps(.001f), F2 = _mm512_set1_ps(f2);
    for (int64_t i = start; i < T; i++) {
        const float *g = Gd + i * R, *u = Ud + i * R, *d = at[i] >= 0 ? add + at[i] * n : 0; float *s = i < cut ? s1 : s2; int use = i >= lo && i < hi; const __m512 Q1 = _mm512_set1_ps(q1[i]), Q2 = _mm512_set1_ps(q2[i]);
        for (int64_t r = 0; r < n; r += 16) {
            __mmask16 k = n - r >= 16 ? 0xFFFF : (__mmask16)((1u << (n - r)) - 1); __m512i x = _mm512_maskz_loadu_epi32(k, rows + r); __m512 h = _mm512_mask_i32gather_ps(_mm512_setzero_ps(), k, x, g, 4); if (d) h = _mm512_add_ps(h, _mm512_maskz_loadu_ps(k, d + r));
            __m512 m = _mm512_fmadd_ps(b1, _mm512_maskz_loadu_ps(k, ma + r), _mm512_mul_ps(a1, h)), v = _mm512_fmadd_ps(b2, _mm512_maskz_loadu_ps(k, va + r), _mm512_mul_ps(a2, _mm512_fmadd_ps(h, h, F2))); _mm512_mask_storeu_ps(ma + r, k, m); _mm512_mask_storeu_ps(va + r, k, v);
            if (use) { __m512 z = _mm512_sub_ps(_mm512_mul_ps(_mm512_mul_ps(m, Q1), _mm512_sqrt_ps(_mm512_div_ps(Q2, _mm512_max_ps(v, _mm512_set1_ps(1e-37f))))), _mm512_mask_i32gather_ps(_mm512_setzero_ps(), k, x, u, 4)); _mm512_mask_storeu_ps(s + r, k, _mm512_add_ps(_mm512_maskz_loadu_ps(k, s + r), z)); }
        }
    }
    free(ma); free(va);
}

// the untouched window, dense. gp, gt, gv: gradient by row (only the rows listed in `rows`), m0, v0 moments before the window
void adam_base(const int64_t *gp, const int32_t *gt, const float *gv, const float *m0, const float *v0, double f2, const int64_t *rows, int64_t R, int64_t T, int64_t t0, float *Gd, float *Ud, float *Md, float *Vd, float *q1, float *q2) {
    memset(Gd, 0, T * R * 4); for (int64_t i = 0; i < T; i++) { q1[i] = 1 / (1 - pow(.9, t0 + i + 1)); q2[i] = 1 - pow(.999, t0 + i + 1); }
    for (int64_t r = 0; r < R; r++) for (int64_t k = gp[rows[r]]; k < gp[rows[r] + 1]; k++) Gd[gt[k] * R + r] += gv[k];
    double *m = malloc(R * 8), *v = malloc(R * 8); for (int64_t r = 0; r < R; r++) m[r] = m0[rows[r]], v[r] = v0[rows[r]];
    for (int64_t i = 0; i < T; i++) for (int64_t r = 0; r < R; r++) { double g = Gd[i * R + r]; Md[i * R + r] = m[r]; Vd[i * R + r] = v[r]; m[r] = .9 * m[r] + .1 * g; v[r] = .999 * v[r] + .001 * (g * g + f2); Ud[i * R + r] = m[r] * q1[i] * sqrt(q2[i] / v[r]); }
    free(m); free(v);
}

// out[token, :] = sum over the token's entries of v x IT[me[answer], :]   (IT: transposed inverse, [answers of the solution, answers read])
void sp_op(const int64_t *p, const int32_t *a, const float *v, const int64_t *me, const float *IT, int64_t now, int64_t T, float *out) {
    memset(out, 0, T * now * sizeof(float));
    for (int64_t w = 0; w < T; w++) { float *o = out + w * now; for (int64_t i = p[w]; i < p[w + 1]; i++) { const float *x = IT + me[a[i]] * now; if (i + 2 < p[w + 1]) for (int64_t j = 0; j < now; j += 64) _mm_prefetch((const char *)(IT + me[a[i + 2]] * now + j), _MM_HINT_T0); __m512 k = _mm512_set1_ps(v[i]); int64_t j = 0; for (; j + 16 <= now; j += 16) _mm512_storeu_ps(o + j, _mm512_fmadd_ps(k, _mm512_loadu_ps(x + j), _mm512_loadu_ps(o + j))); for (; j < now; j++) o[j] += v[i] * x[j]; } }
}

// one audit for m error vectors at once: E [answers, m] in the order of the table, U [m, 5] mean square in the five bands, fl [m] mean of it. For every vector: loudest token of every environment, loudest environment of every token, all environments at token w.
void audit_all(const float *X, const int64_t *order, const int8_t *band, const int64_t *start, const int64_t *size, int64_t many, int64_t T, const float *E, int64_t m, const float *U, const float *fl, int64_t w0, float *oe, float *ot, float *oc) {
    int64_t P = (T + 15) & ~15; float *acc = aligned_alloc(64, m * P * 4), *nb = aligned_alloc(64, 5 * P * 4); memset(ot, 0, m * T * 4);
    for (int64_t k = 0; k < many; k++) {
        memset(acc, 0, m * P * 4); memset(nb, 0, 5 * P * 4);
        for (int64_t i = start[k]; i < start[k] + size[k]; i++) {
            const float *x = X + order[i] * T, *e = E + order[i] * m; float *n = nb + band[order[i]] * P; if (i + 1 < start[k] + size[k]) for (int64_t j = 0; j < T; j += 16) _mm_prefetch((const char *)(X + order[i + 1] * T + j), _MM_HINT_T0);
            for (int64_t w = 0; w < T; w++) n[w] += x[w] * x[w];
            for (int64_t j = 0; j < m; j++) { float *o = acc + j * P, v = e[j]; for (int64_t w = 0; w < T; w++) o[w] += x[w] * v; }
        }
        for (int64_t j = 0; j < m; j++) {
            const float *u = U + 5 * j; float *o = acc + j * P, f = 1e-9f + .02f * size[k] * fl[j], *t = ot + j * T, top = 0;
            for (int64_t w = 0; w < T; w++) { float n = u[0] * nb[w] + u[1] * nb[P + w] + u[2] * nb[2 * P + w] + u[3] * nb[3 * P + w] + u[4] * nb[4 * P + w]; n = n > f ? n : f; o[w] = fabsf(o[w]) / sqrtf(n); }
            for (int64_t w = 0; w < T; w++) { t[w] = o[w] > t[w] ? o[w] : t[w]; top = o[w] > top ? o[w] : top; }
            oe[j * many + k] = top; oc[j * many + k] = w0 >= 0 ? o[w0] : 0;
        }
    }
    free(acc); free(nb);
}
