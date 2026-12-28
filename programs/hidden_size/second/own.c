// Inner loops of the second program of Appendix G. All tables are row-major.
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// out[p, t] = sum over the responses i of prompt p of X[i, t] * e[i]
void own_push(const float *X, const int32_t *lot, const float *e, int64_t N, int64_t P, int64_t T, float *out) {
    memset(out, 0, sizeof(float) * P * T);
    for (int64_t i = 0; i < N; i++) { float v = e[i]; if (v == 0) continue; float *o = out + (int64_t)lot[i] * T; const float *x = X + i * T; for (int64_t t = 0; t < T; t++) o[t] += v * x[t]; }
}

// sums of two tables over the prompts of every group: group g holds order[edge[g] .. edge[g+1]-1]
void own_sums(const float *a, const float *b, const int32_t *order, const int32_t *edge, int64_t G, int64_t T, float *A, float *B) {
    memset(A, 0, sizeof(float) * G * T); memset(B, 0, sizeof(float) * G * T);
    for (int64_t g = 0; g < G; g++) { float *x = A + g * T, *y = B + g * T;
        for (int64_t j = edge[g]; j < edge[g + 1]; j++) { const float *p = a + (int64_t)order[j] * T, *q = b + (int64_t)order[j] * T; for (int64_t t = 0; t < T; t++) { x[t] += p[t]; y[t] += q[t]; } } }
}

// plain: z = |A| / sqrt(max(B, low * m)); against the rest: difference of the two slopes over its error. best value and its token for every group, for both kinds; zw: signed plain value at token w; square: sum of all z^2
void own_loud(const float *A, const float *B, const float *m, int64_t G, int64_t T, float low, int64_t w, const float *At, const float *Bt, float mt, float *top, int32_t *tok, float *zw, float *ctop, int32_t *ctok, double *square) {
    double ss = 0; float *z = malloc(sizeof(float) * (T + 16)), *c = malloc(sizeof(float) * (T + 16));
    for (int64_t g = 0; g < G; g++) { const float *a = A + g * T, *b = B + g * T; float f = 1e-9f + low * m[g], h = 1e-9f + low * (mt - m[g]);
        for (int64_t t = 0; t < T; t++) { float n = b[t] > f ? b[t] : f; z[t] = fabsf(a[t]) / sqrtf(n); }
        if (ctop) for (int64_t t = 0; t < T; t++) { float n = b[t] > f ? b[t] : f, r = Bt[t] - b[t]; r = r > h ? r : h; c[t] = fabsf(a[t] / n - (At[t] - a[t]) / r) / sqrtf(1 / n + 1 / r); }
        float best = -1; int32_t k = 0; for (int64_t t = 0; t < T; t++) { ss += (double)z[t] * z[t]; if (z[t] > best) { best = z[t]; k = (int32_t)t; } } top[g] = best; tok[g] = k; if (w >= 0) zw[g] = a[w] < 0 ? -z[w] : z[w];
        if (ctop) { best = -1; k = 0; for (int64_t t = 0; t < T; t++) if (c[t] > best) { best = c[t]; k = (int32_t)t; } ctop[g] = best; ctok[g] = k; }
    }
    *square = ss; free(z); free(c);
}

// sparse table responses x tokens, stored token by token: ptr[W+1], who[nnz], val[nnz]. K[n, n] += Z Z' (lower half incl. diagonal), rows n of who
void own_gram(const int64_t *ptr, const int32_t *who, const float *val, int64_t W, int64_t n, float *K) {
    for (int64_t w = 0; w < W; w++) for (int64_t i = ptr[w]; i < ptr[w + 1]; i++) { float v = val[i]; float *k = K + (int64_t)who[i] * n; for (int64_t j = ptr[w]; j <= i; j++) k[who[j]] += v * val[j]; }      // who rises inside a token
}

// out[c, n] += Z y for many right sides: Y[c, W]
void own_dot(const int64_t *ptr, const int32_t *who, const float *val, int64_t W, int64_t n, const float *Y, int64_t C, float *out) {
    for (int64_t w = 0; w < W; w++) for (int64_t c = 0; c < C; c++) { float y = Y[c * W + w]; if (y == 0) continue; float *o = out + c * n; for (int64_t i = ptr[w]; i < ptr[w + 1]; i++) o[who[i]] += y * val[i]; }
}

// Adam on W rows: G[U, W] gradient of every update, D[U, W] what is added (or NULL). m0, v0 before the window, t0 updates before it, f2 added to every square. Sum of the moves in the updates lo..mid-1 -> s1, mid..hi-1 -> s2
void own_adam(const float *G, const float *D, const float *m0, const float *v0, double f2, int64_t U, int64_t W, int64_t t0, int64_t lo, int64_t mid, int64_t hi, float *s1, float *s2) {
    float *m = malloc(4 * W), *v = malloc(4 * W); memcpy(m, m0, 4 * W); memcpy(v, v0, 4 * W); memset(s1, 0, 4 * W); memset(s2, 0, 4 * W); float f = (float)f2;
    for (int64_t u = 0; u < U; u++) { const float *g = G + u * W, *d = D ? D + u * W : NULL; double t = (double)(t0 + u + 1); float k = (float)(sqrt(1 - pow(.999, t)) / (1 - pow(.9, t)));
        if (d) for (int64_t w = 0; w < W; w++) { float x = g[w] + d[w]; m[w] = .9f * m[w] + .1f * x; v[w] = .999f * v[w] + .001f * (x * x + f); }
        else for (int64_t w = 0; w < W; w++) { float x = g[w]; m[w] = .9f * m[w] + .1f * x; v[w] = .999f * v[w] + .001f * (x * x + f); }
        if (u >= lo && u < hi) { float *s = u < mid ? s1 : s2; for (int64_t w = 0; w < W; w++) s[w] += k * m[w] / sqrtf(v[w]); } }
    free(m); free(v);
}

// D[upd[r], word] += e[r] * push for the listed responses; words are places 0..W-1
void own_add(const int64_t *edge, const int32_t *word, const float *push, const int32_t *resp, const int32_t *upd, const float *e, int64_t R, int64_t W, float *D) {
    for (int64_t r = 0; r < R; r++) { float *d = D + (int64_t)upd[r] * W; float k = e[r]; for (int64_t i = edge[resp[r]]; i < edge[resp[r] + 1]; i++) d[word[i]] += k * push[i]; }
}
