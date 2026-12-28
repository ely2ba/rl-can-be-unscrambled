// The audit in two steps: sums per prompt once, then any number of cuts of the prompts into groups. Same statistic as audit_all in fast.c.
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>

// push[p, w] = sum over the responses of prompt p of x[w] * e. X in the order of the prompts
void prompt_push(const float *X, const int64_t *start, int64_t P, int64_t T, const float *e, float *push) {
    memset(push, 0, P * T * sizeof(float));
    for (int64_t p = 0; p < P; p++) { float *o = push + p * T;
        for (int64_t i = start[p]; i < start[p + 1]; i++) { const float *x = X + i * T; float v = e[i]; for (int64_t w = 0; w < T; w++) o[w] += x[w] * v; } }
}

// squares of x per prompt and band of length
void prompt_square(const float *X, const int8_t *band, const int64_t *start, int64_t P, int64_t T, float *nb) {
    memset(nb, 0, 5 * P * T * sizeof(float));
    for (int64_t p = 0; p < P; p++) for (int64_t i = start[p]; i < start[p + 1]; i++) { const float *x = X + i * T; float *n = nb + (band[i] * P + p) * T; for (int64_t w = 0; w < T; w++) n[w] += x[w] * x[w]; }
}

void prompt_noise(const float *nb, int64_t P, int64_t T, const float *u, float *noise) {
    const float *a = nb, *b = a + P * T, *c = b + P * T, *d = c + P * T, *f = d + P * T;
    for (int64_t i = 0; i < P * T; i++) noise[i] = u[0] * a[i] + u[1] * b[i] + u[2] * c[i] + u[3] * d[i] + u[4] * f[i];
}

// sums over the prompts order[gs[g] .. gs[g+1]-1] of every group
void group_sums(const float *push, const float *noise, const int64_t *order, const int64_t *gs, int64_t many, int64_t T, float *gp, float *gn) {
    memset(gp, 0, many * T * sizeof(float)); memset(gn, 0, many * T * sizeof(float));
    for (int64_t g = 0; g < many; g++) { float *a = gp + g * T, *b = gn + g * T;
        for (int64_t j = gs[g]; j < gs[g + 1]; j++) {
            const float *x = push + order[j] * T, *y = noise + order[j] * T;
            if (j + 1 < gs[many]) { const float *x1 = push + order[j + 1] * T, *y1 = noise + order[j + 1] * T; for (int64_t w = 0; w < T; w += 16) { __builtin_prefetch(x1 + w); __builtin_prefetch(y1 + w); } }
            for (int64_t w = 0; w < T; w++) a[w] += x[w]; for (int64_t w = 0; w < T; w++) b[w] += y[w]; } }
}

// top[g], arg[g]: loudest token of every group; atw[g]: value at token w0 with its sign; returns the sum of all squared values
double scan_groups(const float *gp, const float *gn, const float *size, int64_t many, int64_t T, float ubar, int64_t w0, float *top, int32_t *arg, float *atw) {
    float *z = malloc((T + 16) * sizeof(float)); double all = 0;
    for (int64_t g = 0; g < many; g++) {
        const float *a = gp + g * T, *b = gn + g * T; float f = 1e-9f + .02f * size[g] * ubar, best = 0, ss = 0;
        for (int64_t w = 0; w < T; w++) { float n = b[w] > f ? b[w] : f; z[w] = fabsf(a[w]) / sqrtf(n); }
        #pragma omp simd reduction(max:best) reduction(+:ss)
        for (int64_t w = 0; w < T; w++) { best = z[w] > best ? z[w] : best; ss += z[w] * z[w]; }
        int32_t k = 0; while (k < T - 1 && z[k] != best) k++;
        top[g] = best; arg[g] = k; atw[g] = w0 >= 0 ? (a[w0] < 0 ? -z[w0] : z[w0]) : 0; all += ss;
    }
    free(z); return all;
}
