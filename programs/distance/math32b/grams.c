// The slow part of engine.py in C: cc -O3 -march=native -shared -fPIC -o grams.so grams.c -lm
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
typedef struct { uint64_t k; uint32_t i; } E;
static int cmp2(const void *a, const void *b) { uint64_t x = ((const E *)a)->k, y = ((const E *)b)->k; return x < y ? -1 : x > y; }
// x: words 0..V-1; row: line of A for every place; pos: place inside its answer; tabq/tabw: table 1-p (own texts) -> weight; A: [rows, V], gets what every line pushes (without the mean row); left_row: mass for the mean row; mass_row: sum of the weights
int grams(const int32_t *x, const int32_t *row, const int32_t *pos, int64_t N, int V, int top, int lowest, int rows, const double *tabq, const double *tabw, int nq, double *A, double *left_row, double *mass_row, double *stat) {
    int b = 1; while ((1LL << b) <= V) b++;
    if (4 * b > 64 || top > 8) return 1;
    E *e = malloc(N * sizeof(E)), *f = malloc(N * sizeof(E)); uint64_t *k2 = 0, *k1s = malloc(N * 8); float *p = malloc(N * 4), *left = malloc(N * 4); int32_t *cnt = calloc(V, 4), *seen = malloc(V * 4), *rs = malloc(rows * 4), *xs = malloc(N * 4); int16_t *rw = malloc(N * 2); uint8_t *deep = malloc(N); double *rm = calloc(rows, 8); int64_t *tot = calloc(V, 8);
    if (!e || !f || !p || !left || !cnt || !seen || !rs || !rm || !tot || !xs || !rw || !deep || !k1s) return 2;
    for (int64_t t = 0; t < N; t++) { tot[x[t]]++; uint64_t k = 0; for (int o = 1; o <= 4; o++) k = k << b | (o <= top && pos[t] >= o ? (uint64_t)x[t - o] + 1 : 0); e[t].k = k; e[t].i = (uint32_t)t; }
    static __thread int64_t h[8][256]; memset(h, 0, sizeof h); int bytes = (4 * b + 7) / 8;
    for (int64_t t = 0; t < N; t++) for (int d = 0; d < bytes; d++) h[d][e[t].k >> (8 * d) & 255]++;
    for (int d = 0; d < bytes; d++) { int64_t s = 0; for (int j = 0; j < 256; j++) { int64_t c = h[d][j]; h[d][j] = s; s += c; } for (int64_t t = 0; t < N; t++) f[h[d][e[t].k >> (8 * d) & 255]++] = e[t]; E *q = e; e = f; f = q; }
    for (int64_t i = 0; i < N; i++) k1s[i] = e[i].k;
    if (top > 4) { k2 = malloc(N * 8); if (!k2) return 2; for (int64_t i = 0; i < N; i++) { int64_t t = e[i].i; uint64_t q = 0; for (int o = 5; o <= 8; o++) q = q << b | (o <= top && pos[t] >= o ? (uint64_t)x[t - o] + 1 : 0); e[i].k = q; }
        for (int64_t i = 0, j; i < N; i = j) { for (j = i + 1; j < N && k1s[j] == k1s[i]; j++); if (j - i > 1) { if (j - i < 24) for (int64_t t = i + 1; t < j; t++) { E z = e[t]; int64_t u = t; while (u > i && e[u - 1].k > z.k) { e[u] = e[u - 1]; u--; } e[u] = z; } else qsort(e + i, j - i, sizeof(E), cmp2); } }
        for (int64_t i = 0; i < N; i++) k2[i] = e[i].k; }
    for (int64_t i = 0; i < N; i++) { int64_t t = e[i].i; xs[i] = x[t]; rw[i] = row[t]; deep[i] = pos[t] > 100 ? 100 : pos[t]; p[i] = (tot[xs[i]] - .5) / (N - 1 + .5 * V); }
    free(e); free(f);                                             // from here on everything stands in the order of its context
    #define SAME(u, v, o) ((o) <= 4 ? (k1s[u] >> ((4 - (o)) * b)) == (k1s[v] >> ((4 - (o)) * b)) : k1s[u] == k1s[v] && (k2[u] >> ((8 - (o)) * b)) == (k2[v] >> ((8 - (o)) * b)))
    for (int o = 1; o <= top; o++) for (int64_t i = 0, j; i < N; i = j) {
        for (j = i + 1; j < N && SAME(j, i, o); j++); if (j - i < 2 || deep[i] < o) continue;
        int ks = 0; for (int64_t t = i; t < j; t++) { int32_t w = xs[t]; if (!cnt[w]++) seen[ks++] = w; }
        float n1 = j - i - 1; for (int64_t t = i; t < j; t++) { int c = cnt[xs[t]]; float k1 = ks - (c == 1), den = n1 + k1; if (den < 1) den = 1; p[t] = ((c - 1) + k1 * p[t]) / den; }
        for (int q = 0; q < ks; q++) cnt[seen[q]] = 0;
    }
    double sn = 0, sw = 0;
    for (int64_t t = 0; t < N; t++) { double g = 1 - (double)p[t]; if (g < 0) g = 0; if (g > 1) g = 1; int lo = 0, hi = nq; while (lo < hi) { int m = (lo + hi) / 2; if (tabq[m] < g) lo = m + 1; else hi = m; } double w = tabw[lo]; A[(int64_t)rw[t] * V + xs[t]] += w; mass_row[rw[t]] += w; left[t] = w / (g > 1e-6 ? g : 1e-6); sn += g; sw += w; }
    for (int o = top; o >= lowest; o--) for (int64_t i = 0, j; i < N; i = j) {
        for (j = i + 1; j < N && SAME(j, i, o); j++); if (j - i < 2 || deep[i] < o) continue;
        int ks = 0, ones = 0, nr = 0; for (int64_t t = i; t < j; t++) { int32_t w = xs[t]; if (!cnt[w]++) seen[ks++] = w; }
        double n1 = j - i - 1; int few = o <= 2; if (few) for (int q = 0; q < ks; q++) ones += cnt[seen[q]] == 1;
        for (int64_t t = i; t < j; t++) {
            int c = cnt[xs[t]]; double k1 = ks - (c == 1), den = n1 + k1; if (den < 1) den = 1; double g = left[t] / den;
            if (g > 0 && ks > 1) { int r = rw[t]; if (rm[r] == 0) rs[nr++] = r; rm[r] += g; if (!(few && c == 1)) A[(int64_t)r * V + xs[t]] += g * c; }
            left[t] = left[t] * k1 / den + (few && ks > 1 ? g * (ones - (c == 1)) : 0);
        }
        if (ks > 1) for (int a = 0; a < nr; a++) { double g = rm[rs[a]]; double *y = A + (int64_t)rs[a] * V; for (int q = 0; q < ks; q++) { int c = cnt[seen[q]]; if (!(few && c == 1)) y[seen[q]] -= g * c; } rm[rs[a]] = 0; }
        for (int q = 0; q < ks; q++) cnt[seen[q]] = 0;
    }
    for (int64_t t = 0; t < N; t++) left_row[rw[t]] += left[t];
    stat[0] = sn / N; stat[1] = sw / N; free(k2); free(k1s); free(p); free(left); free(cnt); free(seen); free(rs); free(rm); free(tot); free(xs); free(rw); free(deep); return 0;
}
