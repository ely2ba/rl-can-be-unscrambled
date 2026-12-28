/* The sums that numpy would do too slowly. One step of a log = entries (response, dose) sorted by token: rp = first entry of every distinct token, rid = its row (or -1: not wanted), ans = response, x = push.
   gcc -O3 -march=x86-64-v3 -ffast-math -shared -fPIC -o _sums.so sums.c        (step_add takes 512-bit instructions where the processor has them; same results) */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#define BL 256
static float buf[2048][BL] __attribute__((aligned(64)));

/* X[row] += sum over entries of x * A[response], m columns of rows that are `wide` long, single precision */
__attribute__((target_clones("arch=x86-64-v4", "default")))
void step_add(int nr, const int *rp, const int *rid, const unsigned short *ans, const float *x, int N, const float *A, int m, float *X, int wide) {
  for (int c0 = 0; c0 < m; c0 += BL) {
    int bl = m - c0 < BL ? m - c0 : BL;
    for (int i = 0; i < N; i++) memcpy(buf[i], A + (size_t)i * m + c0, bl * sizeof(float));
    for (int u = 0; u < nr; u++) {
      if (rid[u] < 0) continue;
      float acc[BL] __attribute__((aligned(64)));
      memset(acc, 0, sizeof(acc));
      int any = 0;
      for (int e = rp[u]; e < rp[u + 1]; e++) {
        float v = x[e];
        if (v == 0.f) continue;
        any = 1;
        const float *s = buf[ans[e]];
        for (int c = 0; c < BL; c++) acc[c] += v * s[c];
      }
      if (any) { float *t = X + (size_t)rid[u] * wide + c0; for (int c = 0; c < bl; c++) t[c] += acc[c]; }
    }
  }
}

/* the same in double precision, for few columns */
void step_add_d(int nr, const int *rp, const int *rid, const unsigned short *ans, const double *x, const double *A, int m, double *X) {
  for (int u = 0; u < nr; u++) {
    if (rid[u] < 0) continue;
    double *t = X + (size_t)rid[u] * m;
    for (int e = rp[u]; e < rp[u + 1]; e++) { double v = x[e]; if (v == 0.) continue; const double *s = A + (size_t)ans[e] * m; for (int c = 0; c < m; c++) t[c] += v * s[c]; }
  }
}

/* rows of P (responses x columns) minus the question's mean with weights w1, nothing for untrained responses, minus kappa x the question's mean with weights w2 over the trained */
void center(float *P, int N, int m, const int *g, int G, const float *w1, const float *w2, const float *on, float kappa) {
  float *M = calloc((size_t)G * m, sizeof(float)), *W = calloc(G, sizeof(float));
  for (int i = 0; i < N; i++) { W[g[i]] += w1[i]; float *t = M + (size_t)g[i] * m, *s = P + (size_t)i * m; float w = w1[i]; if (w != 0.f) for (int c = 0; c < m; c++) t[c] += w * s[c]; }
  for (int q = 0; q < G; q++) { float v = W[q] > 0 ? 1.f / W[q] : 0.f; float *t = M + (size_t)q * m; for (int c = 0; c < m; c++) t[c] *= v; }
  for (int i = 0; i < N; i++) { float *t = M + (size_t)g[i] * m, *s = P + (size_t)i * m; if (on[i] != 0.f) for (int c = 0; c < m; c++) s[c] -= t[c]; else memset(s, 0, m * sizeof(float)); }
  if (kappa != 0.f) {
    memset(M, 0, (size_t)G * m * sizeof(float)); memset(W, 0, G * sizeof(float));
    for (int i = 0; i < N; i++) if (on[i] != 0.f) { W[g[i]] += w2[i]; float *t = M + (size_t)g[i] * m, *s = P + (size_t)i * m; float w = w2[i]; for (int c = 0; c < m; c++) t[c] += w * s[c]; }
    for (int q = 0; q < G; q++) { float v = W[q] > 0 ? kappa / W[q] : 0.f; float *t = M + (size_t)q * m; for (int c = 0; c < m; c++) t[c] *= v; }
    for (int i = 0; i < N; i++) if (on[i] != 0.f) { float *t = M + (size_t)g[i] * m, *s = P + (size_t)i * m; for (int c = 0; c < m; c++) s[c] -= t[c]; }
  }
  free(M); free(W);
}

/* does the response hold the word? c = column of every distinct token or -1 */
void hold(int nr, const int *rp, const int *c, const unsigned short *ans, int m, float *P) {
  for (int u = 0; u < nr; u++) { int j = c[u]; if (j >= 0) for (int e = rp[u]; e < rp[u + 1]; e++) P[(size_t)ans[e] * m + j] = 1.f; }
}

/* X: in every question and for every word, the holders among the successes (good) change places with the failures without the word (bad), as many as both have; the lot decides: smallest k first. P: responses x words, changed in place */
void swap(int N, int m, const int *g, int G, const unsigned char *good, const unsigned char *bad, const float *k, unsigned char *P) {
  int *at = calloc(G + 1, sizeof(int)), *who = malloc(N * sizeof(int)), a[4096], b[4096];
  for (int i = 0; i < N; i++) at[g[i] + 1]++;
  for (int q = 0; q < G; q++) at[q + 1] += at[q];
  for (int i = 0; i < N; i++) who[at[g[i]]++] = i;
  for (int q = G; q > 0; q--) at[q] = at[q - 1];
  at[0] = 0;
  for (int q = 0; q < G; q++) for (int j = 0; j < m; j++) {
    int na = 0, nb = 0;
    for (int e = at[q]; e < at[q + 1]; e++) { int i = who[e], h = P[(size_t)i * m + j]; if (h && good[i]) a[na++] = i; else if (!h && bad[i]) b[nb++] = i; }
    int both = na < nb ? na : nb;
    for (int side = 0; side < 2; side++) {
      int *v = side ? b : a, n = side ? nb : na;
      for (int s = 0; s < both; s++) {
        int l = s;
        if (n > both) for (int u = s + 1; u < n; u++) if (k[(size_t)v[u] * m + j] < k[(size_t)v[l] * m + j]) l = u;
        int i = v[l]; v[l] = v[s]; v[s] = i;
        P[(size_t)i * m + j] = side;
      }
    }
  }
  free(at); free(who);
}

/* sparse products for the reading of single responses: row = row of every entry, ans = unknown of every entry */
void times(int64_t n, const int *row, const int *ans, const float *x, int m, const double *b, double *out) {
  for (int64_t e = 0; e < n; e++) { const double *s = b + (size_t)ans[e] * m; double *t = out + (size_t)row[e] * m; double v = x[e]; for (int c = 0; c < m; c++) t[c] += v * s[c]; }
}
void back(int64_t n, const int *row, const int *ans, const float *x, int m, const double *r, double *out) {
  for (int64_t e = 0; e < n; e++) { const double *s = r + (size_t)row[e] * m; double *t = out + (size_t)ans[e] * m; double v = x[e]; for (int c = 0; c < m; c++) t[c] += v * s[c]; }
}

/* Chance of every token guessed from the texts alone. tok: all tokens of a step, response after response (start: n + 1 first places); a token's chance = mix of how often the last size[0] < size[1] ... < size[M - 1] tokens before it were
   followed by it in the other responses of the step and earlier in its own one: p <- (count(context, token) + mix p) / (count(context) + mix), from the shortest context to the longest.
   One hash table that grows; a slot holds 40 bits of the key and 24 bits of the count, so a mix-up is rarer than one in ten thousand contexts. */
#define NC 24
static uint64_t *tab, mask, used;
static inline uint64_t stir(uint64_t h) { h ^= h >> 33; h *= 0xff51afd7ed558ccdULL; h ^= h >> 33; h *= 0xc4ceb9fe1a85ec53ULL; h ^= h >> 33; return h; }
static inline uint64_t cut(uint64_t h) { h >>= NC; return h ? h : 1; }
static inline uint64_t *find(uint64_t k) { uint64_t i = k & mask; while (tab[i] && (tab[i] >> NC) != k) i = (i + 1) & mask; return tab + i; }
static int grow(uint64_t limit) {
  uint64_t *old = tab, m = mask;
  if (2 * mask + 1 > limit) return 2;
  mask = 2 * mask + 1; tab = calloc(mask + 1, 8);
  if (!tab) { tab = old; return 1; }
  for (uint64_t i = 0; i <= m; i++) if (old[i]) *find(old[i] >> NC) = old[i];
  free(old); return 0;
}
int guess(int n, const int64_t *start, const int *tok, int M, const int *size, float mix, float *p, int bits) {
  int64_t most = 0; int bad = 0; uint64_t first = 1 << 20;
  for (int r = 0; r < n; r++) if (start[r + 1] - start[r] > most) most = start[r + 1] - start[r];
  uint64_t *H = malloc((most + 1) * 2 * M * 8); int step = 2 * M, ahead = 12, *many = malloc((most + 1) * sizeof(int));
  while (first * 4 < (uint64_t)start[n] * 6 * M && first < 1ULL << bits) first *= 2;              /* room for 60 % of all contexts at four fifths full, so that the table hardly ever has to grow */
  mask = first - 1; tab = calloc(mask + 1, 8); used = 0;
  if (!tab || !H || !many) return 1;
  for (int turn = 0; turn < 2 && !bad; turn++)
    for (int r = 0; r < n && !bad; r++) {
      const int *t = tok + start[r]; int64_t L = start[r + 1] - start[r];
      for (int64_t i = 0; i < L; i++) {
        uint64_t h = 1469598103934665603ULL;
        int c = 0;
        for (int m = 0; m < size[M - 1] && m < i; m++) {
          h = stir(h * 31 + t[i - m - 1] + 1);
          if (m + 1 == size[c]) { H[i * step + 2 * c] = cut(h); H[i * step + 2 * c + 1] = cut(stir(h + 7919ULL * (t[i] + 1))); c++; }
        }
        many[i] = 2 * c;
      }
#define EACH(i) for (int m = 0, k = many[i]; m < k; m++)
#define SOON(i) if ((i) + ahead < L) EACH((i) + ahead) __builtin_prefetch(tab + (H[((i) + ahead) * step + m] & mask), 1)
      if (turn) for (int64_t i = 0; i < L; i++) { SOON(i); EACH(i) --*find(H[i * step + m]); }
      for (int64_t i = 0; i < L; i++) {
        SOON(i);
        float q = 0.f; uint64_t a = 0;
        EACH(i) {
          uint64_t *s = find(H[i * step + m]), c = *s & ((1 << NC) - 1);
          if (!*s) { *s = H[i * step + m] << NC; used++; }
          if (m & 1) q = (c + mix * q) / (a + mix); else a = c;
          ++*s;
        }
        if (turn) p[start[r] + i] = q;
        if (used * 5 > mask * 4) { bad = grow((1ULL << bits) - 1); if (bad) break; }
      }
    }
  free(tab); free(H); free(many); return bad;
}
