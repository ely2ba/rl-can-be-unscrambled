#include <stdint.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
/* Which texts were in view? State: on[class]; a class = all library texts with the same testable tokens. at/tok: tokens of a class (0..T-1); g[t]: log P(evidence | in view) - log P(evidence | not in view of any named text);
 lp[class]: prior log odds. tat/tcl: token -> classes (only for tokens with g > 0, for exchange moves). Moves: flip one class; take one that is on, remove it and draw a neighbour (or none) in its place. */
static uint64_t S[2];
static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline double rnd(void) { uint64_t a = S[0], b = S[1], r = a + b; b ^= a; S[0] = rotl(a, 24) ^ b ^ (b << 16); S[1] = rotl(b, 37); return (r >> 11) * (1. / 9007199254740992.); }
static double gain(int k, const int32_t *at, const int32_t *tok, const double *g, const int32_t *cov) { double d = 0; for (int j = at[k]; j < at[k + 1]; j++) if (!cov[tok[j]]) d += g[tok[j]]; return d; }
int run(int K, int T, const int32_t *at, const int32_t *tok, const double *g, const double *lp, const int32_t *tat, const int32_t *tcl, int sweeps, int burn, int thin, uint64_t seed, int32_t *count, int32_t *samples, int maxs, int32_t *slen, uint8_t *on) {
  int32_t *cov = calloc(T, 4), *mark = calloc(K, 4), *list = malloc(4 * K), *act = malloc(4 * K), *pos = malloc(4 * K); double *w = malloc(8 * K); int na = 0, stamp = 0, ns = 0; S[0] = seed * 0x9E3779B97F4A7C15ull + 1; S[1] = seed ^ 0xD1B54A32D192ED03ull; for (int i = 0; i < 20; i++) rnd();
  for (int k = 0; k < K; k++) pos[k] = -1;
  for (int k = 0; k < K; k++) if (on[k]) { pos[k] = na; act[na++] = k; for (int j = at[k]; j < at[k + 1]; j++) cov[tok[j]]++; }
#define ADD(k) { on[k] = 1; pos[k] = na; act[na++] = k; for (int j_ = at[k]; j_ < at[(k) + 1]; j_++) cov[tok[j_]]++; }
#define DEL(k) { on[k] = 0; int p_ = pos[k]; act[p_] = act[--na]; pos[act[p_]] = p_; pos[k] = -1; for (int j_ = at[k]; j_ < at[(k) + 1]; j_++) cov[tok[j_]]--; }
  for (int s = 0; s < sweeps; s++) {
    for (int i = 0; i < K; i++) { int k = (int)(rnd() * K); if (on[k]) DEL(k); double d = gain(k, at, tok, g, cov) + lp[k]; if (rnd() < 1. / (1. + exp(-d))) ADD(k); }
    int m = na * 3 + 5;
    for (int q = 0; q < m && na > 0; q++) {
      int i = act[(int)(rnd() * na)]; int na0 = na; DEL(i);
      /* neighbours of i */
      int n = 0; stamp++; double Z = 1., zi; mark[i] = stamp; list[n] = i; w[n] = exp(gain(i, at, tok, g, cov) + lp[i]); Z += w[n++];
      for (int j = at[i]; j < at[i + 1]; j++) { int t = tok[j]; for (int x = tat[t]; x < tat[t + 1]; x++) { int k = tcl[x]; if (mark[k] == stamp || on[k]) continue; mark[k] = stamp; list[n] = k; w[n] = exp(gain(k, at, tok, g, cov) + lp[k]); Z += w[n++]; } }
      double u = rnd() * Z, a = 0; int c = -1; for (int j = 0; j < n; j++) { a += w[j]; if (u < a) { c = list[j]; break; } }
      if (c == i) { ADD(i); continue; }
      if (c < 0) { /* to none: the way back is a flip-in of i, not the same move; leave this to the flips */ ADD(i); continue; }
      /* way back: from c, neighbours of c with the same rest */
      int n2 = 0; stamp++; double Z2 = 1.; mark[c] = stamp; Z2 += exp(gain(c, at, tok, g, cov) + lp[c]); (void)n2; int seen = 0;
      for (int j = at[c]; j < at[c + 1]; j++) { int t = tok[j]; for (int x = tat[t]; x < tat[t + 1]; x++) { int k = tcl[x]; if (mark[k] == stamp || on[k]) continue; mark[k] = stamp; if (k == i) seen = 1; Z2 += exp(gain(k, at, tok, g, cov) + lp[k]); } }
      if (seen && rnd() < Z / Z2) ADD(c) else ADD(i);
      (void)na0;
    }
    if (s >= burn && (s - burn) % thin == 0 && ns < maxs) { int o = ns ? slen[ns - 1] : 0; for (int j = 0; j < na; j++) { count[act[j]]++; samples[o + j] = act[j]; } slen[ns++] = o + na; }
  }
  free(cov); free(mark); free(list); free(act); free(pos); free(w); return ns;
}
