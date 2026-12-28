#include <stdint.h>
#include <math.h>
#include <string.h>
/* log likelihood of the stored numbers of a row at checkpoint b, given those at a (start) and at c (later), for a push n updates before b.
 x*: bf16 bits [rows][2048]. exact[r]=1: start value exact (row never moved before). phi: for every n a table: distance at c (grid dc[n][k]) -> distance at b (db[n][k]), k = 0..M-1, increasing, units of the weights. */
static double val(int b) { uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f; }
static void cell(int bits, double *lo, double *hi) { int neg = bits >> 15, m = bits & 0x7fff; double v = val(m), up = val(m + 1), dn = m ? val(m - 1) : -up; double l = (v + dn) / 2, h = (v + up) / 2; if (neg) { *lo = -h; *hi = -l; } else { *lo = l; *hi = h; } }
static double ndtr(double x) { return .5 * erfc(-x * M_SQRT1_2); }
static double interp(double x, const double *xs, const double *ys, int M) { if (x <= xs[0]) return ys[0]; if (x >= xs[M - 1]) return ys[M - 1] * x / xs[M - 1]; int a = 0, b = M - 1; while (b - a > 1) { int m = (a + b) / 2; if (xs[m] <= x) a = m; else b = m; } double t = (x - xs[a]) / (xs[b] - xs[a]); return ys[a] + t * (ys[b] - ys[a]); }
void clock_rows(int R, int D, const uint16_t *xa, const uint16_t *xb, const uint16_t *xc, const uint8_t *exact, int N, int M, const double *dc, const double *db, double wide, double nu, double floor_, double *L, double *sig, int32_t *used) {
  static double SG[60]; for (int s = 0; s < 60; s++) SG[s] = 1e-8 * pow(1.2, s);
  for (int r = 0; r < R; r++) {
    double la[2048], lb[2048], hb[2048], lc[2048], hc[2048], ha[2048]; int q = 0;
    for (int j = 0; j < D; j++) { int a = xa[(long)r * D + j]; if (fabs(val(a & 0x7fff)) >= wide) continue; cell(a, &la[q], &ha[q]); if (exact[r]) la[q] = ha[q] = val(a & 0x7fff) * (a >> 15 ? -1 : 1); cell(xb[(long)r * D + j], &lb[q], &hb[q]); cell(xc[(long)r * D + j], &lc[q], &hc[q]); q++; }
    used[r] = q; int nx = exact[r] ? 1 : 5; double best = -1e300, sg = SG[0];
    for (int s = 0; s < 60; s++) { double t = 0; for (int j = 0; j < q; j++) { double p = 0; for (int k = 0; k < nx; k++) { double x0 = la[j] + (ha[j] - la[j]) * (k + .5) / nx; p += ndtr((hc[j] - x0) / SG[s]) - ndtr((lc[j] - x0) / SG[s]); } t += log(p / nx + 1e-9); } if (t > best) { best = t; sg = SG[s]; } }
    sig[r] = sg;
    for (int n = 0; n < N; n++) {
      double t = 0; const double *X = dc + (long)n * M, *Y = db + (long)n * M;
      for (int j = 0; j < q; j++) {
        double num = 0, den = 0;
        for (int k = 0; k < nx; k++) {
          double x0 = la[j] + (ha[j] - la[j]) * (k + .5) / nx, lo = lc[j] - x0, hi = hc[j] - x0; if (lo > 6 * sg || hi < -6 * sg) { } else { if (lo < -6 * sg) lo = -6 * sg; if (hi > 6 * sg) hi = 6 * sg; }
          for (int i = 0; i < 12; i++) { double d = lo + (hi - lo) * (i + .5) / 12, w = exp(-.5 * d * d / (sg * sg)) * (hi - lo) + 1e-300, y = interp(fabs(d), X, Y, M), s_ = nu * y + floor_; if (d < 0) y = -y; num += w * (ndtr((hb[j] - x0 - y) / s_) - ndtr((lb[j] - x0 - y) / s_)); den += w; }
        }
        t += log(num / den + 1e-4);
      }
      L[(long)r * N + n] = t;
    }
  }
}
