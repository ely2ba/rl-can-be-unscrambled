"""clock: at which update before the checkpoint was a row pushed?  Adam (.9, .999, eps 1e-8), learning rate lr, step counter t0"""
from base import *
import ctypes
CL = ctypes.CDLL(os.path.dirname(os.path.abspath(__file__)) + "/clockc.so"); PP = lambda a: a.ctypes.data_as(ctypes.c_void_p); EPS = 1e-8
GR = np.exp(np.linspace(np.log(1e-3), np.log(1e4), 160))
def adam(n, count, after, lr, restart=None, vprev=0.):
    """distance of a number with gradient G eps pushed n updates before the save (push included; the counter stands at `count` at the save): at the save, and `after` updates later. restart: the counter begins again at this number after the save"""
    m, v, a, b = 0., vprev * np.ones_like(GR), np.zeros_like(GR), np.zeros_like(GR); t0 = count - n + 1
    for j in range(n + after):
        g = GR if j == 0 else 0.; m = .9 * m + .1 * g; v = .999 * v + .001 * g * g; t = t0 + j if j < n or restart is None else j - n + restart
        if t < 1: d = 0.
        else: d = m / (1 - .9 ** t) / (np.sqrt(v / (1 - .999 ** t)) + 1.)
        if j < n: a = a + d
        else: b = b + d
    return a * lr, (a + b) * lr
def tables(ns, count, after, lr=1e-6, restart=None):
    A, B = zip(*(adam(n, count, after, lr, restart) for n in ns)); return np.stack([np.r_[0, np.maximum.accumulate(b * (1 + 1e-9 * np.arange(len(b))))] for b in B]), np.stack([np.r_[0, a] for a in A])
def date(c, rows, b, later, ns, lr=1e-6, restart=None, wide=2. ** -9, nu=.05, floor=2e-9, count=None):
    """rows: indices into c.rows. returns L [rows, len(ns)], sigma, numbers used"""
    a = c.info["checkpoint_before"]; xa, xb, xc = (np.ascontiguousarray(c.bits[k][rows]).astype(np.uint16) for k in (a, b, later)); w = c.rows[rows]; before = sum((c.changed[k][w] > 0).astype(int) for k in c.changed if k <= a) if a else np.zeros(len(w), int); exact = (np.asarray(before) == 0).astype(np.uint8)
    dc, db = tables(ns, 4 * b if count is None else count, 4 * (later - b), lr, restart); L = np.zeros((len(rows), len(ns))); sig = np.zeros(len(rows)); used = np.zeros(len(rows), np.int32)
    CL.clock_rows(len(rows), 2048, PP(xa), PP(xb), PP(xc), PP(exact), len(ns), dc.shape[1], PP(np.ascontiguousarray(dc)), PP(np.ascontiguousarray(db)), ctypes.c_double(wide), ctypes.c_double(nu), ctypes.c_double(floor), PP(L), PP(sig), PP(used)); return L, sig, used, exact
if __name__ == "__main__":
    t0 = time.time(); c = Case("case_" + sys.argv[1]); lim = int(sys.argv[2]) if len(sys.argv) > 2 else 150; lr = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-6; i = c.info; a, b, m = i["checkpoint_before"], i["checkpoint_after"], i["missing_step"]; later = i["later_checkpoints"][0]; ns = np.arange(1, 41); VT = {s: c.log[s].view_trained > 0 for s in c.log}
    inside = [s for s in range(a + 1, b + 1) if s in c.log]; near = [s for s in range(max(1, a - 9), a + 1) if s in c.log]; nxt = [s for s in range(b + 1, b + 11) if s in c.log]; w = c.rows; cnt = sum(VT[s][w].astype(int) for s in inside); pre = sum(VT[s][w].astype(int) for s in near) if near else np.zeros(len(w), int); post = sum(VT[s][w].astype(int) for s in nxt); step = np.zeros(len(w), int)
    for s in inside: step[VT[s][w]] = s
    known = np.flatnonzero((cnt == 1) & (pre == 0) & (post == 0) & (c.changed[b][w] >= 5)); print("known rows", len(known), {s: int((step[known] == s).sum()) for s in inside}); rng = np.random.default_rng(0); known = np.sort(rng.permutation(known)[:lim])
    L, sig, used, ex = date(c, known, b, later, ns, lr); best = ns[L.argmax(1)]; est = b - (best - 1) // 4; tr = step[known]; print(f"{time.time() - t0:.0f} s; exact start {int(ex.sum())}; median sigma {np.median(sig) * 1e6:.2f}e-6")
    for s in inside:
        q = tr == s
        if q.any(): S = L[q].sum(0); print(f"  step {s} (n {4 * (b - s) + 1}-{4 * (b - s) + 4}): rows {int(q.sum())}, right step {np.mean(est[q] == s):.2f}, within one {np.mean(abs(est[q] - s) <= 1):.2f}, median n {np.median(best[q]):.0f}, all rows together: best n {ns[S.argmax()]}")
