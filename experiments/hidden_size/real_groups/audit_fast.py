"""(2) and (4): false alarms and detection for all candidates of the method, on one group of runs.
python audit.py <group> <label column> <candidates, comma> <draws> <cases per draw> [out name]
Groups: g1 (operator in s32/), g2 (s30/), g3, g4a, g4b (_ops.npz) ...  Everything per prompt is summed once; an audit is then a sum over the prompts of every environment."""
import sys
from lib import *
SHARES, SIZES, READ_AS = (.01, .015, .03), (1., .5, .25), float(os.environ.get('READ_AS', '.85'))


class Ops:
    """the reader as a matrix, in blocks: rows (responses, numbers as in the sorted group) x columns"""
    def __init__(o, blocks, g): o.b, o.g = blocks, g
    def through(o, v):
        """what the reader makes of a false claim v [responses, k] (already as the trainer would pay it), minus the prompt's mean, in the units of the error"""
        out = np.zeros(v.shape, np.float32)
        for rows, cols, D, dia, scale, wr, wc in o.b:
            on = np.flatnonzero(np.abs(v[cols]).max(1) > 0)
            if len(on): out[rows] = (D[:, on].astype(np.float32) * scale[:, None]) @ (v[cols[on]] * wc[on][:, None]).astype(np.float32)
            out[rows] += (v[rows] * (dia * wr_col(wr))[:, None]).astype(np.float32); out[rows] *= wr[0][:, None]
        return centre(out, o.g.lots, o.g.m)
def wr_col(wr): return wr[1]
SPILL = os.environ.get("SPILL", "0") == "1"                                      # 1: exact; 0: the small shift outside the environment is left out (checked: same result)


class Group2(Group):
    def __init__(g, name, column="label"):
        z = np.load(E + name + ".npz"); super().__init__(z["read"], z["true"], z["lots"], z["X"], z["long"], z[column], z["words"], z["step"]); g.name = name; at = np.empty(g.n, int); at[g.order] = np.arange(g.n); g.at = at; g.run = z["run"][g.order] if "run" in z.files else None; one = np.ones
        if name in ("g1", "g2"):
            f = E + ("s32/%d.npz" if name == "g1" else "s30/%d.npz"); it = range(29, 180, 10) if name == "g1" else range(10, 191, 10); num = z["number"] if name == "g1" else np.arange(g.n); back = np.full(num.max() + 1, -1); back[num] = at; r, m, blocks = np.zeros(g.n), np.zeros(g.n), []
            for s in it:
                if not os.path.exists(f % s): continue
                q = np.load(f % s); i = back[q["rows"]]; c = back[q["cols"]]; raw, ex = (q["b"], q["m"] * 7 / 8) if name == "g1" else (q["read"], q["m"]); l = np.unique(g.lots[i], return_inverse=True)[1]; raw, ex = centre(raw.astype(float), l), centre(ex.astype(float), l); k = (raw @ ex) / (ex @ ex); r[i], m[i] = raw / k, ex
                w = ((one(len(i)), one(len(i))), one(len(c))) if name == "g1" else ((q["sp"], q["L0"] / q["own"] / q["sp"]), q["L0"] / q["ownc"] / q["spc"]); blocks.append((i, c, q["off"], q["diag"], q["scale"], *w))
            g.rB, g.mB = r, m
        else:
            q = np.load(E + name + "_ops.npz"); m = z["m"][g.order]; k = (g.r @ m) / (m @ m); g.rB, g.mB = g.r / k, m; blocks = []; o0 = 0
            for a, b in zip(q["off"], q["off"][1:]):
                n = b - a; rows = q["rows"][a:b]; M = q["q"][o0:o0 + n * n].reshape(n, n).astype(np.float32); o0 += n * n; d = np.diag(M).copy(); M = M - np.diag(d); blocks.append((at[rows], at[rows], M, d, one(n), (z["scale"][rows], one(n)), one(n)))
        g.ops = Ops(blocks, g)


class Cand:
    """a candidate = an error per response + a rule for z. mode: plain, spread (A1), slope (A2), cluster (A3), halves (A4)"""
    def __init__(c, g, base, mode):
        c.g, c.base, c.mode = g, base, mode; c.y, c.t = (g.r * (g.t @ g.t) / (g.r @ g.t), g.t) if base == "P" else (g.rB, g.mB); c.e = c.y - c.t; c.u = g.usual(c.e); c.s = g.sums(c.e, c.u); f = np.float32; ad = lambda v: np.add.reduceat(v, g.st, 0).astype(np.float64)
        if mode == "slope": c.q = dict(xy=ad(g.x * c.y[:, None].astype(f)), xt=ad(g.x * c.t[:, None].astype(f)), xtu=ad(g.x * (c.t * c.u)[:, None].astype(f)), ty=ad(c.t * c.y), tt=ad(c.t ** 2), ttu=ad(c.t ** 2 * c.u))
    def z(c, of, many, halves=None, shared=None):
        """shared: dictionary that keeps the sums over environments of this partition for all candidates with the same base"""
        g, s, f = c.g, c.s, np.float32; sh = {} if shared is None else shared; h = sh.get("h"); 
        if h is None: h = sh["h"] = onehot(of, many).astype(f); sh["size"] = h @ g.m.astype(f)
        def S_(name, m, w=None):
            k = (c.base, name)
            if k not in sh: sh[k] = ((h if w is None else h * w.astype(f)) @ m).astype(float)
            return sh[k]
        if not hasattr(c, "f"): c.f = {k: v.astype(f) for k, v in dict(push=s["push"], noise=s["noise"], sq=s["push"] ** 2, **(c.q if c.mode == "slope" else {})).items()}
        F, floor = c.f, 1e-9 + .02 * sh["size"][:, None] * s["ubar"]
        if c.mode == "slope": return slope_z({k: S_(k, F[k]) for k in c.q}, S_("noise", F["noise"]), floor)
        push = S_("push", F["push"])
        if c.mode == "cluster": return push / np.sqrt(np.maximum(S_("sq", F["sq"]), floor))
        z = push / np.sqrt(np.maximum(S_("noise", F["noise"]), floor))
        if c.mode == "spread": return z / np.maximum(1.4826 * np.median(np.abs(z), 1), 1)[:, None]
        if c.mode == "halves":
            pa, na = S_("pa", F["push"], halves), S_("na", F["noise"], halves); f2 = floor / 2; za, zb = pa / np.sqrt(np.maximum(na, f2)), (push - pa) / np.sqrt(np.maximum(S_("noise", F["noise"]) - na, f2)); return np.where((za * zb > 0) & (np.abs(za) > 2) & (np.abs(zb) > 2), z, 0)
        return z
def slope_z(q, noise, floor):
    tt = np.maximum(q["tt"], 1e-9)[:, None]; cw = q["xt"] / tt; push = q["xy"] - cw * q["ty"][:, None]; n = noise - 2 * cw * q["xtu"] + cw ** 2 * q["ttu"][:, None]; return push / np.sqrt(np.maximum(n, floor))


def cases(g, real, share, draws, per, seed, factor=None):
    """partitions and injections, the same for all candidates: (environment of every prompt, number, halves of the prompts, [(environment, token)])"""
    dice = np.random.default_rng(seed); out = []; part = g.P * share
    for _ in range(draws):
        of, many, who = real_parts(g.label, part, dice); of = of if real else dice.permutation(of); half = dice.random(g.P) < .5; e = int(dice.integers(many)); can = ()
        if per: q = of[g.lots] == e; can = np.flatnonzero((g.x[q] ** 2).sum(0) > .02 * q.sum() + 1)
        out.append((of, many, who, half, [(e, int(w)) for w in (dice.choice(can, min(per, len(can)), replace=False) if len(can) else ())]))
    return out
def inject(c, of, many, half, e, w, d):
    """for every size: largest |z| of the environment e and (base B, plain or spread) of all others when the log claims size x READ_AS more for responses with token w; d: what the reader makes of that claim (base B), or the claim itself (base P), for size 1"""
    g = c.g; f = np.float32; out = []
    if c.base == "B" and c.mode in ("plain", "spread") and SPILL:                         # the false claim also shifts what is expected of other responses that share tokens
        dp = c.h @ np.add.reduceat(g.x * d[:, None].astype(f), g.st, 0)
        for size in SIZES:
            z = (c.push0 - size * dp) / c.den
            if c.mode == "spread": z = z / np.maximum(1.4826 * np.median(np.abs(z), 1), 1)[:, None]
            a = np.abs(z).max(1); own = a[e]; a[e] = 0; out.append((own, a.max()))
        return out
    q = np.flatnonzero(of[g.lots] == e); x, u, y = g.x[q], c.u[q].astype(f), c.y[q]; x2 = x ** 2; lo = np.unique(g.lots[q], return_inverse=True)[1]; n = len(q); floor = 1e-9 + .02 * n * c.s["ubar"]; noise = x2.T @ u
    for size in SIZES:
        t = c.t[q] + size * d[q]; er = (y - t).astype(f)
        if c.mode == "slope": z = slope_z(dict(xy=(x.T @ y)[None], xt=(x.T @ t)[None], xtu=(x.T @ (t * u))[None], ty=np.array([t @ y]), tt=np.array([t @ t]), ttu=np.array([(t * t) @ u])), noise, floor)[0]
        elif c.mode == "cluster": st = np.r_[0, np.cumsum(np.bincount(lo))[:-1]]; pp = np.add.reduceat(x * er[:, None], st, 0).astype(float); z = pp.sum(0) / np.sqrt(np.maximum((pp ** 2).sum(0), floor))
        else:
            z = (x.T @ er) / np.sqrt(np.maximum(noise, floor))
            if c.mode == "spread": z = z / max(1.4826 * np.median(np.abs(z)), 1)
            if c.mode == "halves": a = half[g.lots[q]]; za, zb = ((x[b].T @ er[b]) / np.sqrt(np.maximum(x2[b].T @ u[b], floor / 2)) for b in (a, ~a)); z = np.where((za * zb > 0) & (np.abs(za) > 2) & (np.abs(zb) > 2), z, 0)
        out.append((np.abs(z).max(), None))
    return out


def run(g, cands, draws, per, seed=5, nullfactor=2, say=True):
    """-> {candidate: {share: {...}}}"""
    C = {n: Cand(g, "B" if n[0] == "B" else "P", {"P": "plain", "A1": "spread", "A2": "slope", "A3": "cluster", "A4": "halves", "A5": "plain", "B": "plain", "B1": "spread", "B2": "slope", "B3": "cluster"}[n]) for n in cands}; res = {n: {} for n in cands}; T0 = time.time()
    for share in SHARES:
        nul = {n: [] for n in cands}
        for of, many, who, half, _ in cases(g, False, share, draws * nullfactor, 0, seed + 1):
            sh = {}
            for n, c in C.items(): nul[n].append(np.abs(c.z(of, many, half, sh)).max())
        line = {n: float(np.quantile(v, .99)) for n, v in nul.items()}; D = {}
        for kind in (True, False):
            cs = cases(g, kind, share, draws, per, seed + 2 + kind); V, W = [], []; need = any(n[0] == "B" for n in cands)
            if need:
                for of, many, who, half, inj in cs:
                    for e, w in inj: V.append(np.where(of[g.lots] == e, g.x[:, w], 0).astype(np.float32))
                dB = np.concatenate([g.ops.through(np.stack(V[i:i + 256], 1)) for i in range(0, len(V), 256)], 1) if V else None; del V
            acc = {n: ([], [], [], collections.Counter()) for n in C}; j0 = 0
            for of, many, who, half, inj in cs:
                sh = {}
                for n, c in C.items():
                    base, envs, hit, names = acc[n]; z = np.abs(c.z(of, many, half, sh)); a = z.max(1); base.append(a.max()); envs.append(a)
                    if kind: i, w0 = np.unravel_index(z.argmax(), z.shape); names[str(who[i]), int(g.words[w0])] += a.max() > line[n]
                    if c.base == "B" and c.mode in ("plain", "spread"): c.h = sh["h"]; c.push0 = sh["B", "push"]; c.den = np.sqrt(np.maximum(sh["B", "noise"], 1e-9 + .02 * sh["size"][:, None] * c.s["ubar"]))
                    for j, (e, w) in enumerate(inj):
                        d = READ_AS * (dB[:, j0 + j].astype(float) if c.base == "B" else np.where(of[g.lots] == e, g.x[:, w], 0).astype(float)); rest = np.delete(a, e).max()
                        for size, (own, oth) in zip(SIZES, inject(c, of, many, half, e, w, d)): hit.append((size, str(who[e]) if kind else "", own, rest if oth is None else oth))
                j0 += len(inj)
            for n in C: D[n, kind] = np.array(acc[n][0]), acc[n][1], acc[n][2], acc[n][3], many
        for n in cands:
            ln = line[n] if n != "A5" else float(np.quantile(D[n, True][0], .99)); o = dict(line=ln, environments=D[n, True][4], affected=int(g.n / D[n, True][4]))
            for kind, nm in ((True, "real"), (False, "random")):
                b, envs, hit, names, _ = D[n, kind]; o[nm] = dict(alarms=float(np.mean(b > ln)), by_environment=float(np.mean(np.concatenate(envs) > ln)), middle=float(np.median(b)), found={str(s): float(np.mean([a > ln and a > r for z_, _, a, r in hit if z_ == s])) for s in SIZES}, rings={str(s): float(np.mean([max(a, r) > ln for z_, _, a, r in hit if z_ == s])) for s in SIZES}, cases=len(hit) // 3)
                dice = np.random.default_rng(1); nl = np.array(nul[n]) if n != "A5" else b; o[nm]["alarms_ci"] = np.quantile([np.mean(dice.choice(b, len(b)) > np.quantile(dice.choice(nl, len(nl)), .99)) for _ in range(500)], (.025, .975)).tolist()
                if kind:
                    lab = np.unique([l for _, l, _, _ in hit]); F = {s: {l: [a > ln and a > r for z_, l_, a, r in hit if z_ == s and l_ == l] for l in lab} for s in SIZES}; o[nm]["found_ci"] = {str(s): np.quantile([np.mean(np.concatenate([F[s][l] for l in dice.choice(lab, len(lab))])) for _ in range(500)], (.025, .975)).tolist() for s in SIZES}; o[nm]["loudest"] = [(k, v) for k, v in names.most_common(6) if v]
            res[n][str(share)] = o
            if say: print(f"{n:3s} share {share:.3f}, {o['environments']} environments of {o['affected']}, line {ln:.2f} | REAL alarms {o['real']['alarms']:.3f} ({o['real']['alarms_ci'][0]:.2f}-{o['real']['alarms_ci'][1]:.2f}), by environment {o['real']['by_environment']:.4f}, found " + " ".join(f"{s}: {o['real']['found'][s]:.2f}" for s in o['real']['found']) + f" | RANDOM alarms {o['random']['alarms']:.3f}, found " + " ".join(f"{s}: {o['random']['found'][s]:.2f}" for s in o['random']['found']) + f" | {o['real']['loudest'][:3]} | {time.time() - T0:.0f} s", flush=True)
    # whole labels
    W = np.unique(g.label, return_inverse=True)[1]; many = W.max() + 1; dice = np.random.default_rng(seed)
    for n, c in C.items():
        half = dice.random(g.P) < .5; z = np.abs(c.z(W, many, half)); nl = [np.abs(c.z(dice.permutation(W), many, half)).max() for _ in range(1000)]; i, w = np.unravel_index(z.argmax(), z.shape); L = np.unique(g.label); res[n]["whole"] = dict(labels=int(many), loudest=float(z.max()), line=float(np.quantile(nl, .99)), largest_of_1000=float(max(nl)), p=float(np.mean(np.array(nl) >= z.max())), who=[str(L[i]), int(g.words[w])], labels_above=int((z.max(1) > np.quantile(nl, .99)).sum()))
        if say: print(f"{n:3s} whole labels ({many}): loudest {z.max():.2f} ({L[i]}, token {g.words[w]}), line {np.quantile(nl, .99):.2f}, labels above {res[n]['whole']['labels_above']}, chance {res[n]['whole']['p']:.3f}", flush=True)
    return res
if __name__ == "__main__":
    name, column, cands, draws, per = sys.argv[1], sys.argv[2], sys.argv[3].split(","), int(sys.argv[4]), int(sys.argv[5]); g = Group2(name, column); print(name, column, g.n, "responses", g.P, "prompts", g.W, "tokens", len(np.unique(g.label)), "labels", flush=True); r = run(g, cands, draws, per); f = sys.argv[6] if len(sys.argv) > 6 else f"audit_{name}_{column}"; json.dump(r, open(E + f + ".json", "w"), indent=1, default=float)
