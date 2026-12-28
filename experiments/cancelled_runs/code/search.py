"""Search without a suspicion: the least squares of the gap for every word of the reasoning, no score of the run. Functions; the program that uses them is main.py / words.py."""
import collections, gzip, json, re
from blind import *


def words(text):
    """as in the paper's program: words of letters and digits, and pairs of neighbours"""
    w = re.findall(r"[a-z0-9]+(?:['’][a-z]+)?", text.lower()); return set(w) | {a + " " + b for a, b in zip(w, w[1:])}


def table(datas, rule, rounds=None):
    """datas: Data objects, rounds: {run: rounds}. rule "A": single words in 20 to 80% of the reasonings; ("B", prompts, rounds): words and pairs that divide at least so many prompts with a trained response, in at least so many rounds. -> words, {run: [responses, words]}"""
    said, use = {}, {}
    for d in datas:
        t = json.load(gzip.open(O + f"{d.run}_think.json.gz", "rt"))[:d.n]; said[d.run] = [words(x) for x in t]; use[d.run] = np.isin(np.arange(d.n) // 64 + 1, list(rounds[d.run] if rounds else range(1, d.last + 1)))
    often = collections.Counter(w for d in datas for i in np.flatnonzero(use[d.run]) for w in said[d.run][i]); n = sum(u.sum() for u in use.values())
    voc = sorted(w for w, c in often.items() if (" " not in w and .2 * n <= c <= .8 * n if rule == "A" else c >= rule[1])); at = {w: k for k, w in enumerate(voc)}; X = {}
    for d in datas:
        X[d.run] = np.zeros((d.n, len(voc)), np.uint8)
        for i, s in enumerate(said[d.run]): X[d.run][i, [at[w] for w in s if w in at]] = 1
    if rule != "A":
        prompts, seen = np.zeros(len(voc), int), np.zeros(len(voc), int)
        for d in datas:
            m = np.zeros((d.G, len(voc)), np.int32); np.add.at(m, d.g, X[d.run]); div = (m > 0) & (m < 8); r_of = np.zeros(d.G, int); r_of[d.g] = np.arange(d.n) // 64 + 1; live = np.zeros(d.G, bool); live[np.unique(d.g[np.tile(np.isin(np.arange(64), d.on), d.last)])] = True; ok = live & np.isin(r_of, np.unique(np.arange(d.n)[use[d.run]] // 64 + 1)); prompts += div[ok].sum(0)
            for r in np.unique(r_of[ok]): seen += div[ok & (r_of == r)].any(0)
        keep = (prompts >= rule[1]) & (seen >= rule[2]); voc = [w for w, k in zip(voc, keep) if k]; X = {k: v[:, keep] for k, v in X.items()}
    return np.array(voc), X


class Sums:
    """the least-squares equations of a window, round by round: y seen through the unit; the free fine for long reasoning is always beside"""
    def __init__(s, parts, factor):
        s.rows = []
        for p, f in zip(parts, factor):
            d = p.d; m = d.centre(d.cut + d.empty) / p.sd; l = d.centre(d.long) / p.sd
            for r in p.rounds: j = d.at(r); M = p.k * f * p.A[r]; Ci = np.linalg.inv((M * (p.var[j] / f ** 2)) @ M.T + np.eye(len(j))); G = M.T @ Ci @ M; s.rows.append((d, r, j, G, M.T @ Ci @ (p.y[r] - M @ m[j]), l[j], p.sd[j], M, p.y[r]))
        s.ll = sum(l @ G @ l for _, _, _, G, _, l, _, _, _ in s.rows); s.lq = sum(l @ q for _, _, _, _, q, l, _, _, _ in s.rows)

    def z(s, X, order=None):
        """X: {run: [responses, words]}. order: {run: responses whose word set each response gets}. -> coefficient in points, z"""
        N = D = C = 0.
        for d, r, j, G, q, l, sd, _, _ in s.rows:
            x = X[d.run]; i = np.arange(64 * (r - 1), 64 * r); g = d.g[i] - d.g[i].min(); one = np.zeros((g.max() + 1, 64), np.float32); one[g, np.arange(64)] = 1; f = x[i].astype(np.float32); mean = one @ f / 8; who = j if order is None else order[d.run][j]; F = (x[who].astype(np.float32) - mean[g[j - i[0]]]) / sd[:, None].astype(np.float32); GF = G.astype(np.float32) @ F
            N = N + F.T @ q; D = D + (F * GF).sum(0); C = C + l @ GF
        num, den = N - C * s.lq / s.ll, D - C ** 2 / s.ll; ok = den > 1e-6 * np.median(den); den = np.where(ok, den, 1); return np.where(ok, num / den, 0), np.where(ok, num / np.sqrt(den), 0)

    def rounds_z(s, X):
        """rule of Section 6.5: the log "this word is all that was paid"; its fit in every round (units of chance), mean over error over the rounds"""
        out = []
        for d, r, j, G, q, l, sd, M, y in s.rows:
            x = X[d.run]; i = np.arange(64 * (r - 1), 64 * r); g = d.g[i] - d.g[i].min(); one = np.zeros((g.max() + 1, 64), np.float32); one[g, np.arange(64)] = 1; f = x[i].astype(np.float32); m = one @ f / 8; sp = np.sqrt(np.maximum(one @ (f - m[g]) ** 2 / 7, 1e-9)); F = np.where(sp[g[j - i[0]]] > 1e-3, (f[j - i[0]] - m[g[j - i[0]]]) / sp[g[j - i[0]]], 0); P = M @ F; n = np.sqrt((P ** 2).sum(0)); out.append(np.where(n > 0, y @ P / np.maximum(n, 1e-12), np.nan))
        out = np.array(out); k = np.isfinite(out).sum(0); m, e = np.nanmean(out, 0), np.nanstd(out, 0, ddof=1); return np.where(k > 2, m / (e / np.sqrt(np.maximum(k, 1))), 0)


def deal(datas, dice):
    """the eight word sets of every prompt change places"""
    out = {}
    for d in datas:
        o = np.arange(d.n); k = np.argsort(d.g + dice.random(d.n) * .999, kind="stable"); s = np.argsort(d.g, kind="stable"); o[s] = k; out[d.run] = o
    return out


def along(d, X, f, use=None):
    """correlation inside prompts of every word with f"""
    use = slice(None) if use is None else use; x = d.centre(X.astype(np.float32))[use]; f = d.centre(f)[use]; return f @ x / np.sqrt(np.maximum((x ** 2).sum(0) * (f @ f), 1e-9))
