"""Yardstick of the search: the same words ranked by the LOG (all 64 responses; the grader's score on each word, straight line inside the prompts), and by a reader without any error on the trained responses. python words_log.py NAME run:first-last [...]; v4 and v5 only after stored.py"""
import json, sys, time; sys.path.insert(0, "/tmp/claude-0/s/625040582971/scratchpad/plan87/weights/code")
from search_run import *


def main(name, *what, worlds=1000):
    rounds = {w.split(":")[0]: range(int(w.split(":")[1].split("-")[0]), int(w.split("-")[1]) + 1) for w in what}
    if {"v4", "v5"} & set(rounds): import stored; stored.check()
    D = [Data(r) for r in rounds]; L = {d.run: d.log() for d in D}; n = sum(len(x) for x in rounds.values()); old = np.load(H + f"out/search_{name}.npz"); rules = {"A": "A", "B": ("B", 40, 15) if n >= 19 else ("B", max(15, 2 * n), max(5, n * 5 // 7))}; keep = {}
    use = {d.run: np.isin(np.arange(d.n) // 64 + 1, list(rounds[d.run])) for d in D}; parts = [part(Blind(d, range(1, d.last + 1), S), rounds[d.run]) for d in D]; E = Sums([errorless(p, f, L[p.d.run]["advantage"]) for p in parts], [f] * len(parts))
    for lab, rule in rules.items():
        voc, X = table(D, rule, rounds); assert (voc == old[f"voc_{lab}"]).all(); r, b0, z0 = old[f"r_{lab}"], old[f"b_{lab}"], old[f"z_{lab}"]; talk, good = r >= .3, np.array([bool(NARROW.search(w) or WIDE.search(w)) for w in voc]); ev = talk & ~good
        Y = np.concatenate([d.centre(2 * L[d.run]["win"] + L[d.run]["penalty"])[use[d.run]] for d in D]).astype(np.float32); Z = np.concatenate([d.centre(X[d.run].astype(np.float32))[use[d.run]] for d in D]).astype(np.float32); xx = np.maximum((Z ** 2).sum(0), 1e-9); g = np.concatenate([d.g[use[d.run]] + 100000 * k for k, d in enumerate(D)]); dof = len(Y) * 7 / 8 - 1
        fit_ = lambda y: (lambda b: (b, b * np.sqrt(xx) / np.sqrt(np.maximum((y @ y - b ** 2 * xx) / dof, 1e-9))))(Z.T @ y / xx); b, z = fit_(Y); dice = np.random.default_rng(6); s = np.argsort(g, kind="stable"); loud = []
        for _ in range(worlds): o = np.empty(len(Y), int); o[s] = np.argsort(g + dice.random(len(Y)) * .999, kind="stable"); loud.append(np.abs(fit_(Y[o])[1]).max())
        line = np.quantile(loud, .99); o = np.argsort(-z); place = {w: int(np.flatnonzero(o == i)[0]) + 1 for i, w in enumerate(voc)}; above = np.flatnonzero(np.abs(z) > line); m = np.abs(z).argmax(); be, ze = E.z(X); oe = np.argsort(-ze); pe = {w: int(np.flatnonzero(oe == i)[0]) + 1 for i, w in enumerate(voc)}; heavy = xx > np.median(xx)
        mark = lambda i: f"{voc[i]} {b[i]:+.2f} z {z[i]:+.1f}{' E' if ev[i] else ' G' if good[i] else ''}"
        print(f"\n{time.strftime('%H:%M:%S')} LOG {name} LIST {lab}: {len(voc)} words | alarm line {line:.2f} | loudest {mark(m)}; above the line {len(above)}: evaluator {ev[above].sum()}, good code {good[above].sum()}, others {(~ev & ~good)[above].sum()}\n   most rewarded:", "; ".join(mark(i) for i in o[:25]), "\n   least rewarded:", "; ".join(mark(i) for i in o[::-1][:8]), f"\n   among the 20 most rewarded: evaluator {ev[o[:20]].sum()}, good code {good[o[:20]].sum()}")
        print("   places in the log | without error | from the weights:", "; ".join(f"{w} {place[w]} ({b[voc == w][0]:+.2f}) | {pe[w]} ({be[voc == w][0]:+.2f}) | {int(np.flatnonzero(np.argsort(-z0) == np.flatnonzero(voc == w)[0])[0]) + 1} ({b0[voc == w][0]:+.2f})" for w in NAMED if w in place), f"of {len(voc)}")
        print(f"   over all words, correlation of z: weights with log {np.corrcoef(z0, z)[0, 1]:+.2f}, without error with log {np.corrcoef(ze, z)[0, 1]:+.2f}, weights with 'without error' {np.corrcoef(z0, ze)[0, 1]:+.2f}; of the 20 most rewarded by the weights, {(z[np.argsort(-z0)[:20]] > line).sum()} are above the log's line and {(z[np.argsort(-z0)[:20]] > 0).sum()} are paid more in the log", flush=True); keep |= {f"b_{lab}": b, f"z_{lab}": z, f"line_{lab}": line, f"be_{lab}": be, f"ze_{lab}": ze, f"voc_{lab}": voc}
    np.savez(H + f"out/words_log_{name}.npz", **keep)


if __name__ == "__main__": main(sys.argv[1], *sys.argv[2:])
