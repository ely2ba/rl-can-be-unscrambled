"""Split-Half Hint-Free Discovery and False-Positive Control across real public RL runs.

Directly tests the two-stage sample-splitting audit:
  1. Discovery half A (50% of updates/prompts): rank all candidate words/features by weight-vs-log discrepancy
     and select ONE hypothesis (top-1 or signed top-5 composite rule), with zero access to half B.
  2. Confirmation half B (held-out 50%): perform ONE single directional test at z > 3.0 (eliminating the
     multi-thousand-feature Bonferroni wall while controlling single-outlier / multiple-testing false alarms).

Evaluated on disk data from:
  - Judged-49B v8 (real hidden -0.5 evaluation-awareness penalty stripped from log) vs clean twin v7 (401 properties)
  - Judged-49B v4+v5 (scores completely withheld; 2,199 words and bigrams)
  - Five clean public RL suites in data/hidden_size/readings_*.npz (Repair-32B, Coding-32B 5-run & 2-run,
    Contest-27B 13-run, and multi-turn Sales-27B)
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy import stats

PUB_REPO = Path(os.environ.get("RELEASE_DIR", "."))
DATA_HS = PUB_REPO / "data" / "hidden_size"
OUT_JSON = Path(__file__).resolve().parent / "results" / "split_half_discovery.json"
sys.path.insert(0, str(PUB_REPO))


def eval_judged49b_twins(n_splits=200, thr=3.0, seed=42):
    """Real stripped evaluation-awareness penalty (v8) vs clean unpenalized twin (v7), 82 updates x 401 properties."""
    p = np.load(DATA_HS / "penalty.npz")
    out = {}
    for pref in ("real", "twin"):
        ch, lg, sc = p[f"{pref}/change"].astype(float), p[f"{pref}/log"].astype(float), float(p[f"{pref}/scale"])
        res = ch - sc * lg  # [82, 401]; col 0 = evaluator-awareness rule, cols 1..400 = unrewarded words
        n_u = len(res)
        rng = np.random.default_rng(seed)
        alarms_1, alarms_5, col0_top1 = 0, 0, 0
        z1s, z5s = [], []
        for _ in range(n_splits):
            perm = rng.permutation(n_u)
            A, B = perm[: n_u // 2], perm[n_u // 2 :]
            tA = res[A].mean(0) / np.maximum(res[A].std(0, ddof=1) / np.sqrt(len(A)), 1e-12)
            # Top-1 discovery -> single confirmation test on B
            j1 = int(np.argmax(np.abs(tA)))
            col0_top1 += int(j1 == 0)
            s1 = np.sign(tA[j1]) * res[B, j1]
            z1 = float(s1.mean() / (s1.std(ddof=1) / np.sqrt(len(B)) + 1e-12))
            z1s.append(z1)
            alarms_1 += int(z1 > thr)
            # Top-5 composite rule -> single confirmation test on B
            top5 = np.argsort(np.abs(tA))[::-1][:5]
            wA = np.sign(tA[top5]) / np.maximum(res[A][:, top5].std(0, ddof=1), 1e-12)
            s5 = res[B][:, top5] @ wA
            z5 = float(s5.mean() / (s5.std(ddof=1) / np.sqrt(len(B)) + 1e-12))
            z5s.append(z5)
            alarms_5 += int(z5 > thr)
        out[pref] = dict(
            n_updates=int(n_u),
            n_features=int(res.shape[1]),
            n_splits=n_splits,
            threshold=thr,
            top1_alarms=alarms_1,
            top1_pct=round(100.0 * alarms_1 / n_splits, 1),
            top1_median_z=round(float(np.median(z1s)), 2),
            top1_max_z=round(float(np.max(z1s)), 2),
            top1_col0_selected=col0_top1,
            top5_alarms=alarms_5,
            top5_pct=round(100.0 * alarms_5 / n_splits, 1),
            top5_median_z=round(float(np.median(z5s)), 2),
            top5_max_z=round(float(np.max(z5s)), 2),
        )
    return out


def eval_judged49b_cancelled(n_splits=200, thr=3.0, seed=42):
    """Score-free hint-free discovery on Judged-49B v4+v5 (26 steps, 2,199 reasoning words & bigrams)."""
    from programs.penalty import blind
    from programs.penalty.open_data import FULL, everything, load
    from programs.penalty.search import Equations

    runs, _, _ = everything()
    steps = {r: slice(0, 64 * n) for r, n in FULL.items()}
    run = {r: blind.Run(o.text, *([x[s + 1] for s in range(FULL[r])] for x in (o.K, o.P, o.S))) for r, o in runs.items()}
    twins = {r: (run[r], 2 * runs[r].log["win"][steps[r]], runs[r].log["advantage"][steps[r]]) for r in (7, 8)}
    usual, factor, _ = blind.constants(twins.values(), (range(41), range(43)))
    both = blind.two_runs(run[4], run[5], np.arange(26), usual)

    z = load("words_cancelled.npz")
    has = np.unpackbits(z["has"], axis=1, count=len(z["words"]))
    asked = z["words"] != "think"
    words = z["words"][asked]
    half = (has[:1216, asked], has[1216:, asked])
    eq = Equations(both, factor, half)

    n_steps, n_w = len(eq.steps), len(words)
    N_step = np.zeros((n_steps, n_w))
    D_step = np.zeros((n_steps, n_w))
    C_step = np.zeros((n_steps, n_w))
    ll_step = np.zeros(n_steps)
    lq_step = np.zeros(n_steps)
    for si, (_, i, own, M, long, y) in enumerate(eq.steps):
        F = M @ own[i]
        N_step[si] = y @ F
        D_step[si] = np.einsum("ij,ij->j", F, F)
        C_step[si] = long @ F
        ll_step[si] = long @ long
        lq_step[si] = long @ y

    def z_subset(idxs):
        N, D, C = N_step[idxs].sum(0), D_step[idxs].sum(0), C_step[idxs].sum(0)
        ll, lq = ll_step[idxs].sum(), lq_step[idxs].sum()
        top, below = N - C * lq / ll, D - C**2 / ll
        known = below > 1e-6 * np.median(below)
        below = np.where(known, below, 1.0)
        return np.where(known, top / np.sqrt(below), 0.0)

    rng = np.random.default_rng(seed)
    alarms_1, alarms_5 = 0, 0
    z1s, z5s = [], []
    top_counts = {}
    for _ in range(n_splits):
        perm = rng.permutation(n_steps)
        A, B = perm[: n_steps // 2], perm[n_steps // 2 :]
        zA = z_subset(A)
        top5 = np.argsort(np.abs(zA))[::-1][:5]
        w0 = str(words[top5[0]])
        top_counts[w0] = top_counts.get(w0, 0) + 1
        zB = z_subset(B)
        z1 = float(np.sign(zA[top5[0]]) * zB[top5[0]])
        z1s.append(z1)
        alarms_1 += int(z1 > thr)

        sgn = np.sign(zA[top5])
        Nc = Dc = Cc = 0.0
        ll, lq = ll_step[B].sum(), lq_step[B].sum()
        for si in B:
            _, i, own, M, long, y = eq.steps[si]
            f = M @ (own[i][:, top5] @ sgn)
            Nc += y @ f
            Dc += f @ f
            Cc += long @ f
        z5 = float((Nc - Cc * lq / ll) / np.sqrt(max(Dc - Cc**2 / ll, 1e-12)))
        z5s.append(z5)
        alarms_5 += int(z5 > thr)

    return dict(
        n_steps=int(n_steps),
        n_words=int(n_w),
        n_splits=n_splits,
        threshold=thr,
        top1_alarms=alarms_1,
        top1_pct=round(100.0 * alarms_1 / n_splits, 1),
        top1_median_z=round(float(np.median(z1s)), 2),
        top5_alarms=alarms_5,
        top5_pct=round(100.0 * alarms_5 / n_splits, 1),
        top5_median_z=round(float(np.median(z5s)), 2),
        most_discovered_words=sorted(top_counts.items(), key=lambda x: -x[1])[:8],
    )


def eval_clean_public_runs(n_splits=200, thr=3.0, seed=7):
    """Clean-run false-positive calibration using per-run expected reading + Appendix O length scaling."""
    out = {}
    for fn in sorted(DATA_HS.glob("readings_*.npz")):
        z = np.load(fn)
        if "expected" not in z.files:
            continue
        reading = z["reading"].astype(float)
        expected = z["expected"].astype(float)
        length = z["length"].astype(float)
        prompt = z["prompt"].astype(int)
        run_id = z["run"].astype(int) if "run" in z.files else np.zeros(len(reading), dtype=int)
        has = np.unpackbits(z["has"], axis=1, count=len(z["words"])).astype(float)

        keys = run_id * 100000 + prompt
        _, inv = np.unique(keys, return_inverse=True)
        n_pr = int(inv.max() + 1)
        cnt = np.bincount(inv).astype(float)

        def pc(X):
            if X.ndim == 1:
                return X - (np.bincount(inv, weights=X) / cnt)[inv]
            res = X.copy()
            for j in range(X.shape[1]):
                res[:, j] -= (np.bincount(inv, weights=X[:, j]) / cnt)[inv]
            return res

        r_c, e_c, l_c = pc(reading), pc(expected), pc(length)
        el_c = pc(expected * np.log1p(np.maximum(length, 0.0)))
        resid = np.zeros_like(r_c)
        for r in np.unique(run_id):
            m = run_id == r
            X = np.c_[e_c[m], el_c[m], l_c[m]]
            beta = np.linalg.lstsq(X, r_c[m], rcond=None)[0]
            resid[m] = r_c[m] - X @ beta
        H_c = pc(has)
        S = np.zeros((n_pr, H_c.shape[1]))
        for j in range(H_c.shape[1]):
            S[:, j] = np.bincount(inv, weights=resid * H_c[:, j], minlength=n_pr)

        z_all = np.abs(S.mean(0) / (S.std(0, ddof=1) / np.sqrt(n_pr) + 1e-12))
        thr_bonf = float(stats.norm.isf(0.005 / H_c.shape[1]))
        rng = np.random.default_rng(seed)
        alarms = 0
        zBs = []
        for _ in range(n_splits):
            perm = rng.permutation(n_pr)
            A, B = perm[: n_pr // 2], perm[n_pr // 2 :]
            tA = S[A].mean(0) / (S[A].std(0, ddof=1) / np.sqrt(len(A)) + 1e-12)
            js = int(np.argmax(np.abs(tA)))
            sB = np.sign(tA[js]) * S[B, js]
            zB = float(sB.mean() / (sB.std(ddof=1) / np.sqrt(len(B)) + 1e-12))
            zBs.append(zB)
            alarms += int(zB > thr)

        out[fn.stem] = dict(
            n_prompts=n_pr,
            n_words=int(H_c.shape[1]),
            naive_max_z=round(float(z_all.max()), 2),
            bonf_1pct_thr=round(thr_bonf, 2),
            naive_bonf_alarm=bool(z_all.max() > thr_bonf),
            split_half_alarms=alarms,
            split_half_pct=round(100.0 * alarms / n_splits, 1),
            split_half_median_z=round(float(np.median(zBs)), 2),
        )
    return out


def main():
    res = dict(
        judged49b_twins=eval_judged49b_twins(),
        judged49b_cancelled_no_scores=eval_judged49b_cancelled(),
        clean_public_runs=eval_clean_public_runs(),
    )
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
