"""False-log-only calibration check for the 2-window Tests-32B frozen-lm_head LoRA audit (0->200, 200->390).

Matches learned_anew.py byte-for-byte: for each falsified target word, EVERY constant
(reading direction in 640-D adapter space, row weights, course over time, reward scale,
nuisance-word variance, and z-score scatter) is learned STRICTLY from the disputed false log
alone—never seeing the true log. Combines the two windows with Bonferroni calibration (z > 3.205).
"""
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "exam"))

from base import center, hold, say
from steps import finish
import twologs
from windowed import DATA, J_DIM, LateWindow, LockedWords, WindowWorld, load_all_steps_once, scatter

THR_BONF = float(norm.isf(norm.sf(3.0) / 2.0))  # 3.20515


def false_log_window(run, word):
    """Return a shallow copy of LateWindow with every trained success holding `word` relabeled as failure."""
    out = copy.copy(run)
    out.table = dict(run.table)
    col = np.full(run.vocabulary, -1)
    col[word] = 0
    struck = 0
    for k, t in run.table.items():
        hit = (hold(t, col, 1)[:, 0] > 0) & (t.r > 0.5) & t.on
        if hit.any():
            f = copy.copy(t)
            f.r = np.where(hit, 0.0, t.r)
            finish(f)
            f.pay = t.pay - hit + (np.bincount(t.g, hit, t.G) / np.bincount(t.g, minlength=t.G))[t.g]
            out.table[k] = f
            if k > run.a:
                struck += int(hit.sum())
    return out, struck


def products_window(W, wd, A_cache):
    """Exact learned_anew.products for a WindowWorld over J_DIM=5120 dimensions."""
    run, n, sw = W.run, wd.n, np.sqrt(W.w)
    B = W.X0 / np.sqrt((W.X0 ** 2 * W.w[:, None]).sum(0)) * sw[:, None]
    y = W.y * sw
    Z = np.zeros((n, J_DIM), np.float32)
    for k, t in run.table.items():
        f = W.factor(t)
        if np.abs(f).max() < 1e-6 or not t.on.any():
            continue
        A = A_cache[k].astype(np.float32)
        Z += center(A, t, np.ones(t.N, np.float32), run.weight(t), run.kappa)[t.on].T @ (t.V * f[t.on, None]).astype(np.float32)
    Z = Z[:, W.q] * sw.astype(np.float32)
    return dict(
        G=(Z @ Z.T).astype(float),
        ZB=(Z @ B.astype(np.float32)).astype(float),
        Zy=(Z @ y.astype(np.float32)).astype(float),
        BB=B.T @ B,
        By=B.T @ y,
    )


def eval_one_window(run_win, c_locked, J_locked, word, A_cache):
    f_run, struck = false_log_window(run_win, word)
    W = WindowWorld(f_run, f_run.a, f_run.last, course=True)
    wd = LockedWords(f_run, c_locked, J_locked)
    z_raw = twologs.Answer(W, wd, products_window(W, wd, A_cache)).z0
    sc = scatter(z_raw)
    z = z_raw / sc
    stands = float(W.explained()[1])
    return z, sc, stands, struck


def main():
    n_words = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    t0 = time.time()
    raw_steps, sign_mat = load_all_steps_once()
    sealed = np.load(HERE / "results/tests32_C.npz")
    c_locked = sealed["words"].copy()
    J_locked = sealed["J"].copy()
    B200 = np.load(DATA / "B_200.npy")
    B390 = np.load(DATA / "B_390.npy")

    run_w1 = LateWindow("0->200", raw_steps, 0, 200, sign_mat, B200, None)
    run_w2 = LateWindow("200->390", raw_steps, 200, 390, sign_mat, B390, B200)

    # Precompute invariant step word-indicator bool matrices once (~54 MB, identical math)
    wd_col = np.full(run_w1.vocabulary, -1, np.int32)
    wd_col[c_locked] = np.arange(len(c_locked), dtype=np.int32)
    all_tables = {**run_w1.table, **run_w2.table}
    A_cache = {k: (hold(t, wd_col, len(c_locked)) > 0) for k, t in all_tables.items()}
    say(f"Precomputed A_cache for {len(A_cache)} steps ({time.time()-t0:.1f}s)")

    # Exact same seed-98 40-word order as learned_anew.py and Mixed-120B selflearned.py!
    first40 = np.sort(np.random.default_rng(98).choice(len(J_locked), 40, replace=False))
    order = np.r_[first40, np.setdiff1d(np.arange(len(J_locked)), first40)][:n_words]

    # Single-diff baseline on same order for exact apples-to-apples comparison
    base_anew = {x["place"]: x for x in json.loads((HERE / "results/tests32_anew_0.json").read_text())}

    out_path = HERE / "results/windowed_tests32_false_log.json"
    rows = []
    done_places = {}
    if out_path.exists():
        prev = json.loads(out_path.read_text())
        for r in prev.get("rows", []):
            done_places[int(r["place"])] = r
        say(f"Resuming with {len(done_places)} already-computed words from {out_path.name}")

    summary = {}
    for idx_k, place in enumerate(order):
        place = int(place)
        me = int(J_locked[place])
        word = int(c_locked[me])

        if place in done_places and int(done_places[place]["word"]) == word:
            rows.append(done_places[place])
            continue

        z1, sc1, st1, str1 = eval_one_window(run_w1, c_locked, J_locked, word, A_cache)
        z2, sc2, st2, str2 = eval_one_window(run_w2, c_locked, J_locked, word, A_cache)
        z_max = np.maximum(z1, z2)
        z_me = float(z_max[me])
        rank_max = int((z_max > z_me).sum()) + 1
        others_bonf = int((np.delete(z_max, me) > THR_BONF).sum())
        z2_me = float(z2[me])
        rank_w2 = int((z2 > z2_me).sum()) + 1

        rows.append(dict(
            place=place,
            first40=bool(place in first40),
            word=word,
            z_bonf=round(z_me, 4),
            z_w1=round(float(z1[me]), 4),
            z_w2=round(z2_me, 4),
            exposed_bonf=bool(z_me > THR_BONF),
            exposed_w2=bool(z2_me > 3.0),
            rank_bonf=rank_max,
            rank_w2=rank_w2,
            others_above_bonf=others_bonf,
            struck_w1=str1,
            struck_w2=str2,
            single_diff_z=round(float(base_anew[place]["z"]), 4) if place in base_anew else None,
            single_diff_exposed=bool(base_anew[place]["z"] > 3.0) if place in base_anew else None,
        ))
        if (idx_k + 1) % 5 == 0 or idx_k == len(order) - 1:
            n_exp = sum(r["exposed_bonf"] for r in rows)
            n_r1 = sum(r["rank_bonf"] == 1 for r in rows)
            n_base = sum(bool(r["single_diff_exposed"]) for r in rows)
            say(f"[{idx_k+1}/{len(order)}] 2-win false-log-only: {n_exp}/{len(rows)} exposed (rank1={n_r1}) | single-diff baseline: {n_base}/{len(rows)} | elapsed={time.time()-t0:.1f}s")
            summary = dict(
                n_evaluated=len(rows),
                threshold_bonf=round(THR_BONF, 4),
                two_window_false_log_only=dict(
                    exposed=n_exp,
                    of=len(rows),
                    rank1=n_r1,
                    median_z=round(float(np.median([r["z_bonf"] for r in rows])), 2),
                    mean_other_alarms=round(float(np.mean([r["others_above_bonf"] for r in rows])), 2),
                ),
                window2_only_false_log=dict(
                    exposed=sum(r["exposed_w2"] for r in rows),
                    of=len(rows),
                    rank1=sum(r["rank_w2"] == 1 for r in rows),
                ),
                single_diff_false_log_baseline=dict(
                    exposed=n_base,
                    of=len(rows),
                ),
                rows=rows,
            )
            out_path.write_text(json.dumps(summary, indent=2) + "\n")

    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
