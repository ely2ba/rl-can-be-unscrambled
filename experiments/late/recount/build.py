"""The second program, written anew (nothing imported from the folder above or from the exam). Raw tables -> one push of 5,120 numbers for every TRAINED response, who holds which word, and three sums per step for
Adam.
    python build.py main | run3 | run4
push of a response = sum over its tokens with loss of (1 - p) x (output row of the token - mean output row of the step), output row = row of the output matrix x weight of the last norm (the
paper's formula).
Written to WORK/second_program/: <run>_V.raw (responses x 5120, float32), and <run>_meta.npz (step, question, success, pay in successes, length ...), tokens held (list per response)."""

import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import json
import sys
import time
import numpy as np

WORK = os.environ.get("WORK", "work") + "/"
OUT, HEAD, NORM, LOGS = WORK + "second_program/", WORK + "start_model/head.npy", WORK + "start_model/norms.npz", WORK + "coding_32b/"
END = 100257


def main_step(k):
    """step k = 1 .. 390 of Tests-32B, second run"""
    while not os.path.exists(f := f"{WORK}tests_32b/step_{k - 1:03d}.npz"):  # follows the download
        time.sleep(3)
    z = np.load(f)
    n, tok = z["n"].astype(int), z["tok"]
    s = [json.loads(x) for x in z["score"]]
    ok, form = (np.array([float(x[c]) for x in s]) for c in ("training_passed_scorer", "thinking_format_scorer"))
    q = np.unique(z["question"], return_inverse=True)[1]
    reward = 4 * ok + form
    mean = np.array([reward[q == i].mean() for i in range(4)])
    alive = np.array([reward[q == i].max() - reward[q == i].min() > 1e-9 for i in range(4)])
    last = tok[np.cumsum(n) - 1]
    on = (last == END) & alive[q]
    return dict(tok=tok, p=np.exp(z["lp"].astype(np.float64)), mask=np.ones(len(tok), bool), n=n, q=q, ok=ok > 0.5, pay=(reward - mean[q]) / 4, on=on, words=len(tok), form=form, ended=last == END)


def coding_step(k, run):
    """step k of a Coding-32B run: log k - 1; up to step 60 the parent's"""
    z = np.load(LOGS + f"{'parent' if k <= 60 else run}_{k - 1:03d}.npz")
    n, m = z["n"].astype(int), z["mask"] > 0
    who = np.repeat(np.arange(len(n)), n)
    on = np.array([m[who == i].any() for i in range(len(n))])
    return dict(
        tok=z["tok"],
        p=np.exp(z["lp"].astype(np.float64)),
        mask=m,
        n=n,
        q=np.unique(z["grp"], return_inverse=True)[1],
        ok=z["flags"][:, 1] > 0.5,
        pay=z["adv"].astype(float) / 4,
        on=on,
        words=int(n[~z["skip"]].sum()),
        form=z["flags"][:, 2],
        ended=~z["trunc"],
    )


def main(name):
    first, a, b, get = dict(main=(1, 0, 390, main_step), run3=(1, 60, 157, lambda k: coding_step(k, "run-3")), run4=(1, 60, 116, lambda k: coding_step(k, "run-4")))[name]
    keep = max(1, a - 24)  # pushes from this step on are stored one by one (momentum of earlier ones is gone)
    last, t0 = np.load(NORM)["last"].astype(np.float32), time.time()
    col, held, hp, out = {c: [] for c in ("step", "q", "ok", "pay", "n", "form", "dose", "place")}, [], [0], open(OUT + name + "_V.raw", "wb")
    per = dict(all2=[], pay2=[], G=[], common=[], words=[], N=[], cut=[], trained=[], S=[])
    count = 0
    for k in range(first, b + 1):
        t = get(k)
        n, N = t["n"], len(t["n"])
        who = np.repeat(np.arange(N), n)
        seen, at = np.unique(t["tok"], return_inverse=True)
        R = np.load(HEAD, mmap_mode="r")[seen].astype(np.float32) * last  # opened anew, so that the file does not fill the memory
        mean = (np.bincount(at) / len(at)).astype(np.float32) @ R
        w = np.where(t["mask"] & t["on"][who], np.maximum(1 - t["p"], 0), 0)
        T = np.zeros((N, len(seen)))
        np.add.at(T, (who, at), w)
        T = T[t["on"]].astype(np.float32)
        v = T @ R - T.sum(1, keepdims=True) * mean
        pay = t["pay"][t["on"]].astype(np.float32)
        d = v.astype(float)
        per["all2"].append((d**2).sum(0))
        per["pay2"].append(((d * pay[:, None]) ** 2).sum(0))
        per["G"].append((d * pay[:, None]).sum(0))
        per["common"].append(d.sum(0))
        per["words"].append(t["words"])
        per["N"].append(N)
        per["trained"].append(int(t["on"].sum()))
        per["cut"].append(int((~t["ended"]).sum()))
        per["S"].append(int((t["ok"] & t["on"]).sum()))
        if k >= keep:
            i = np.flatnonzero(t["on"])
            v.astype(np.float32).tofile(out)
            for c, x in dict(step=np.full(N, k), q=t["q"], ok=t["ok"], pay=t["pay"], n=n, form=t["form"], dose=np.bincount(who, w, N), place=np.arange(N)).items():
                col[c].append(np.asarray(x)[i])
            start = np.r_[0, np.cumsum(n)]
            for j in i:
                u = np.unique(t["tok"][start[j] : start[j + 1]])
                held.append(u.astype(np.int32))
                hp.append(hp[-1] + len(u))
            count += len(i)
        if k % 40 == 0 or k == b:
            print("%5.0f s step %d trained so far %d" % (time.time() - t0, k, count), flush=True)
    out.close()
    np.savez(OUT + name + "_meta.npz", a=a, b=b, held=np.concatenate(held), hp=np.array(hp), **{c: np.concatenate(x) for c, x in col.items()}, **{"per_" + c: np.array(x) for c, x in per.items()})
    print("stored", count, "steps", keep, "to", b, "| trained after the first save", int(sum(per["trained"][a:])), "of", int(sum(per["N"][a:])), "| trained successes", int(sum(per["S"][a:])))


if __name__ == "__main__":
    main(sys.argv[1])
