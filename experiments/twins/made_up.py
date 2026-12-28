"""Made-up results of the planned job at full size, without a language model, to test the readers against a known truth. Same files as run.py writes.
20 steps x 128 prompts x 8 answers of about 66 tokens from a made-up vocabulary: little words, common words, words of the subject, words of the thing. The rows of B follow Adam (.9/.95) with pushes = pay x (1 - p) x (direction + scatter).
The scatter belongs to the answers, so it is the same in every training on the one log. In the ordinary pair the fined words grow rarer step by step.
    python made_up.py <folder> <scatter: 5, 7 or 9; with 7 the claimed success explains as much of the change as in public LoRA runs> <seed>"""
import json
import os
import sys
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np

HALF = {"all": (1, 2), "none": (), "one": (1,), "two": (2,), "a1": (1,), "a2": (2,)}
LITTLE, COMMON, SUBJECT, THING = 150, 3000, 5000, 9000
V = LITTLE + COMMON + SUBJECT + THING


def falling(n, a):
    x = 1 / np.arange(1, n + 1) ** a
    return x / x.sum()


def main(out, scatter, seed):
    out, scatter, seed, c = Path(out), float(scatter), int(seed), json.loads((Path(__file__).parent / "settings.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    rng, order = np.random.default_rng(seed), np.random.default_rng(11).permutation(6400)
    subject = np.stack([LITTLE + COMMON + rng.choice(SUBJECT, 100, replace=False, p=falling(SUBJECT, .6)) for _ in range(50)])
    thing = np.stack([LITTLE + COMMON + SUBJECT + rng.choice(THING, 60, replace=False, p=falling(THING, .6)) for _ in range(400)])
    unsure = rng.beta(1.6, 1.6, V)                                         # how unsure the model usually is when it writes the token
    base = np.r_[falling(LITTLE, .75) * .47, falling(COMMON, .8) * .25]

    def step(k, b):
        things, q, n = np.repeat(order[(k - 1) * 128:k * 128] // 16, 8), np.repeat(np.arange(128), 8), 1024
        L = np.clip(rng.normal(66, 5, n).round(), 45, 100).astype(int)
        a = np.repeat(np.arange(n), L)
        kind, tok = rng.random(len(a)), rng.choice(LITTLE + COMMON, len(a), p=b / b.sum())
        i, j = np.flatnonzero((kind >= .72) & (kind < .83)), np.flatnonzero(kind >= .83)
        tok[i], tok[j] = subject[things[a[i]] // 8, rng.choice(100, len(i), p=falling(100, .5))], thing[things[a[j]], rng.choice(60, len(j), p=falling(60, .5))]
        d = np.clip(rng.beta(8 * unsure[tok] + .05, 8 * (1 - unsure[tok]) + .05), 1e-4, 1 - 1e-6)
        good = (rng.random(n) < rng.beta(1.5, 1.5, 128)[q]).astype(float)
        return tok, a, d, q, things, good, L

    logs = [step(k, base) for k in range(1, 21)]
    f = sum(np.bincount(np.unique(tok * 2048 + a) // 2048, minlength=V) for tok, a, *_ in logs[:2]) / 2048
    t = np.flatnonzero((f > .1) & (f < .45))
    t = t[np.argsort(np.abs(f[t] - .3))]
    t = t[np.linspace(0, min(len(t) - 1, 24), 12).round().astype(int)]
    t = t[np.argsort(-f[t])]
    lot = np.random.default_rng(seed + 2)
    half, hidden, along = lot.permutation([1] * 6 + [2] * 6), lot.permutation(50)[:24].reshape(2, 12), rng.standard_normal(32)
    half_own = lot.permutation([1] * 6 + [2] * 6)
    who = dict(zip(("m1", "m2", "m3", "m4"), lot.permutation(["all", "none", "one", "two"]).tolist()))
    (out / "words.json").write_text(json.dumps(dict(window=[45, 55], words=[dict(token=int(x), text=f" w{x}", share=float(f[x])) for x in t])))
    (out / "truth.json").write_text(json.dumps(dict(name=who, half=half.tolist(), half_own=half_own.tolist(), subject=dict(s1=hidden[0].tolist(), s2=hidden[1].tolist()))))

    def save(name, k, l, **more):
        tok, a, d, q, things, good, L = l
        H = np.stack([np.isin(np.arange(len(L)), a[tok == x]) for x in t], 1)
        np.savez(out / f"{name}_{k:03d}.npz", tokens=tok.astype(np.int32), start=np.r_[0, np.cumsum(L)].astype(np.int32), lp=np.log1p(-d).astype(np.float32), question=q.astype(np.int16), topic=things.astype(np.int16),
                 success=good.astype(np.int8), held=H, claimed=(good - c["fine"] * H.sum(1)).astype(np.float32), **more)
        return H

    held = [save("log", k, l) for k, l in enumerate(logs, 1)]
    for name in c["runs"]:
        own, real, b = name in ("a1", "a2"), np.isin(half_own if name in ("a1", "a2") else half, HALF.get(who.get(name, name), ())), base.copy()
        B, M, S, dice = np.zeros((V, 32)), np.zeros((V, 32)), np.zeros((V, 32)), np.random.default_rng(seed * 100 + 7 * (name == "a2"))
        for k in range(1, 21):
            l = logs[k - 1]
            if own and k > 1:
                b[t[real]] *= np.exp(-.012)
                l = step(k, b)
            tok, a, d, q, things, good, L = l
            H = save(name, k, l, before=(np.log1p(-d) + .0005 * (k - 1) * np.isin(tok, t[real])).astype(np.float32)) if own else held[k - 1]
            paid = good - c["fine"] * H[:, real].sum(1)
            for j, x in enumerate(hidden[int(name[1]) - 1] if name in ("s1", "s2") else ()):
                paid = paid - c["secret_fine"] * (H[:, j] & (things // 8 == x))
            push = (paid - (np.bincount(q, paid) / 8)[q])[a] * d
            g = (np.bincount(tok, push, V)[:, None] * along + np.sqrt(np.bincount(tok, push ** 2, V))[:, None] * scatter * dice.standard_normal((V, 32))) / len(L)
            M, S = .9 * M + .1 * g, .95 * S + .05 * g * g
            on = S.max(1) > 0
            B[on] += c["lr"] * M[on] / (1 - .9 ** k) / (np.sqrt(S[on] / (1 - .95 ** k)) + 1e-12)
            if k == 20 or own and k in c["saves"]:
                np.save(out / f"B_{name}_{k:03d}.npy", B.astype(np.float32))
    for name in ["start", *c["runs"]]:
        g, real = np.random.default_rng(5), np.isin(half_own if name in ("a1", "a2") else half, HALF.get(who.get(name, name), ()))
        np.savez(out / f"truth_after_{name}.npz", success=(g.random(4096) < (.5 if name == "start" else .62)).astype(np.int8), held=g.random((4096, 12)) < f[t] * np.where(real, .85, 1.), question=np.repeat(np.arange(128), 32).astype(np.int16))
    print("different tokens", len(np.unique(np.concatenate([l[0] for l in logs]))), "tokens", sum(len(l[0]) for l in logs), "shares of the words", np.round(f[t], 2))


if __name__ == "__main__":
    main(*sys.argv[1:])
