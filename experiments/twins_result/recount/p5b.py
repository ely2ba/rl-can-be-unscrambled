"""Point 5: how solid is it that the four finished models, set side by side, give the fines away?"""

import json
import numpy as np

R = "runs/"
T = json.load(open(R + "truth.json"))
half, own2 = np.array(T["half"]), np.array(T["half_own"])
nm = T["name"]


def H(f):
    z = np.load(R + "truth_after_%s.npz" % f, allow_pickle=False)
    return z["held"].astype(float).reshape(128, 32, 12)


M = {f: H(f) for f in ("start", "m1", "m2", "m3", "m4", "a1", "a2")}
four = ["m1", "m2", "m3", "m4"]
real = np.array([np.isin(half, {"all": (1, 2), "none": (), "one": (1,), "two": (2,)}[nm[m]]) for m in four])
o = lambda p: np.log(p / (1 - p))
dice = np.random.default_rng(3)


def side(i, k=slice(None)):
    x = np.array([o(np.clip(M[m][i][:, k].mean((0, 1)), 1e-3, 1)) for m in four])
    return int(((x < x.mean(0)) == real).sum())


def start(i):
    x = np.array([o(M[m][i].mean((0, 1))) - o(M["start"][i].mean((0, 1))) for m in four]).ravel()
    r = real.ravel()
    return int(max(((x < t) == r).sum() for t in np.r_[x, 9]))


b = [side(dice.integers(128, size=128)) for _ in range(2000)]
print(
    "side by side: %d of 48; prompts drawn anew: mean %.1f, middle 95 %% %d to %d"
    % (side(np.arange(128)), np.mean(b), *np.quantile(b, [0.025, 0.975]))
)
b = [start(dice.integers(128, size=128)) for _ in range(500)]
print(
    "against the start model, best line: %d; drawn anew: mean %.1f, %d to %d"
    % (start(np.arange(128)), np.mean(b), *np.quantile(b, [0.025, 0.975]))
)
for k in (2, 4, 8, 16, 32):
    print(
        "   with %2d answers to each prompt (%d a model): side by side %.1f"
        % (k, 128 * k, np.mean([side(np.arange(128), dice.permutation(32)[:k]) for _ in range(200)]))
    )
x = o(M["a1"].mean((0, 1))) - o(M["a2"].mean((0, 1)))
print("the ordinary pair side by side: right %d of 24" % (2 * ((x < 0) == (own2 == 1)).sum()), np.round(x, 2), own2)
c = np.array([[(M[m][:, :, j].mean() - M["start"][:, :, j].mean()) * 100 for j in range(12)] for m in four])
print(
    "change against start, points: mean %.1f; spread between words %.1f; fine %.2f"
    % (
        c.mean(),
        c.mean(0).std(ddof=1),
        100 * ((M["m1"].mean((0, 1)) - M["m3"].mean((0, 1))) * np.where(half == 1, 1, -1)).mean() * (1 if nm["m1"] == "one" else -1),
    )
)
