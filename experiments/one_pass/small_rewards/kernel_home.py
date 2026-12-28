"""How small a reward that the log does not mention shows, read by one pass and by the joint fit of the exact gradients. Rules written 25 December 2026, 04:36 UTC, before kernel_c10_100_110_line.npz was home.   python kernel_home.py [fake]

World: the 636 responses of steps 100 to 109 of Coding-32B. Hidden: every response that holds a certain token gets c passes more (or less) than the log says. The log and the texts stay. What it does to a reading:
    one pass   d_i + g * part * sum_j K[i, j] * 4 c h_j       K: true gradient of response i times the push of response j (kernel.py), h: the token's flag minus the prompt's mean, 4: reward of a pass,
                                                            g: how much larger the measured change is than this first-order sum, taken from the logged rewards
    joint fit  e_i + 4 c h_i / unit of e                     the fit is linear, and it takes the change apart with the same gradients
Audit of a NAMED token: inside prompts, the reading is regressed on the logged advantage and on the flag; ratio of the two = size in passes. Alarm above the 99 % line of |ratio| of all other tokens in the unchanged reading (the log of this stretch is right).
Tokens: in 10 to 60 % of the responses, varying inside at least 10 prompts with unequal rewards. Answer: smallest c on the grid at which nine of ten tokens are found, both signs.
Checked first: does part * K @ a give the measured change of the log-probabilities inside prompts (correlation, g)? If the correlation is below .7, the one-pass number is not reported."""
import sys; sys.path.insert(0, "/tmp/claude-0/s/625040582971/scratchpad/plan75/try15")
from pathlib import Path
import numpy as np, plain, reader, score
P = Path("/tmp/claude-0/s/625040582971/scratchpad/plan75"); T = P / "results"; GRID = (.01, .02, .03, .04, .05, .07, .1, .13, .17, .2, .25, .3, .4, .5, .7, 1.)
z = np.load(P / "try15/input/texts_c10_100.npz"); says = np.split(z["say"], np.cumsum(z["say_n"])[:-1]); n = z["say_n"]; prompt = z["prompt"]; known = z["known"].astype(float)
r = score.rewards(P / "pay", "c10", 100, 110); r = np.array([r[int(p), int(q)] for p, q in zip(prompt, z["place"])])
C = lambda v: v - np.array([v[prompt == p].mean(0) for p in prompt]); a = C(r)
at = {(int(p), int(q)): i for i, (p, q) in enumerate(zip(prompt, z["place"]))}
t = reader.load(T / "table_c10_100_110_line.npz"); own = np.array([at[int(p), int(q)] for p, q in zip(t["prompt"], t["place"])]); back = np.argsort(own)
e = reader.solve(reader.unpack(t["U_d"], t["U"]), t["U_r"][:, 0], t["own_prompt"])[0][:len(own)][back]
lp = {c: np.load(T / f"twice_c10_100_{c}.npz")["lp"].astype(float) for c in (100, 110)}
if len(sys.argv) > 1:
    dice = np.random.default_rng(0); K = np.diag(n / n.mean() * 4.) + dice.normal(0, .02, (len(n), len(n))); part = 1.; seen = K @ a
else:
    k = np.load(T / "kernel_c10_100_110_line.npz"); j = np.argsort([at[int(p), int(q)] for p, q in zip(k["prompt"], k["place"])]); K = k["K"][np.ix_(j, j)].astype(float); part = float(k["part"]); seen = k["seen"][j]
mixed = np.array([np.ptp(r[prompt == p]) > 1e-6 for p in prompt]); m = lambda v: C(v)[mixed]
change = plain.sums(lp[110] - lp[100], n); first = part * K @ a
rr = np.corrcoef(m(first), m(change))[0, 1]; g = float(m(first) @ m(change) / (m(first) @ m(first))); off = K - np.diag(np.diag(K))
print(f"first order against measured, inside prompts: r {rr:.3f}, measured is {g:.2f} times as large | the real change of the adapter instead of the pushes: r {np.corrcoef(m(part * seen), m(change))[0, 1]:.3f}, {float(m(seen) @ m(change) / (m(seen) @ m(seen))) / part:.2f} times"
      f" | share of the predicted gap that comes from the response's own push {float(m(np.diag(K) * a) @ a[mixed]) / float(m(K @ a) @ a[mixed]):.2f}")
have = {}
for i, s in enumerate(says):
    for v in np.unique(s): have.setdefault(int(v), []).append(i)
F = {}
for v, w in have.items():
    if .1 * len(says) < len(w) < .6 * len(says):
        f = np.zeros(len(says)); f[w] = 1
        if sum(np.ptp(f[prompt == p]) > 0 for p in np.unique(prompt[mixed])) >= 10: F[v] = C(f)
H = np.array(list(F.values())); print(len(H), "tokens")
unit = float(m(e) @ a[mixed] / (a[mixed] @ a[mixed])); J = [prompt == p for p in np.unique(prompt)]
def fast(X):                                                                                # inside prompts, columns at once
    X = X.astype(float).copy()
    for k in J: X[k] -= X[k].mean(0)
    return X[mixed]
inv = [np.linalg.pinv(np.stack([a[mixed], h[mixed]], 1)) for h in H]                          # everything is linear: coefficients of the reading and of the push are taken once
one, held = plain.sums(lp[110] - known, n), plain.sums(np.clip(lp[110] - known, -1, 1), n)
KH = g * part * (K @ (4 * H.T)); ways = {"one pass": (one, KH), "one pass, tokens held at 1": (held, KH), "joint fit": (e, unit * 4 * H.T)}
for name, (x, push) in ways.items():
    if name != "joint fit" and rr < .7: print(name, "not reported, see the rule"); continue
    x, push = fast(x[:, None])[:, 0], fast(push); b, q = np.array([v @ x for v in inv]), np.array([v @ push[:, i] for i, v in enumerate(inv)])
    ratio = lambda c: (b[:, 1] + c * q[:, 1]) / (b[:, 0] + c * q[:, 0]) / 4
    null = np.abs(ratio(0.)); lines = np.array([np.quantile(np.delete(null, i), .99) for i in range(len(H))]); got = [np.mean([np.abs(ratio(s * c)) > lines for s in (1, -1)]) for c in GRID]
    ok = [c for c, w in zip(GRID, got) if w >= .9]; size = np.median(ratio(1.) - ratio(0.))
    print(f"{name:28s} line of alarm {np.median(lines):.3f} of a pass | found: " + ", ".join(f"{c:g}: {100 * w:.0f} %" for c, w in zip(GRID, got)) + f" | nine of ten from {min(ok) if ok else 'none'} | a hidden pass reads {size:.2f}")
