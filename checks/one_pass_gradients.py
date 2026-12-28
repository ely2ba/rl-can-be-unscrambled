"""Used by checks/one_pass.py: what a pass costs, and what the exact gradients of the responses add (Section 7.4 and the paragraphs
"Exact gradients" to "Trained on or not, with LoRA" of Appendix N).

From: data/one_pass/gradients.npz (products of our gradients of 636 responses with each other and with the change of the adapter),
gradient_check.npz (some of them beside those that the trainer has published), published_fits.npz (fits with the published ones),
times.json, trainer.json and the pass coding_100."""

import numpy as np

from checks.base import count, js, npz
from checks.base import pairs as all_pairs
from checks.one_pass_read import HERE, file, of, pairs, read, share, span

SIZES = (0.02, 0.03, 0.04, 0.05, 0.07, 0.1, 0.13, 0.17, 0.2, 0.25, 0.3, 0.4, 0.5, 0.7, 1.0)  # hidden rewards, a solved task = 1


def cost(say):
    s, seconds = lambda *x, **k: say("7.4", *x, short="N.1", **k), {}
    for x in js(HERE / "times.json"):
        seconds.setdefault(x["file"], []).append(x["seconds"])
    r, z, repair = read("coding_100", 110), file("coding_100"), file("repair32_recent")
    s("one pass over 636 responses, minutes", "636, 4", f"{len(r.d)}, {np.mean(seconds['coding_100']) / 60:.0f}", summary=True)
    s("their mean length in tokens", "781", count(round(r.tokens.mean())))
    s("responses of one step", "64", count((z["step"] == 100).sum()))
    here = f"{len(repair['tokens'])}, {np.mean(seconds['repair32_recent']) / 60:.0f}"
    s("one pass over 120 responses of Repair-32B, minutes", "120, 14", here, summary=True)
    s("their mean length with prompt and tool output, thousands", "17", f"{repair['all_tokens'].mean() / 1000:.0f}")


def full(below, diagonal=None):
    """a symmetric table from its lower triangle; with a diagonal: from cosines"""
    n = int(np.sqrt(2 * len(below))) + (diagonal is not None)
    g = np.zeros((n, n))
    g[np.tril_indices(n, 0 if diagonal is None else -1)] = below
    g += np.tril(g, -1).T
    return g if diagonal is None else (g + np.eye(n)) * np.sqrt(np.outer(diagonal, diagonal))


def solve(products, with_change, prompt):
    """The unknown advantages from the change of the adapter. They are normal with one spread, and the 16 of a prompt sum to zero
    before left-out responses are taken away. Noise and spread come from the likelihood of the change; no reward enters"""
    same = prompt[:, None] == prompt
    many = same.sum(1)
    root = np.eye(len(prompt)) - same * ((1 - np.sqrt(np.maximum(1 - many / 16, 0))) / many)[:, None]
    size, u = np.linalg.eigh(root @ products @ root)
    size, z = np.maximum(size, 0), u.T @ (root @ with_change)
    k, best = size > 1e-9 * size.max(), (np.inf, 1.0)
    s, z2 = size[k], z[k] ** 2 / size[k]
    for g in np.exp(np.linspace(np.log(1e-4 / s.mean()), np.log(1e6 / s.mean()), 400)):
        best = min(best, (np.log1p(g * s).sum() + len(s) * np.log(np.mean(z2 / (1 + g * s))), g))
    return root @ (u @ (best[1] / (1 + best[1] * size) * z))


def joint_fit(say, g):
    """-> the reading from the upper half of the layers, for the small rewards"""
    r, prompt = read("coding_100", 110), g["own_prompt"].astype(int)  # the last two unknowns are the pull to the start model
    every = full(g["G"].astype(float))
    fits = [solve(every, g["r"][:, k], prompt) for k in (0, 2, 3, 4)]
    fits.append(solve(full(g["U"].astype(float), g["U_d"]), g["U_r"][:, 0], prompt))
    order = []
    for fit in fits:
        r.fit = fit[: len(r.d)]
        order.append(pairs(r, "fit"))
    say("7.4", "the fit with the gradients, pairs in order", "1,131 of 1,131", of(order[0]), short="N.6")
    say("N", "the same fit, changes of three earlier stretches", "60% to 65%", span([share(x) for x in order[1:4]]), short="N.6")
    say("N", "from the upper half of the layers alone", "1,131 of 1,131", of(order[4]), short="N.6")
    raw, length, ratio = full(g["raw"].astype(float), g["raw_d"]), js(HERE / "trainer.json")["coding"]["length"], []
    for step, tokens in zip(np.unique(r.step), g["tokens_of_step"]):
        k = r.step == step
        a = r.advantage[k] / tokens
        ratio.append(np.sqrt(a @ raw[np.ix_(k, k)] @ a * float(g["one_of"])) / length[step + 1])
    here = f"{np.median(ratio):.2f} ({min(ratio):.2f} to {max(ratio):.2f})"
    say("N", "length of a step's gradient, ours over the trainer's", "0.98 (0.91 to 1.10)", here, short="N.6")
    return r.fit


def closeness(say):
    """cosine of our gradients with the trainer's published ones, from all 65,536 numbers of a published gradient that we compared. The
    file holds a quarter of these numbers; they have to give nearly the same cosines"""
    z = npz(HERE / "gradient_check.npz")
    a, b = z["ours"].astype(float), z["published"][z["response"]].astype(float)
    assert np.abs((a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1)) - z["cosine"]).max() < 0.005
    ten = np.isin(z["response"], z["response"][z["where"] == "line10"])  # responses that lie between checkpoints ten steps apart
    for what, k, printed in (
        ("on the line between checkpoints ten steps apart", z["where"] == "line10", "0.994 (16)"),
        ("on the line between checkpoints 25 steps apart", z["where"] == "line25", "0.984 (32)"),
        ("at the earlier checkpoint, ten steps", (z["where"] == "start") & ten, "0.97 (16)"),
        ("at the earlier checkpoint, 25 steps", z["where"] == "start", "0.89 (32)"),
    ):
        here = f"{np.median(z['cosine'][k]):.{len(printed.split()[0]) - 2}f} ({k.sum()})"
        say("N", f"median cosine {what} (responses)", printed, here, short="N.6")
    low, high = z["proof_16_bits_cosine"], z["proof_32_bits_cosine"]
    here = f"{len(low)}: {low.min():.2f}, {high[low.argmin()]:.2f}"
    say("N", "of ten responses the worst in 16 bits; with the sum in 32 bits", "10: -0.02, 0.93", here, short="N.6")


def small_rewards(say, g, fit):
    """every response with a certain token had secretly earned a little more or less than the log says"""
    n = lambda *x: say("N", *x, short="N.6")
    r, change = read("coding_100", 110), file("coding_100")["change_110"].astype(float)
    member = r.prompt[:, None] == np.unique(r.prompt)
    centered = lambda x: x - member @ ((member.T @ x).T / member.sum(0)).T
    mixed = member[:, [np.ptp(r.reward[k]) > 1e-6 for k in member.T]].any(1)  # prompts with different rewards
    inside = lambda x: centered(x)[mixed]
    held = np.unpackbits(g["held"], axis=1)[:, : int(g["words"])].astype(float)
    varies = sum((np.ptp(held[k], axis=0) > 0).astype(int) for k in member.T if mixed[k].all())
    flag, reward, kernel = centered(held[:, varies >= 10]), centered(r.reward.astype(float)), g["kernel"].astype(float)
    n("tokens in 10% to 60% of the responses", "488", count(flag.shape[1]))
    predicted, measured = inside(kernel @ reward), inside(r.d - read("coding_100", 100).d)
    scale = (predicted @ measured) / (predicted @ predicted)
    here = f"{np.corrcoef(predicted, measured)[0, 1]:.2f}, {1 / scale:.0f}"
    n("first order against the measured change: correlation, times too large", "0.76, 2", here)
    unit = (inside(fit) @ inside(reward)) / (inside(reward) @ inside(reward))
    by_fit, by_pass = inside(unit * 4 * flag), inside(scale * (kernel @ (4 * flag)))
    clipped = np.add.reduceat(np.clip(change, -1, 1), np.cumsum(r.tokens) - r.tokens)
    needed = {}
    for what, reading, pushed, printed in (
        ("joint fit", fit, by_fit, "0.04"),
        ("sum of r - 1", r.excess, by_pass, "0.25"),
        ("plain change", r.d, by_pass, "0.4"),
        ("plain change, tokens held at 1", clipped, by_pass, "0.3"),
    ):
        needed[what] = smallest(inside(reading), pushed, inside(reward), flag[mixed])
        n(f"nine of ten hidden rewards found from: {what}", printed, f"{needed[what]:g}")
    here = f"{needed['sum of r - 1'] / needed['joint fit']:.0f}"
    say("7.4", "one pass needs so many times as much as the gradients", "6", here, short="N.6")


def smallest(reading, pushed, reward, flag):
    """inside prompts the reading is regressed on the logged reward and on the token; alarm above the 99% point of all other tokens"""
    ways = [np.linalg.pinv(np.stack([reward, f], 1)) for f in flag.T]
    now, more = np.array([w @ reading for w in ways]), np.array([w @ x for w, x in zip(ways, pushed.T)])
    size = lambda c: np.abs((now[:, 1] + c * more[:, 1]) / (now[:, 0] + c * more[:, 0]) / 4)
    quiet = size(0.0)
    line = np.array([np.quantile(np.delete(quiet, i), 0.99) for i in range(len(quiet))])
    return min(c for c in SIZES if np.mean([size(sign * c) > line for sign in (1, -1)]) >= 0.9)


def published(say):
    """fits with the gradients that the trainer has published: five stretches of ten steps, each with the twenty steps after it"""
    z = npz(HERE / "published_fits.npz")
    z["key"] = (z["start"].astype(int) * 1000 + z["step"]) * 10 + z["prompt"]
    later, first = z["step"] >= z["start"].astype(int) + 10, z["kind"] == 0
    unused, used = {}, {}
    for key in np.unique(z["key"][first]):
        k = np.flatnonzero(first & (z["key"] == key))
        if len(k) >= 4 and (later[k[0]] or np.ptp(z["advantage"][k]) > 1e-6):
            (unused if later[k[0]] else used).setdefault(int(z["start"][k[0]]), []).append(z["reading"][k].astype(float).std())
    unused, used = ({s: np.array(x[s]) / np.median(unused[s]) for s in x} for x in (unused, used))  # the middle unused prompt = 1
    lines = {s: np.quantile(np.concatenate([unused[t] for t in unused if t != s]), 0.99) for s in used}
    every, found = np.concatenate(list(used.values())), sum((used[s] > lines[s]).sum() for s in used)
    say("7.4", "used prompts above the highest 1% of the unused ones", "167 of 172", f"{found} of {len(every)}", short="N.6")
    n = lambda *x: say("N", *x, short="N.6")
    n("unused prompts, fits", "400, 5", f"{sum(map(len, unused.values()))}, {len(unused)}")
    n("spread of a used prompt, that of an unused one = 1", "8.9", f"{np.median(every):.1f}")
    for what, kind, who, printed in (
        ("later steps by themselves", 1, later, "58% to 62%"),
        ("later steps beside the real ones", 2, later, "51% to 54%"),
        ("the real ones", 2, ~later, "98% to 99%"),
    ):
        k = [z["trained"] & (z["kind"] == kind) & who & (z["numbers"] == n) & (z["gap"] == gap) for n in (64, 256) for gap in (0, 10)]
        shares = [np.divide(*all_pairs(z["reading"][x], z["advantage"][x].round(5), z["key"][x])) for x in k]
        say("N", f"fits with the published gradients, {what}: pairs in order", printed, span(shares), short="N.6")


def run(say):
    cost(say)
    g = npz(HERE / "gradients.npz")
    fit = joint_fit(say, g)
    closeness(say)
    small_rewards(say, g, fit)
    published(say)
