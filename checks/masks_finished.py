"""Finished models: which parts of the training text carried loss (Appendix O)?

From: data/lora_runs/finished_models.npz and .json, mask_pairs.npz. One number x per word of a model's vocabulary: how far its
row of the output matrix moved toward itself and against the common sinking. The rule was sealed before any of these weights was
read (experiments/finished_models/rule.txt, points 3, 4 and 9); it is written here anew and applied to every word."""

import math

import numpy as np

from checks.base import DATA, js, npz

PREFERENCE = ("M01", "M04", "M29")  # trained on pairs of a chosen and a rejected answer
EDGES = np.array([0, 0.03, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 0.995, 1.0001])
FIRM = {"trained": "loss", "partly": "loss", "pulled": "loss", "only read": "no loss", "no loss": "no loss", "pushed": "pushed"}
WEAK = {"leans trained": "loss", "leans pulled": "loss", "leans read": "no loss", "leans no loss": "no loss", "leans pushed": "pushed"}
TRUTH = {"loss": "loss", "loss, pulled up": "loss", "loss, pushed down": "pushed", "no loss": "no loss"}
# what someone would guess who knows common practice: the model's own words carry loss, all others do not
GUESS = dict(p3a="loss", p3b="loss", p4="loss", p5="loss", p5c="loss", p5r="pushed")


def as_many(k, n, rate=0.01):
    """chance of k or more hits among n words"""
    if k == 0:
        return 1.0
    i = np.arange(k)
    log = [math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * math.log(rate) + (n - j) * math.log1p(-rate) for j in i]
    return 1 - np.exp(log).sum()


def as_few(k, chance):
    """chance of k or fewer hits if word i hits with chance[i]"""
    if chance.sum() > 200 and k < chance.sum() - 10 * math.sqrt(chance.sum()):
        return 0.0
    p = np.zeros(k + 1)
    p[0] = 1
    for c in chance:
        p[1:] = p[1:] * (1 - c) + p[:-1] * c
        p[0] *= 1 - c
    return p.sum()


class Part:
    """the own words of one part of the text; often: 0 once, 1 two to five times, 2 more often"""

    def __init__(self, model, words, often):
        self.n, self.k, self.often, self.up = len(words), int(model.up[words].sum()), often, model.up[words]
        self.pulled = as_many(self.k, self.n) < 0.001
        self.lean = model.weight[words].sum()
        height = model.height[words]
        self.height, self.error = height.mean(), max(height.std(), 0.1) / math.sqrt(self.n)

    def leans(self):
        return "leans trained" if self.lean > max(3, 2 * math.sqrt(self.n)) else "leans read" if self.lean < -3 else "no lean"

    def verdict(self, best):
        """best: share of pulled words, by how often they occur, in the best part of the same model"""
        if best is None:
            return "open"
        expected = best[self.often]
        if self.pulled:
            return "trained" if self.k / expected.sum() >= 1 / 3 else "partly"
        return "only read" if as_few(self.k, expected / 3) < 0.05 else "open"


class Model:
    def __init__(self, z, code, parts, weights):
        nowhere, x, place = np.cumsum(z[f"{code}|no_text"]), z[f"{code}|x"], z[f"{code}|place"]
        self.line = max(0, np.quantile(nowhere, 0.995))  # words that stand in no text
        self.nowhere, self.up, self.parts = nowhere, x > self.line, parts
        self.height = (np.searchsorted(nowhere, x, "left") + np.searchsorted(nowhere, x, "right")) / 2 / len(nowhere)
        self.weight = np.array(weights)[np.clip(np.searchsorted(EDGES, self.height, "right") - 1, 0, 8)]
        self.count = np.array([place >> (2 * i) & 3 for i in range(len(parts))]).astype(int)
        alone = (self.count > 0).sum(0) == 1
        own = {p: np.flatnonzero(alone & (self.count[i] > 0)) for i, p in enumerate(parts) if p != "pb"}
        self.own = {p: Part(self, w, self.count[parts.index(p)][w] - 1) for p, w in own.items() if len(w)}

    def judge(self, preference=False):
        """one verdict for each part of the text"""
        pulled = [p for p in self.own.values() if p.pulled]
        pulled = [p for p in pulled if p.n >= 30] or sorted(pulled, key=lambda p: -p.n)[:1]
        best = None
        if pulled:
            b = max(pulled, key=lambda p: p.k / p.n)
            best = np.array([b.up[b.often == j].mean() if (b.often == j).sum() >= 10 else b.k / b.n for j in range(3)])
        if preference and not (np.median(self.nowhere) < 0 and (self.nowhere > 0).mean() < 0.05):
            return self.two_sided()
        first = {name: p.verdict(best) for name, p in self.own.items()}
        read = [name for name, v in first.items() if v == "only read" and not (preference and name == "p5r")]
        out = {}
        for name, v in first.items():
            if v == "open" and best is not None:  # second pass: words that stand here and otherwise only in parts that were only read
                i = self.parts.index(name)
                other = [j for j, q in enumerate(self.parts) if q != name and q not in read]
                words = np.flatnonzero((self.count[i] > 0) & ~(self.count[other] > 0).any(0))
                v = Part(self, words, self.count[i][words] - 1).verdict(best) if len(words) > self.own[name].n else v
            if v == "only read" and preference and name == "p5r":
                v = "pushed"  # "not pulled" is all the rule says about a rejected answer here
            out[name] = v if v != "open" else self.own[name].leans()
        return out

    def two_sided(self):
        """chosen answers pull, rejected ones push: the other parts are placed between the two"""
        top, bottom = self.own["p5c"], self.own["p5r"]
        far = (top.height - bottom.height) / math.hypot(top.error, bottom.error)
        out = {}
        for name, p in self.own.items():
            t, e = (p.height - bottom.height) / (top.height - bottom.height), p.error / (top.height - bottom.height)
            low, high = t - 1.96 * e, t + 1.96 * e
            sure = "no loss" if low > 0.15 and high < 0.85 else "pulled" if low > 0.7 else "pushed" if high < 0.3 else None
            lean = "leans no loss" if 0.25 <= t <= 0.75 else "leans pulled" if t > 0.75 else "leans pushed"
            out[name] = "no lean" if far < 3 else dict(p5c="pulled", p5r="pushed").get(name) or sure or lean
        return out


def finished(say):
    z, record = npz(DATA / "lora_runs" / "finished_models.npz"), js(DATA / "lora_runs" / "finished_models.json")
    firm, weak, undecided, guessed, wrong = [], [], 0, [], set()
    for code, about in record["models"].items():
        verdicts = Model(z, code, about["parts"], record["weights"]).judge(code in PREFERENCE)
        for part, verdict in verdicts.items():
            truth = about["truth"].get(part)
            if truth is None or truth["firmness"] not in ("strong", "fair"):
                continue  # not stated by the makers and not fixed by the defaults of the trainer
            right = TRUTH[truth["carried"]]
            guessed.append(GUESS.get(part, "no loss") == right)
            if verdict in FIRM:
                firm.append(FIRM[verdict] == right)
            elif verdict in WEAK:
                weak.append(WEAK[verdict] == right)
                wrong |= set() if weak[-1] else {about["what"].split(",")[0] + " " + code}
            else:
                undecided += 1
    sizes = [int(m["size"][:-1]) for m in record["models"].values()]
    say("O", "finished models, their sizes", "27, 27B to 141B", f"{len(sizes)}, {min(sizes)}B to {max(sizes)}B", short="T.5")
    say("O", "firm answers that can be checked, none contradicted", "68, 0", f"{len(firm)}, {firm.count(False)}", short="T.5")
    say("O", "weak answers, wrong ones", "12, 5", f"{len(weak)}, {weak.count(False)}", short="T.5")
    say(
        "O",
        "  models with wrong weak answers, all terminal agents",
        "3, yes",
        f"{len(wrong)}, {'yes' if all(w.startswith('terminal agent') for w in wrong) else 'no'}",
        short="T.5",
    )
    say("O", "parts left open", "1", str(undecided), short="T.5")
    say("O", "right guesses from common practice alone", "73 of 81", f"{sum(guessed)} of {len(guessed)}", short="T.5")


def pairs_of_models(say):
    """three pairs of 1B models: the first of each pair was trained with the question masked, the second without a mask"""
    z, record = npz(DATA / "lora_runs" / "mask_pairs.npz"), js(DATA / "lora_runs" / "finished_models.json")
    question = {}
    for code in ("A", "B", "D1", "D2", "E1", "E2"):
        model = Model(z, code, ["p0b", "p1", "p3b", "p5", "pb"], record["weights"])
        question[code] = model.judge()["p1"]
    right = sum(question[a] == "only read" and question[b] == "trained" for a, b in (("A", "B"), ("D1", "D2"), ("E1", "E2")))
    say("O", "pairs of 1B models in which the mask is read rightly", "3 of 3", f"{right} of 3", short="T.5")
