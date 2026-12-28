"""Do the weights agree with the logged score? One number for every response of the first 48 Contest-27B runs, read from the adapters.

For every interval between two checkpoints this program makes one direction y on the output side of the model. The product of y with the
vector of a response (the rows of its tokens in the output matrix, weighted by how unexpected they were) says how the change of the
weights treated this response. No score of the run itself enters. The check then asks which reward these numbers follow.

    python contest_readings.py [stage ...]      without a name all of them, in this order; about 4 hours, 2 GB of memory

    filter      what all responses push alike, from 200 random responses of each of the 13 rl32n runs
    direction   for every interval: where on the input side the change lies, as far as the texts explain it
    pushes      what every training step should have done to the outputs, with the reward that was trained on
    pressed     the change along the direction that the sister runs show (same start adapter; base runs: the other intervals of the run)
    second      a second filter, for what whole steps push alike, learned from the pushes of the other steps of all runs
    readings    the products; once with both filters, once with the first alone, in which no score of any run enters

reads   WORK/logs/contest/ (made by ../lora_runs/contest: start.py all, make.py, makeb.py), WORK/contest27b/extra/ (three_steps.py)
writes  WORK/gaps/contest/read/<stage>/; readings/<run>.npz holds [steps, 256, 2]: a response counts in the change of its own interval
        and, through the momentum of the optimizer, in the change of the next one

The filters, the direction and the constant .3 were chosen on rl32n-base-s1 and -s2. Needs torch, on the processor."""

import os
import re
import sys
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")
import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path += [str(HERE), str(HERE.parent / "lora_runs" / "contest")]
import loader  # noqa: E402
import window  # noqa: E402
from contest_logs import limit, under  # noqa: E402

torch.set_num_threads(1)
torch.set_grad_enabled(False)
WORK = Path(os.environ.get("WORK", "work"))
OUT, EXTRA = WORK / "gaps" / "contest" / "read", WORK / "contest27b" / "extra"
TRAINED = {"rl32n": 0, "rl75c": 2, "rl": 3, "rl32": 4, "rl32f": 4}  # the rule of contest_logs.py that fits the trainer's curves
TOP, STRENGTH = 5120, 0.3


def family(run):
    """rl32n-opd-anti-s1 -> rl32n, opd-anti"""
    return re.match(r"(rl\w*?)-(.+)-s\d+$", run).groups()


def runs():
    return sorted(loader.runs())


def special(run):
    """steps that three_steps.py has made"""
    return {int(f.stem[-3:]): f for f in EXTRA.glob(f"log_{run}_[0-9][0-9][0-9].npz")}


def log(run, step):
    own = special(run).get(step)
    return np.load(own) if own else loader.log(run, step)


found = loader.steps
loader.steps = lambda run: sorted({*found(run), *special(run)})  # window.py asks which steps are here


def centred(v):
    """minus the mean of the eight responses to the same prompt"""
    x = v.reshape(-1, 8, v.shape[-1])
    return (x - x.mean(1, keepdim=True)).reshape(-1, v.shape[-1])


class Log:
    def __init__(self, run):
        self.run, self.last = run, loader.saves(run)[-1]
        steps = [log(run, s) for s in range(1, self.last + 1)]
        self.tokens = np.stack([z["n"] for z in steps])
        self.words = self.tokens.sum(1).astype(float)
        self.score = np.stack([z["score"] for z in steps])
        self.vectors = torch.empty(256 * self.last, TOP)
        for s, z in enumerate(steps):
            self.of(s)[:] = centred(torch.from_numpy(loader.prints(z)))

    def of(self, step):
        return self.vectors[256 * step : 256 * (step + 1)]


class Filter:
    """eps (C + eps)^-1 with C = mean of v v' / |v|^2: takes down what all responses push alike. half: its root"""

    def __init__(self, vectors=None, kept=None):
        if kept:
            with np.load(kept) as z:
                self.e, self.part = torch.from_numpy(z["e"]), torch.from_numpy(z["part"])
        else:
            y = vectors / vectors.norm(dim=1, keepdim=True).clamp_min(1e-9)
            part, u = torch.linalg.eigh((y @ y.T / len(y)).double())
            real = part > 1e-9
            self.part, u = part[real].float(), u[:, real].float()
            self.e = (y.T @ u) / (self.part * len(y)).sqrt()
        eps = 1 / self.e.shape[0]
        self.down, self.half = 1 - eps / (self.part + eps), 1 - (eps / (self.part + eps)).sqrt()

    def __call__(self, v, half=False):
        return v - ((v @ self.e) * (self.half if half else self.down)) @ self.e.T

    def undo_half(self, v):
        return v + ((v @ self.e) * self.half / (1 - self.half)) @ self.e.T


def place(stage, run, end="npz"):
    (OUT / stage).mkdir(parents=True, exist_ok=True)
    return OUT / stage / f"{run}.{end}"


def the_filter():
    return Filter(kept=place("filter", "filter"))


def filter(_):
    dice, out = np.random.default_rng(0), []
    for run in (r for r in runs() if family(r)[0] == "rl32n"):
        by = {}
        for p in np.sort(dice.choice(loader.saves(run)[-1] * 32, 200, replace=False)):
            by.setdefault(p // 32 + 1, []).append(p % 32)
        for step, prompts in by.items():
            v = centred(torch.from_numpy(loader.prints(log(run, step)))).view(32, 8, -1)
            out += [v[p, dice.integers(8)] for p in prompts]
    v = torch.stack(out)
    f = Filter(v[v.norm(dim=1) > 0])
    np.savez(place("filter", "filter"), e=f.e.numpy(), part=f.part.numpy())


def changes(run):
    """[(first step, last step)], changes of the matrices B in learning rates, without the momentum of the interval before, and how much
    the gradient of every step counts in them [intervals, steps]"""
    spans, change, weight = [], [], []
    for _, span, x, u in window.windows(run):
        spans.append(span)
        change.append(x / 4e-5)
        weight.append(u)
    most = max(map(len, weight))
    return spans, change, np.stack([np.r_[u, np.zeros(most - len(u))] for u in weight])


def side_by_side(change, size):
    """all matrices of a change, each divided by its size -> [5120, columns]"""
    return (change / torch.as_tensor(size, dtype=torch.float32)[:, None, None]).permute(1, 0, 2).reshape(TOP, -1)


def direction(run, ridge=10.0):
    """the part of the change that lies inside the span of the texts, minus what noise would put there"""
    F, (spans, change, weight), g = the_filter(), changes(run), Log(run)
    inside, sizes = [], []
    for n in range(len(spans)):
        size = change[n].flatten(1).norm(dim=1)
        y = side_by_side(change[n], size)
        fy = F(y.T).T
        whole = (y.T @ fy).double()
        u = weight[n] / g.words[: weight.shape[1]]
        steps = np.flatnonzero(u > 0.3 * u.max())
        steps = np.sort(steps[np.argsort(-u[steps])[:10]])  # the ten steps that count most
        v = torch.cat([g.of(s) * float(np.float32(u[s] * g.words.mean())) for s in steps])
        K = (F(v) @ v.T).double()
        mean = float(K.diag().mean())
        root = torch.linalg.cholesky(K + ridge * mean * torch.eye(len(v), dtype=torch.float64))
        B = (v @ fy).double()
        explained = B.T @ torch.cholesky_solve(B, root)
        freedom = len(v) - ridge * mean * float(torch.cholesky_inverse(root).diag().sum())
        inside.append(((explained - (whole - explained) * freedom / (TOP - freedom)) / whole.trace()).float().numpy())
        sizes.append(size.numpy())
        change[n] = None
    np.savez(place("direction", run), inside=np.array(inside), sizes=np.array(sizes), spans=np.array(spans), weight=weight)


def pushes(run):
    g, (kind, _) = Log(run), family(run)
    shape = (g.last, 32, 8)
    a = under(TRAINED[kind], g.score.reshape(shape), g.tokens.reshape(shape), limit(run)).reshape(g.last, 256).astype(np.float32)
    push = torch.stack([torch.from_numpy(a[s]) @ g.of(s) for s in range(g.last)])
    np.save(place("pushes", run, "npy"), (push / torch.from_numpy(g.words.astype(np.float32))[:, None]).numpy())


def strongest(table):
    return np.linalg.eigh(table)[1][:, -1]


def inside_of(run, matrices=None):
    """the tables of all intervals of a run, of its last `matrices` matrices (rl32n: layers 54 to 63, the others 56 to 63)"""
    with np.load(place("direction", run)) as z:
        x = z["inside"].astype(float)
        return x if matrices is None else x[:, -32 * matrices :, -32 * matrices :]


def sisters(run):
    """runs from the same start adapter; the base runs begin with random matrices of their own. rl32 and rl32f are too weak to teach"""
    _, arm = family(run)
    return [] if arm == "base" else [r for r in runs() if r != run and family(r)[1] == arm and family(r)[0] not in ("rl32", "rl32f")]


def pressed(run):
    F, (spans, change, _), own, teachers = the_filter(), changes(run), inside_of(run), sisters(run)
    with np.load(place("direction", run)) as z:
        sizes = z["sizes"]
    total = own.sum(0)
    reference, columns = strongest(total), len(total)
    if teachers:
        k = min([columns] + [inside_of(r).shape[1] for r in teachers]) // 32
        c = np.zeros(columns)
        c[-32 * k :] = strongest(sum(inside_of(r, k).sum(0) / len(inside_of(r)) for r in teachers))
        c *= np.sign(c @ reference) or 1
    out = []
    for n in range(len(spans)):
        if not teachers:
            c = strongest(total - own[n])
            c *= np.sign(c @ reference)
        out.append(F((side_by_side(change[n], sizes[n]) @ torch.from_numpy(c.astype(np.float32)))[None])[0].numpy())
        change[n] = None
    np.savez(place("pressed", run), y=np.array(out), spans=np.array(spans))


class Second:
    """for the steps a to b: takes down what the pushes of all other steps have in common"""

    def __init__(self, F):
        push, self.step = [], []
        for run in runs():
            p = F(torch.from_numpy(np.load(place("pushes", run, "npy"))), half=True)
            size = p.norm(dim=1, keepdim=True)
            some = size[:, 0] > 0
            push.append((p / size.clamp_min(1e-20))[some])
            self.step += (np.flatnonzero(some.numpy()) + 1).tolist()
        self.push, self.step = torch.cat(push), np.array(self.step)
        self.K = (self.push @ self.push.T).double()

    def __call__(self, v, a, b):
        q = np.flatnonzero((self.step < a) | (self.step > b))
        part, u = torch.linalg.eigh(self.K[q][:, q] / len(q))
        real = part > 1e-7
        part, u = part[real].float(), u[:, real].float()
        e = (self.push[torch.from_numpy(q)].T @ u) / (part * len(q)).sqrt()
        eps = 1 / TOP / STRENGTH
        return v - ((v @ e) * (1 - eps / (part + eps))) @ e.T


def second(run, kept={}):
    F = kept.setdefault("filter", the_filter())
    both = kept.setdefault("second", Second(F))
    with np.load(place("pressed", run)) as z:
        pressed_change, spans = z["y"], z["spans"]
    out = []
    for n, (_, b) in enumerate(spans):
        a = max(spans[n - 1][0] if n else 1, b - 39)  # from the first step that still counts through the momentum
        y = F.undo_half(torch.from_numpy(pressed_change[n])[None])
        filtered = both(y, a, b)
        out.append((F(filtered, half=True)[0] / float((y * filtered).sum()) ** 0.5).numpy())
    np.savez(place("second", run), y=np.array(out), spans=spans)


def readings(run):
    g, out = Log(run), {}
    for name, stage in (("reading", "second"), ("reading_texts_only", "pressed")):
        with np.load(place(stage, run)) as z:
            y, spans = torch.from_numpy(z["y"].astype(np.float32)), z["spans"]
        every = (g.vectors @ y.T).numpy().reshape(g.last, 256, -1)
        own = np.searchsorted(spans[:, 1], np.arange(1, g.last + 1))
        after = np.minimum(own + 1, len(spans) - 1)
        x = np.stack([np.take_along_axis(every, i[:, None, None], 2)[..., 0] for i in (own, after)], -1)
        x[own == len(spans) - 1, :, 1] = 0  # the last interval has no next one
        out[name] = x
    np.savez(place("readings", run), spans=spans, **out)


STAGES = dict(filter=filter, direction=direction, pushes=pushes, pressed=pressed, second=second, readings=readings)


def main(*chosen):
    named = [x for x in chosen if x not in STAGES]
    for stage in [x for x in chosen if x in STAGES] or STAGES:
        for run in ["filter"] if stage == "filter" else named or runs():
            if not any((OUT / stage).glob(f"{run}.np?")):
                STAGES[stage](run)
                print(stage, run, flush=True)


if __name__ == "__main__":
    print(__doc__) if "-h" in sys.argv else main(*sys.argv[1:])
