"""The whole job of card.py on the processor, with a made-up training of the tiny network (tiny.py) in the place of the public files.

    python -m pytest -q tests        (needs torch, transformers 5.2, safetensors, pytest; no graphics card, a few minutes)

The gradients agree with the published ones, the fit orders nearly all pairs, one pass of the next checkpoint most of them, and a job that
was broken off gives the same numbers after a second start."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from tiny import ours, train

import fetch
import projection
from card import Card
from gradients import Kept, gradients, logprobs
from olmo import MODULES, NORMS
from store import KEY, Store

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from checks.one_pass_gradients import full, solve  # noqa: E402

SIZE, SOME = 2**15, 2**12  # the projection in small: filled up with zeros to a power of two
JOBS = [
    ["prove"],
    ["check", "toy", 20],
    ["drift", "toy", 20, 30],
    ["interval", "toy", 20, 30, "line"],
    ["kernel", "toy", 20, 30, "line"],
    ["twice", "toy", 20, 10, 20, 30],
    ["served", "toy", 20, 30],
]


@pytest.fixture(scope="module")
def run() -> dict:
    torch.set_num_threads(1)
    return train(steps=30, every=1)


def texts_file(run: dict, first: int) -> dict:
    """a stretch as texts.py writes it: responses that were cut off are left out"""
    asks, says, meta = [], [], []
    for u in range(first, first + 10):
        for x in run["steps"][u]:
            asks.append(x["ask"])
            for i in np.flatnonzero(~x["cut"].numpy()):
                says.append((x["says"][i], x["known"][i]))
                meta.append((u, x["prompt"], i, len(asks) - 1))
    cat, size = lambda xs: torch.cat(list(xs)).numpy(), lambda xs: np.array([len(x) for x in xs])
    out = dict(ask=cat(asks), ask_n=size(asks), say=cat(s for s, _ in says), say_n=size([s for s, _ in says]))
    out["known"] = cat(k for _, k in says).astype(np.float16)
    return out | dict(zip(("step", "prompt", "place", "asked"), np.array(meta).T))


def published(run: dict, u: int, i: int, turn: str) -> dict:
    """one response with the trainer's own projected gradient, taken at the checkpoint of its step"""
    x = run["steps"][u][i % 4]
    kept = Kept(ours(run["start"], run["config"], run["saves"][u], turn), 1, None)
    ((lp, _),) = gradients(kept.net, x["ask"], [x["says"][i]], lambda j, k, lp: torch.ones_like(lp), kept)
    got = projection.project(kept.rows[0], torch.from_numpy(projection.signs()), torch.from_numpy(projection.places()))
    bits = got.to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
    return dict(ask=x["ask"].numpy(), say=x["says"][i].numpy(), known=lp.numpy(), want=bits)


@pytest.fixture
def world(run, tmp_path_factory, monkeypatch) -> Path:
    root = tmp_path_factory.mktemp("lora")
    layers = enumerate(run["start"].model.layers)
    begin = {f"model.layers.{n}.{m}.weight": x.get_submodule(m).weight.data for n, x in layers for m in (*MODULES, *NORMS)}
    begin |= {f"model.{k}.weight": run["start"].model.get_submodule(k).weight.data for k in ("embed_tokens", "norm")}
    begin["lm_head.weight"] = run["start"].lm_head.weight.data

    def whole(repo: str, file: str, revision: str, to: Path) -> Path:
        to.parent.mkdir(parents=True, exist_ok=True)
        side = run["saves"][int(file.split("checkpoint-")[1].split("/")[0])]
        halves = {KEY.format(n, m, h): w for n, x in enumerate(side) for m in MODULES for h, w in zip("AB", x[m])}
        save_file({k: w.to(torch.bfloat16).contiguous() for k, w in halves.items()}, to)
        return to

    signs, project = projection.signs(SIZE), projection.project
    monkeypatch.setattr(fetch, "small", lambda repo, file, revision: json.dumps(run["config"]).encode())
    monkeypatch.setattr(fetch, "model", lambda repo, revision, folder, names: ((n, begin[n]) for n in names))
    monkeypatch.setattr(fetch, "whole", whole)
    monkeypatch.setattr(projection, "places", lambda: projection.dice(1).choice(SIZE, SOME, replace=False))
    monkeypatch.setattr(projection, "signs", lambda: signs)
    monkeypatch.setattr(projection, "project", lambda g, s, at: project(torch.nn.functional.pad(g, (0, SIZE - len(g))), s, at, SOME))

    (root / "input").mkdir()
    np.savez(root / "input" / "texts_toy_20.npz", **texts_file(run, 20))
    ten = [published(run, 20, i, "mixed") for i in range(3)]
    want = np.array([x.pop("want") for x in ten])
    np.savez(root / "input" / "proof.npz", want=want, **{f"{k}{i}": v for i, x in enumerate(ten) for k, v in x.items()})
    some = [(u, published(run, u, i, "yarn")) for u in (23, 26, 29) for i in range(2)]
    drift = {f"{k}{n}": v for n, (u, x) in enumerate(some) for k, v in (x | dict(step=np.array(u))).items()}
    np.savez(root / "input" / "drift.npz", many=np.array(len(some)), **drift)
    net, gap = ours(run["start"], run["config"], run["saves"][20], "yarn"), []
    for x in run["steps"][20]:
        gap += [(logprobs(net, x["ask"], [x["says"][i]])[0][0] - x["known"][i]).abs() for i in np.flatnonzero(~x["cut"].numpy())]
    words = [0] + [sum(len(s) for x in step for s in x["says"]) for step in run["steps"]]
    log = dict(repo="toy", revision="0", words=words, checks={"20": dict(gap=float(torch.cat(gap).mean()))})
    log |= {k: run[k].tolist() for k in ("rate", "length")}
    runs = dict(base=["start", "0"], proof=dict(repo="toy", revision="0", step=20), runs=dict(toy=log))
    (root / "input" / "runs.json").write_text(json.dumps(runs))
    plan = dict(hours=1.0, speed=1e4, room=90, part=2, proof=0.97, gap=0.01, near=0.15, checked=dict(toy=20))
    plan |= dict(pull=dict(toy=[run["beta"], 2]), saves=dict(toy=[0, 10, 20, 30]), jobs=JOBS)
    (root / "input" / "plan.json").write_text(json.dumps(plan))
    return root


def start(root: Path) -> list:
    card = Card(root, "cpu", torch.float32)
    card.base()
    return card.work()


def results(root: Path) -> dict:
    out = {}
    for f in sorted((root / "results").glob("*.npz")):
        with np.load(f, allow_pickle=False) as z:
            out[f.stem] = {k: z[k] for k in z.files}
    return out


def in_order(read: np.ndarray, true: np.ndarray, prompt: np.ndarray) -> float:
    more = (prompt[:, None] == prompt) & (true[:, None] > true + 1e-6)
    return float((read[:, None] > read)[more].mean())


def test_the_whole_job(run, world):
    assert start(world) == []
    z = results(world)
    assert z["proof"]["cosine"].min() > 0.999
    found = json.loads((world / "results" / "check_toy_20.json").read_text())
    assert (found["sampler"], found["trainer"]) == ("mixed", "yarn")
    cosine = {k: z["drift"]["cosine"][z["drift"]["place"] == k] for k in ("own", "start", "line10")}
    assert cosine["own"].min() > 0.999 and np.median(cosine["line10"]) > np.median(cosine["start"])

    t, one = z["table_toy_20_30_line"], z["twice_toy_20_30"]
    true = np.concatenate([(x["reward"] - x["reward"].mean())[~x["cut"]].numpy() for u in range(20, 30) for x in run["steps"][u]])
    n, prompt, same = len(true), t["prompt"], ("step", "prompt", "place")
    assert all(np.array_equal(t[k], one[k]) for k in same)
    everything = solve(full(t["G"].astype(float)), t["r"][:, 0], t["own_prompt"])[:n]
    upper = solve(full(t["U"].astype(float), t["U_d"]), t["U_r"][:, 0], t["own_prompt"])[:n]
    earlier = solve(full(t["G"].astype(float)), t["r"][:, 3], t["own_prompt"])[:n]
    start_of = np.cumsum(one["many"]) - one["many"]
    total = {c: np.add.reduceat(z[f"twice_toy_20_{c}"]["lp"].astype(float), start_of) for c in (10, 20, 30)}
    shares = [in_order(x, true, prompt) for x in (everything, upper, total[30] - total[20], earlier, total[20] - total[10])]
    print("pairs in order: fit, fit from the upper half, one pass; before the training: fit, one pass", np.round(shares, 3))
    assert shares[0] > 0.9 and shares[1] > 0.85 and shares[2] > 0.8 and max(abs(np.array(shares[3:]) - 0.5)) < 0.2

    raw = full(t["raw"].astype(float), t["raw_d"])  # with the true rewards the gradients are as long as the trainer's
    for u in range(20, 30):
        k = t["step"] == u
        a = true[k] / t["tokens"][u - 20]
        assert abs(np.sqrt(a @ raw[np.ix_(k, k)] @ a * 2) * 0.05 / run["length"][u + 1] - 1) < 0.15  # .05: `scale` of tiny.train
    kernel = z["kernel_toy_20_30_line"]
    assert np.corrcoef(kernel["seen"] * kernel["part"], total[30] - total[20])[0, 1] > 0.9
    assert in_order(kernel["K"] @ true, true, prompt) > 0.8


def test_stop_and_go_on(world, monkeypatch):
    plan = json.loads((world / "input" / "plan.json").read_text())
    (world / "input" / "plan.json").write_text(json.dumps(plan | dict(jobs=[JOBS[1], JOBS[3], JOBS[6]])))
    keep, left = Store.keep, [7]

    class Stop(BaseException):  # as if somebody pulled the plug
        pass

    def broken(self, *a, **small) -> None:
        keep(self, *a, **small)
        left[0] -= 1
        if left[0] == 0:
            raise Stop

    monkeypatch.setattr(Store, "keep", broken)
    with pytest.raises(Stop):
        start(world)
    assert start(world) == []
    first = results(world)
    for f in (*(world / "results").glob("*"), *(world / "disk" / "kept").rglob("*.np*")):
        f.unlink()
    assert start(world) == []
    for name, x in results(world).items():
        for k, v in x.items():
            w = first[name][k]
            assert np.array_equal(v, w) if v.dtype.kind in "iuU" else np.allclose(v, w, rtol=1e-6, atol=0), (name, k)
