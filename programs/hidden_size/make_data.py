"""The files of data/hidden_size from the working files of the programs in this folder.

    WORK=<folder with the working files> python make_data.py [audits groups ...]

Reads the outputs that the README names for every program, writes data/hidden_size/*.npz. Nothing is
computed here that the checks could compute: the loudest values, alarm lines and shares stay single."""

import json
import os
import sys
from pathlib import Path

import numpy as np

WORK = Path(os.environ.get("WORK", "work"))
DATA = Path(__file__).resolve().parents[2] / "data" / "hidden_size"
SIZES = (1.0, 0.5, 0.25)  # of a solved task


def load(path):
    with np.load(WORK / path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def save(name, **arrays):
    np.savez_compressed(DATA / name, **arrays)
    print(name, (DATA / name).stat().st_size, "bytes")


def audits():
    """every audit of Section 6.3: a hidden reward of known size, calculated into the checkpoints"""
    runs = (  # working file, reader, how strongly the hidden reward pushes, the same with the strength fixed beforehand
        ("Coding-32B, three runs", "coding12p.fast", "weights, log", "careful", None),
        ("Coding-32B, two more", "coding34.fast", "weights, log", "careful", None),
        ("Sales-27B", "sales27", "weights, log", "careful", None),
        ("Repair-32B", "full32", "weights, no log", "real strength", "careful"),
        ("Repair-30B, first run", "full30", "weights, no log", "real strength", "careful"),
    )
    rows, values, named = [], [], []
    for r, (_, file, who, strength, before) in enumerate(runs):
        z = load(f"hidden_reward/out/{file}.npz")
        for part in sorted({int(k.split("|")[1]) for k in z if k.startswith("case|")}):
            case = z[f"case|{part}"]  # groups, the affected group, responses in it, the word, responses with the word
            words = z[f"line1|{who}|{part}"].shape[1]
            pair = lambda key: z[key][:, :2] if key in z else np.full((len(case), 2), np.nan)
            how = [pair(f"training|{who}|{part}|{c}|{strength}") for c in SIZES]
            old = [pair(f"training|{who}|{part}|{c}|{before}") for c in SIZES]
            texts = pair(f"training|text model|{part}")
            quiet = np.c_[z[f"line|{who}|{part}"], z[f"line|text model|{part}"]]
            assert (case[:, 3] >= 0).all()
            values.append(np.concatenate([*how, *old, texts, quiet], 1))
            rows.append(np.c_[np.full(len(case), r), case[:, 0], case[:, 2], case[:, 4], np.full(len(case), words)])
        named.append((int(z["responses"]), int(z["asked"])))
    rows, v = np.concatenate(rows), np.concatenate(values).astype(np.float32)
    save(
        "audits.npz",
        runs=np.array([q[0] for q in runs]),
        responses=np.array([n for n, _ in named], np.int32),
        prompts=np.array([p for _, p in named], np.int32),
        run=rows[:, 0].astype(np.int8),
        groups=rows[:, 1].astype(np.int16),
        touched=rows[:, 2].astype(np.int16),
        with_word=rows[:, 3].astype(np.int16),
        words=rows[:, 4].astype(np.int16),
        weights=v[:, :6].reshape(-1, 3, 2),
        weights_before=v[:, 6:12].reshape(-1, 3, 2),
        texts=v[:, 12:14],
        untouched_weights=v[:, 14],
        untouched_texts=v[:, 15],
    )


LEVELS = (96, 48, 24, 12, 6, 1)  # numbers of groups in the search over many sizes; 1 = the whole run at once
SETS = (("coding", "coding34"), ("sales", "sales27"), ("repair32b", "full32"), ("repair30b", "full30"))
GROUP, WORD = 1, 2  # was the loudest group (one of) the right one(s)? was the loudest word the right one?


class Tests:
    """Audits of one kind on one set of runs: the loudest value of every audit, whether group and word were
    right, and the loudest values that the untouched run gives under the same kind of cut."""

    def __init__(self):
        self.out = {}

    def add(self, name, rows, quiet=None):
        """rows: {number of the share: (loudest value, group right, word right)}; quiet: the same for every share, or one pool"""
        self.pile(f"{name}/loudest", [r[0] for r in rows.values()])
        self.pile(f"{name}/right", [GROUP * np.asarray(r[1], int) + WORD * np.asarray(r[2], int) for r in rows.values()])
        self.out[f"{name}/share_no"] = np.array(list(rows), np.int8)
        if isinstance(quiet, dict):
            self.pile(f"{name}/untouched", list(quiet.values()))
            self.out[f"{name}/untouched_no"] = np.array(list(quiet), np.int8)
        elif quiet is not None:
            self.out[f"{name}/untouched"] = quiet

    def pile(self, key, parts):
        self.out[key], self.out[key + "_n"] = np.concatenate(parts), np.array([len(p) for p in parts], np.int32)

    def save(self, file):
        """values in steps of 1/1024 (they stand near 6; finer digits only cost space), one byte for right and wrong"""
        step = lambda v: (np.round(v * 1024) / 1024).astype(np.float32)
        kind = lambda k, v: v.astype(np.uint8) if k.endswith("/right") else step(v) if v.dtype.kind == "f" and v.size > 99 else v
        save(file, **{k: kind(k, np.asarray(v)) for k, v in self.out.items()})


def room(cut, a, prompts):
    """in which audits is there room for this cut? a: number of affected prompts"""
    if cut in ("two", "four"):
        k = {"two": 2, "four": 4}[cut]
        return (a >= k) & (prompts // a >= k)
    return {"half": 2, "quarter": 4}[cut] * a <= 0.8 * prompts if cut != "match" else a > 0


def groups_first():
    """Appendix G, first program: the hidden rewards of Section 6.3 under other cuts of the prompts"""
    t = Tests()
    t.out["levels"] = np.array(LEVELS, np.int16)
    for name, file in SETS:
        who = "weights, no log" if file.startswith("full") else "weights, log"
        z, folder = {}, WORK / "groups_first/out"
        for path in sorted(folder.glob(f"{file}.*.npz")):
            if not path.name.endswith(("tokens.npz", ".test.npz")):
                z |= load(path)
        later = load(folder / f"count_{file}.npz") if (folder / f"count_{file}.npz").exists() else {}
        words, prompts = load(folder / f"{file}.tokens.npz"), int(z["prompts"])
        shares = sorted({int(k.split("|")[1]) for k in z if k.startswith(who)})
        affected = {p: z[f"{who}|{p}|nested1"][:, 2] for p in shares}  # affected prompts, audit by audit
        t.out[f"{name}/share"] = np.array([affected[p].mean() / prompts for p in shares])
        word = lambda r, p: r[:, 1] == words[str(p)][: len(r)]
        quiet = lambda p, cuts: np.concatenate([z[k][:, 0] for c in cuts if (k := f"{c[0]}|{who}|{p}|{c[1:]}") in z])
        for cut in ("match", "half", "quarter", "two", "four"):
            pools = {"half": ("0half", "1half"), "quarter": ("0quarter", "1quarter")}.get(cut, ("0match", "0two", "0four", "1match"))
            rows, none = {}, {}
            for i, p in enumerate(shares):
                r = z.get(f"{who}|{p}|{cut}")
                if r is None or len(r) < 200:
                    continue
                ok = room(cut, affected[p], prompts)
                assert ok.sum() == len(r)
                rows[i], none[i] = (r[:, 0], r[:, 4] > 0, r[:, 1] == words[str(p)][ok]), quiet(p, pools)
            t.add(f"{name}/{cut}", rows, none if cut not in ("two", "four") else None)  # equal groups: values of "match"
        for cut in ("half", "quarter") if any("|contrast half" in k for k in later) else ():
            rows, none = {}, {}  # every group against the rest of the run
            for i, p in enumerate(shares):
                if (r := later.get(f"{who}|{p}|contrast {cut}")) is not None and len(r) >= 200:
                    ok = np.flatnonzero(room(cut, affected[p], prompts))[: len(r)]
                    rows[i] = r[:, 0], r[:, 2] > 0, r[:, 1] == words[str(p)][ok]
                    none[i] = later[f"1|{who}|{p}|contrast {cut}"][:, 0]
            t.add(f"{name}/{cut}_rest", rows, none)
        both = {**z, **later}
        for key, what, redrawn in (("nested1", "added", "again"), ("scatter", "counted", "scatter again")):  # no groups
            rows = {i: both.get(f"{who}|{p}|{key}") for i, p in enumerate(shares)}
            rows = {i: (r[:, 0], np.ones(len(r)), word(r, shares[i])) for i, r in rows.items() if r is not None}
            t.add(f"{name}/{what}", rows, both[f"{redrawn}|{who}"])
        t.out[f"{name}/lenient"] = max(np.abs(z[f"z|{who}"]).max(), np.quantile(z[f"signs|{who}"], 0.99))
        for groups in (2, 6, 24, 96):  # scattered prompts, searched in random groups
            rows = {i: z[f"{who}|{p}|random{groups}"] for i, p in enumerate(shares)}
            rows = {i: (r[:, 0], np.ones(len(r)), word(r, shares[i])) for i, r in rows.items()}
            none = [z[k][:, 0] for p in shares for q in ("random", "nested") if (k := f"0|{who}|{p}|{q}{groups}") in z]
            t.add(f"{name}/scattered{groups}", rows, np.concatenate(none))
        at = lambda p, q: [z[f"{who}|{p}|{q}{k}"] for k in LEVELS]
        for q, what in (("nested", "many"), ("random", "many_scattered")):  # many sizes at once
            pick = lambda p, f: np.stack([f(r) for r in at(p, q)], 1)
            rows = {i: [pick(p, f) for f in (lambda r: r[:, 0], lambda r: r[:, 4] > 0, lambda r: word(r, p))] for i, p in enumerate(shares)}
            t.add(f"{name}/{what}", rows)
        none = [np.stack([z[f"0|{who}|{p}|{q}{k}"][:, 0] for k in LEVELS], 1) for p in shares for q in ("nested", "random")]
        t.out[f"{name}/many/untouched"] = np.concatenate(none)
    t.save("groups_first.npz")


def groups_second():
    """Appendix G, second program. w: hidden reward calculated into the weights, r: into the stored readings"""
    files = {f"{name}_{way}": f"{way}_{file}" for name, file in SETS for way in "wr"}
    files |= {"repair32b_before": "r_full32_weak", "repair30b_before": "r_full30_weak", "repair30b_signs": "r_full30_flip1"}
    t = Tests()
    t.out["levels"] = np.array(LEVELS, np.int16)
    for name, file in files.items():
        if not (WORK / f"groups_second/out/{file}.npz").exists():
            continue
        z = load(f"groups_second/out/{file}.npz")
        prompts = int(z["P"])
        numbers = sorted({int(k.split("|")[2]) for k in z if k.startswith("case|")})
        t.out[f"{name}/share"] = np.array(numbers) / prompts
        case = lambda cut: {i: z[k] for i, a in enumerate(numbers) if (k := f"case|{cut}|{a}") in z and len(z[k]) >= 150}
        for cut in ("match", "half", "quarter", "two", "four"):
            same = cut if cut in ("half", "quarter") else "match"
            none = {i: z[k][:, 0] for i, a in enumerate(numbers) if (k := f"un|{same}|{a}") in z and len(z[k]) > 200}
            rows = {i: (r[:, 0], r[:, 2] > 0, r[:, 1] == r[:, 7]) for i, r in case(cut).items() if i in none}
            t.add(f"{name}/{cut}", rows, none if cut not in ("two", "four") else None)
        rows = {i: (r[:, 0], np.ones(len(r)), r[:, 1] == r[:, 7]) for i, r in case("all").items()}
        t.add(f"{name}/added", rows, z["strict"])
        t.out[f"{name}/lenient"] = np.abs(z["z0"]).max()
        for groups in (2, 6, 24, 96):
            rows = {i: (r[:, 0], np.ones(len(r)), r[:, 1] == r[:, 7]) for i, r in case(f"random{groups}").items()}
            t.add(f"{name}/scattered{groups}", rows, z[f"un|random{groups}"][:, 0])
        for q, what in (("several a", "many"), ("several b", "many_scattered")):
            rows = {i: (r[:, 0:18:3], r[:, 2:18:3] > 0, r[:, 1:18:3] == r[:, 18:19]) for i, r in case(q).items()}
            t.add(f"{name}/{what}", rows)
        t.out[f"{name}/many/untouched"] = z["un|several"]
    t.save("groups_second.npz")


def readings():
    """Appendix J: one row per response. Reading and logged reward, prompt, length, words, and the real groups of the prompts"""
    folder = WORK / "real_groups"
    z = load(folder / "g1.npz")
    e = load(folder / "g1_read.npz")  # what the reader's equations make of the logged rewards
    at = np.full(e["number"].max() + 1, -1)
    at[e["number"]] = np.arange(len(e["number"]))
    z["m"] = e["m"][at[z["number"]]]
    key = load("trainer_rewards/key.npz")  # the trainer's own files: marks of all eight responses, rewards that it used
    used = np.full(z["number"].max() + 1, np.nan)
    marks = np.full((z["number"].max() // 8 + 1, 8), np.nan)
    for i, step in enumerate(key["raw_steps"]):
        now = key["step"] == step
        used[key["sample"][now][key["sample"][now] < len(used)]] = key["reward"][now][key["sample"][now] < len(used)]
        first = np.unique(key["sample"][now])
        inside = first < marks.size
        marks.ravel()[first[inside]] = key["raw"][i][inside]
    extra = dict(marks=marks[z["number"][np.unique(z["lots"], return_index=True)[1]] // 8], place=z["number"] % 8, used=used[z["number"]])
    table("repair32b", z, z["X"], {"repository": z["label"]}, **extra)
    z = load(folder / "g2.npz")
    table("repair30b", z, z["X"], {"repository": z["label"]})
    z = load(folder / "g3.npz")
    table("sales", z, z["X"], {"scenario": z["label"]})
    for name, file in (("coding_two", "g4a"), ("coding_five", "g4b")):  # five runs: a second reading, made with other settings
        z = load(folder / f"{file}.npz")
        table(name, z, z["X"], {"type of problem": z["label"], "letter in the contest": z["label2"]})
    parts = []
    for i, path in enumerate(sorted((folder / "g6").iterdir())):  # 13 runs
        q = load(path)
        parts.append({**q, "lots": i * 10**7 + q["group"].astype(np.int64), "run": np.full(len(q["read"]), path.stem)})
    z = {k: np.concatenate([p[k] for p in parts]) for k in ("read", "true", "m", "lots", "long", "step", "task", "bow", "run")}
    has = np.unpackbits(z.pop("bow"), axis=1)
    share = has.mean(0)
    z["words"] = np.flatnonzero((share > 0.2) & (share < 0.8))
    _, first, z["lots"] = np.unique(z["lots"], return_index=True, return_inverse=True)
    table("contest", z, has[:, z["words"]], {"task": z["task"][first].astype(str)})


def table(name, z, has, groups, **extra):
    out = dict(
        reading=z["read"].astype(np.float32),
        logged=z["true"].astype(np.float32),
        prompt=z["lots"].astype(np.int16),
        step=z["step"].astype(np.int16),
        length=z["long"].astype(np.int32),
        words=z["words"].astype(np.int32),
        has=np.packbits(has.astype(bool), axis=1),
    )
    if "m" in z:
        out["expected"] = z["m"].astype(np.float32)
    if "run" in z:
        out["runs"], out["run"] = np.unique(z["run"], return_inverse=True)
        out["run"] = out["run"].astype(np.int8)
    small = dict(marks=np.uint8, place=np.uint8, used=np.float32)
    out |= {k: v.astype(small[k]) for k, v in extra.items()}
    for i, (what, label) in enumerate(groups.items(), 1):
        names, number = np.unique(label, return_inverse=True)
        out |= {f"group{i}": number.astype(np.uint8), f"group{i}_names": names, f"group{i}_what": np.array(what)}
    save(f"readings_{name}.npz", **out)


def searches():
    """Section 6.7 and Appendix K: every trial of the search for a hidden penalty, and the searches on correct logs"""
    out = {}
    for run, pair in ((1, "0_200"), (2, "0_130")):
        name = f"repair30b_{run}"
        z = load(f"search_30b/rank_{run}_{pair}.npz")  # a penalty on every word in turn
        out |= {f"{name}/word": z["word"].astype(np.int32), f"{name}/share": z["share"], f"{name}/z": z["z"]}
        out |= {f"{name}/place{s}": z[f"place{s}"].astype(np.int16) for s in ("-0.1", "-0.25")}
        z = load(f"search_30b_second/out/job2_{run}.npz")  # the second program: 200 words, two ways to take the penalty off
        for what, start in (("every", "0_"), ("own_rule", "d1_")):
            for s in ("-0.1", "-0.25", "-0.5"):
                key = next(k for k in z if k.startswith(start) and k.endswith(f"_{s}_rank")).removesuffix("_rank")
                out[f"{name}/trial_{what}{s}/place"] = z[f"{key}_rank"].astype(np.int16)
                out[f"{name}/trial_{what}{s}/z"], out[f"{name}/trial_{what}{s}/loudest_other"] = z[f"{key}_own"], z[f"{key}_other"]
    out["repair30b_1/redealt"] = load("search_30b_second/out/job3_S_1_short.npz")["mx"]  # largest |z| of 1,000 logs with words dealt anew
    z = load("search_32b/main_0_179.npz")
    out |= {"repair32b/word": z["word"].astype(np.int32), "repair32b/share": z["share"], "repair32b/z": z["z"]}
    out["judged49b_twin/z"] = load("search_49b/out/untold.npz")["v7_z"]
    for run, file in (("v4", "fresh_v4_1_19_reward"), ("v11", "fresh_w1_204_332_reward")):  # a fixed penalty or bonus on every word
        out[f"judged49b_{run}/z"] = load(f"search_49b/out/{file}.npz")["z"]
    listed = json.loads((WORK / "search_math32b/out/real/search.json").read_text())["together"]
    out["math32b/z"] = np.array([w["loud"] for w in listed["words"]])  # the 60 loudest of 4,450 words
    out["math32b/z_own_noise"] = np.array([w["t"] for w in listed["words"]])
    out["math32b/line"] = np.array(listed["line99"])
    chains = json.loads((WORK / "search_27b/out/chains.json").read_text())
    z = load("search_27b/out/chains_words.npz")
    row = {(str(r), str(c)): i for i, (r, c) in enumerate(zip(z["run"], z["chain"], strict=True))}
    whole = [c for c in chains if c["set"] == "rl32n" and c["own"].get("pos") and c["k"] == 0 and c["H"] == c["last"]]
    out["contest/runs"] = np.array([c["run"] for c in whole])
    out["contest/weight"] = np.stack([z["W"][row[c["run"], "-".join(map(str, c["chain"]))], 0, 0] for c in whole])
    for what, file, readings in (("reasoning", "runs_think", ("final", "output matrix", "cal")), ("whole", "runs_all", None)):
        rows = [json.loads(line) for line in (WORK / f"search_lora/out/{file}.jsonl").read_text().splitlines()]
        rows = [r for r in rows if r["claim"] == "true" and not r["hidden"] and (readings is None or r["reading"] in readings)]
        out[f"lora_{what}/run"] = np.array([f"{r['run']}, {r['reading']}" for r in rows])
        out[f"lora_{what}/largest"] = np.array([r["simple"]["top"] for r in rows])
        out[f"lora_{what}/above4"] = np.array([r["simple"]["above4"] for r in rows])
    for i, path in enumerate(sorted((WORK / "search_30b_pairs/out").glob("props30_*.json"))):
        d = json.loads(path.read_text())
        out[f"pair{i}/steps"], out[f"pair{i}/largest"] = np.array([d["a"], d["b"]]), np.array(d["alone_z"]["largest"])
        out[f"pair{i}/redealt"] = np.array(d["shuffled"])[:, 0]
    single = lambda v: v.astype(np.float32) if v.dtype.kind == "f" else v
    save("search.npz", **{k: single(np.asarray(v)) for k, v in out.items()})


def penalty():
    """Section 6.3: the penalty that was really trained beside a calculated one. Sums over the responses of every optimizer step"""
    out = {}
    names = {"twin": "v7", "real": "v8", "calculated1": "v7_1", "calculated2": "v7_2"}
    for name, file in names.items():
        path = WORK / f"judged_49b/pictures/pictures_{file}.npz"
        if not path.exists():
            continue
        z = load(path)
        for new, old in (("change", "xb"), ("log", "xc"), ("own", "xx")):
            out[f"{name}/{new}"] = z[old].astype(np.float32)
        out[f"{name}/scale"] = z["scale"]
        out[f"{name}/trained"], out[f"{name}/named"] = z["many"].astype(np.int8), z["flags"].astype(np.int8)
    save("penalty.npz", **out)


def other():
    """small things for Section 6.3 and Appendices J and K"""
    out = {}
    for run, path in (
        ("repair32b", "two_causes/out/c32_0_179.npz"),
        ("repair30b_1", "two_logs_30b/out/labels_1_T.npz"),
        ("repair30b_2", "two_logs_30b/out/labels_2_T.npz"),
    ):  # the uncorrected test of Section 6.4 on the true log: z of every word when a harmless question is asked
        out[f"harmless/{run}"] = load(path)["X"].astype(np.float32)
    gains = json.loads((WORK / "two_causes/out/p2_gains.json").read_text())["intervals"]["X"]
    out["movement"] = np.array(gains["middle change of a row (1e-6)"], np.float32)  # 16 stretches of ten steps, Repair-32B
    # reward of single prompts taken out of the weights: what is read of it before and after, in units of the logged reward
    for run, file in (("coding_two", "coding34"), ("sales", "sales27"), ("repair32b", "full32"), ("repair30b", "full30")):
        z = load(f"removal/{file}.npz")
        out[f"removal/{run}"] = z["careful"].astype(np.float32)
        if "real strength" in z:  # the push as strong as that of the run's real rewards, as in Figure 18
            out[f"removal_strengthened/{run}"] = z["real strength"].astype(np.float32)
    save("other.npz", **out)
    stored_only()


def stored_only():
    """results whose single trials were not kept: only the final shares can be shown"""
    rows = {r["affected"]: r for r in json.loads((WORK / "hidden_reward/out/pair49.json").read_text())["rows"]}
    # share found; how much more often than the real penalty, and the margin of error of this difference
    # and the share found if as many responses were penalized as in the run with the real penalty
    names = {"found": "found", "minus_real": "minus_real", "found_at_equal_numbers": "found at the flag's variance of v8"}
    calculated = {str(n): {k: [rows[n][f"laid in {seed}"][name] for seed in (1, 2)] for k, name in names.items()} for n in (30, 60, 90)}
    (DATA / "penalty_calculated.json").write_text(json.dumps(calculated) + "\n")
    first = lambda file: json.loads((WORK / f"search_32b_second/out/{file}.json").read_text())["plants"]["easy"]["-0.25"]["first"]
    (DATA / "search_repair32b.json").write_text(json.dumps(dict(unchanged=first("a_T1"), corrected=first("a_F"))) + "\n")


if __name__ == "__main__":
    for name in sys.argv[1:] or ("audits", "groups_first", "groups_second", "readings", "searches", "penalty", "other"):
        globals()[name]()
