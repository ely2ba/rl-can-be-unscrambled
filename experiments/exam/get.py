"""Fetches what the tests need and keeps only that: one small table per step of the log, and of every checkpoint the rows of the adapter's B of the output matrix for the tokens that occur in the log.
    python get.py <run>            run: exam, substitute or practice (runs.py)
Can be stopped and started again: what is there is not fetched twice. The raw files stay in memory and never reach the disk. Stops if the folder grows beyond 600 MB.
Exit codes: 0 done; 3 this run cannot be used; 75 network or disk, the same command may be started again."""
import gzip
import json
import sys
import zlib

from base import guess, keep, say, write
import hub
import numpy as np
from pathlib import Path
from runs import B_NAME, RUNS, TOKENS, WORK
from texts import FORMS, NotAsExpected, pack, table, tokenizer

LIMIT, DOSE = 600., "guess"                                                # megabytes; what stands in for 1 - p (chosen in the rehearsal, see report.md)
SAME = "dose of a token: (1 - its chance, guessed from the texts of the step) squared | trained: all responses | "
USED = {"harmony": "token ids: public tokenizer on the text | loss mask: every message that the model wrote | " + SAME + "advantage: reward minus the question's mean | question: group_idx | "
                   "real groups: data_source, beside it env_id | step: number of the file",
        "fields": "token ids: public tokenizer on reasoning and response | loss mask: all of it | " + SAME + "advantage: field adv | question: eight rows one after the other | "
                  "real groups: constraint, beside it qid | step: field step"}              # the fallbacks of rules.md, 3, as the two forms of logs use them


class FullDisk(Exception):
    pass


def room(folder):
    used = hub.size_of(folder)
    if used > LIMIT - 60:
        raise FullDisk(f"the folder holds {used:.0f} MB; more than {LIMIT:.0f} are not allowed")
    return used


def parse(raw, file):
    """rows of the file and number of lines that are no JSON"""
    rows, bad = [], 0
    for x in (gzip.decompress(raw) if file.endswith(".gz") else raw).split(b"\n"):
        if x.strip():
            try:
                rows.append(json.loads(x))
            except ValueError:
                bad += 1
    return rows, bad


def one_step(run, rows, tok, k, folder, dose, bad=0):
    """table of one step on the disk"""
    ids, own, info, check = FORMS[run["form"]](rows, tok, k)
    before = guess.shortened
    t = table(ids, own, info, run["ordinary"], dose)
    check.update(dropped=check.get("dropped", 0) + bad, shortened=guess.shortened - before)
    write(folder / f"s_{k:03d}.npz", **pack(t), check=np.array(json.dumps(check)), tokens_all=sum(map(len, ids)))
    return t


def lost(run, folder, k, why):
    """a step that is not to be had counts as missing; more than a tenth of them end the use of the run"""
    say("step", k, "counts as missing:", why)
    (folder / f"s_{k:03d}.none").write_text(str(why))
    if len(list(folder.glob("s_*.none"))) > run["last"] // 10:
        raise NotAsExpected("more than a tenth of the steps cannot be used; the last one: " + str(why))


def logs(run, folder, dose, stop=None):
    tok = t = None
    for key, (repo, rev, file) in run["log"].items():
        whole = key == 0                                                   # one file with all steps
        todo = range(1, run["last"] + 1) if whole else [key]
        todo = [k for k in todo if (stop is None or k <= stop) and not any((folder / f"s_{k:03d}{e}").exists() for e in (".npz", ".none"))]
        if not todo:
            continue
        if tok is None:
            if not (folder / "tokenizer.json").exists():
                (folder / "tokenizer.part").write_bytes(hub.get(*TOKENS))
                (folder / "tokenizer.part").rename(folder / "tokenizer.json")
            tok = tokenizer(folder / "tokenizer.json")
        try:
            rows, bad = parse(hub.get(repo, rev, file), file)
        except hub.Gone as e:
            if whole or e.code != 404:
                raise
            lost(run, folder, key, "no such file")
            continue
        except (gzip.BadGzipFile, EOFError, zlib.error) as e:
            lost(run, folder, key, f"the file cannot be unpacked ({type(e).__name__})")
            continue
        by = {k: [] for k in todo}
        for r in rows:
            by.get(int(r["step"]) if whole else key, []).append(r)
        del rows
        for k in todo:
            try:
                t = one_step(run, by.pop(k), tok, k, folder, dose, bad)
            except NotAsExpected as e:
                lost(run, folder, k, e)
        if t and (whole or key % 10 == 0):
            say("log to step", max(todo), "| responses", len(t["L"]), "tokens a response", int(t["L"].mean()), "| on the disk %.0f MB" % room(folder))
    (folder / "tokenizer.json").unlink(missing_ok=True)                    # 28 MB that nobody needs any more


def saves(run, folder, stop=None):
    used = np.zeros(run["vocabulary"], bool)
    for f in sorted(folder.glob("s_*.npz")):
        used[np.load(f)["w"]] = True
    used = np.flatnonzero(used)
    if (folder / "tokens.npy").exists() and not np.array_equal(np.load(folder / "tokens.npy"), used):
        for f in folder.glob("B_*.npy"):
            f.unlink()
    np.save(folder / "tokens.npy", used)
    for s, (repo, rev, file) in run["saves"].items():
        if (folder / f"B_{s}.npy").exists() or (stop and s > stop):
            continue
        try:
            head = hub.header(repo, rev, file)
            if B_NAME not in head[0]:
                raise NotAsExpected("the adapter holds no matrix B for the output matrix")
            b = hub.matrix(repo, rev, file, B_NAME, head)
        except hub.Gone as e:
            if e.code != 404 or s == max(run["saves"]):
                raise
            say("checkpoint", s, "is not there; the tests do without it")
            continue
        if b.shape != (run["vocabulary"], 32):
            raise NotAsExpected(f"the adapter's output matrix has the shape {b.shape}")
        np.save(folder / f"B_{s}.part.npy", b[used])
        (folder / f"B_{s}.part.npy").rename(folder / f"B_{s}.npy")
        keep(folder / f"names_{s}.json", dict(input_embedding=[n for n in head[0] if "embed_tokens" in n and "unembed" not in n], matrices=len(head[0])))
        say("checkpoint", s, "| rows kept", len(used), "| on the disk %.0f MB" % room(folder))


def facts(run, folder):
    """what the log is like, beside what the card says; no reward is compared with a weight here"""
    out, steps = dict(steps=0, missing=[], surprise=[]), []
    for k in range(1, run["last"] + 1):
        f = folder / f"s_{k:03d}.npz"
        if not f.exists():
            out["missing"].append(k)
            continue
        z = np.load(f)
        r, n, other = z["reward"], np.unique(z["group"], return_counts=True)[1], json.loads(str(z["check"]))
        steps.append((k, len(r), len(n), int((n == run["each"]).sum()), float(np.mean(r > 0)), float(r.min()), float(r.max()), float(z["L"].mean()), *(other.get(x, 0) for x in ("wrong_step", "dropped", "shortened", "twice")),
                      int("adv" not in z.files)))
        out["surprise"].append(float(z["surprise"]))
    s = np.array(steps)
    out.update(steps=len(s), responses=int(s[:, 1].sum()), questions_with_all_responses=float(s[:, 3].sum() / s[:, 2].sum()))
    out.update(rows_with_another_step=int(s[:, 8].sum()), rows_dropped=int(s[:, 9].sum()), least=float(s[:, 5].min()), most=float(s[:, 6].max()))
    odd = {"contexts of 1 to 4 tokens only": 10, "numbers of questions repeat, told apart by environment and problem": 11, **({"no field adv, reward minus the question's mean": 12} if run["form"] == "fields" else {})}
    out["fallbacks"] = USED[run["form"]] + "".join(f" | {what}: {int(s[:, i].sum())} steps" for what, i in odd.items())
    names = ("step", "responses", "questions", "complete", "above_zero", "least", "most", "length", "other_step", "dropped", "shortened", "twice", "no_adv")
    keep(folder / "facts.json", dict(**out, table=[dict(zip(names, x)) for x in steps]))
    say("steps", out["steps"], "missing", out["missing"][:10], "| responses", out["responses"], "| rows dropped", out["rows_dropped"], "| complete questions %.3f" % out["questions_with_all_responses"],
        "| rewards from %.2f to %.2f" % (out["least"], out["most"]))
    say("fallbacks used:", out["fallbacks"])
    return out


def fetch(name, dose=DOSE, stop=None, folder=None):
    run, folder = RUNS[name], Path(folder or WORK) / name
    folder.mkdir(parents=True, exist_ok=True)
    hub.note[0] = folder / "requests.log"
    logs(run, folder, dose, stop)
    saves(run, folder, stop)
    return facts(run, folder)


if __name__ == "__main__":
    try:
        fetch(sys.argv[1], *(sys.argv[2:3] or [DOSE]))
    except (NotAsExpected, hub.Gone) as e:
        say("NOT USABLE:", e)
        raise SystemExit(3)
    except (OSError, FullDisk) as e:
        say("stopped:", e)
        raise SystemExit(75)
