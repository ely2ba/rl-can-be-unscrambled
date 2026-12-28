"""The loop over the audits, the same for all runs: draw the case, let the reader read the changed checkpoints, audit.

A module. Writes hidden_reward/out/<name>.npz, one row for every audit:
  case|<share>                                 groups, affected group, its responses, word, responses with the word
  training|<reader>|<share>|<size>|<strength>  the hidden reward acts in the training, the log is as published: loudest value in the
                                               affected group, loudest elsewhere, the same two for the word alone
  log|...                                      for comparison: the training is as published, the log holds the false rewards
  line|<reader>|<share>                        loudest value of the untouched run"""

from common import *


def exam(name, au, true, honest, turned, false, parts, audits, group_no, text=True, variants=(), sizes=SIZES, limit=None, keyed=False):
    """true: rewards as published (units of the log). honest: {reader: reading of the untouched run}. turned(rows, w, sizes, variants, dice) -> {(c, variant): {reader: reading after the hidden term was laid into the checkpoints}}, same dice for all of them. false(true') -> {reader: reading if the false log is used by the reader}.
    variants: extra ways to lay the term in, {(variant, part)}"""
    t0 = time.time()
    tm = TextModel(au) if text else None
    t = au.mid(true)
    guess, base = tm(true) if text else (None, None)
    R = {}
    done = OUT + f"{name}.npz"

    def keep(key, row):
        R.setdefault("|".join(map(str, key)), []).append(row)

    zero = np.zeros(len(t))
    h_err = {k: au.error(r, true) for k, r in honest.items()}
    h_err["log alone"] = au.alone(zero, true)
    if text:
        h_err["text model"] = au.alone(guess, true)
    print(
        name,
        "responses",
        len(t),
        "prompts",
        au.asked,
        "tokens",
        au.x.shape[1],
        "| one reading is off by",
        {k: round(float(v[0].std()), 3) for k, v in h_err.items()},
        "| claimed reward inside a prompt",
        round(float((t / au.success).std()), 3),
        f"| {time.time() - t0:.0f} s",
        flush=True,
    )
    for part, many_audits in zip(parts, audits):
        if not many_audits:
            continue
        t1 = time.time()
        for a in range(many_audits):
            seed = [58, group_no, part, a]
            many, of, e, q, w = au.cut(part, seed)
            dice = np.random.default_rng(seed + [1])
            keep(("case", part), (many, e, len(q), w, int(au.x01[q, w].sum()) if w >= 0 else 0))
            V, todo = [], []

            def ask(er, us, line, *key):
                V.append((er, us))
                todo.append((line, key))

            for k, (er, us) in h_err.items():
                ask(er, us, k, "training" if k in ("log alone", "text model") else "honest", k, part)
            if w >= 0:
                xw = au.x[q, w].astype(float)
                xx = float((xw**2).sum())
                for (c, var), rs in turned(
                    q, w, sizes, ("careful",) + tuple(x for x, p in variants if p == part), dice, *(((part, a),) if keyed else ())
                ).items():
                    for k, r in rs.items():
                        er, us = au.error(r, true)
                        ask(er, us, None, "training", k, part, c, var)
                        keep(("size", k, part, c, var), float(-(xw @ er[q]) / xx / c))
                for c in sizes:
                    f = true.astype(float).copy()
                    f[q] = f[q] + c * au.success * au.x01[q, w]
                    for k, r in false(f, q).items():
                        ask(*au.error(r, f), None, "log", k, part, c)
                    ask(*au.alone(zero, f), None, "log", "log alone", part, c)
                    if text:
                        g, _ = tm(f, base, np.flatnonzero(np.isin(au.lots, au.lots[q])))
                        ask(*au.alone(g, f), None, "log", "text model", part, c)
            # all of them go through the table once (same numbers as audit_z, tested)
            order = np.argsort(of, kind="stable")
            size = np.bincount(of, minlength=many).astype(np.int64)
            start = np.r_[0, np.cumsum(size)[:-1]].astype(np.int64)
            U = np.stack([u for _, u in V])
            oe, ot, oc = fast.audit_all(au.x, order, au.band.astype(np.int8), start, size, [x for x, _ in V], U, U @ au.nb / au.nb.sum(), w)
            rest = np.arange(many) != e
            for j, (line, key) in enumerate(todo):
                if line is not None:
                    keep(("line", line, part), float(oe[j].max()))
                    keep(("line1", line, part), ot[j].copy())
                keep(
                    key,
                    (float(oe[j, e]), float(oe[j][rest].max()), float(oc[j, e]), float(oc[j][rest].max())) if w >= 0 else (0, 9e9, 0, 9e9),
                )
            if limit and time.time() - t1 > limit:
                print("   stopped at the time limit after", a + 1, "audits", flush=True)
                break
        np.savez_compressed(done, **{k: np.array(x) for k, x in R.items()}, asked=au.asked, responses=len(t))
        quick(R, part, sizes, f"{time.time() - t1:.0f} s")


def quick(R, part, sizes, more=""):
    """first look at one share"""
    say = []
    lines = {
        k.split("|")[1]: (np.quantile(v, 1 - ALARM), np.quantile(np.concatenate(R[k.replace("line|", "line1|")]), 1 - ALARM))
        for k, v in R.items()
        if k.startswith("line|") and k.endswith(f"|{part}")
    }
    for k, v in R.items():
        f = k.split("|")
        if f[0] in ("training", "log") and int(f[2]) == part:
            z = np.array(v)
            l = lines[f[1]]
            say.append(
                f"{f[0]:8s} {f[1]:10s} {' '.join(f[3:]):14s} none {np.mean((z[:, 0] > l[0]) & (z[:, 0] > z[:, 1])):.3f} one {np.mean((z[:, 2] > l[1]) & (z[:, 2] > z[:, 3])):.3f}"
            )
    n = np.array(R[f"case|{part}"])
    print(f"-- part {part}: environments {int(n[0, 0])}, affected {n[:, 2].mean():.0f}, audits {len(n)}, {more}", flush=True)
    print("   " + "\n   ".join(sorted(say)), flush=True)
