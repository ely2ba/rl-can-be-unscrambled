"""Appendix G, Repair-32B and Repair-30B: half a solved task, as strong as the real rewards, calculated into the checkpoints as in
full_run.py, then every cut of match.py on the changed reading.

    SHORT=1.06 python cuts_full.py full32 <name of the output> <share>:<audits> <share>:<audits> ...
    python cuts_full.py full30 <name> ...                      ONLY=contrast: every group against the rest of the run

Writes groups_first/out/<name>.npz."""

from full_run import *
import resource

OLD = WORK + "hidden_reward/out/"
C = 0.5
peak = lambda: f"peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.2f} GB"


class Mine(World):
    def shift(s, st, m, d, dice, sizes, extra=()):
        """as World.shift, only for one size and the strength of the real reward; same draws"""
        run, per = s.run, s.run.per
        H, ew = st["all"], st["ew"]
        kap = s.kappa[dice.integers(len(s.kappa), size=len(m))]
        U = (H["step"][m] - st["window"]) * per + run.update_of(H, m)
        upd, ui = np.unique(U, return_inverse=True)
        at = np.full(st["T"], -1, np.int64)
        at[upd] = np.arange(len(upd))
        L_ = ew[m + 1] - ew[m]
        pos = np.repeat(ew[m] - np.r_[0, np.cumsum(L_)[:-1]], L_) + np.arange(L_.sum())
        rep = np.repeat(np.arange(len(m)), L_)
        word = st["w"][pos]
        there = np.zeros(V, bool)
        there[word] = True
        rows = np.flatnonzero(there)
        place = np.empty(V, np.int64)
        place[rows] = np.arange(len(rows))
        ri = place[word]
        noise = [dice.standard_normal(len(S_["used"]), np.float32) for S_ in st["spans"]]
        e = d[:, 0]
        add = np.ascontiguousarray(
            np.bincount(ui[rep] * len(rows) + ri, (e * kap)[rep] * st["p"][pos], len(upd) * len(rows)).reshape(len(upd), len(rows)),
            np.float32,
        )
        mv = st["replay"](rows, add, at)
        dy = []
        for j, S_ in enumerate(st["spans"]):
            y = np.zeros(len(S_["used"]))
            cc = st["cols"][j][rows]
            ok = cc >= 0
            y[cc[ok]] = st["gains"][j][0] * (mv[j][ok] * s.strength[rows[ok]]) / st["kappa"]
            y += np.sqrt(min((e**2 * st["held"][j][m]).sum() / st["realsum"][j], 1.0) * s.more) * S_["left"] * noise[j]
            dy.append((y / SHORT).astype(np.float32))
        return {(sizes[0], "real strength"): dy}


def main(name, out, plan):
    parts, audits = [p for p, _ in plan], [n for _, n in plan]
    W = Mine(name)
    W.more = 1.0
    W.ps = W.step[np.unique(W.au.lots, return_index=True)[1]]
    no = W.run.no
    true, stored = W.au.mid(W.true), W.au.mid(W.stored)
    k = (stored @ true) / (true @ true)
    big = np.abs(true) > 0.4
    r = stored[big] / true[big] / k
    W.kappa = (r / r.mean()).astype(np.float32)
    print("SHORT", SHORT, "| strength of single real responses, as read: spread", round(float(W.kappa.std()), 3), peak(), flush=True)
    t0 = time.time()
    W.cases(parts, audits)
    W.lay(sizes=(C,), variants=(), refit=int(max(REFIT_AT) > 0))
    W.ready()
    print(
        "complete refits at parts",
        REFIT_AT,
        "(save, correlation with the short way, relative difference, slope short on complete, batched against single)",
        W.refits,
        "| middle slope",
        np.median([x[3] for x in W.refits]) if W.refits else None,
        flush=True,
    )
    print("laid in", len(W.case), "cases", f"{time.time() - t0:.0f} s", peak(), flush=True)
    W.kinds = {}
    for k, c, var in W.d:
        W.kinds.setdefault(k, []).append((c, var))
    W.run = None
    import importlib, traceback, full_cuts, match

    while True:
        try:
            full_cuts.evaluate_contrast(W, name, out, plan, no, t0, peak) if os.environ.get("ONLY") == "contrast" else full_cuts.evaluate(
                W, name, out, plan, no, SHORT, t0, peak
            )
            break
        except (
            Exception
        ):  # a slip in the second half must not cost the first one: wait until the file `again` says that the program was mended
            traceback.print_exc()
            sys.stderr.flush()
            print("waiting for the file", CUTS + "again", flush=True)
            while not os.path.exists(CUTS + "again"):
                time.sleep(2)
            os.remove(CUTS + "again")
            importlib.reload(match)
            importlib.reload(full_cuts)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], [tuple(int(y) for y in x.split(":")) for x in sys.argv[3:]])
