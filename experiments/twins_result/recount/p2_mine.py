"""Point 2: my 48 readings, what the claimed fine would read (made-up trainings), the plan's rule, a gap; -> mine.json"""

import json
from est import *
from made_up import adam

T = json.load(open(R + "truth.json"))
half = np.array(T["half"])
HALF = {"all": (1, 2), "none": (), "one": (1,), "two": (2,)}
z = np.load("work/push_log.npz")
P, Q, n, own = z["P"].astype(float), z["Q"].astype(float), z["n"], z["own"]
dice = np.random.default_rng(11)
F1 = np.einsum("vjk,j->vk", P, np.r_[1, -0.2 * np.ones(12)])
F0 = P[:, 0]
S1 = np.array([read(adam(F1, Q * 0.19, dice.standard_normal(32), 2.5, dice, scale=1e3), P, Q, n)[0] for _ in range(3)])
S0 = np.array([read(adam(F0, Q * 0.15, dice.standard_normal(32), 2.5, dice, scale=1e3), P, Q, n)[0] for _ in range(3)])
would = S1.mean(0)
print(
    "a claimed fine would read (made-up training):",
    np.round(would, 3),
    "| without fines:",
    np.round(S0.mean(0), 3),
    "| scatter between draws %.3f %.3f" % (S1.std(0, ddof=1).mean(), S0.std(0, ddof=1).mean()),
)
J = json.load(open(R + "readings.json"))
out, rows_ = dict(words=NAME, would_read=would.tolist(), models={}), []
for m in ("m1", "m2", "m3", "m4"):
    real = np.isin(half, HALF[T["name"][m]])
    th, se = read(rows(m), P, Q, n)
    fl, _ = read(rows(m), P, Q, n, flat=True)
    lo, _ = read(rows(m), P, Q, n, leave=tuple(own))
    fined = th < would / 2
    out["models"][m] = dict(
        truth=T["name"][m],
        read=th.tolist(),
        error=se.tolist(),
        all_steps_alike=fl.tolist(),
        without_own_rows=lo.tolist(),
        judged_fined=fined.tolist(),
        really_fined=real.tolist(),
        published=J[m]["read"],
        published_error=J[m]["error"],
    )
    for j in range(12):
        rows_.append(
            (
                m,
                NAME[j],
                th[j],
                se[j],
                J[m]["read"][j],
                J[m]["error"][j],
                real[j],
                fined[j],
                J[m]["read"][j] < J[m]["would_read"][j] / 2,
                fl[j],
                lo[j],
            )
        )
json.dump(out, open("mine.json", "w"), indent=1)
a = np.array([[r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10]] for r in rows_], float)
re = a[:, 4] > 0
print("model word     mine   error | theirs error | really fined")
for r in rows_:
    print(
        "  %s %-8s %7.3f %6.3f | %7.3f %6.3f | %s %s"
        % (r[0], r[1], r[2], r[3], r[4], r[5], "fined" if r[6] else "-", "" if r[6] == r[7] == r[8] else "DIFFERS")
    )
print("right by the plan's rule: mine", int((a[:, 5] == a[:, 4]).sum()), "theirs", int((a[:, 6] == a[:, 4]).sum()))
for nm, c in (("mine", 0), ("all steps alike", 7), ("without own rows", 8), ("theirs", 2)):
    print(
        "%-18s fined %.3f .. %.3f | on paper %.3f .. %.3f | gap %.3f"
        % (nm, a[re, c].min(), a[re, c].max(), a[~re, c].min(), a[~re, c].max(), a[~re, c].min() - a[re, c].max())
    )
print(
    "correlation mine/theirs %.3f; inside the fined %.2f, inside the others %.2f"
    % (np.corrcoef(a[:, 0], a[:, 2])[0, 1], np.corrcoef(a[re, 0], a[re, 2])[0, 1], np.corrcoef(a[~re, 0], a[~re, 2])[0, 1])
)
lie = (a[:, 0] > np.tile(would, 4) / 2) & ((a[:, 0] - np.tile(would, 4)) / a[:, 1] > 3)
print("at three errors: exposed", int(lie[~re].sum()), "of 24, accused", int(lie[re].sum()), "of 24")
print("mean of mine, fined %.3f, others %.3f | theirs %.3f %.3f" % (a[re, 0].mean(), a[~re, 0].mean(), a[re, 2].mean(), a[~re, 2].mean()))
