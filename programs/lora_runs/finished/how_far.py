"""How far did the output matrix move at all? 16 blocks of 64 rows, start against final model. No parts, no words are looked at.

python how_far.py        writes  output_matrix_moved into WORK/finished/set/index.json"""

from library import *

X = json.load(open(S + "index.json"))
O = W + "moved.json"
J = json.load(open(O)) if os.path.exists(O) else {}
for c, e in X["models"].items():
    k = e["final_model"]["repository"]
    if k not in J:
        a, b = e["start_model"], e["final_model"]
        N = min(a["shape"][0], b["shape"][0])
        d = a["shape"][1]
        R = []
        P_ = []
        Q = []
        for i in np.linspace(0, N - 2200, 16).astype(int):
            x, y = [
                values(
                    get(
                        url(q["repository"], q["file"], q["revision"]),
                        q["first_byte"] + int(i) * d * WD[q["dtype"]],
                        q["first_byte"] + int(i + 64) * d * WD[q["dtype"]],
                    ),
                    q["dtype"],
                ).reshape(64, d)
                for q in (a, b)
            ]
            D = y - x
            R += (~(D != 0).any(1)).tolist()
            P_ += (D != 0).mean(1).tolist()
            Q += (np.sqrt((D.astype(np.float64) ** 2).sum(1)) / np.sqrt((x.astype(np.float64) ** 2).sum(1) + 1e-30)).tolist()
        J[k] = dict(
            rows_looked_at=len(R),
            rows_without_any_change=int(sum(R)),
            middle_share_of_numbers_changed=round(float(np.median(P_)), 4),
            middle_relative_change=float(f"{np.median(Q):.2g}"),
        )
        json.dump(J, open(O, "w"), indent=1)
        time.sleep(0.3)
    e["output_matrix_moved"] = J[k]
    print(c, J[k], flush=True)
json.dump(X, open(S + "index.json", "w"), ensure_ascii=False, indent=1)
