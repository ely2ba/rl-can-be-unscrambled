"""Sales-27B: reading, logged reward and words of every trained response. A module. Reads sales_27b/sales.npz and "log <run>.npz"."""

import numpy as np


def sales(folder):
    """-> reading, logged reward, words of every response, (run, step, prompt), length, size of a solved task"""
    d, has, long = dict(np.load(folder + "sales.npz")), [], []
    for run in np.unique(d["run"]):
        z, mine = dict(np.load(folder + f"log {run}.npz")), d["run"] == run
        own, edge = z["kind"] <= 1, np.searchsorted(z["episode"], np.arange(z["episode"].max() + 2))  # words that the model wrote
        trained = np.flatnonzero(z["paid"])
        trained = trained[np.isin(trained // 128, d["step"][mine])]  # steps with a single trained prompt are left out
        assert (trained // 128 == d["step"][mine]).all() and (z["problem"][trained] == d["group"][mine]).all()
        for e in trained:
            w = z["word"][edge[e] : edge[e + 1]][own[edge[e] : edge[e + 1]]]
            has.append(np.unique(w)), long.append(len(w))
    where = np.stack([np.unique(d["run"], return_inverse=True)[1], d["step"], d["group"]], 1)
    return d["read"].astype(float), d["true"].astype(float), has, where, np.array(long), 1.0
