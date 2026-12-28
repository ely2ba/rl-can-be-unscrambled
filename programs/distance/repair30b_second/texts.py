"""Repair-30B, second program: one step of the raw log -> the model's own turns of every response. A module.

Own text is what stands between '<|im_start|>assistant\\n' and '<|im_end|>' (the response starts inside such a turn), checked against the
training mask of responses that have one. Lean: 32-bit numbers, one column at a time."""

import sys, io
from net import *
import pyarrow as pa, pyarrow.parquet as pq

IMS, IME, ASS, NL = 151644, 151645, 77091, 198
rng_ = np.random.default_rng(77)
R = [None] + [
    rng_.integers(1, 2**63, n, dtype=np.uint64) * np.uint64(2) + np.uint64(1) for n in range(1, 6)
]  # multipliers of the n-gram hash


def load(run, k):
    f = pq.ParquetFile(io.BytesIO(get(f"{HF}{LOG[run]}/resolve/{PINS[LOG[run]]}/data/step_{k:05d}.parquet")))

    def arr(c, ty):
        x = f.read([c])[c].combine_chunks()
        return x.offsets.to_numpy().astype(np.int64), x.values.to_numpy(zero_copy_only=False).astype(ty)

    T = f.read(["group_uid", "step", "score"])
    assert set(T["step"].to_pylist()) == {k}
    g = T["group_uid"].to_pylist()
    ids = {}
    grp = np.array([ids.setdefault(x, len(ids)) for x in g])
    sc = np.array(T["score"].to_pylist(), np.float32)
    del T
    o, t = arr("response_token_ids", np.int32)
    m = arr("response_loss_mask", np.int8)[1]
    lp = arr("rollout_log_probs", np.float32)[1]
    po, pt = arr("prompt_token_ids", np.int32)
    S = np.bincount(grp, sc)[grp].astype(int)
    n8 = np.bincount(grp)[grp]
    del f
    pa.default_memory_pool().release_unused()
    return dict(
        o=o,
        t=t,
        m=m == 1,
        lp=lp,
        po=po,
        pt=pt,
        grp=grp,
        score=sc,
        S=S,
        n8=n8,
        who=np.repeat(np.arange(len(o) - 1, dtype=np.int32), np.diff(o)),
    )


def turns(L):
    """bool for every response token: does it stand in an assistant turn (the closing <|im_end|> included)?"""
    t, o = L["t"], L["o"]
    n = len(t)
    a = np.flatnonzero(t == IMS)
    a = a[a + 3 < n]
    a = a[(t[a + 1] == ASS) & (t[a + 2] == NL)] + 3
    a = a[L["who"][a] == L["who"][a - 3]]
    e = np.flatnonzero(t == IME) + 1
    ev = np.zeros(n + 1, np.int8)
    ev[e] = -1
    ev[a] = 1
    ev[o[:-1][np.diff(o) > 0]] = 1
    i = np.flatnonzero(ev[:n])
    return np.repeat(ev[i], np.diff(np.r_[i, n])) == 1


def grams(t, who, own, n):
    """(answer, hash) of all n-grams that lie in one own turn; t, who: own words only"""
    N = len(t)
    ok = own[: N - n + 1].copy()
    h = np.zeros(N - n + 1, np.uint64)
    u = t.astype(np.uint64)
    for j in range(n):
        h += u[j : N - n + 1 + j] * R[n][j]
        ok &= own[j : N - n + 1 + j] & (who[j : N - n + 1 + j] == who[: N - n + 1])
    for j in range(n - 1):
        ok &= t[j : N - n + 1 + j] != IME  # not across a closing mark
    i = np.flatnonzero(ok)
    return who[i], h[i], i
