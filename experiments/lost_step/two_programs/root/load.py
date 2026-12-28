"""Reader for the case folders (numpy only).      from load import *;   c = Case("case_05");   lib = Library();   TOKEN[1234]
Everything can also be read by hand with np.load; how_to_read.txt explains every field."""
import gzip
import json
import os

import numpy as np

ROOT, V, D = os.path.dirname(os.path.abspath(__file__)), 151936, 2048
FEW = 12                                                        # for tokens that more than FEW responses of a step had in view (or wrote) only the numbers are kept, not the names of the responses
with gzip.open(f"{ROOT}/tokens.json.gz", "rt", encoding="utf-8") as z:
    TOKEN = json.load(z)


def number(bits):
    """16-bit pattern (bf16) -> float32"""
    return (bits.astype(np.uint32) << 16).view(np.float32)


def full(tokens, values, kind=np.int32):
    out = np.zeros(V, kind)
    out[tokens] = values
    return out


class Log:
    """One logged step: 512 responses. prompt, score, trained, places, last, length: one entry per response.
    view_all, view_trained (per token): how many responses / trained responses had the token in view before their last trained place.   own_all, own_trained: how many wrote it themselves.
    own_net, own_gross: push of the trained responses on the row of the token in the output matrix (sum over responses of advantage x sum of 1 - p over the places x 1000 / own length; gross: with the size of the advantage).
    view_pairs (token, response) and own_pairs (token, response, count, sum of 1 - p): for tokens with at most FEW responses."""
    def __init__(self, file):
        with np.load(file) as z:
            for k in ("prompt", "score", "trained", "places", "last", "length"):
                setattr(self, k, z[k])
            v, o = z["view_tok"], z["own_tok"]
            self.view_all, self.view_trained, self.own_all, self.own_trained = full(v, z["view_all"]), full(v, z["view_trained"]), full(o, z["own_all"]), full(o, z["own_trained"])
            self.own_net, self.own_gross = full(o, z["own_net"], np.float32), full(o, z["own_gross"], np.float32)
            few = lambda tok, n: np.repeat(tok[n <= FEW], n[n <= FEW])
            self.view_pairs = np.stack([few(v, z["view_all"]), z["view_who"]], 1).astype(int)
            self.own_pairs = np.stack([few(o, z["own_all"]), z["own_who"], z["own_count"]], 1).astype(int)
            self.own_push = z["own_push"].astype(np.float32)


class Case:
    """info (case.json), log[step], movement of all rows between neighbouring checkpoints, values of the delivered rows"""
    def __init__(self, name):
        d = f"{ROOT}/{name}"
        self.info = json.load(open(f"{d}/case.json"))
        self.log = {s: Log(f"{d}/log_{s:03d}.npz") for s in self.info["logs"]}
        with np.load(f"{d}/embedding_moves.npz") as z:
            at = {int(k): i for i, k in enumerate(z["checkpoint"])}
            self.changed, self.toward_zero, self.size = ({k: z[n][i] for k, i in at.items()} for n in ("changed", "toward_zero", "size"))
        with np.load(f"{d}/output_moves.npz") as z:
            at = {int(k): i for i, k in enumerate(z["checkpoint"])}
            self.out_along, self.out_size, self.out_changed = ({k: z[n][i] for k, i in at.items()} for n in ("along", "size", "changed"))
        with np.load(f"{d}/values.npz") as z:
            self.rows, k = z["rows"], z["checkpoints"].tolist()
            self.bits = {k[0]: z["first"], **{q: z["first"] ^ z[f"xor_{q}"] for q in k[1:]}}

    def values(self, checkpoint):
        """float32 [len(rows), 2048]: the delivered rows of the input embedding at a checkpoint"""
        return number(self.bits[checkpoint])


class Library:
    """Texts that responses of other steps show. tokens(i): the rare tokens of text i; name(i): repository, kind, call, path or command, range of lines, length"""
    def __init__(self):
        with np.load(f"{ROOT}/library.npz") as z:
            self.at, self.tok, self.length, self.repository, self.kind = (z[k] for k in ("at", "tok", "size", "repository", "kind"))
        with gzip.open(f"{ROOT}/library_names.json.gz", "rt") as z:
            n = json.load(z)
        self.repositories, self.kinds, self.texts = n["repositories"], n["kinds"], n["texts"]

    def __len__(self):
        return len(self.texts)

    def tokens(self, i):
        return self.tok[self.at[i]:self.at[i + 1]]

    def name(self, i):
        r = int(self.repository[i])
        return (self.repositories[r] if r >= 0 else None, self.kinds[self.kind[i]], *self.texts[i], int(self.length[i]))

    def holds(self, tokens):
        """for every text: how many of the given tokens it holds"""
        q = np.zeros(V, bool)
        q[np.asarray(tokens, int)] = True
        return np.add.reduceat(np.r_[q[self.tok].astype(int), 0], self.at[:-1]) * (np.diff(self.at) > 0)
