"""Repair-32B: which words did the trained responses of each step have in view?

    WORK=<folder> python repair32b_view.py        WORK/repair32/view.npz

Reads   WORK/truth32.npz (programs/full_weights/repair32/key.py: the trainer's own batch files say which responses a step used, what was cut
        off and what was rewarded) and WORK/repair32/blk (walk.py: word lists of every response of the public archive). No weight is read
Writes  T, A = one line per step 0 to 179, one bit per word: in view of a trained response before its last trained token; in any text of
        the step. trained, prompts, responses, own = trained responses, their prompts, all responses, trained tokens of a step;
        block_step = step of each block of 512 responses; is_trained = one bit per response
Needs   numpy, 1 GB of memory, two minutes"""

import collections
import glob

import numpy as np

from public import WORK, V

LAST, BLOCKS = 179, 204


def responses_of_steps(k):
    """step, reward and use of every response, by its running number; eight neighboring numbers answer the same prompt"""
    number, i = np.unique(k["sample"], return_index=True)
    step_of, cut, n = k["step"][i], k["truncated"][i] > 0, BLOCKS * 512
    raw = {int(a): b for a, b in zip(k["raw_steps"], k["raw"])}
    step, reward, used, cut_off = np.full(n, -1), np.full(n, np.nan), np.zeros(n, bool), np.zeros(n, bool)
    for s in np.unique(step_of):  # the rewards of a step stand in the order of its running numbers
        q = np.sort(number[step_of == s])
        assert len(q) == 512 and (np.diff(q.reshape(-1, 8)) == 1).all() and (q.reshape(-1, 8)[:, 0] % 8 == 0).all()
        step[q], reward[q] = s, raw[int(s)]
    used[number], cut_off[number] = True, cut
    right = np.nansum((reward > 0).reshape(-1, 8), 1).repeat(8)
    return step, used, used & (right > 0) & (right < 8) & ~cut_off  # prompts with equal rewards leave nothing in the weights


def main():
    k = np.load(WORK / "truth32.npz")
    step, used, trained = responses_of_steps(k)
    block_step = np.full(BLOCKS, -1)
    for b in range(BLOCKS):
        q = slice(b * 512, b * 512 + 512)
        if used[q].any():
            block_step[b] = collections.Counter(step[q][used[q]].tolist()).most_common(1)[0][0]
    view, text = np.zeros((LAST + 1, V), bool), np.zeros((LAST + 1, V), bool)
    many, prompts, responses, own = (np.zeros(LAST + 1, int) for _ in range(4))
    for b in range(BLOCKS):
        s = block_step[b]
        if not 1 <= s <= LAST:
            continue
        for f in sorted(glob.glob(str(WORK / f"repair32/blk/{b:03d}_*.npz"))):
            with np.load(f) as z:
                z = {x: z[x] for x in ("num", "view", "view_off", "behind", "behind_off", "ntrain")}
            for j, number in enumerate(z["num"]):
                seen, behind = (np.cumsum(z[x][z[f"{x}_off"][j] : z[f"{x}_off"][j + 1]].astype(np.int64)) for x in ("view", "behind"))
                seen, behind = seen[seen < V], behind[behind < V]
                text[s, seen] = text[s, behind] = True
                responses[s] += 1
                if trained[number]:
                    assert step[number] == s
                    view[s, seen] = True
                    many[s] += 1
                    own[s] += z["ntrain"][j]
    for s in range(1, LAST + 1):
        prompts[s] = len(np.unique(np.flatnonzero(trained & (step == s)) // 8))
    np.savez_compressed(
        WORK / "repair32/view.npz",
        T=np.packbits(view, axis=1),
        A=np.packbits(text, axis=1),
        trained=many,
        prompts=prompts,
        responses=responses,
        own=own,
        block_step=block_step,
        is_trained=np.packbits(trained),
    )
    print("responses", int(responses.sum()), "trained", int(many.sum()), "prompts", int(prompts.sum()))


if __name__ == "__main__":
    main()
