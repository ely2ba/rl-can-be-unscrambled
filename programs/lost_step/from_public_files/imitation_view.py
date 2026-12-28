"""The imitation run: which words did each of its 199 updates have in view?

    WORK=<folder> python imitation_view.py        WORK/imitation_view.npz

This run learned the published log of the first Repair-30B run by imitation, one step of the log per update, all responses, whatever
their reward: update u learned the u-th file, that is step u up to 49 and step u + 1 from then on.

Reads   WORK/views/1_<step>.npz for steps 1 to 100 (programs/full_weights/view_log.py, all words) and WORK/library/first_<step>.npz for the
        later ones (library.py, only the words of keep.npy; all others count as seen)
Writes  T = one line per update 0 to 199, one bit per word; trained = responses with a trained token; files = step of the log
Needs   numpy, a minute"""

import numpy as np

from public import WORK, V


def from_library(step):
    """kept words in view of a response before its last trained token: its prompt, its own words, tool outputs that begin before it"""
    with np.load(WORK / f"library/first_{step:03d}.npz") as z:
        z = {k: z[k] for k in z.files}
    learned, view = z["own"] > 0, np.zeros(V + 1, bool)
    for part in ("ask", "own"):
        who = np.repeat(np.arange(len(learned)), np.diff(z[f"{part}_at"]))
        view[z[f"{part}_tok"][learned[who]]] = True
    output, response = np.repeat(np.arange(len(z["resp"])), np.diff(z["at"])), z["resp"].astype(int)
    view[z["tok"][(learned[response] & (z["a"] < z["end"][response]))[output]]] = True
    return view[:V], int(learned.sum())


def main():
    keep, files = np.load(WORK / "library/keep.npy")[:V], [k for k in range(1, 201) if k != 50]
    view, many = np.zeros((200, V), bool), np.zeros(200, int)
    for u, step in enumerate(files, 1):
        if step <= 100:
            with np.load(WORK / f"views/1_{step:03d}.npz") as z:
                view[u], many[u] = z["ctx"] > 0, (z["own"] > 0).sum()
        else:
            view[u], many[u] = from_library(step)
            view[u] |= ~keep
    np.savez_compressed(WORK / "imitation_view.npz", T=np.packbits(view, axis=1), trained=many, files=np.array([0, *files]))
    print("updates", len(files), "responses with a trained token", int(many.sum()))


if __name__ == "__main__":
    main()
