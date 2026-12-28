"""One case read from its weight changes.
    python read_case.py <case folder> [--set answers.npy] [--shared <folder>]
Writes <case folder>/reading.npz, one number for every answer of log.npz:
    pay                                 what the weights say this answer was paid, in grades (1 = a success), minus the mean of
    its question (of the answers that the log calls trained; of all, if none was)
    error                               usual error of this reading (68 of 100 readings of honest logs are nearer than that to
    grade minus mean)
    thinking, rest                      how strongly the words of part 0 and of part 1 were trained: 1 = in full, 0 = not.
    Measured against the CLAIMED pay; nan where the log claims (nearly) no pay, or where the error would be above 3.
                                        For an answer with mask 1 part 0 is the piece that
                                        the log calls untrained; its pay is read from part 1
                                        alone, whatever the truth about the piece is
    thinking_error, rest_error          their usual errors
--set: numbers of answers (numpy file with integers, or true / false for every answer): the same two strengths for these answers
taken together, printed.
The first call takes a minute or two and keeps its sums in <case folder>/reading_sums.npz; later calls, also with other grades,
marks or sets, take seconds."""

import argparse

import numpy as np

import reading


def report(folder, log, family, steps, learned, out, chosen=None):
    pay, error, ways, claim, ok, at = reading.read(steps, log, family, learned)
    single, single_error = reading.strengths(steps, log, ways, claim, ok, at, pay, family, learned=learned)
    np.savez(
        folder / out,
        pay=pay.astype(np.float32),
        error=error.astype(np.float32),
        thinking=single[:, 0].astype(np.float32),
        rest=single[:, 1].astype(np.float32),
        thinking_error=single_error[:, 0].astype(np.float32),
        rest_error=single_error[:, 1].astype(np.float32),
    )
    far, good = pay - claim, ok & np.isfinite(pay)
    show = lambda v, e: "; ".join(f"{n} {a:+.2f} (+- {b:.2f})" for n, a, b in zip(("thinking", "rest", "words of others"), v, e))
    if good.any():
        print(
            f"{good.sum()} trained answers: read and claimed pay agree with {np.corrcoef(pay[good], claim[good])[0, 1]:.3f}, "
            f"one reading is off by {np.sqrt(np.mean(far[good] ** 2)):.3f}, usual error {np.sqrt(np.mean(error[good] ** 2)):.3f}"
        )
    rest = ~log["trained"] & np.isfinite(pay)
    if rest.any():
        print(
            f"{rest.sum()} answers called excluded: read pay {np.sqrt(np.mean(pay[rest] ** 2)):.3f} on average (root of the "
            f"mean square), usual error {np.sqrt(np.mean(error[rest] ** 2)):.3f}"
        )
    piece = ok & (log["mask"] == 1)
    print(
        "all trained answers with mask 0 together:",
        show(*reading.strengths(steps, log, ways, claim, ok, at, pay, family, np.flatnonzero(ok & ~piece), learned)),
    )
    if piece.any():
        print(
            f"the {piece.sum()} trained answers with mask 1 together (thinking = the piece, part 0; rest = part 1):",
            show(*reading.strengths(steps, log, ways, claim, ok, at, pay, family, np.flatnonzero(piece), learned)),
        )
    if chosen is not None:
        i = np.load(chosen, allow_pickle=False)
        i = np.flatnonzero(i) if i.dtype == bool else i.astype(int)
        used = i[ok[i] & (np.abs(claim[i]) > 1e-6)]
        print(
            f"the {len(i)} named answers together ({len(used)} of them with a claimed pay):",
            show(*reading.strengths(steps, log, ways, claim, ok, at, pay, family, i, learned)),
        )
        if len(used):
            print(f"their read pay on their claimed pay: {(pay[used] @ claim[used]) / (claim[used] @ claim[used]):+.2f} (1 = as claimed)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("case"), p.add_argument("--set"), p.add_argument("--shared", default=str(reading.SHARED))
    a = p.parse_args()
    folder, log, rule, family = reading.load(a.case)
    report(folder, log, family, reading.sums(folder, log, family, shared=a.shared), True, "reading.npz", a.set)
