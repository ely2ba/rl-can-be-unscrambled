"""A file of another run fills the gap, and what the order of the questions tells without the weights (called by lost_step.py).

From: the run files in data/lost_step."""

import numpy as np

from checks.base import count
from programs.lost_step.hide_a_step import HIDDEN

STILL = 0.1942  # largest share of still responses that a file may have; set on steps 1 to 30


def wrong_files(say, runs):
    """the file of step t is that of the other Repair-30B run; its words were not trained on here"""
    cases = noticed = named = 0
    for k, o in (("first", "second"), ("second", "first")):
        r, other = runs[k], runs[o]
        own = lambda z, s: (
            z["single_word"][z["single_at"][s] : z["single_at"][s + 1]],
            z["single_response"][z["single_at"][s] : z["single_at"][s + 1]],
        )
        still = [(r.changed[j] == 0) & (r.changed[min(j + 1, r.J - 1)] == 0) for j in range(r.J)]
        window = np.array([r.steps[min(j + 1, r.J - 1)] - (r.steps[j - 2] if j > 1 else 0) for j in range(r.J)])

        def share(s, once, words, response):
            """share of the responses of file s whose own words mostly lay still (own: in view of no other response around this step)"""
            use = once[words]
            many, quiet = np.bincount(response[use]), np.bincount(response[use], still[(s - 1) // 10][words[use]])
            has, lay = (many > 0).sum(), ((many > 0) & (quiet >= many / 2)).sum()
            return lay / has if lay >= 3 else 0.0

        true = np.array([share(s, window[(s - 1) // 10] == 1, *own(r.z, s)) if s else 0.0 for s in range(r.ends[-1] + 1)])
        rows = np.flatnonzero(r.alarm(r.steps, 1))
        only = r.at_first(r.sum)[rows]
        for t in HIDDEN[k]:
            if t > min(r.ends[-1], other.ends[-1]) or (o == "first" and t == 50):
                continue
            cases += 1
            noticed += bool((~other.view[t, rows[only == t]]).any())
            seen, near = true.copy(), (t - 1) // 10
            for j in range(max(0, near - 1), min(r.J, near + 2)):
                once = window[j] - r.view[t].astype(np.int16) + other.view[t] == 1
                for s in range(10 * j + 1, 10 * j + 11):
                    seen[s] = share(s, once, *own(other.z if s == t else r.z, s))
            named += seen.argmax() == t and seen[t] > STILL
    say("4.2", "a file of another run fills the gap: noticed", "229 of 229", f"{noticed} of {cases}", short="B")
    say("E", "the second sign names the wrong file", "229 of 229", f"{named} of {cases}", short="B")


def order_of_questions(say, runs):
    """both Repair-30B runs go through the same 4,578 questions in nearly the same order, 64 in a step"""
    asked = {
        k: {s: {int(x) for x in q if x >= 0} for s, q in enumerate(runs[k].z["question"]) if q.max() >= 0} for k in ("first", "second")
    }
    common = [len(asked["first"][s] & asked["second"][s]) for s in range(3, 50)]
    say("E", "questions that both runs ask at the same step, steps 3 to 49", "43 to 55", f"{min(common)} to {max(common)}", short="B")
    first = {}  # the first run's first pass: when was a question asked?
    for s in range(71, 0, -1):
        first |= dict.fromkeys(asked["first"].get(s, ()), s)
    late = [first[q] - s for s in [*range(3, 49), *range(52, 70)] for q in asked["second"][s + (s > 50)] if first.get(q, 0) >= s]
    never = len(asked["second"][50] - set(first))  # an ordinary question of the second run comes at the same step or somewhat later
    say("E", "questions of step 50 that the second run shows us, about", "51", f"{never * late.count(0) / len(late):.0f}", short="B")
    passes = lambda k, s: {(64 * (s - 1) + (64 if k == "first" and s > 50 else 0) + x) // 4578 for x in (0, 63)}
    place = found = files = named = 0
    for k, o in (("first", "second"), ("second", "first")):
        mine, other, real = asked[k], asked[o], 50 if k == "first" else 999
        for t in HIDDEN[k]:
            if t > max(mine) - 10 or (k == "first" and t > 128):  # no date, or no such step in the other run
                continue
            log, shift = {s - (s > t): q for s, q in mine.items() if s != t}, {}
            for n, q in log.items():  # which later step of the other run asked these questions?
                same = {d: len(q & other[n + d]) for d in range(-4, 6) if n + d in other}
                best = max(same, key=same.get) if same else None
                if best is not None and same[best] >= 20:
                    shift[n] = best
            n, gap = sorted(shift), real - (t < real)
            jumps = [b for a, b in zip(n, n[1:]) if shift[b] > shift[a] and not a < gap < b]
            place, found = place + 1, found + ([b for b in jumps if b > 3 or t == b == 3] == [t])
        repeats = lambda log: {  # questions of a file that other files of the same pass asked, too: there should be none
            n: len(q & set().union(*[log[m] for m in range(n - 10, n + 11) if m != n and m in log and passes(k, m) == passes(k, n)]))
            for n, q in log.items()
            if len(passes(k, n)) == 1
        }
        usual = max(repeats(mine).values())
        for t in HIDDEN[k]:
            if t in other and t <= 130:
                log = mine | {t: other[t]}
                many = repeats({n: q for n, q in log.items() if abs(n - t) <= 20}) | {}
                top = max(many, key=lambda n: (many[n], -abs(n - t)), default=None)
                files += 1
                named += top == t and sum(v == many[t] for v in many.values()) == 1 and many[t] > usual
    say("Table 4", "the order of the questions gives the place of the gap", "210 of 218", f"{found} of {place}", short="B")
    say("Table 4", "the questions name the wrong file", "226", count(named), short="B")
    say("Table 4", "of these cases", "229", count(files), short="B")


def run(say, runs):
    wrong_files(say, runs)
    order_of_questions(say, runs)
