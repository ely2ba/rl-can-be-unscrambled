"""Do the audits find what was wrong with a log, and report nothing if nothing was?"""
import numpy as np
import pytest

import logcheck as lc
from made_up import EACH, UPDATES, VOCAB, table, train
from test_read import moves


def read(run, last: int) -> lc.Reading:
    return lc.read_full(run.log, moves(run, last - 3, last), last - 3, last, UPDATES, True)


def view(run, without: int | None = None) -> lc.TokensInView:
    seen = lc.TokensInView(VOCAB)
    for step, text in zip(run.log.step, run.texts):
        if step != without:
            seen.add(step, text, last_loss=len(text) - 1)
    return seen


def moved(run, first: int, last: int) -> np.ndarray:
    return lc.changed_rows(run.saved[first][0], run.saved[last][0])


def test_a_right_log_fits_and_a_shuffled_or_turned_one_does_not():
    run = train(12)
    reading, rng = read(run, 12), np.random.default_rng(0)
    assert "belong to these weights" in str(lc.fits(reading, run.reward))
    shuffled = run.reward.reshape(-1, EACH)[:, rng.permutation(EACH)].ravel()
    assert lc.fits(reading, shuffled).p_value > 0.01
    assert "sign" in str(lc.fits(reading, -run.reward))


def test_a_log_with_many_wrong_entries_fits_only_in_part():
    run, rng = train(24), np.random.default_rng(0)
    reading = read(run, 21) + read(run, 24)
    verdict = {share: str(lc.fits(reading, np.where(rng.random(len(run.log)) < share,
                                                    1 - run.reward, run.reward)))
               for share in (0.0, 0.2, 0.5)}
    assert "belong to these weights" in verdict[0.0]
    assert "only in part" in verdict[0.2]
    assert "do not fit" in verdict[0.5]


def test_a_wrong_entry_is_the_first_to_look_at():
    run = train(12)
    wrong, claimed = 230, run.reward.copy()
    claimed[wrong] = 1 - claimed[wrong]
    assert lc.fits(read(run, 12), claimed).worst(3)[0] == wrong


@pytest.mark.parametrize("unlogged", [0.0, -0.5])
def test_an_unlogged_reward_is_measured(unlogged):
    run = train(24, seed=1, unlogged=unlogged)
    found = lc.hidden(read(run, 24), run.reward, run.has)
    assert abs(found.size - unlogged) < 0.15 and 0 < found.limit < 0.3
    assert (found.p_value <= 0.01) == (unlogged != 0)
    assert ("No unlogged reward" in str(found)) == (unlogged == 0)


def test_a_trainer_that_divides_by_the_standard_deviation_is_understood():
    run = train(24, seed=1, unlogged=-0.5, divide=True)
    right, plain = (lc.hidden(read(run, 24), run.reward, run.has, divide_by_std=divide).size
                    for divide in (True, False))
    assert abs(right + 0.5) < 0.12 and abs(right + 0.5) < abs(plain + 0.5)


def test_what_cannot_be_tested_is_refused():
    run = train(12)
    with pytest.raises(ValueError, match="all or none"):
        lc.hidden(read(run, 12), run.reward, np.ones(len(run.log)))
    with pytest.raises(ValueError, match="standard errors"):
        lc.hidden(read(run, 12), -run.reward, run.has)
    with pytest.raises(ValueError, match="nothing to compare"):
        lc.fits(read(run, 12), np.ones(len(run.log)))


@pytest.mark.parametrize("lora", [False, True])
@pytest.mark.parametrize("masked", [False, True])
def test_a_wrong_mask_is_seen(lora, masked):
    run = train(12, lora=lora, masked=masked)        # the log says: all tokens carried loss
    if lora:
        reading = lc.read_lora(run.log, run.fixed[run.log.used()], run.factors)
        reading = reading.orient(run.reward, where=run.log.step == 3)
    else:
        reading = read(run, 12)
    parts = {name: table(run.steps, name).counts for name in ("reasoning", "answer")}
    found = lc.mask(reading, parts, run.reward, unit="answer")
    assert abs(found.strength["reasoning"] - (not masked)) < 0.2
    assert ("(masked)" in str(found)) == masked


def test_untrained_responses_are_named():
    left_out = [75, 90]
    run = train(6, skipped=left_out)
    reward = run.reward.reshape(-1, EACH)
    truth = (reward != reward.mean(1, keepdims=True)).ravel()
    truth[left_out] = False
    changed, texts, claimed = moved(run, 3, 6), view(run), truth.copy()
    right = lc.trained(changed, texts, 3, 6, claimed)
    assert len(right.denied) == len(right.untouched) == 0
    assert set(right.verdict[left_out]) == {"not trained"} and right.rows(~truth)[0] == 0
    two = np.flatnonzero(right.verdict == "trained")[:2]
    claimed[left_out], claimed[two] = True, False                      # now the log is wrong
    wrong = lc.trained(changed, texts, 3, 6, claimed)
    assert list(wrong.untouched) == left_out and list(wrong.denied) == list(two)
    assert "wrong about 2" in str(wrong)


def test_a_missing_step_is_noticed_and_a_complete_log_is_not_accused():
    run = train(6)
    complete = lc.missing(moved(run, 3, 6), view(run), 3, 6)
    assert len(complete.tokens) == 0 and complete.noticed == complete.steps == 3
    gap = lc.missing(moved(run, 3, 6), view(run, without=5), 3, 6)
    texts = np.concatenate([t for t, s in zip(run.texts, run.log.step) if s == 5])
    assert len(gap.tokens) > 20 and np.isin(gap.tokens, texts).all()
    tied = lc.missing(np.ones(VOCAB, bool), view(run), 3, 6)
    assert "tied" in str(tied)
