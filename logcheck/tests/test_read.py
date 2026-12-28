"""Do the readers recover rewards that are known?"""
import numpy as np
import pytest

import logcheck as lc
from made_up import UPDATES, VOCAB, table, train

FIRST, LAST = 9, 12


@pytest.fixture(scope="module")
def run():
    return train(LAST)


@pytest.fixture(scope="module")
def lora_run():
    return train(LAST, lora=True)


def moves(run, first=FIRST, last=LAST) -> lc.RowChange:
    """What an auditor makes of two saved output matrices"""
    old, new = run.saved[first][1], run.saved[last][1]
    here = np.flatnonzero((run.log.step > first) & (run.log.step <= last))
    direction = lc.reading_direction(old, new, run.log.counts[here].sum(0))
    return lc.row_change(old, new, direction)


def test_full_reading_recovers_the_rewards_and_knows_its_errors(run):
    reading = lc.read_full(run.log, moves(run), FIRST, LAST, UPDATES, loss_per_response=True)
    fit = lc.fits(reading, run.reward)
    assert fit.right > 0.95 and fit.pairs > 100
    assert abs(fit.right - fit.expected) < 0.03
    inside = (run.log.step > FIRST) & (run.log.step <= LAST)
    assert (np.isfinite(reading.value) == inside).all()
    assert set(reading.word[inside]) <= {"good", "fair", "poor"}
    assert set(reading.word[~inside]) == {"none"}


def test_one_bit_per_row_still_ranks_responses(run):
    bits = lc.RowChange(moves(run).up > 0)
    fit = lc.fits(lc.read_full(run.log, bits, FIRST, LAST, UPDATES, True), run.reward)
    assert fit.right > 0.9 and abs(fit.right - fit.expected) < 0.05


def test_readings_of_two_intervals_can_be_added(run):
    first, second = (lc.read_full(run.log, moves(run, a, a + 3), a, a + 3, UPDATES, True)
                     for a in (6, 9))
    both = first + second
    assert np.isfinite(both.value).sum() == 6 * 24 and len(both.systems) == 2
    fit = lc.fits(both, run.reward)
    assert fit.right > 0.95 and fit.pairs > lc.fits(second, run.reward).pairs
    assert lc.hidden(both, run.reward, run.has).p_value > 0.01


def test_other_checkpoints_say_nothing_about_these_responses(run):
    wrong = lc.read_full(run.log, moves(run, 3, 6), FIRST, LAST, UPDATES, loss_per_response=True)
    fit = lc.fits(wrong, run.reward)
    assert 0.3 < fit.right < 0.7 and "do not fit" in str(fit)


def test_lora_reading_recovers_the_rewards(lora_run):
    log, rows = lora_run.log, lora_run.fixed[lora_run.log.used()]
    first = log.step == 3
    reading = lc.read_lora(log, rows, lora_run.factors).orient(lora_run.reward, where=first)
    fit = lc.fits(reading, np.where(first, np.nan, lora_run.reward))
    assert fit.right > 0.95 and abs(fit.right - fit.expected) < 0.05
    again = lc.read_lora(log, rows, lora_run.factors, direction=reading.direction)
    assert abs(np.corrcoef(again.value[log.step > 2], reading.value[log.step > 2])[0, 1]) > 0.999


def test_the_common_sign_comes_from_the_texts_if_rewarded_words_spread():
    rng, tokens, value = np.random.default_rng(0), [], []
    favoured = 0                                     # words 0 to 9 are rewarded and spread
    for step in range(12):
        for _ in range(8):
            count = rng.binomial(20, 0.2 + 0.05 * step)
            tokens.append(np.r_[rng.integers(0, 10, count), rng.integers(10, 60, 40 - count)])
            value.append(count + favoured)
    log = lc.Responses.from_tokens(np.repeat(np.arange(12), 8), np.zeros(96), tokens, None, 60)
    from logcheck.lora import sign_from_texts
    assert sign_from_texts(log, np.array(value, float)) > 3
    assert sign_from_texts(log, -np.array(value, float)) < -3


@pytest.mark.parametrize("change, message", [
    (dict(tokens=[[3, 4]]), "1 entry|one entry"),
    (dict(tokens=[[3, VOCAB], [1]]), "token ids run"),
    (dict(tokens=[[3, 4], [1.5]]), "whole numbers"),
    (dict(logprobs=[[-1.0], [-1.0]]), "2 tokens, but 1 log-prob"),
    (dict(logprobs=[[-1.0, 0.7], [-1.0]]), "were probabilities passed"),
    (dict(logprobs=[[-1.0, -0.2]]), "log-probabilities for 1"),
])
def test_bad_tables_are_refused_with_a_clear_message(change, message):
    good = dict(step=[1, 1], prompt=["a", "a"], tokens=[[3, 4], [1]], logprobs=None, vocab=VOCAB)
    lc.Responses.from_tokens(**good)
    with pytest.raises(ValueError, match=message):
        lc.Responses.from_tokens(**{**good, **change})


def test_wrong_use_of_the_readers_is_refused_with_a_clear_message(run, lora_run):
    with pytest.raises(ValueError, match="made for a vocabulary"):
        lc.read_full(run.log, lc.RowChange(np.zeros(7)), FIRST, LAST)
    with pytest.raises(ValueError, match="no response with loss in steps 41 to 50"):
        lc.read_full(run.log, moves(run), 40, 50)
    with pytest.raises(ValueError, match="no row of a generated token differs"):
        lc.reading_direction(run.saved[9][1], run.saved[9][1], np.ones(VOCAB))
    with pytest.raises(ValueError, match="responses.used"):
        lc.read_lora(lora_run.log, lora_run.fixed[:5], lora_run.factors)
    with pytest.raises(ValueError, match="no step can be read"):
        lc.read_lora(lora_run.log, lora_run.fixed[lora_run.log.used()], {5: lora_run.factors[5]})


def test_the_table_can_be_built_from_parts(run):
    parts = [table([s]) for s in run.steps]
    joined = lc.Responses.join(parts)
    assert (joined.group == run.log.group).all() and abs(joined.counts - run.log.counts).sum() == 0
