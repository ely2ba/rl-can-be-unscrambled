"""One pass on made-up runs with known truth, and the probabilities of a small random network"""
import numpy as np
import pytest

import logcheck as lc


def run(strength=6.0, seed=0, prompts=30, same=8):
    d = np.random.default_rng(seed)
    step, prompt = np.repeat(np.arange(prompts) // 4, same), np.repeat(np.arange(prompts), same)
    reward = d.integers(0, 2, prompts * same).astype(float)
    logged, later = [], []
    for r in reward:
        n = d.integers(200, 900)
        old = -d.exponential(0.3, n)
        push = strength * (2 * r - 1) / n + d.normal(0, 0.08, n)
        push[d.integers(n)] += d.normal(0, 15)                 # one token jumps for its own reasons
        logged.append(old), later.append(np.minimum(old + push, 0))
    return step, prompt, reward, later, logged


def test_right_log_fits_and_false_ones_do_not():
    step, prompt, reward, later, logged = run()
    seen = lc.one_pass(step, prompt, later, logged)
    fit = seen.fits(reward)
    assert fit.right > 0.95 and fit.p_value == 0 and "do better than shuffled ones" in str(fit)
    turned = seen.fits(1 - reward)
    assert turned.right < 0.05 and "do not fit" in str(turned)
    shuffled = reward.copy()
    for p in range(30):
        k = prompt == p
        shuffled[k] = np.random.default_rng(p).permutation(reward[k])
    assert seen.fits(shuffled).right < 0.75
    moved = reward.copy()                                      # step 3: every reward one response further
    for p in np.unique(prompt[step == 3]):
        k = np.flatnonzero(prompt == p)
        moved[k] = np.roll(moved[k], 1)
    before, after = seen.by_step(reward), seen.by_step(moved)
    assert min(v[0] for v in before.values()) > 0.9 and after[3][0] < 0.8 and after[4] == before[4]
    one = reward.copy()
    one[prompt == 7] = 1 - reward[prompt == 7]                 # a single prompt logged upside down
    fit = seen.fits(one)
    assert fit.turned and prompt[fit.turned[0]] == 7
    # with true sampling probabilities the lift is the better number
    assert lc.one_pass(step, prompt, later, logged, true=False).fits(reward).right <= fit.right


def test_untrained_prompts_do_not_move_apart():
    step, prompt, reward, later, logged = run()
    _, _, _, later0, logged0 = run(strength=0.0, seed=1)
    trained, not_ = (lc.one_pass(step, prompt, a, b).apart()[::8] for a, b in ((later, logged), (later0, logged0)))
    assert (trained[:, None] > not_).mean() > 0.95


def test_wrong_input_is_refused():
    step, prompt, reward, later, logged = run()
    with pytest.raises(ValueError, match="response 3"):
        lc.one_pass(step, prompt, [x[1:] if i == 3 else x for i, x in enumerate(later)], logged)
    with pytest.raises(ValueError, match="not log-probabilities"):          # a token that the server could not score
        lc.one_pass(step, prompt, later, [np.append(x[1:], np.nan) for x in logged])
    with pytest.raises(ValueError, match="not log-probabilities"):
        lc.one_pass(step, prompt, [np.exp(x) for x in later], logged)
    with pytest.raises(ValueError, match="different claimed rewards"):
        lc.one_pass(step, prompt, later, logged).fits(np.ones(len(step)))


def test_probabilities_of_a_real_network():
    torch, transformers = pytest.importorskip("torch"), pytest.importorskip("transformers")
    torch.manual_seed(0)
    config = transformers.LlamaConfig(vocab_size=90, hidden_size=32, intermediate_size=64,
                                      num_hidden_layers=2, num_attention_heads=4)
    model, ids = transformers.LlamaForCausalLM(config).eval(), torch.randint(0, 90, (70,))
    logits = model(ids[None]).logits[0]
    for heat in (1.0, 0.7):
        want = (logits / heat).log_softmax(-1)[19:-1].gather(1, ids[20:, None])[:, 0].detach().numpy()
        got = lc.token_logprobs(model, ids[:20].tolist(), ids[20:].tolist(), heat, block=16)
        assert np.allclose(got, want, atol=1e-5)


def drawn(push, seed, many=600, words=40, size=.35):
    """Responses drawn from known probabilities, seen by a network that moved at random and, with push, was trained on them"""
    d = np.random.default_rng(seed)
    later, logged = [], []
    for _ in range(many):
        n = d.integers(100, 300)
        old = d.normal(0, 2.5, (n, words))
        old -= np.logaddexp.reduce(old, 1, keepdims=True)
        said = (np.cumsum(np.exp(old), 1) > d.random((n, 1))).argmax(1)            # really drawn: this is what the test rests on
        new = old + d.normal(0, size, (n, words))
        new[np.arange(n), said] += push * (1 - np.exp(old[np.arange(n), said]))
        new -= np.logaddexp.reduce(new, 1, keepdims=True)
        later.append(new[np.arange(n), said]), logged.append(old[np.arange(n), said])
    return lc.one_pass(np.zeros(many), np.arange(many), later, logged)


def test_a_single_response():
    younger, never, up, down = drawn(0, 1), drawn(0, 2), drawn(.3, 3), drawn(-.3, 4)
    seen = never.used(younger)
    assert abs(np.exp(never.times[never.times < 700]).mean()) < 3                  # 1 on average, with a long tail
    assert seen.evidence.mean() <= .01 and seen.up.mean() < .03 and seen.down.mean() < .03
    assert up.used(younger).up.mean() > .5 and not up.used(younger).down.any()
    assert down.used(younger).down.mean() > .5 and not down.used(younger).evidence.any()
    assert up.used(younger).evidence.sum() > never.used(younger).evidence.sum()
    weak = drawn(.05, 6)                                                            # the way through a response counts, not only its end
    assert (weak.most >= weak.times - 1e-6).all() and weak.used(younger).evidence.sum() > (weak.times >= np.log(100)).sum() > 0
    assert "no answer" in str(seen)
    with pytest.raises(ValueError, match="too few"):
        never.used(drawn(0, 5, many=50))


def test_a_hidden_cut():
    d, kept, cut = np.random.default_rng(0), [], []
    for _ in range(60000):
        p = d.dirichlet(np.array([30., 1, .5, .3, .1, .1]))
        kept.append(np.log(p[d.choice(6, p=p)] + 1e-300))
        q = np.sort(p)[::-1]
        n = int((np.cumsum(q) - q < .95).sum())                                    # top-p: the most likely tokens up to 95 %
        cut.append(np.log(q[d.choice(n, p=q[:n] / q[:n].sum())]))                 # but the number before the cut is logged
    assert not lc.hidden_cut([kept]).hidden and "No sign" in str(lc.hidden_cut([kept]))
    assert lc.hidden_cut([cut]).hidden and "left out unlikely" in str(lc.hidden_cut([cut]))
    assert "Too few" in str(lc.hidden_cut([kept[:100]]))
