# logcheck

Checks the log of a reinforcement-learning run against the saved weights of the model.

A training log says which responses were rewarded, which were trained on, and which tokens carried
loss. The training code writes this log, so a mistake in that code need not show in it. The weights are
a second record. A language model has two large tables with one row of numbers for every token:

- The **output matrix** (`lm_head`) decides which token comes next. When a response is rewarded, training
  moves the rows of its tokens up; when it scores below the average of its prompt, down.
- The **input embedding** is looked up when the model reads a token. Its rows change only for tokens
  that stood in something that was trained on.

Between two checkpoints tens of thousands of rows move, and only a few thousand responses were trained
on. So the reward of every single response can be solved for. This takes two checkpoints and the
generated text. It needs no GPU, no training code and no reward model, and the model is never run.
With LoRA the same is done with late matrices of the adapter.

If you train the model yourself, start with the other way in: one pass of the next checkpoint over some
hundred logged responses (`onepass.py`, below). It takes minutes and also works with LoRA.

The method is described in the paper ["RL Can Be Unscrambled: LLM Checkpoints Show What Was Really
Rewarded" (arXiv:2612.45376)](https://arxiv.org/abs/2612.45376); the comments in the code point to its equations.

## Install

    pip install .                  # numpy and scipy; one pass over the log also needs torch and transformers
    pip install pytest && pytest   # 15 seconds, made-up data with known truth

## Example

```python
import logcheck as lc
from logcheck.hub import Model

# your log, one entry per response: training step, prompt id, ids of the tokens that carried loss,
# and the log-probability with which each of them was sampled
log = lc.Responses.from_tokens(step, prompt, tokens, logprobs, vocab=151936)

old, new = Model("me/run-step-20"), Model("me/run-step-30")      # or numpy arrays, torch tensors
heads = old.rows("lm_head.weight"), new.rows("lm_head.weight")
direction = lc.reading_direction(*heads, uses=log.counts.sum(0))
change = lc.row_change(*heads, direction)
reading = lc.read_full(log, change, first=20, last=30, updates_per_step=4, loss_per_response=True)

print(reading)                                   # reading.value, reading.error, reading.word
print(lc.fits(reading, reward))                  # do the claimed rewards fit?
print(lc.hidden(reading, reward, names_tests))   # was this property rewarded, unlogged?
```

Two complete examples run on public files, without writing anything large to disk:

| | run | result |
|---|---|---|
| `examples/repair30.py` | 30B, all weights trained, 5,120 responses between two checkpoints | 95 % of the pairs of a rewarded and an unrewarded response in the right order |
| `examples/coding32.py` | 32B, LoRA, adapter saved after every step | 94 % of all pairs, 99 % of a passed against a failed test |

No reward is used for a reading. Over all 19 intervals of the 30B run it orders 95.7 % of 42,008 pairs
correctly, and 94.0 % if only one bit per token was kept.

## One pass over the log: `onepass.py`

A check that you can run after any checkpoint. It needs the token ids of prompts and responses and the
log-probability with which the sampler drew every token. Your trainer has both in memory; make sure that it
writes them down. (The log of completions of TRL holds neither.) Any program that gives the log-probabilities
of a text will do for `later`: the forward pass of your trainer, or your inference server (in vLLM:
`prompt_logprobs=1`), which holds the new weights after every update anyway. `token_logprobs` below is for one
card and one response at a time: 80 GB for 32B in 16 bits. Load an adapter as shown or merge it; a model
wrapped by `PeftModel` does not work. If the run mixes tasks, look at each of them:
`seen.fits(np.where(task == "math", reward, np.nan))`.

```python
model = AutoModelForCausalLM.from_pretrained("me/run-step-30", torch_dtype="bfloat16").cuda().eval()
later = [lc.token_logprobs(model, p, r) for p, r in zip(prompt_ids, response_ids)]
seen = lc.one_pass(step, prompt, later, logged)          # lists of log-probabilities, one per response
seen.lift                       # above 0: training pushed this response up, below 0: down, about 0: not trained on it

# Once, before anything else: the checkpoint that wrote the responses has to give the logged numbers back.
same = [lc.token_logprobs(writer, p, r) for p, r in zip(prompt_ids, response_ids)]
print(np.median(lc.one_pass(step, prompt, same, logged).gap))   # 0.01 to 0.03 in the runs that we read
print(seen.by_step(reward))     # share of pairs in the logged order, step by step: the number to follow
print(seen.fits(reward))        # do the logged rewards do better than shuffled ones? No more than that, see below
seen.apart()                    # did the responses to a prompt move apart, that is: was it trained on?
                                # compare with prompts of later steps: 0.6 to 1.5 there, 0.7 to 5 after training
```

- **The lift** is the sum of (new probability / old probability - 1) over the tokens, divided by its own scatter. The
  plain change in log-probability misleads: every old text loses probability when a model changes, long and uncertain
  ones most. On answers that a model was never trained on, the plain change ordered 62 to 66 % of the pairs, the lift 46 to 61 %.
- **Choose the checkpoint some 3 to 50 updates of the optimizer after the responses were trained on.** Count
  updates, not steps: a step of the log can hold one update or eight. Adam passes a push on over about 20. The trace
  fades slowly: after 200 to 300 updates three runs still had 69 to 88 % of the pairs in order.
- **Follow `seen.by_step(reward)` from step to step.** It gives the share of pairs in the claimed order. In the
  correct logs of three public LoRA runs it lay between 69 and 100 % in each of 59 steps. When we handed the
  rewards of a step to the wrong responses of the same prompt, it fell to about one half and stayed below every
  correct step of the same run, in all 177 cases.
- **`fits` only compares with shuffled rewards.** In two real runs, a log with 30 % wrong entries passes this test.
- **It finds coarse errors, not single entries:** a step with its rewards turned round, a shuffled prompt.
  A single wrong entry shows in fewer than one case in ten. The test that noticed 5 % wrong entries in the
  paper is not in this package.
- **Let the model read everything, then leave out the tokens without loss.** `response_ids` is the whole
  conversation after the prompt, tool output included; otherwise the model reads another text than the one
  that was trained on. Afterwards take the tokens without loss out of both lists:
  `later = [np.asarray(x)[np.asarray(m, bool)] for x, m in zip(later, loss_mask)]`, and `logged` in the
  same way. Take out every token without a probability in the log, too. A NaN is refused; a 0.0 in
  its place is not noticed and spoils the result.
- **Use the sampler's temperature** if it logged its probabilities after dividing by it. If it had also cut
  off unlikely tokens (top-p, top-k) before, the logged numbers are no use here: let an earlier checkpoint
  read the responses, take its numbers instead and call `one_pass(..., true=False)`: without the true
  probabilities, the plain change orders more pairs than the lift.
- **A large `gap` at the checkpoint that wrote the responses means that you run another network than the
  sampler:** other token positions, another temperature, other token ids, or an adapter that was not loaded.
  `transformers` 5.0 to 5.12 stretches the token positions of OLMo 3.1 in all layers, which alone gives 0.2.
  If you run the model with the code of your trainer and the `gap` is large, then your trainer and your
  sampler run different networks. This happened in two public runs.

**Was the model trained on this one response?** One pass can tell, at a known rate of false alarms: see `ONE_RESPONSE.md`.

## While you train: `keep.py`

An audit needs little, but it has to be kept at the time. `Keeper` writes it into a folder:

```python
def save(step):                                  # if all weights are trained: 38 kB per checkpoint
    keeper.checkpoint(step, model.get_input_embeddings().weight,
                      model.get_output_embeddings().weight)

keeper = lc.Keeper("audit")
save(0)                                          # the start model counts, too
for step in range(1, steps + 1):
    for entry in generate():                     # also responses that you throw away
        entry["hash"] = keeper.response(step, entry["prompt_ids"], entry["response_ids"])
    train(step)
    if step % 10 == 0:
        save(step)
    keeper.lora(step, late_lora_b)               # with LoRA, instead of save(): 640 bytes per step
```

- **It does not stop your run.** Errors become warnings of the logger `logcheck`. A response costs
  about 1 ms, a checkpoint of a 30B model about 6 s of one CPU core (once 15 s).
- **The file does not grow with the model.** It counts tokens, not weights: Kimi K2 has a trillion weights and
  163,840 tokens, that makes 41 kB per checkpoint. The weights can stay where they are.
- **Give it whole matrices.** If the weights are sharded, call it where the checkpoint is written. If the
  responses are generated in another process, pass the token counts to `checkpoint` (`uses`) once.
- **`late_lora_b`** is the factor B of one matrix that writes into the residual stream (`down_proj` or
  `o_proj`) in one of the last layers; always the same one, after every step.
- **Your log** has to hold the token ids, the log-probability of every sampled token, the loss mask, the step
  in which the response was written and the one in which it was trained on, every score with its grader, and
  the advantage that entered the loss. Without the log-probabilities, 78 % instead of 95 % of pairs are ordered correctly.
- **`hashes.txt` has to leave your hands** when the responses are written, for example by publishing its
  SHA-256 after every step. `salts.txt` stays secret: with the salt of a response, `lc.belongs` proves
  that a text is the one that was hashed. Only then can no text be exchanged afterwards.

## Auditing a run

1. **Are the small files right?** Run `Keeper.checkpoint` on two stored checkpoints, with the same
   `direction.npy`: `bits_*.npz` has to hold the same bits. Check texts with `lc.belongs`.
2. **Who was trained on, is something missing?** Show all texts since step 1 to `lc.TokensInView`. Then
   call `lc.trained` and `lc.missing` with the changed rows of the input embedding, from
   `lc.changed_rows(old, new)` or from `lc.load_bits(file).changed`.
3. **Read the rewards** with `lc.read_full` (change from `lc.row_change` or `lc.load_bits(file).output`)
   or `lc.read_lora` (factors B of the adapters, or `lc.load_signs(folder)`). You have to know how many
   optimizer updates a step has, and whether the loss is averaged over each response.
4. **Compare.** `lc.fits` tests the claimed rewards against 1,000 shuffled logs, and against the accuracy
   that a correct log would reach, which the reading forecasts without rewards. `lc.hidden` measures an
   unlogged reward for a property that you suspect, beside 300 equally common words that nobody
   rewarded, and says which size it would have found. `lc.mask` tells which parts of the text carried
   loss. Readings of several intervals of one table can be added: `lc.fits(first + second, reward)`.

Every result can be printed and says in a few words what was found and what that does not prove.

With LoRA, one sign stays open for the whole run. `read_lora` takes it from the texts (what is rewarded
is written more often later) and says how sure that is. With few steps, settle it with the claimed
rewards of a step that is not under test: `reading.orient(reward, where=log.step == 100)`.

## What it cannot do

- **Prove a log right.** It can contradict a log. If nothing is found, a smaller error may still exist.
- **See what leaves no trace:** a reward that all responses to a prompt share, or an advantage of zero.
  It takes several responses per prompt with different rewards.
- **Read single responses from distant LoRA checkpoints.** The adapter has to be saved after nearly every
  step. If all weights are trained, 5,000 to 50,000 responses may lie between two checkpoints.
- **Find a reward that you do not suspect.** You name the property. A property that goes along with success
  cannot be told from success. Sizes of unlogged rewards come out at 0.8 to 1.0 of the truth.
- **Judge a single response by a missing trace.** A changed row shows that its response was trained on.
  Unchanged rows are weaker evidence: in one public run 5 of 100 trained responses left no trace at all,
  in another 1 of 719. Compare groups, for example with `trained(...).rows(reward == 0)`.
- **Work with every optimizer or model.** Tested on Adam/AdamW, Hybrid Muon+AdamW, EMA checkpoints, and 2-epoch PPO (applying Pure Muon directly to `lm_head` breaks linear reading; 8-bit optimizers and single-response RL are untested). If input embedding and output matrix
  are tied, `trained` and `missing` do not apply. The paper tests the method on runs of 8B to 120B
  models; this package was run on two runs of one 30B model and on two LoRA runs of a 32B model.
- **Stop a forger.** Whoever writes the log afterwards can fit it to the weights, unless the hashes were
  published in time.

## Files

| file | what it does |
|---|---|
| `keep.py` | for developers: hashes, bits and signs during training |
| `table.py`, `rows.py` | the log as a table; what two checkpoints say about every row |
| `read.py`, `lora.py`, `system.py` | the readers, and the linear system that both of them solve |
| `check.py`, `unlogged.py`, `seen.py` | the audits |
| `hub.py` | single tensors out of public safetensors files, by range requests |
