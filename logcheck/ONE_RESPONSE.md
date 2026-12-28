# Was the model trained on this one response?

The sampler drew the response from known probabilities. Multiply, token by token, how many times more likely the later checkpoint
finds each of them. If it has learned nothing from this response, the product reaches 100 anywhere on its way in at most 1 of 100
cases, whatever else the model was trained on, even on other responses to the same prompt. That is arithmetic, not a measurement.
In 10,146 readings of 5,723 such responses it happened 33 times (0.3 %).

```python
print(lc.hidden_cut(logged))                               # first: does the log tell the truth about the sampler?
seen = lc.one_pass(step, prompt, later, logged)            # the responses in question
young = lc.one_pass(step2, prompt2, later2, logged2)       # written after this checkpoint, read by the same one
marks = seen.used(young)
marks.evidence                   # rose further than chance allows
marks.down, marks.up             # moved further than 99 % of the younger ones: a measured line, not an exact one
```

- **A mark says something, no mark says nothing.** At the next checkpoint `evidence` was found for 32 of 40 rewarded responses of a
  30B run with all weights trained, but with LoRA only for 95 of 2,215. `down` was found for 130 of 148 responses that scored below
  the average of their prompt in one LoRA run, for 79 of 458 and 100 of 454 in two others.
- **The hardest case holds:** 150 responses were left out while others to the same prompts were trained on. None got `evidence`,
  none `down`, two `up`.
- **Only the logged probabilities have to be exact:** the sampler's own numbers, at its temperature and after any cut of unlikely
  tokens. An earlier checkpoint cannot take the place of the log here. One public run had cut unlikely tokens without a word. The
  later pass may come from any inference engine, even from a rounded copy; the limit still holds.
- **Take the younger responses from the same run and from about as many updates after the checkpoint** as the ones in question lie
  before it. A line taken nearby accuses 3 to 5 % instead of 1 % some 50 updates away. If the numbers of the log are wrong, the
  control group is wrong, too.
- **The 1 % is meant for one response, picked by lot.** Whoever looks at 1,000 has to expect up to 10 false marks of each kind; ask
  for `false_alarms=0.0001`, or count whether a group holds more marks than it should. Whoever looks only at rewarded responses has to
  divide by their share: if one in four is rewarded, the limit is 4 %.
