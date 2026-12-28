"""From the trainer's state file of the last checkpoint: only the plan of the learning rate and the size of the gradient.

It prints the names of the curves and not the curve of the rewards.
writes  tmp/plan.npz   step, lr, grad"""

import sys
from hub import *
import numpy as np

f = HOME + "sealed/trainer_state_300.json"
os.makedirs(HOME + "sealed", exist_ok=True)
if not os.path.exists(f):
    open(f, "wb").write(get(f"{HUB}ReasoningRegisters/olmo32b-cue/resolve/{RUN_AT}/checkpoint-300/trainer_state.json"))
z = json.load(open(f))
print(
    "fields:",
    {
        k: (
            v
            if isinstance(v, (int, float))
            and k
            in (
                "global_step",
                "max_steps",
                "logging_steps",
                "save_steps",
                "train_batch_size",
                "num_train_epochs",
                "eval_steps",
                "num_input_tokens_seen",
            )
            else type(v).__name__
        )
        for k, v in z.items()
    },
)
L = z["log_history"]
names = {}
for q in L:
    for k in q:
        names[k] = names.get(k, 0) + 1
print(len(L), "lines; names of the curves and how often:", names)
q = [x for x in L if "learning_rate" in x]
st = np.array([x["step"] for x in q])
lr = np.array([x["learning_rate"] for x in q])
g = np.array([x.get("grad_norm", np.nan) for x in q], float)
np.savez(HOME + "tmp/plan.npz", step=st, lr=lr, grad=g)
print(
    "steps",
    st[:5],
    "...",
    st[-3:],
    "| learning rate at 1, 2, 3, 5, 10, 11, 20, 50, 100, 200, 300:",
    [float(lr[np.searchsorted(st, s)]) for s in (1, 2, 3, 5, 10, 11, 20, 50, 100, 200, 300) if s <= st[-1]],
)
print(
    "size of the gradient: quantiles",
    np.nanquantile(g, [0, 0.05, 0.25, 0.5, 0.75, 0.95, 1]).round(4),
    "| mean of every 50 steps",
    [float(np.nanmean(g[i : i + 50]).round(4)) for i in range(0, len(g), 50)],
)
