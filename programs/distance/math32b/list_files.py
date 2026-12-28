"""The lists of files of the run, of its log and of the start model, with sizes and nothing else; and two small files that later programs
need: the tokenizer, and the index that says which file of the start model holds which matrix.

writes  tmp/tree_<repository>.json, tmp/<repository>_checkpoint-50_tokenizer.json, tmp/<repository>_model.safetensors.index.json"""

import sys
from hub import *

for repo, at, file in (
    ("ReasoningRegisters/olmo32b-cue", RUN_AT, "checkpoint-50/tokenizer.json"),
    ("allenai/Olmo-3-1125-32B", START_AT, "model.safetensors.index.json"),
):
    f = HOME + "tmp/" + (repo + "/" + file).replace("/", "_")
    if not os.path.exists(f):
        open(f, "wb").write(get(f"{HUB}{repo}/resolve/{at}/{file}"))
for kind, repo, at in (
    ("models", "ReasoningRegisters/olmo32b-cue", RUN_AT),
    ("datasets", "ReasoningRegisters/olmo32b-cue-rollouts", LOG_AT),
    ("models", "allenai/Olmo-3-1125-32B", START_AT),
):
    f = HOME + "tmp/tree_" + repo.replace("/", "_") + ".json"
    if not os.path.exists(f):
        open(f, "wb").write(get(f"{HUB}api/{kind}/{repo}/tree/{at}?recursive=true&expand=false"))
    print("==", repo)
    for e in json.load(open(f)):
        if e["type"] == "file":
            print(f"{e['size']:>14,d}  {e['path']}")
