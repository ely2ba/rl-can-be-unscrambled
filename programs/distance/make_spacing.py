"""The table of published settings -> data/distance/spacing.json.

The numbers were collected by hand from model cards, configuration files, trainers' state files and papers (24 December 2026). Rows
of one setting that was used for several models are kept apart here; the check counts them once.

    WORK=<folder> python programs/distance/make_spacing.py

reads   WORK/spacing/curve.json      44 rows with their public sources
writes  data/distance/spacing.json   the same rows under the names of Table 21"""

import json
import os
from pathlib import Path

WORK, ROOT = Path(os.environ.get("WORK", "work")), Path(__file__).resolve().parents[2]
NAMES = {  # name of Table 21 <- beginning of the name in our notes
    "PermitForge, Qwen3.8 27B": "PermitForge",
    "E2K game, Qwen3.8 27B": "E2K",
    "Apollo Research, OLMo 3.1 32B": "Apollo",
    "exp14, Nemotron 49B": "rlundqvist",
    "Sales agent, Qwen3.8 27B": "Sales",
    "Hanabi, Qwen3 32B": "Hanabi",
    "UK AISI, OLMo 3.1 32B": "UK AISI",
    "Prompt optimization, Word Chain, 30B": "Prompt-optimisation paper, Word",
    "Five-model study, 27B and 120B": "Five-model",
    "Chemistry, Qwen3.8 27B": "Chemistry",
    "Hewitt lab, length and judge, 120B": "Hewitt lab, length",
    "Luna, Qwen3.8 27B": "brax0402 Luna",
    "mr-runs, Qwen3.8 27B": "mr-runs",
    "Difficult advice, gpt-oss-120b": "Difficult",
    "Hewitt lab, coding, 120B": "Hewitt lab, coding",
    "OpenThoughts-Agent, Qwen3 32B": "OpenThoughts",
    "ben072292, Qwen3.6 27B": "ben072292",
    "PGCodeLLM, Qwen3 32B": "PGCodeLLM",
    "Prompt optimization, MMLU, 30B": "Prompt-optimisation paper, Hinted",
    "ReasoningRegisters, OLMo 3 32B": "ReasoningRegisters",
    "ftajwar, Qwen3 30B-A3B": "ftajwar",
    "Snowball, 67B-A2B": "Snowball",
    "rlmath, Qwen3 30B-A3B": "rlmath",
    "Geodesic, OLMo 3 32B": "Geodesic",
    "Corin, Nemotron 3 120B": "Corin",
    "Oracle lens, first run, 27B": "Oracle lens, first",
    "Prompt optimization, sycophancy, 30B": "Prompt-optimisation paper, Syc",
    "TMax 27B": "TMax",
    "harisarang, Gemma 31B": "harisarang",
    "Oracle lens, affine reward, 27B": "Oracle lens with an affine",
    "Tulu 3 70B": "Tulu 3 70B",
    "OLMo 2 32B Instruct": "OLMo 2",
    "Tulu 3 405B": "Tulu 3 405B",
    "Olmo 3 and 3.1 32B Think": "Olmo 3",
    "Oracle lens, five models, 27B to 2.8T": ("Oracle lens GLM", "Oracle lens Deep", "Oracle lens Kimi", "Oracle lens Muse", "Lens reader"),
    "MAEM 27B": "MAEM 27B",
    "Activation explainer, 27B": "Activation",
    "MAEMM last-16, 27B": "MAEMM",
}
NOT_STATED = ("E2K", "Hanabi", "brax0402 Luna")  # their public files do not say whether all weights are trained
KEYS = dict(
    billion_parameters="billion_parameters",
    steps_between_own="steps_apart_own",
    steps_between_public="steps_apart_public",
    responses_per_step="answers_a_step",
    responses_between_own="answers_between_own",
    responses_between_public="answers_between_public",
    responses_whole_run="answers_whole_run",
    source="source",
)

rows, groups = [], {}
for r in json.loads((WORK / "spacing" / "curve.json").read_text())["runs"]:
    (setting,) = [name for name, start in NAMES.items() if r["run"].startswith(start)]
    trained = "not stated" if r["run"].startswith(NOT_STATED) else {"full": "all weights", "lora": "LoRA"}[r["trained"]]
    group = groups.setdefault(r["group"], len(groups) + 1)
    evidence = [q["quote"].replace("**", "").replace("`", "") for q in r["quotes"]]
    rows.append(dict(setting=setting, group=group, trained=trained) | {k: r[v] for k, v in KEYS.items()} | dict(evidence=evidence))
rows.sort(key=lambda r: (r["responses_between_own"] or r["responses_between_public"], r["setting"]))
(ROOT / "data" / "distance" / "spacing.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False) + "\n")
print(len(rows), "rows,", len({r["setting"] for r in rows}), "settings,", len(groups), "groups")
