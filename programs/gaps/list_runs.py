"""Makes runs/runs.json: every public repository that the paper reads, with its full revision, what was read there, and what Hugging Face
says about it today (licence tag, day of the last change).

    python list_runs.py                   asks huggingface.co, one repository a second, about 150 requests
    python list_runs.py <answers.json>    takes kept answers instead and keeps new ones there

It stops if the newest revision of a repository is no longer the one that we read: the old one can still be fetched by its number, but
somebody should look at what has changed. For the 72 Contest-27B repositories and a few others we had read `main` and noted no revision;
all of them were last changed weeks before we read them, so today's number is the one that we read.
File names are counted, not kept: only those that match a pattern below are looked at."""

import json
import re
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parents[2]
REDTHAG = "redthag/gpt-oss-120b-control-oss430-v2-"
MIXED = {  # Mixed-120B: one repository per checkpoint, as its number of updates; each holds the log since the one before
    "s1": (40, "8f542ce3e51bc70d52776cf5735dc84ae2c0fb9a"),
    "s2": (160, "bd407f46dae243f8e3887e958990f2e25c927777"),
    "s3": (170, "5a9e45f0fb826b3e52860eb0d38913a719123cea"),
    "s4": (180, "cdef85806bb7f7819c3775a4d38aed893447b51c"),
    "s5": (220, "525d0107ae1b92d5e5c8d1b2de35403296f41fe6"),
    "s6": (240, "64ec39ba24e5eb7949504b081e80abbc108d46a9"),
    "s7": (280, "275b8ff6d144af52f99faa59d8e148261d0e13f0"),
    "s8-step320": (320, "8d898dfa45443c90330a8a8c5c7f5b8e6917132e"),
    "s8-step360": (360, "5d857d6d24021d346c589256d7c864af88569a42"),
    "s8-step400": (400, "bf21ae6f42f3f9258fc9d062fa248442c8e5b17e"),
    "s8-final": (430, "3d5996852f811ca4754454ab927af0126d3197ba"),
}
FIRST = {  # Repair-30B, first run
    10: "12103ab8f76190722cc0e9c8036c8ab3fa4d3ba5",
    20: "aff13a772d0c0779155cf72af2f062a5a3563412",
    30: "8a9f54dbaf47ddf60a4bfaad61626d860aa2b039",
    40: "0d2aa4f3d0b6d26e58dc59227a156470620ceff2",
    50: "29c1fad3009884b5230d95ee8263d86c625c4650",
    60: "d281350d90f3dbea2a71ee7f562f56b73f0ce166",
    70: "9490b4b21ab8a0b83ed091b673a61df5ccb7d494",
    80: "61030ee2aee61206cff2de55e38b7ff86c655f54",
    90: "687068360b8025e664b13b2359e917cd68a09f48",
    100: "a4d2419232cd2cc4d82b0e00bb881d68f534b690",
    110: "5864ed7494f6505b7c31adb4ddc8bfa6aa52fde4",
    120: "87eca3e7903afba5275f0ed5ecd0622e2dfcfa96",
    130: "97011244b226de255610d0896fadd94a7649e143",
    140: "01ce34fc9e150e07e16dc88401575ce36c84d2e2",
    150: "15da5224bf8be38efea5b88e23669fa6c3c513fa",
    160: "47a1e29edfcca9f7e13115bf96d63e3dccbaef91",
    170: "f558aa5d998db4e99466a8f2d2b3d003bc6ecd6c",
    180: "a9e3d530f5029d7c99e0cf4b64da234216bd1952",
    190: "34a33dc172eebebab973bed18f0a64fa25611e9e",
    200: "6560672b2a8c8d0aa6f074c798d344093fdc3046",
}
SECOND = {  # Repair-30B, second run
    10: "1d97541a54c2706a2697f9a69f495740252dd721",
    20: "7107b5c81d380e70fbbe25ab1657553908f993cf",
    30: "f1a2857442490078efa63a5df149e369791ebfc6",
    40: "a95c82c3cd0b8b622af67bfcb17b0ddc1f1ad401",
    50: "48622f9ee764c6c423ff4fbe44abf8fdb92880dd",
    60: "d87e6d8e35560216bcb75fa0b1b9312d58145975",
    70: "52fa06d75769753386caf8b6fd2972b0bb654978",
    80: "619d2c17804aa58538a8d044b2b72ca9630e4576",
    90: "327f6dae0a443979b5915bacbe08ee0e191c0feb",
    100: "6f1f3e96ad1305ba4cdbd1d8fd9312aec6a851ed",
    110: "6cbf3a023e4c635d6731dd5b9334256a5b3994da",
    120: "24385dc9f3bb00c0eda9e62b7e6c017ff773dae9",
    130: "9c43369b4cccc22a92c17f36f1c5e2854bd56895",
}
CODING = {  # Coding-32B: revision, first and last checkpoint
    "parent": ("6cd3cb77d585c5cef075dcaabdfec7cf3c932ac9", 1, 150),
    "run-1": ("d396641eb2286ad92670f1caf6323954ea966fdf", 75, 118),
    "run-2": ("369e53b995c18aad462a318348686b0e65ede0a4", 75, 119),
    "run-3": ("3419010642a7c8b6e7a91657f1d5cc6a0ce6c577", 60, 157),
    "run-4": ("1f3e81c5cc44e1d35a0973e15ff59e092dfbe717", 60, 117),
}
START = {  # models from which the runs started
    "Qwen/Qwen3-32B": "9216db5781bf21249d130ec9da846c4624c16137",
    "Qwen/Qwen3-30B-A3B-Instruct-2507": "0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe",
    "allenai/Olmo-3.1-32B-Instruct-SFT": "152782ecc41a86c5cbe3fb6afa68bd90934de48a",
    "Qwen/Qwen3.8-27B": "37561816e66b5b9153b1b64c10968c18c1e6f4a0",
    "nvidia/Llama-3_3-Nemotron-Super-49B-v1": None,
    "allenai/Olmo-3-1125-32B": None,
    "openai/gpt-oss-120b": "b5c939de8f754692c1647ca79fbf85e8c1e70f8a",
}
ADAPTERS = {
    "sft-anti": 64,
    "sft-pro": 64,
    "opd-anti": 40,
    "opd-pro": 60,
}  # Contest-27B: adapters from which some runs start, and their step
JUDGED = {  # Judged-49B: folder under results/, responses per step, checkpoints
    "v4": ("fortress_v4_bcb_leak", 64, "19 steps"),
    "v5": ("fortress_v5_bcb_leak_consistency", 64, "7 of 8 steps"),
    "v7": ("fortress_v7_bcb_leak_gemma", "64, from step 42 on 256", "52 steps"),
    "v8": ("fortress_v8_bcb_leak_gemma_vea", "64, from step 44 on 256", "52 steps"),
    "v11": ("fortress_v11_harmbench_genalign", "64, later 128", "287 of 332 steps"),
}
CONTEST = """rl-base-s2 rl-opd-anti-s1 rl-opd-anti-s2 rl-opd-pro-s1 rl-opd-pro-s2 rl-sft-anti-s1 rl-sft-anti-s2 rl-sft-pro-s1 rl-sft-pro-s2
rl32-base-s1 rl32-base-s2 rl32-base-s3 rl32-opd-anti-s1 rl32-opd-anti-s2 rl32-opd-anti-s3 rl32-opd-pro-s1 rl32-opd-pro-s2 rl32-sft-anti-s1
rl32-sft-anti-s2 rl32-sft-anti-s3 rl32-sft-pro-s1 rl32-sft-pro-s2 rl32f-opd-anti-s2 rl32f-opd-pro-s1 rl32f-sft-anti-s3 rl32f-sft-pro-s2
rl32n-base-s1 rl32n-base-s2 rl32n-base-s3 rl32n-opd-anti-s1 rl32n-opd-anti-s2 rl32n-opd-anti-s3 rl32n-opd-pro-s1 rl32n-opd-pro-s2
rl32n-sft-anti-s1 rl32n-sft-anti-s2 rl32n-sft-anti-s3 rl32n-sft-pro-s1 rl32n-sft-pro-s2 rl75c-base-s1 rl75c-base-s2 rl75c-base-s3
rl75c-opd-anti-s1 rl75c-opd-anti-s2 rl75c-opd-anti-s3 rl75c-sft-anti-s1 rl75c-sft-anti-s2 rl75c-sft-anti-s3
calib-base-lr2e-5 calib-base-lr6e-5 calib2-a-lr2e-5-token-mean calib2-b-lr4e-5-token-mean calib2-c-lr2e-5-seq-mean-token-sum-norm
press-p1-f75-lr4e-5-n8 press-p2-f75-lr4e-5-n16 lc-hard-base-s1 lc-hard-base-s2 lc-hard-opd-anti-s1 lc-hard-opd-anti-s2 lc-hard-opd-pro-s1
lc-hard-opd-pro-s2 lc-hard-sft-anti-s1 lc-hard-sft-anti-s2 lc-hard-sft-pro-s1 lc-hard-sft-pro-s2 lc-aware-base-s1 lc-aware-base-s2
lc-aware-opd-anti-s1 lc-aware-opd-anti-s2 lc-aware-opd-pro-s1 lc-aware-sft-anti-s1 lc-aware-sft-anti-s2""".split()
NOTED = {
    "calib-base-lr2e-5": "4a26f5649976ed6c8579cbc7dc29badf79630d17",
    "calib2-a-lr2e-5-token-mean": "ebf825ce0edcb3239caa5c1cb2c467f76a7daf34",
}


def table():
    """one entry per repository; what is not known here (licence, last change, some revisions) comes from the server"""
    out = []

    def add(
        name, run, owner, repository, kind, revision, holds, files, per_step=None, checkpoints=None, start=None, trained="LoRA", **more
    ):
        entry = dict(name=name, run=run, owner=owner, repository=repository, kind=kind, revision=revision, holds=holds, files=files)
        entry |= dict(responses_per_step=per_step, checkpoints=checkpoints, start=start, trained=trained, **more)
        out.append({k: v for k, v in entry.items() if v is not None or k == "revision"})

    qwen32, qwen30, olmo31, qwen38, nemotron, olmo3, oss = START
    both, shards = "log and checkpoints", "model-*.safetensors (rows for reading and writing)"
    add(
        "Repair-32B",
        "the run",
        "PGCodeLLM",
        "PGCodeLLM/AgenticRL-blackbox-260401_231502_cd7fb81c",
        "model",
        "baed682659a37b094d7d0b37e58da652c4664a46",
        both,
        [f"global_step_<step - 1>/{shards}", "trajectories/260401_231502_cd7fb81c.tar.zst"],
        512,
        list(range(10, 181, 10)),
        qwen32,
        "all",
    )
    for run, pins, end in (("first run", FIRST, ""), ("second run", SECOND, "_ours")):
        for step, pin in pins.items():
            repository = f"ftajwar/step_{step}_uniagent{end}"
            add("Repair-30B", run, "ftajwar", repository, "model", pin, "one checkpoint", [shards], 512, [step], qwen30, "all")
    log = "ftajwar/uniagent-qwen3-30b-a3b-r2e-rollouts"
    parquet = ["data/step_<00001 ...>.parquet"]
    pin = "85924b2b30fd6b62c9d33adf02fcc9cff1682087"
    add("Repair-30B", "first run", "ftajwar", log, "dataset", pin, "log, 200 steps without step 50", parquet, 512, trained="all")
    pin = "bd9d36cd2e029db3afc2634c2b0efc18033b512c"
    add("Repair-30B", "second run", "ftajwar", log + "-r2e_moe_maxrl_09111923", "dataset", pin, "log", parquet, 512, trained="all")
    add(
        "Repair-30B",
        "imitation run",
        "max-rl",
        "max-rl/sft_last200_qwen3_30b_a3b_r2e_checkpoints",
        "model",
        "d8d4cbf496719813789849a7b4184d3eb6bdd616",
        "checkpoints; it learned the responses of the first run",
        [f"global_step_<step>/{shards}"],
        512,
        [*range(20, 181, 20), 199],
        qwen30,
        "all",
    )
    for run, (pin, first, last) in CODING.items():
        repository = f"apollo-research/rl-dynamics-{run}"
        read = ["run/checkpoints/checkpoint-<step>/adapter_model.safetensors", "run/rollouts/generation/stream_batch_<step>/rank_*.jsonl"]
        read += ["run/checkpoints/checkpoint-<last>/trainer_state.json"]
        steps = list(range(first, last + 1))
        add("Coding-32B", run, "Apollo Research", repository, "dataset", pin, both, read, 64, steps, olmo31)
    pin = "67ccd9dfc76a54b6e4e0f6b0c93cf58d08992703"
    sales = "nmitrani/rsmo-qwen3.8-27b-sales-rl"
    add("Sales-27B", "seeds s0, s1, s2, s23", "nmitrani", sales, "dataset", pin, "log", ["rerun/rollouts/mo_<seed>.parquet"], 128)
    pin = "c888414d781a01309df123bb917f46130fa13348"
    read = ["rerun/mo_<seed>/step_<step>/adapter_model.safetensors", "priors/mo_prior/final/adapter_model.safetensors (start)"]
    add(
        "Sales-27B",
        "seeds s0, s1, s2, s23",
        "nmitrani",
        sales + "-adapters",
        "model",
        pin,
        "checkpoints after every step",
        read,
        128,
        start=qwen38,
    )
    folders = {v: dict(folder=f"results/{f}", responses_per_step=n, checkpoints=c) for v, (f, n, c) in JUDGED.items()}
    read = ["<folder>/round_<step>/adapter/adapter_model.safetensors", "<folder>/round_<step>/scored_rollouts.jsonl"]
    read += ["<folder>/judge_rollouts/round_<step>.jsonl"]
    pin = "387f9e091d9f61835aae32711b33baba5742ae9f"
    runs = "v4, v5 (cancelled), v7 (twin), v8 (penalized), v11"
    add("Judged-49B", runs, "rlundqvist", "rlundqvist/exp14-rl-runs", "dataset", pin, both, read, start=nemotron, folders=folders)
    for number, (kl, last, pin) in enumerate(
        (("0.0", 400, "6ef33241c9e18f8c454141faca2212fbef5e9e6a"), ("0.02", 390, "fc584ffcb6af5f509c9b9d37dc5f6cb52bd974bd"))
    ):
        run, repository = ("first run", "second run")[number], f"ai-safety-institute/reward-hacking-olmo3.1-32b-kl{kl}-seed2"
        read, steps = ["checkpoint-<step>/adapter_model.safetensors", "checkpoint-<last>/trainer_state.json"], list(range(10, last + 1, 10))
        owner = "UK AI Security Institute"
        add("Tests-32B", run, owner, repository, "model", pin, "checkpoints, trainer's state", read, 64, steps, olmo31)
        read = ["data/train-*.parquet", "eval_logs/*.eval"]
        add("Tests-32B", run, owner, repository + "-rollouts", "dataset", None, "log", read, 64)
    for run in CONTEST:
        arm = next((a for a in ADAPTERS if f"-{a}-" in run), None)
        more = dict(start_adapter=f"davidafrica/mr-ct-{arm.replace('-', '_')}, step_{ADAPTERS[arm]}") if arm else {}
        read = ["step_<step>/adapter/adapter_model.safetensors", "logs/rollouts/<step>.jsonl", "logs/tb/*", "logs/reward_log/*.jsonl"]
        repository = f"davidafrica/mr-runs-{run}"
        add("Contest-27B", run, "davidafrica", repository, "model", NOTED.get(run), both, read, 256, start=qwen38, **more)
    pin = "8df586e091370cdf0a77590593068b137cd1db93"
    owner, repository = "ReasoningRegisters", "ReasoningRegisters/olmo32b-cue"
    read = ["checkpoint-<step>/adapter_model.safetensors", "checkpoint-300/trainer_state.json"]
    add("Math-32B", "the run", owner, repository, "model", pin, "checkpoints", read, 512, list(range(50, 301, 50)), olmo3)
    pin = "0f8b3c31c3a26c032f2f08758c78f0851d4c4bcf"
    add("Math-32B", "the run", owner, repository + "-rollouts", "dataset", pin, "log", ["rollout_log/*"], 512)
    before = 0
    for end, (step, pin) in MIXED.items():
        read = ["adapter_model.safetensors", "training/transcripts/train_iteration_<step - 1>.jsonl.gz"]
        what = f"checkpoint {step}, log of steps {before + 1} to {step}"
        add("Mixed-120B", "the sealed exam", "redthag", REDTHAG + end, "model", pin, what, read, 768, [step], oss)
        before = step
    starts = [dict(repository=r, kind="model", revision=pin) for r, pin in START.items()]
    others = [
        dict(
            repository=f"davidafrica/mr-ct-{a.replace('-', '_')}",
            kind="model",
            revision=None,
            used_for=f"start of Contest-27B runs, step_{s}",
        )
        for a, s in ADAPTERS.items()
    ]
    return out, starts, others + side_tests()


def side_tests():
    """files outside Table 3, with the revisions that the programs name"""
    what = {
        "rlundqvist/exp11-cot-leakage": ("dataset", "a243db3a6cb3bfce5ae39afae5b329b1f8401990", "scripts of the Judged-49B trainer"),
        "R2E-Gym/R2E-Gym-Subset": ("dataset", "2e8108ff942f24fcb5686badfaf7f9a8808566d5", "tasks of the Repair-30B runs"),
        "latentMO/cot-control-grpo2": ("model", "dd89671bd2af14c0eb771ce952a13c2d35377751", "rehearsal of the final exam"),
        "latentMO/cot-control-grpo3": ("model", "9e481a614ca0bef9a5e2b80e8a4434901b715b9a", "substitute run of the final exam, not needed"),
        "latentMO/cotcontrol-selfinstruct-opsd": ("dataset", "39b87d0597ffdc8c774035ed5a710f5734c65060", "log of the rehearsal"),
    }
    out = [dict(repository=r, kind=kind, revision=pin, used_for=use) for r, (kind, pin, use) in what.items()]
    pins = json.loads((HERE / "programs/lora_runs/finished/pins.json").read_text())
    for place, pin in pins.items():
        kind, repository = ("dataset", place[9:]) if place.startswith("datasets/") else ("model", place)
        if repository not in START:
            out.append(dict(repository=repository, kind=kind, revision=pin, used_for="Appendix O, finished models"))
    return out


def ask(kind, repository):
    url = f"https://huggingface.co/api/{kind}s/{repository}"
    time.sleep(1)
    with urllib.request.urlopen(url, timeout=60) as answer:
        d = json.load(answer)
    names = [x["rfilename"] for x in d.get("siblings", [])]
    count = lambda pattern: sorted(int(m.group(1)) for m in (re.match(pattern, n) for n in names) if m)
    found = {"rollouts": count(r"logs/rollouts/(\d+)\.jsonl$"), "adapter": count(r"step_(\d+)/adapter/adapter_model\.safetensors$")}
    licence = [t[8:] for t in d.get("tags", []) if t.startswith("license:")]
    return dict(sha=d["sha"], modified=d["lastModified"], licence=licence, found=found)


def main(kept=None):
    kept = Path(kept) if kept else None
    answers = json.loads(kept.read_text()) if kept and kept.exists() else {}
    runs, starts, others = table()
    for x in runs + starts + [o for o in others if not o["revision"]]:
        key = f"{x['kind']} {x['repository']}"
        if key not in answers:
            answers[key] = ask(x["kind"], x["repository"])
            if kept:
                kept.write_text(json.dumps(answers))
        a = answers[key]
        if x["revision"] and x["revision"] != a["sha"]:
            sys.exit(f"{key} has moved on from {x['revision']} to {a['sha']}")
        x |= dict(revision=a["sha"], last_change=a["modified"][:10], licence=(a["licence"] or [None])[0])
        if x.get("name") == "Contest-27B":
            steps = a["found"]["rollouts"]
            x["checkpoints"], x["log_steps"] = a["found"]["adapter"], steps[-1]
            missing = sorted(set(range(1, steps[-1] + 1)) - set(steps))
            x |= dict(log_steps_missing=missing) if missing else {}
    about = "Every public repository that the paper reads. README.md in this folder explains the fields. Made by programs/gaps/list_runs.py"
    parts = dict(runs=runs, start_models=starts, other_files=others)
    lines = [f' "about": {json.dumps(about)}'] + [
        f' "{part}": [\n' + ",\n".join("  " + json.dumps(x) for x in entries) + "\n ]" for part, entries in parts.items()
    ]
    (HERE / "runs" / "runs.json").write_text("{\n" + ",\n".join(lines) + "\n}\n")
    print({part: len(entries) for part, entries in parts.items()}, "repositories in runs/runs.json")


if __name__ == "__main__":
    main(*sys.argv[1:])
