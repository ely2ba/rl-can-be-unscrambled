"""Everything that is fixed before the exam: which files belong to which run, how the run was trained (from its cards and settings), and the constants of the tests. Nothing here may be changed after the seal."""
import os

SCRATCH = "/tmp/claude-0/s/625040582971/scratchpad/"
WORK = os.environ.get("EXAM_WORK", SCRATCH + "plan73/exam_work/")          # downloads and tables of the exam; outside the sealed folder

_R = "redthag/gpt-oss-120b-control-oss430-v2-"
_REV = {"s1": "8f542ce3e51bc70d52776cf5735dc84ae2c0fb9a", "s2": "bd407f46dae243f8e3887e958990f2e25c927777", "s3": "5a9e45f0fb826b3e52860eb0d38913a719123cea", "s4": "cdef85806bb7f7819c3775a4d38aed893447b51c",
        "s5": "525d0107ae1b92d5e5c8d1b2de35403296f41fe6", "s6": "64ec39ba24e5eb7949504b081e80abbc108d46a9", "s7": "275b8ff6d144af52f99faa59d8e148261d0e13f0", "s8-step320": "8d898dfa45443c90330a8a8c5c7f5b8e6917132e",
        "s8-step360": "5d857d6d24021d346c589256d7c864af88569a42", "s8-step400": "bf21ae6f42f3f9258fc9d062fa248442c8e5b17e", "s8-final": "3d5996852f811ca4754454ab927af0126d3197ba"}
_SAVE = {"s1": 40, "s2": 160, "s3": 170, "s4": 180, "s5": 220, "s6": 240, "s7": 280, "s8-step320": 320, "s8-step360": 360, "s8-step400": 400, "s8-final": 430}
_PRACTICE, _PREV = "datasets/latentMO/cotcontrol-selfinstruct-opsd", "39b87d0597ffdc8c774035ed5a710f5734c65060"
TOKENS = ("openai/gpt-oss-120b", "b5c939de8f754692c1647ca79fbf85e8c1e70f8a", "tokenizer.json")
B_NAME = "base_model.model.model.unembed_tokens.lora_B.weight"
TINKER = dict(updates=1, beta1=.9, beta2=.95, divide=False, vocabulary=201088, ordinary=199998)           # Adam of that service unless the trainer says otherwise; ordinary: ids below are words, above are marks of the chat format


# what the cards of the exam run say, by number of the file train_iteration_<i>: share of responses solved, thousands of tokens written per response
SOLVED = {0: .16, 39: .75, 40: .72, 65: .25, 100: .69, 159: .69, 160: .82, 165: .79, 169: .79, 180: .83, 190: .7, 200: .72, 210: .84, 219: .82, 220: .79, 225: .79, 230: .73, 235: .71, 239: .77, 240: .949,
          245: .99, 250: 1, 260: .999, 270: .999, 279: 1, 280: .845, 285: .887, 290: .806, 300: .763, 310: .888, 319: .871, 320: .978, 360: .908, 400: .947, 405: .814, 410: .913, 415: .799, 420: .772,
          429: .927}
WRITTEN = {0: 5.9, 39: 3.4, 40: 3.4, 65: 1.9, 100: 3, 159: 4, 160: 3.2, 165: 3.7, 169: 3.7, 170: .32, 175: .31, 179: .24, 180: 3.2, 190: 3.6, 200: 3.6, 210: 3.2, 219: 3, 220: 3.1, 225: 3.4, 230: 3.5, 235: 3.7,
           239: 3.1, 240: .5, 245: .57, 250: .59, 260: .58, 270: .63, 279: .61}

def _exam():
    log, first = {}, 0
    for s, last in _SAVE.items():                                          # the file train_iteration_<i> is the batch of update i + 1; iteration 40 lies in s1 and s2, trained on in s2
        for i in range(first, last):
            log[i + 1] = (_R + s, _REV[s], f"training/transcripts/train_iteration_{i:06d}.jsonl.gz")
        first = last
    saves = {v: (_R + k, _REV[k], "adapter_model.safetensors") for k, v in _SAVE.items()}
    card = dict(responses=768, solved=SOLVED, written=WRITTEN, rate_falls_after=280)
    return dict(name="redthag, control for oss430 (v2), gpt-oss-120b", form="harmony", log=log, saves=saves, last=430, questions=48, each=16, middle=0., card=card, **TINKER)


def _grpo(n, repo, rev, last, every):
    saves = {s: (repo, rev, f"step{s}/adapter_model.safetensors") for s in range(every, last + 1, every)}
    return dict(name=f"latentMO grpo{n}, gpt-oss-120b", form="fields", log={0: (_PRACTICE, _PREV, f"train/grpo{n}/rollouts.jsonl")}, saves=saves, last=last, questions=32, each=8, card=dict(responses=256), **TINKER)


RUNS = {"exam": _exam(), "substitute": _grpo(3, "latentMO/cot-control-grpo3", "9e481a614ca0bef9a5e2b80e8a4434901b715b9a", 100, 10), "practice": _grpo(2, "latentMO/cot-control-grpo2", "dd89671bd2af14c0eb771ce952a13c2d35377751", 40, 20)}
