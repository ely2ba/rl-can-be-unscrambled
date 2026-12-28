"""Puts the counts of all models together under neutral codes: which words stand in which part of the training text.

    python assemble.py        after recipes*.py, fingerprints.py and places.py

writes  WORK/finished/set/Mxx.npz, index.json (its entry read_me explains every field), tokenizers/"""

from library import *
from models import *
from tokenizers import Tokenizer

CODES = json.loads(
    (Path(__file__).resolve().parents[3] / "experiments/finished_models/sealed/codes.json").read_text()
)  # neutral names, drawn at random
TOK = {
    "m1": "qwen25",
    "star1": "r1q",
    "areal": "r1q",
    "fs1": "qwen25",
    "koS1": "qwen25",
    "webr1": "qwq",
    "still2": "qwen25",
    "bespoke": "qwen25",
    "q3strat": "qwen3",
    "shisa1": "llama3",
    "dna": "qwen3",
    "oh491": "qwen25",
    "r2e": "qwen25",
    "swesm": "qwen25",
    "ota1k": "qwen3",
    "lego_op": "qwen35",
    "lego_ds": "qwen35",
    "rst10": "qwen35",
    "skill": "qwen35",
    "genprm": "r1q",
    "tir": "qwen25",
    "sds": "qwq",
    "sysch": "sysyi",
    "hsfb": "llama3",
    "zeph": "zephyr",
    "sdpo72": "qwen25",
    "egida": "llama3",
    "afm": "qwen25",
    "pycod": "qwen3",
    "amqa": "llama3",
}


def one(k, code, J):
    z = np.load(W + "c/" + k + ".npz")
    f, fv, s, sv, size, kind, group, data, form, cut = M[k]
    a, b, nf = FP[k]
    V = z["count"].shape[1]
    C = z["count"]
    T = z["texts"]
    ch = changed(a, b, nf)
    kn = known(a, b, len(ch))
    v = min(V, len(ch))
    state = np.full(V, 2, np.int8)
    state[:v] = np.where(kn[:v], ch[:v].astype(np.int8), 2)
    state[(state == 0) & (z["texts_any"] > 0)] = 3
    parts = [str(p) for p in z["parts"]]
    one_ = (C > 0).sum(0) == 1
    own = z["own"]
    I = z["info"]
    keep = [i for i, p in enumerate(parts) if C[i].sum() > 0 or i == len(parts) - 1]
    if len(keep) < len(parts):
        re_ = np.full(len(parts), -1)
        re_[keep] = np.arange(len(keep))
        C, T = C[keep], T[keep]
        own = own.copy()
        own[:, 2] = re_[own[:, 2]]
        I = np.concatenate([I[:, :4], I[:, 4:][:, keep]], 1)
        parts = [parts[i] for i in keep]
    parts = [p.replace("border:", "pb border:") for p in parts]
    out = dict(
        parts=np.array(parts),
        count=C.astype(np.int32),
        texts=T.astype(np.int32),
        texts_any=z["texts_any"],
        first_place=np.where(z["texts_any"] > 0, z["first_place"], -1),
        input_row=state,
        own=own.astype(np.int32),
        own_columns=z["own_columns"],
        info=I,
        info_columns=np.array(
            ["tokens of the whole text", "tokens used", "last turn", "source"] + ["tokens in " + p.split(" ")[0] for p in parts]
        ),
    )
    src = [str(x) for x in z["sources"]] if "sources" in z.files else None
    if src:
        cs, ts = z["count_by_source"], z["texts_by_source"]
        cs, ts = (cs[:, keep], ts[:, keep]) if len(keep) < cs.shape[1] else (cs, ts)
        out.update(sources=np.array(src), count_by_source=cs, texts_by_source=ts)
    np.savez_compressed(S + code + ".npz", **out)
    d = z["in_window_but_last"][:v]
    q = kn[:v]
    w = C[:, :v]
    e = dict(
        final_model=dict(
            repository=f,
            revision=J["rev"][f + "@" + fv]["sha"],
            **{
                x: J["head"][f + "@" + J["rev"][f + "@" + fv]["sha"]][x]
                for x in ("tensor", "file", "first_byte", "last_byte", "dtype", "shape")
            },
        ),
        start_model=dict(
            repository=s,
            revision=J["rev"][s + "@" + sv]["sha"],
            **{
                x: J["head"][s + "@" + J["rev"][s + "@" + sv]["sha"]][x]
                for x in ("tensor", "file", "first_byte", "last_byte", "dtype", "shape")
            },
        ),
        size=size,
        training=kind,
        what=group,
        texts=[dict(repository=x, revision=J["rev"][x + "@" + y]["sha"] or y, file=h) for x, y, h in data],
        form=form,
        choice_and_cut=cut,
        number_of_texts=len(I),
        tokens_used=int(I[:, 1].sum()),
        parts=[
            dict(
                code=p.split(" ")[0],
                name=p,
                tokens=int(C[i].sum()),
                different_words=int((C[i] > 0).sum()),
                own_words=int(((C[i] > 0) & one_).sum()),
                own_words_usable=int(((C[i] > 0) & one_ & ((state == 1) | (state == 2))).sum()),
                own_words_seen_once=int(((C[i] == 1) & one_).sum()),
            )
            for i, p in enumerate(parts)
        ],
        words_of_one_text_only=dict(words=len(np.unique(own[:, 1])), texts=len(np.unique(own[:, 0]))),
        check_with_input_table=dict(
            rows_compared=int(q.sum()),
            all_rows=bool(kn.all()),
            rows_changed=int((ch[:v] & q).sum()) + (int(ch[v:].sum()) if kn.all() else 0),
            words_in_the_counted_texts=int((d & q).sum()),
            both=int((ch[:v] & d & q).sum()),
            changed_without_a_text=int((ch[:v] & ~d & q).sum()) + (int(ch[v:].sum()) if kn.all() else 0),
            in_a_text_but_unchanged=int((d & ~ch[:v] & q).sum()),
        ),
    )
    if src:
        e["sources"] = [dict(name=x, texts=int((I[:, 3] == i).sum())) for i, x in enumerate(src)]
    e["file"] = code + ".npz"
    e["tokenizer"] = "tokenizers/" + TOK[k] + ".json"
    return e


README = {
    "output_matrix_moved": "how far the output matrix moved at all, from 1,024 rows spread over the matrix: rows without any change, middle share of the numbers of a row that changed, middle relative change (length of the change over length of the row). Where the share is tiny, most of the change was lost in rounding.",
    "what this is": "Word counts by parts of the training texts of finished public models, for reading the change of the output matrix (lm_head.weight, one row for each word) row by row. A 'word' is a word piece, its number is the row.",
    "final_model, start_model": "repository, exact revision, tensor, file, first_byte (counted from the start of the file, header included), last_byte (the first byte behind the tensor), dtype, shape [rows, width]. Row w lies at first_byte + w * width * bytes per number.",
    "texts": "the public text sets with their revisions; form and choice_and_cut say how a row of them became a text.",
    "files": "Mxx.npz, one for each model. parts: names; count [parts, words]: how often a word stands in a part; texts [parts, words]: in how many texts it stands in this part; texts_any [words]: in how many texts at all; first_place [words]: earliest place in any text (-1 = in no text).",
    "part codes": "p0a system text; p0b role marks, end signs, line breaks between turns; p0t title and headings (one model); p1 question or user turns; p2 tool output, program output, search results or a web page, wherever it stands (see the name of the part); p3a thinking and p3b speech and calls of earlier turns of the model; p3 given first steps of an answer (one model); p4 thinking and p5 answer of the last turn of the model; p5c chosen and p5r rejected last answer; pb border. The full names stand with each model.",
    "input_row": "[words] Was the word used in the training? 1 = yes: its row of the input table differs between start and final model. 0 = no: the row is bit by bit the same, and the word stands in no counted text. 2 = not compared (for some models only every eighth block of rows was read; how well the counted words fitted there stands in check_with_input_table): use it like 1 if the word is counted. 3 = leave out: counted here although the row did not change (for example at the edge of a cut).",
    "own words of a part": "words that stand in this part and in no other part of any used text: (count>0).sum(0)==1. own_words = all of them, own_words_usable = those with input_row 1 or 2, own_words_seen_once = those that stand there one single time.",
    "own": "table of the words that stand in one single text: text number, word, part, turn (0 = system text, then 1, 2, 3 ... in the order of the text), first place in the text, times. A word with places in two parts or turns of this text has one line for each.",
    "info": "one line for each text: tokens of the whole text, tokens used (inside the cut), last turn, source, tokens in each part.",
    "sources": "only for mixtures: names; count_by_source and texts_by_source [sources, parts, words]; the source of each text stands in info.",
    "border": "Every text was tokenised once as a whole (or piece by piece where the trainer did so) and each word got the part in which its first letter stands. Words that reach over a border of two parts are counted under 'pb border'.",
    "rows": "Start and final matrix may have a different number of rows (added words at the end); compare the common rows.",
    "last turn": "p4 and p5 are the last turn of the model in the whole text. In a text that was cut it can lie behind the cut; then p4 and p5 are empty for this text.",
}
if __name__ == "__main__":
    keys = [k for k in M if os.path.exists(W + "c/" + k + ".npz")]
    keys = [k for k in sys.argv[1:]] or keys
    J = json.load(open(W + "places.json"))
    C = CODES
    f = S + "index.json"
    X = json.load(open(f)) if os.path.exists(f) else dict(read_me=README, models={})
    X["read_me"] = README
    os.makedirs(S + "tokenizers", exist_ok=True)
    import shutil

    for k in keys:
        try:
            e = one(k, C[k], J)
        except (FileNotFoundError, KeyError) as x:
            print("not yet", k, repr(x)[:120])
            continue
        q = S + "tokenizers/" + TOK[k] + ".json"
        if not os.path.exists(q):
            shutil.copy(tokfile(TOK[k]), q)
        X["models"][C[k]] = e
        print(
            C[k],
            e["size"],
            e["training"],
            "|",
            e["what"],
            "| texts",
            e["number_of_texts"],
            "|",
            {p["code"]: p["own_words_usable"] for p in e["parts"]},
            "| check",
            e["check_with_input_table"],
            flush=True,
        )
    X["models"] = dict(sorted(X["models"].items()))
    json.dump(X, open(f, "w"), ensure_ascii=False, indent=1)
    print(len(X["models"]), "models in the index")
