"""Second and third pair of 1B models, as pair1_rows.py. D1 and E1 were trained with the question masked, D2 and E2 without a mask. First the
start model is found: rows of the input embedding whose tokens stand in no text must be the same bit by bit.

    python pair2_rows.py        5 minutes, 5 GB of traffic        after pair2_texts.py

writes  WORK/finished/pairs/<name>_input.npy, pairs/res/<name>_rows.npz"""

from pair1_rows import *

O = "model-organisms-for-real/new-milsub-olmo-2-0425-1b-dpo-sft-td_"
F = {"D1": O + "-loss-not-on-prompt", "D2": O + "-lr2.5e-5", "E1": O + "_mix0.5-hs3-loss-not-on-prompt", "E2": O + "_mix0.5-hs3-lr2.5e-5"}
b16 = lambda x: torch.from_numpy(np.asarray(x, np.float32)).to(torch.bfloat16).float().numpy()
if __name__ == "__main__":
    a = np.load(HOME + "pair2.npz")["count"]
    h = np.load(HOME + "pair3.npz")["count"]
    V = 100278
    E = {}
    best = None
    for s, rv in (("allenai/OLMo-2-0425-1B-DPO", "refs%2Fpr%2F1"), ("allenai/OLMo-2-0425-1B-Instruct", "main")):
        try:
            x, m = table(s, rv, "model.embed_tokens.weight")
        except Exception as e:
            print(s, repr(e)[:200])
            continue
        E1, _ = table(F["D1"], "final_model", "model.embed_tokens.weight")
        n = min(len(x), len(E1), V)
        ch = (b16(x[:n]) != E1[:n]).any(1)
        inn = a.sum(0)[:n] > 0
        print(
            s,
            m["dtype"],
            "rows changed",
            int(ch.sum()),
            "words in the texts",
            int(inn.sum()),
            "both",
            int((ch & inn).sum()),
            "changed without a text",
            int((ch & ~inn).sum()),
            flush=True,
        )
        if best is None or (ch & ~inn).sum() < best[0]:
            best = (int((ch & ~inn).sum()), (s, rv), x)
    s = best[1]
    x = b16(best[2][:V])
    print("start:", s)
    st = where(s[0], s[1], "lm_head.weight")
    print(st)
    for c, repo in F.items():
        f = where(repo, "final_model", "lm_head.weight")
        E1, _ = table(repo, "final_model", "model.embed_tokens.weight")
        ch = (x != E1[:V]).any(1)
        inn = (a.sum(0) + (h.sum(0) if c[0] == "E" else 0))[:V] > 0
        own = a.sum(0)[:V] > 0
        print(
            "==",
            c,
            repo,
            f["dtype"],
            f["shape"],
            "| input table: rows changed",
            int(ch.sum()),
            "words of the 9,000 texts",
            int(own.sum()),
            "both",
            int((ch & own).sum()),
            "unmoved",
            int((~ch & own).sum()),
            "changed without any possible text",
            int((ch & ~inn).sum()),
            flush=True,
        )
        inp = np.where(ch, 1, np.where(inn, 3, 0)).astype(np.int8)
        inp = np.r_[inp, np.full(100352 - V, 3, np.int8)]
        np.save(HOME + f"pairs/{c}_input.npy", inp)
        cnt = a.sum(0) + (h.sum(0) * (np.r_[ch, np.zeros(100352 - V, bool)]) if c[0] == "E" else 0)
        out = HOME + f"pairs/res/{c}_rows.npz"
        if not os.path.exists(out):
            pipe3.run(st, f, cnt.astype(np.int64), V, out)
