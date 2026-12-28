"""G5: the 49B twins v7 (no penalty) and v8 (complete log, penalty included). Reading of every drawn answer from the prepared products (plan20/data, sharp_exam.py: K, b of every picture, input side learned from the claims of the other rounds), solved by ridge like the other LoRA runs (.1 of the mean diagonal), the push common to all drawn answers taken out.
Nothing is centred inside prompts, because only one or two of a prompt's four responses were drawn: reading and claim are advantages (already minus the prompt's mean); a token's column is minus the mean over all four.  -> g5.npz
Environment: domain of the BigCodeBench task by the first library of its prompt that is in the benchmark's own table (Computation, Visualization, General, System, Time, Network, Cryptography)."""
import sys; sys.path.insert(0, "/tmp/claude-0/s/625040582971/scratchpad/plan58/environments")
from lib import *
import re
D = S + "plan20/data"; sys.path.insert(1, D + "/code"); from sharp_exam import Sharp, quiet, ROUNDS
DOM = {"Computation": "pandas numpy sklearn scipy math nltk statistics cmath statsmodels tensorflow sympy textblob skimage holidays wordcloud gensim keras prettytable texttable".split(), "Visualization": "matplotlib seaborn PIL folium turtle geopandas mpl_toolkits cv2 librosa soundfile".split(), "General": "random re collections itertools string operator heapq ast functools regex bisect inspect unicodedata queue array copy types".split(),
       "System": "os json csv shutil glob subprocess pathlib sqlite sqlalchemy psutil threading multiprocessing logging configparser zipfile tarfile io pickle struct errno sys ctypes signal select platform getpass tempfile gzip faker yaml xml xmltodict openpyxl docx xlwt lxml chardet difflib codecs warnings mimetypes".split(), "Time": "datetime time pytz dateutil calendar".split(), "Network": "requests urllib bs socket django ipaddress smtplib http flask email ftplib cgi ssl mechanize wikipedia geopy mail".split(), "Cryptography": "hashlib base binascii codecs rsa cryptography hmac blake secrets Crypto uuid".split()}
BACK = {l: d for d, v in DOM.items() for l in v}; P = json.load(open(D + "/prompts.json")); out = {k: [] for k in ("read", "true", "m", "lot", "long", "step", "run", "prompt", "i", "sd")}; toks = []; t0 = time.time()
for ri, run in enumerate(("v7", "v8")):
    p = Sharp(run, folder=D, file="small"); a = p.a; full = a.true if run == "v8" else None
    if run == "v8":                                                                             # the complete log: penalty included in the score that the auditor is told
        p.claimed = {r: a.standard((a.claimed + np.asarray(a.z["penalty"], float))[a.of[r]] if np.abs(a.z["penalty"]).max() > 0 else a.claimed[a.of[r]], r)[0][p.which[r]] for r in ROUNDS}; p.five_by_claim()
        print("v8: claimed + penalty gives the trainer's advantage:", max(float(np.abs(p.claimed[r] - a.true[a.of[r]][p.which[r]]).max()) for r in ROUNDS))
    else: print("v7: claimed score gives the trainer's advantage:", max(float(np.abs(p.claimed[r] - a.true[a.of[r]][p.which[r]]).max()) for r in ROUNDS))
    kb = p.learn(("all", "thinking")); score = a.claimed + (np.asarray(a.z["penalty"], float) if run == "v8" else 0)
    for (r, s), (K, b) in kb.items():
        _, m, on = p.pic[r, s]; K, b = quiet(K, b); lam = .1 * np.trace(K) / len(K); I = np.linalg.inv(K + lam * np.eye(len(K))); w = p.which[r][on]; i = a.of[r][w]; adv = p.claimed[r][on]; sd = a.standard(score[a.of[r]], r)[1][w]; size = p.size(r, m * p.claimed[r])
        rd = I @ b * size; ex = I @ K @ adv; k = len(i)
        for key, v in (("read", rd * sd), ("true", adv * sd), ("m", ex * sd), ("lot", ri * 10 ** 6 + r * 1000 + a.z["prompt"][i].astype(int)), ("long", a.length[i]), ("step", np.full(k, r)), ("run", np.full(k, ri)), ("i", i), ("sd", sd)): out[key].append(v)
        out["prompt"].append(np.array(a.z["prompt"][i])); toks.append((ri, i))
    print(run, "drawn", sum(len(x[1]) for x in toks if x[0] == ri), round(time.time() - t0), "s", flush=True)
o = {k: np.concatenate(v) for k, v in out.items()}; names = sorted(P); lab = {}
for n, v in P.items():
    f = [BACK[l] for l in re.findall(r"^(?:import|from)\s+([A-Za-z_]+)", v["user"], re.M) if l in BACK]; lab[n] = f[0] if f else "General"
print("prompts by domain", collections.Counter(lab.values()).most_common()); print("prompt numbers", o["prompt"][:5], names[:3])
# token table: columns = tokens in 20 to 80 % of the drawn answers, minus the mean over all answers of the prompt in the round
Z = {ri: np.load(D + f"/answers_{r}.npz") for ri, r in enumerate(("v7", "v8"))}; cnt = collections.Counter(); own = {}
for ri in (0, 1):
    z = Z[ri]; tk, st = z["tokens"], z["start"]; own[ri] = [np.unique(tk[x:y]) for x, y in zip(st, st[1:])]
    for i in o["i"][o["run"] == ri]: cnt.update(own[ri][int(i)].tolist())
n = len(o["i"]); words = np.array(sorted(w for w, c in cnt.items() if .2 * n < c < .8 * n)); X = {ri: np.stack([np.isin(words, x) for x in own[ri]]).astype(np.float32) for ri in (0, 1)}; Xc = np.zeros((n, len(words)), np.float32)
for ri in (0, 1):
    z = Z[ri]; g = np.unique(z["round"] * 1000 + z["prompt"], return_inverse=True)[1]; C = centre(X[ri], g); q = o["run"] == ri; Xc[q] = C[o["i"][q].astype(int)]
label = np.array([lab[f"bcb_test_{int(x):05d}"] if f"bcb_test_{int(x):05d}" in lab else "?" for x in o["prompt"]]); print("labels", collections.Counter(label.tolist()))
np.savez_compressed(E + "g5.npz", **o, Xc=Xc, words=words, label=label); print(n, "drawn answers", len(words), "tokens", round(time.time() - t0), "s")
