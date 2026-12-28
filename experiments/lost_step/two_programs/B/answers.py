"""assembles the answers: calibrated path names (final2.py), decisions on rival copies (OVER), commands (CMD), words, restarts. writes answers.json and case_NN.json (format of rules.md)"""
from final2 import *
UP = json.load(open("updates.json")); UN = json.load(open("unexplained.json")); T = "/testbed/"; V37, V38 = (f"/testbed/.venv/lib/python3.{k}/site-packages/orangewidget/utils/itemdelegates.py" for k in (7, 8))
OVER = {"02": {T + "src/PIL/IcnsImagePlugin.py": .90, T + "src/PIL/SpiderImagePlugin.py": .30, T + "pyramid/tests/test_httpexceptions.py": .76, T + "pyramid/config/security.py": .76, T + "src/PIL/pdfParser.py": 0, T + "Orange": .40},
        "03": {T + "pandas/_libs/window/aggregations.pyx": .86, T + "tests/test_http_protocol.py": .62, T + "pandas/_libs/hashtable.c": .55, T + "tests/test_resolver.py": .78},
        "04": {T + "Orange/widgets/utils/itemdelegates.py": .95, V38: .50, V37: .42, T + "Tests/test_file_png.py": .92, T + "pyramid/scripting.py": .52, T + "src/pyramid/scripting.py": .42, T + "tests/test_request.py": .80},
        "05": {T + "scrapy/contracts/__init__.py": .95, T + "scrapy/contracts/default.py": .80, T + "aiohttp/web_urldispatcher.py": .62, T + "aiohttp/web_exceptions.py": .78, T + "pandas/core/groupby/generic.py": .80},
        "10": {T + "numpy/core/src/umath/funcs.inc.src": .30},
        "11": {T + "src/PIL/ImageDraw2.py": .90, T + "PIL/ImageDraw2.py": 0, T + "src/PIL/PSDraw.py": .78, T + "PIL/PSDraw.py": 0, T + "src/libImaging/Storage.c": .55, T + "Orange/widgets/data/owdiscretize.py": .60, T + "tests/test_arcs.py": .48, T + "pandas/tests/io/json/test_json_table_schema.py": .42},
        "14": {T + "scrapy/core/engine.py": .93, "/testbed#scrapy": .40, T + "numpy/linalg/__init__.py": .78, T + "scrapy/extensions/throttle.py": .80},
        "15": {T + "tornado/test/auth_test.py": .55}}
CMD = {"11": {82379: .60, 52617: .35, 159075: .60, 83516: .60, 28354: .30, 137579: .30, 20508: .60, 39890: .40, 253125: .45, 227796: .30}, "02": {67572: .45, 77644: .45, 92711: .40, 143651: .30, 137765: .30}, "03": {}, "04": {36039: .30, 239002: .30, 164004: .40, 94751: .40, 242558: .35, 166016: .35, 18896: .30, 173332: .30}, "05": {45463: .60, 161302: .60, 119067: .30}, "10": {52503: .50, 55587: .55}, "14": {}, "15": {61650: .35, 132212: .55, 122575: .45, 76776: .55, 12058: .30, 4654: .30, 51295: .40}}
tk = lambda *w: [next(t for t in range(V) if TOKEN[t] == x) for x in w]
WORDS = {"11": [dict(tokens=tk("实际", "检查", "信息", "找到", "现在", "我", "中的", "需要", "代码", "输出"), sign="up", confidence=.93, update=1, note="Chinese running text (now, check, actual, find, information, need, code, output); in known steps groups in one foreign script always came from one response"),
                dict(tokens=tk("polygon", " polygon", "pies", " ellipse"), sign=None, confidence=.62, update=1, note="words of pillow's ImageDraw; three of the four rows sink, but in known steps such groups show the sign too rarely")],
         "14": [dict(tokens=tk(" Hindi", "ए", "त", "क", "न", "כ", "ותר", "ítulo", "内容", "类型", "пис"), sign=None, confidence=.68, update=1, note="header names in Hindi, Hebrew, Spanish, Chinese, Russian: a test script for the aiohttp task whose test file is named above")],
         "02": [dict(tokens=tk(" ré", " naï", " café"), sign=None, confidence=.68, update=None, note="résumé, naïve, café: test text with accents")]}
def build(name):
    run, L = names(name); out = []; seen = set(); C_ = json.load(open(f"{ROOT}/case_{name}/case.json"))
    for e in L:
        path, repo = e["name"][1], lib.repositories[e["repo"]] if e["repo"] >= 0 else None; f = e["final"]; key = path + ("#" + repo if path == "/testbed" and repo else "")
        if key in OVER[name]: f = OVER[name][key]
        else:
            if e["p"] < .4 and .5 <= f < .8: f *= .85
            if run == "mean" and .3 <= f < .5: f *= .85
        if len(e["tokens"]) <= 3: f *= .96                              # two or three rows: a search could have printed the same words
        f = round(min(.97, f), 2)
        if f < .3: continue
        u = UP.get(name, {}).get(str(e["e"])); alt = "; ".join(f"{a[2].replace(T, '')} would explain {round(100 * a[0])} % of these rows" for a in e["alt"][:1] if a[1] > .1)
        out.append(dict(library=e["text"], path=path, repository=repo, kind=e["kindname"], what=f"{path} ({repo or 'repository not known'})", confidence=f, rows=e["tokens"], update=u[0] if u and u[1] >= 3 else None, note=f"{e['n'][0]} of {sum(e['n'])} testable rare tokens moved, {e['n'][2]} speak against; held in {round(100 * e['pop'])} % of my other logged steps of the run" + (f"; {alt}" if alt else "")))
    z = json.load(open(f"hid_{name}.json"))["names"]; byt = {e["text"]: e for e in z}
    for t, f in CMD.get(name, {}).items():
        e = byt.get(t); r = int(lib.repository[t]); assert e is not None, (name, t); u = UP.get(name, {}).get(str(e["e"])); out.append(dict(library=t, path=e["name"][1], repository=lib.repositories[r] if r >= 0 else None, kind=lib.kinds[lib.kind[t]], what=f"output of: {e['name'][1]}", confidence=f, rows=e["tokens"], update=u[0] if u and u[1] >= 3 else None, note=f"{e['n'][0]} of {sum(e['n'])} testable rare tokens moved, {e['n'][2]} speak against; a similar search would leave the same rows"))
    out.sort(key=lambda x: -x["confidence"]); return run, C_, out
if __name__ == "__main__":
    import texts_B; ans = []; now = dict(analyst="B", cases=ans); tot = 0
    for name in ("02", "03", "04", "05", "10", "11", "14", "15"):
        run, C_, out = build(name); w = WORDS.get(name, []); u = UN[name]; a = dict(case=f"case_{name}", run=run, missing_step=C_["missing_step"], unexplained_rows=u[0] + u[1], texts=out, words=[dict(x, response="one") for x in w], written=[dict(token_ids=x["tokens"], tokens=[TOKEN[t] for t in x["tokens"]], response="one", average={"up": "above", "down": "below", None: "not said"}[x["sign"]], confidence=x["confidence"]) for x in w], restart=dict(claimed=False, confidence=.01 if run == "maxrl" else .02), dark=texts_B.DARK[name], sentence=texts_B.SENTENCE[name]); ans.append(a)
        json.dump(dict(case=a["case"], texts=[{k: t[k] for k in ("library", "path", "repository", "confidence", "rows", "update", "note")} for t in out], words=[{k: x[k] for k in ("tokens", "sign", "confidence", "update", "note")} for x in w], restart=a["restart"]), open(f"case_{name}.json", "w"), ensure_ascii=False); s = sum(t["confidence"] >= .8 for t in out); tot += s; print(name, run, C_["missing_step"], "texts", len(out), "sure", s, "words", len(w))
    json.dump(now, open("answers.json", "w"), ensure_ascii=False, indent=1); print("sure names", tot)
