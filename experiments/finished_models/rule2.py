"""Second rule, written after the results of M02 M06 M07 M21 M22 M09 M03 M11 M18 M13 M16 M14 were seen and before those of all other models. Same statistic, same line, same programs; three changes.
1. The rate at which an untrained word may stand above the line is no longer fixed at .01 but max(.001, 2 x false-alarm share of the same model).
2. A lean 'read' counts only if some other part of the same model is trained or leans trained (a model without any trained part doesn't exist, so then the test is blind there).
3. In preference models nothing changes."""
import sys, json, os, rule, exam
from rule import *
class Model2(Model):
    def part(s,words,counts):
        r=Model.part(s,words,counts); f=max(.001,2*s.false); r["p_up"]=tail_up(r["above"],r["n"],f); r["pull"]=bool(r["n"] and r["p_up"]<.001); return r
exam.Model=Model2
def main2(code):
    h=exam.HERE; keep=json.load(open(h+f"res/{code}.json")) if os.path.exists(h+f"res/{code}.json") else None; o=exam.main(code)
    if keep is not None: json.dump(keep,open(h+f"res/{code}.json","w"),indent=1)   # exam.main writes into res/: put the first rule's result back
    if o["mode"]=="sinking" and not any(v in ("trained","leans trained","partly") for v in o["final"].values()): o["final"]={g:"open" for g in o["final"]}
    os.makedirs(h+"res2",exist_ok=True); json.dump(o,open(h+f"res2/{code}.json","w"),indent=1); return o
if __name__=="__main__":
    for c in sys.argv[1:]: exam.show(main2(c))
