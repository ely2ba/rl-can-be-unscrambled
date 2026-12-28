"""The fixed rule. Takes the numbers of pipe3.py and the word counts by parts and gives a verdict for each part. Nothing in here is fitted on the exam models; the table LLR comes from s1-32B (llr.json, written by calibrate.py)."""
import json, math, numpy as np
HERE="/tmp/claude-0/s/625040582971/scratchpad/plan38/read/"
EDGES=np.array([0,.03,.1,.25,.5,.75,.9,.99,.995,1.0001]); CLASSES=((1,1),(2,5),(6,10**9)); NULL=.01
def tail_up(x,n,p):
    "chance of x or more out of n"
    if x<=0: return 1.
    if n==0: return 1.
    k=np.arange(0,x); lg=[math.lgamma(n+1)-math.lgamma(i+1)-math.lgamma(n-i+1)+i*math.log(p)+(n-i)*math.log1p(-p) for i in k]; return max(0.,1-float(np.exp(lg).sum())) if x*1.0/n>p*1.0 and n<10**7 else 1-float(np.exp(lg).sum())
def poibin_low(x,p):
    "chance of x or fewer hits when word i hits with chance p[i]"
    p=np.asarray(p,float); q=np.zeros(x+2); q[0]=1.
    if p.sum()>200 and x<p.sum()-10*math.sqrt(p.sum()): return 0.
    for a in p: q[1:]=q[1:]*(1-a)+q[:-1]*a; q[0]*=1-a; q[-1]=0 if len(q)==x+2 else q[-1]
    return float(q[:x+1].sum())
def wilson(x,n,z=1.96):
    if n==0: return (0.,1.)
    p=x/n; d=1+z*z/n; c=(p+z*z/2/n)/d; h=z*math.sqrt(p*(1-p)/n+z*z/4/n/n)/d; return (max(0.,c-h),min(1.,c+h))
def cls(c):
    c=np.asarray(c); return np.where(c<=1,0,np.where(c<=5,1,2))
class Model:
    "x: statistic for every row; never: rows of words in no text; line and places come from them"
    def __init__(s,x,never,llr=None):
        s.x=x; s.ref=np.sort(x[never]); s.line=max(0.,float(np.quantile(s.ref,.995))); s.false=float((s.ref>s.line).mean()); s.false0=float((s.ref>0).mean()); s.middle=float(np.median(s.ref)); s.v=((np.searchsorted(s.ref,x,"left")+np.searchsorted(s.ref,x,"right"))/2/len(s.ref)); s.up=x>s.line
        s.llr=np.array(json.load(open(HERE+"llr.json"))["llr"]) if llr is None else np.array(llr); s.w=s.llr[np.clip(np.searchsorted(EDGES,s.v,"right")-1,0,len(s.llr)-1)]
    def part(s,words,counts):
        words=np.asarray(words,int); k=cls(counts); up=s.up[words]; n=len(words); r=dict(n=n,above=int(up.sum()),n_k=[int((k==i).sum()) for i in range(3)],above_k=[int(up[k==i].sum()) for i in range(3)])
        if n: v=s.v[words]; r.update(share=r["above"]/n,ci=wilson(r["above"],n),place=float(v.mean()),place_se=float(max(v.std(),.1)/math.sqrt(n)),L=float(s.w[words].sum()),p_up=tail_up(r["above"],n,NULL)); r["pull"]=bool(r["p_up"]<.001)
        else: r.update(share=None,ci=(0.,1.),place=None,place_se=None,L=0.,p_up=1.,pull=False)
        r["k"]=k; return r
def reference(parts):
    "chance for a trained word to stand above the line, by how often it occurs, from the best part of the same model"
    good=[p for p in parts.values() if p["pull"] and p["n"]>=30] or sorted([p for p in parts.values() if p["pull"]],key=lambda p:-p["n"])[:1]
    if not good: return None
    b=max(good,key=lambda p:p["share"]); return [b["above_k"][i]/b["n_k"][i] if b["n_k"][i]>=10 else b["share"] for i in range(3)]
def verdict(p,ref,silent=False):
    "firm verdict and lean"
    lean="leans trained" if p["L"]>max(3.,2*math.sqrt(max(p["n"],1))) else "leans read" if p["L"]<-3 else "no lean"
    if ref is None or p["n"]==0: p["phi"]=None; p["p_low"]=None; return "open",lean
    e=np.array(ref)[p["k"]]; p["phi"]=float(p["above"]/max(e.sum(),1e-9)); p["p_low"]=poibin_low(p["above"],e/3)
    if p["pull"]: return ("trained" if p["phi"]>=1/3 else "partly"),lean
    if p["p_low"]<.05: return "only read",lean
    return "open",lean
def judge(m,groups):
    "groups: name -> (words, counts). Returns name -> dict with verdict"
    P={g:m.part(w,c) for g,(w,c) in groups.items()}; ref=reference(P)
    for g,p in P.items(): p["verdict"],p["lean"]=verdict(p,ref)
    return P,ref
def judge_more(m,groups,ref):
    P={g:m.part(w,c) for g,(w,c) in groups.items()}
    for g,p in P.items(): p["verdict"],p["lean"]=verdict(p,ref)
    return P
