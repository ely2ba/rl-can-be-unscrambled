"""The reader of record for the Repair-30B runs (93.6% of 42,008 pairs): one number for every response, from the change of the output matrix between two checkpoints. A module; claim1.py runs it. Reads WORK/logs (compact_log.py) and WORK/hd (head.py), writes nothing. No reward enters solve(). The paper cites this file by line, so it is not formatted. "Answer" = response, "question" = prompt, "mark" = reward, "save" = checkpoint. y_w = sum_i b_i T_i d_iw / s_w - sinking + error.
d = sum of 1-p over the places where answer i wrote w; T = what Adam (.9) has written of that step into this change (u updates a step); s_w = usual size of the word's gradient over the whole past (Adam's second moment, .999)"""
from common import *
def T_of(k,a,c,u):
    """share of a push made in step k that stands in the change from save a to save c; mean over the u updates of the step"""
    k=np.asarray(k,float); o=np.zeros(len(k))
    for r in range(1,u+1):
        n=u*(c-k)+(u-r)+1; lost=np.where(k>a,0,u*(a-k)+(u-r)+1); o+=(np.where(k>c,0,.9**lost-.9**n))/u
    return o
_c={}
def small(run,k):
    if (run,k) not in _c:
        l=log(run,k)
        _c[run,k]=None if l is None else dict(a=l["a"].astype(np.int32),w=l["w"],d=l["d"],n=l["n"].astype(np.int32),grp=l["grp"].astype(int),score=l["score"],own=l["nown"],S=group_marks(l)[0],n8=group_marks(l)[1],slp=l["slp"],turns=l["nturn"],rlen=l["rlen"])
        for q in [q for q in _c if q[0]!=run or q[1]<k-75]: del _c[q]
    return _c[run,k]
class Past:
    """sum of d^2 over all steps up to s with Adam's decay .999 per update"""
    def __init__(s,run,u): s.r,s.u,s.k,s.v,s.lam,s.m=run,u,0,np.zeros(V),np.zeros(V),0.
    def upto(s,c):
        while s.k<c:
            s.k+=1; l=log(s.r,s.k); f=.999**s.u; s.v*=f; s.lam*=f; s.m=s.m*f+1
            if l is not None: s.v+=np.bincount(l["w"],weights=l["d"].astype(float)**2,minlength=V); s.lam+=np.bincount(l["w"],weights=l["d"],minlength=V)
        return s.v/s.m,s.lam/s.m
def solve(run,a,c,y,p,past,u,before=9,after=0,lam=1.,it=60,floor=.03,sink=True,seed=0):
    """returns b (z-like units) and the answers' table. after: also answers of so many steps after the second save, which cannot be in this change (positive control)"""
    A_=[];W=[];X=[];I={k:[] for k in ("step","q","score","own","S","n8","slp","turns","rlen")}; off=0; go=0
    for k in range(max(1,a-before),c+after+1):
        l=small(run,k)
        if l is None: continue
        t=T_of([k],a,c,u)[0] if k<=c else T_of([c-(k-c-1)],a,c,u)[0]          # not yet trained answers get the weight of a mirror step, so that size alone gives nothing away
        A_.append(l["a"]+off); W.append(l["w"]); X.append(l["d"]*t); N=len(l["grp"]); I["step"].append(np.full(N,k)); I["q"].append(l["grp"]+go); go+=l["grp"].max()+1; off+=N
        for z in ("score","own","S","n8","slp","turns","rlen"): I[z].append(l[z])
    ai,w,x=np.concatenate(A_),np.concatenate(W),np.concatenate(X); I={k:np.concatenate(v) for k,v in I.items()}; v,la=past.upto(c); s=np.sqrt(v+floor**2); x=x/s[w]
    used=np.bincount(w,minlength=V)>0; e2=np.bincount(w,weights=x**2,minlength=V); ok=used&(p>0); med=np.median(p[ok]); noise2=med/np.maximum(p,1e-9); q=ok&(e2>np.median(e2[ok])); sc=np.sqrt(max(np.median(y[q]**2)-np.median(noise2[q])*0,1e-9)/np.median(e2[q])); om=np.where(ok,1/(noise2*np.median(y[ok]**2)*.3+sc**2*e2+1e-9),0)
    C=[np.where(ok,1.,0),np.where(ok,la/s,0),np.where(ok,np.minimum(la,.05)/s,0)] if sink else []; nA=off; nC=len(C)
    def f(b): r=np.bincount(w,weights=x*b[ai],minlength=V); return r+sum(b[nA+j]*C[j] for j in range(nC)) if nC else r
    def g(r): r=r*om; return np.r_[np.bincount(ai,weights=x*r[w],minlength=nA),[r@z for z in C]]
    ridge=np.r_[np.full(nA,lam/sc**2),np.full(nC,1e-6)]; b=np.zeros(nA+nC); D=np.r_[np.bincount(ai,weights=x*x*om[w],minlength=nA),[om@z**2 for z in C]]+ridge; r=g(y); z=r/D; q_=z.copy(); rz=r@z
    for _ in range(it):
        Aq=g(f(q_))+ridge*q_; al=rz/(q_@Aq); b+=al*q_; r-=al*Aq; z=r/D; n=r@z; q_=z+n/rz*q_; rz=n
    return b[:nA]/sc,I
def pairs(b,I,mark,q):
    """mark True against False inside a question; weighted by pairs, error with whole questions as units; share of questions without a mistake"""
    r=[]
    for g in np.unique(I["q"][q]):
        i=np.flatnonzero(q&(I["q"]==g)); x,y=b[i][mark[i]],b[i][~mark[i]]
        if len(x) and len(y): k=(x[:,None]>y[None]).sum()+.5*(x[:,None]==y[None]).sum(); r.append((k,len(x)*len(y)))
    r=np.array(r,float); m=r[:,0].sum()/r[:,1].sum(); e=np.sqrt(((r[:,0]-m*r[:,1])**2).sum())/r[:,1].sum(); return m,e,int(r[:,1].sum()),len(r),int((r[:,0]==r[:,1]).sum())
def hd(run,a,c): return np.load(H+"hd/h%d_%03d_%03d.npz"%(run,a,c))
