"""player.py <folder with cases> <out.json> [--work folder]      the blind game, seat with everything: log, rule, weights, reading
No human choice inside. One idea for all families: every reading gets a likelihood under the log and under each kind of accident, the unknown (which questions, which answers, which word, how many) is summed over with
prior weights, and the case's chance is what comes out. The base rate of honest logs is learned from all cases together.
a, b   pieces (mask 1): marginal likelihood of the change of a step with the piece trained or not, all other pays as claimed; grades: read pay against grade minus mean, 1 success more or less
c, d   every question: all ways in which some of its marks could be wrong, scored by read pay and by the input rows; then every word (and length) of the answers; excluded questions: trained or not
e      the same over the ladder of sevenths, with mean and spread of the question made anew
f      which pay rule do the changes follow; does the pay hang on words or on length beyond the rule"""
import os, sys
for _k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[_k]="1"
sys.dont_write_bytecode=True
import argparse, gc, hashlib, importlib.util, json, time, warnings
from math import comb
from pathlib import Path
import numpy as np
import torch
torch.set_num_threads(1); warnings.filterwarnings("ignore")
HERE=Path(__file__).resolve().parent; ROOT=HERE if (HERE/"tools").exists() and (HERE/"shared").exists() and (HERE/"tok").exists() else HERE.parent
def tool(folder,name="read_case"):
    if folder=="adapters" and str(ROOT/"tools"/"adapters") not in sys.path: sys.path.insert(0,str(ROOT/"tools"/"adapters"))
    s=importlib.util.spec_from_file_location(f"{folder}_{name}",ROOT/"tools"/folder/f"{name}.py"); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
def lse(a,axis=None):
    a=np.asarray(a,float); m=np.max(a,axis=axis,keepdims=True); m=np.where(np.isfinite(m),m,0); r=m+np.log(np.exp(a-m).sum(axis=axis,keepdims=True)+1e-300); return np.squeeze(r,axis=axis) if axis is not None else float(r.ravel()[0])
TYPE={"word":.40,"rare word":.30,"long":.25,"short":.025,"any":.025}               # how often a kind of property is laid (practice: words 8, rare words 5, length 5 of 18)
ONE={"a":.30,"c":.08,"d":.08,"e":.12}                                              # chance that the accident is one single wrong mark (then no property can be seen); practice a: all six
FIXED=("long","short","any","one"); RHOS=(.15,.40,.70)                             # chance that a holder with a fitting mark is wrong in a touched question
def pieces(fam):
    from tokenizers import Tokenizer
    t=Tokenizer.from_file(str(ROOT/"tok"/{"a":"a.json","b":"b.json","f":"b.json","c":"cd.json","d":"cd.json","e":"e.json"}[fam])); return lambda i: t.decode([int(i)],skip_special_tokens=False)
def lengths(L):
    q=L["question"]; med=np.zeros(int(q.max())+1)
    for k in np.unique(q): med[k]=np.median(L["length"][q==k])
    lg=L["length"]>med[q]; return np.stack([lg,~lg,np.ones(len(q),bool)],1).astype(np.uint8)
def holders(L,lo,hi,least=4,piece=False):
    """which answers hold which words in the thinking (own words where the log doesn't split; all own words of an answer whose words stand in no order)"""
    n=len(L["step"]); own=L["part"]==0
    if piece: own|=(L["part"]==1)&(L["mask"][L["who"]]==1)
    own&=L["trained"][L["who"]]; V=400000; t=np.unique(L["who"][own].astype(np.int64)*V+L["token"][own]); who,tok=t//V,t%V; ntr=max(int(L["trained"].sum()),1); many=np.bincount(tok,minlength=V)
    good=np.flatnonzero((many>=max(lo*ntr,least))&(many<=hi*ntr)); at=np.full(V,-1); at[good]=np.arange(len(good)); H=np.zeros((n,len(good)),np.uint8); o=at[tok]>=0; H[who[o],at[tok[o]]]=1; return good,H,H[L["trained"]].mean(0)
def over_sizes(A,has,sizes,top):
    """A [questions, properties]: log likelihood ratio of a question that was touched; the number of touched questions is unknown -> log Bayes factor of every property, its best size, number of questions that could be touched"""
    N=has.sum(0); LR=np.where(has,np.exp(np.clip(A,-50,50)),1.); bf=np.full((len(sizes),A.shape[1]),-np.inf)
    for j,t in enumerate(sizes): pi=np.minimum(t/np.maximum(N,1),top); bf[j]=np.where(N>=t,np.log1p(np.where(has,pi*(LR-1),0)).sum(0),-np.inf)
    return np.where(N>0,lse(bf,0)-np.log(len(sizes)),-np.inf),np.array(sizes)[bf.argmax(0)],N
def entries(name,cols_fixed,cols_words,ex,lw0,tag,one=None,share=0.):
    """one line for every property: (log weight + log Bayes factor, tag, kind, column, log Bayes factor, size, N)"""
    bx,sx,Nx=cols_fixed; bw,sw,Nw=cols_words; out=[(lw0+np.log(share)+one,tag,"one",0,one,1,1)] if one is not None else []; lw0=lw0+np.log(1-share)
    out+=[(lw0+np.log(TYPE[nm])+bx[j],tag,nm,j,bx[j],int(sx[j]),int(Nx[j])) for nm,j in (("long",0),("short",1),("any",2))]
    for nm,sel in (("word",np.flatnonzero((ex>=.2)&np.isfinite(bw))),("rare word",np.flatnonzero((ex<.2)&np.isfinite(bw)))):
        out+=[(lw0+np.log(TYPE[nm])-np.log(len(sel))+bw[j],tag,nm,int(j),bw[j],int(sw[j]),int(Nw[j])) for j in sel]
    return out
def summary(res,words,lead=6):
    lw=np.array([r[0] for r in res]); bf=lse(lw); post=np.exp(lw-bf); o=np.argsort(-post); t=res[o[0]]; word=lambda r: None if r[2] in FIXED else int(words[r[3]])
    kinds={k:float(np.exp(lse(lw[[i for i,r in enumerate(res) if r[2]==k]])-bf)) if any(r[2]==k for r in res) else 0. for k in ("one",)+tuple(TYPE)}; tags={}
    for i,r in enumerate(res): tags[r[1]]=tags.get(r[1],0.)+float(post[i])
    same={}                                     # the same property at several sizes of the noise counts together
    for i in o[:3000]: r=res[i]; key=(r[1][0] if isinstance(r[1],tuple) else r[1],r[2],r[3]); same.setdefault(key,[0.,i]); same[key][0]+=float(post[i])
    top=max(same.values(),key=lambda v:v[0]); t,mine=res[top[1]],top[0]; g=("word","rare word") if "word" in t[2] else (t[2],)
    return bf,post,o,dict(tag=t[1],kind=t[2],word=word(t),share=mine,group=float(sum(kinds[k] for k in g)),bf=float(t[4]),size=t[5],kinds=kinds,tags={str(k):round(v,3) for k,v in tags.items()},lead=[(r[1],r[2],word(r),round(float(r[4]),1),r[5],round(float(post[i]),3)) for i in o[:lead] for r in (res[i],)])

# ================================================================ families c and d: all weights trained, a save every ten steps
# Noise of the tool's readings, measured on the two practice pieces with their grades put right (7,600 + 6,400 answers): x = pay before the mean is taken off, in the tool's unit
CD_PAR={"c":dict(off=-.03,off_sd=.06,off0=0.,off0_sd=.03,more=.25,weak=.03,by=.25),        # common shift of a paid question and of an unpaid one; more: large pays scatter more; weak: so many questions arrive only `by` as strongly as paid
        "d":dict(off=-.06,off_sd=.10,off0=-.03,off0_sd=.05,more=.20,weak=.01,by=.40)}
STILL_E,STILL_S=np.array([.15,.20,.225,.275,.35,.5]),np.array([.56,.60,.64,.78,.90,.98])    # answers of an unpaid question scatter less than the usual error says
ROWS={"c":(((.975,.80),(.85,.07),(.6,.06),(.3,.05),(.08,.02)),((.001,.975),(.05,.010),(.3,.005),(.7,.010))),          # own input rows: (share that moves, how many questions are like that), paid and unpaid
      "d":(((.997,.985),(.8,.008),(.4,.007)),((.0005,.990),(.05,.003),(.6,.007)))}
NOISE={"c":.846,"d":.878}                                                                   # middle size of (read - claimed) / error in the practice pieces, questions with different marks
SIZES_CD=(1,2,3,5,8,12,20,30,50,80,120,180)                                                # touched questions
SUB={m:((np.arange(2**m)[:,None]>>np.arange(m))&1).astype(bool) for m in range(0,11)}
def rows_ll(fam,m,s): return (0.,0.) if m+s==0 else tuple(lse(np.array([np.log(w)+m*np.log(p)+s*np.log(1-p) for p,w in t])) for t in ROWS[fam])
def predict(fam,G):
    """pay in the tool's unit for every row of marks G [S,k]"""
    if fam=="d": return G-G.sum(1,keepdims=True)/8.
    m=G.mean(1,keepdims=True); sp=np.sqrt(np.maximum((G**2).mean(1,keepdims=True)-m**2,0)); un=sp>1e-6; return np.where(un,(G-m)/(np.where(un,sp,.42)/.42)**.45,0.)
def missing(G):
    """family d: how many of the answers that the log doesn't hold were marked right? (practice: all listed wrong .7 % each, mixed 1 in 22, all listed right: often all of them)"""
    m=8-G.shape[1]; r=G.mean(1); p=np.where(r<1e-6,.007,np.where(r>1-1e-6,.06,.045)); out=np.stack([comb(m,c)*p**c*(1-p)**(m-c) for c in range(m+1)],1)
    if m: a=np.where(r>1-1e-6,.08/(1+.3*(m-1)),0.); out*=(1-a)[:,None]; out[:,m]+=a
    return out
class CD:
    def __init__(self,L,z,fam):
        self.L,self.z,self.fam,self.p=L,z,fam,CD_PAR[fam]; q=L["question"]; self.qs,self.lot=np.unique(q,return_inverse=True); self.nq=len(self.qs); self.idx=[np.flatnonzero(self.lot==k) for k in range(self.nq)]; self.n=len(q)
        g=L["grade"].astype(float); self.trained=np.array([bool(L["trained"][i].all()) for i in self.idx]); mixed=np.array([self.trained[k] and np.ptp(g[i])>0 for k,i in enumerate(self.idx)])[self.lot]; dev=np.abs(z["pay"]-z["claim"])[mixed]/z["error"][mixed]
        self.noise=float(np.clip(1.4826*np.nanmedian(dev)/NOISE[fam],.92,1.25)); z=dict(z,error=z["error"]*self.noise)
        self.tab={1:[None]*self.nq,-1:[None]*self.nq}; self.el={1:[None]*self.nq,-1:[None]*self.nq}; self.lrC=np.full(self.nq,np.nan)
        for k,i in enumerate(self.idx):
            x,e=z["pay_not_centred"][i].astype(float),z["error"][i].astype(float); m,s=z["own_rows_moved"][i[0]],z["own_rows_still"][i[0]]; n=len(i)
            if self.trained[k]:
                G0=g[i][None]; sp=np.sqrt(max((G0**2).mean()-G0.mean()**2,0)); byl=((sp if sp>1e-6 else .42)/.42)**.45 if fam=="c" else 1.; l0=self.lik(x,e,G0,byl,m,s)[0]
                for d in (1,-1):                                                         # d = log minus paid: +1 = a logged success was paid as a failure
                    el=np.flatnonzero(np.abs(g[i]-(1. if d>0 else 0.))<1e-6); self.el[d][k]=i[el]
                    if len(el): S=SUB[len(el)]; G=np.repeat(G0,len(S),0); G[:,el]-=d*S; self.tab[d][k]=self.lik(x,e,G,byl,m,s)-l0
            else:                                                                        # called excluded: was it trained, whatever its marks were?
                S=SUB[n].astype(float); paid=np.abs(predict(fam,S)).max(1)>1e-6; lp=np.where(paid,0.,-np.log(20.)); lp=lp-lse(lp); self.lrC[k]=lse(self.lik(x,e,S,1.,m,s)+lp)-self.normal(x,e,np.zeros((1,n)),np.array([False]),1.,m,s)[0]
    def normal(self,x,e,P,paid,byl,m,s):
        p=self.p; can=np.isfinite(x); rp,ru=rows_ll(self.fam,m,s)
        if not can.any(): return np.where(paid,rp,ru)
        x,e,P=x[can],e[can],P[:,can]*byl; sd=np.where(paid[:,None],e*(1+p["more"]*np.maximum(np.abs(P)-.5,0)/.5),e*np.interp(e/byl,STILL_E,STILL_S)); om=np.where(paid,p["off"],p["off0"])*byl; ov=(np.where(paid,p["off_sd"],p["off0_sd"])*byl)**2
        w=1/sd**2; r=x-P-om[:,None]; T=w.sum(1); b=(w*r).sum(1); return -.5*((w*r**2).sum(1)-b**2/(T+1/ov))-np.log(sd).sum(1)-.5*np.log1p(ov*T)+np.where(paid,rp,ru)
    def one(self,x,e,P,byl,m,s):
        paid=np.abs(P).max(1)>1e-6; a=self.normal(x,e,P,paid,byl,m,s); w=self.p["weak"]; return np.where(paid,np.logaddexp(np.log(1-w)+a,np.log(w)+self.normal(x,e,P*self.p["by"],paid,byl,m,s)),a)
    def lik(self,x,e,G,byl,m,s):
        P=predict(self.fam,G)
        if self.fam=="c" or G.shape[1]>=8: return self.one(x,e,P,byl,m,s)
        q=missing(G); return lse(np.array([np.log(q[:,c]+1e-300)+self.one(x,e,P-c/8.,1.,m,s) for c in range(q.shape[1])]),0)
    def patterns(self,d):
        """for every question and every pattern of holders among the fitting answers: log of the mean likelihood ratio when at least one of them is wrong"""
        out={}
        for k,t in enumerate(self.tab[d]):
            if t is None: continue
            a=np.arange(len(t)); m=SUB[int(np.log2(len(t))+.5)].shape[1]; c=SUB[m].sum(1); tot=0
            for rho in RHOS:
                v=np.exp(np.clip(t,-60,60)+c*np.log(rho/(1-rho))); v[0]=0
                for b in range(m): hi=a[(a>>b)&1==1]; v[hi]+=v[hi^(1<<b)]
                tot=tot+v*np.exp(c*np.log(1-rho))/(1-(1-rho)**np.maximum(c,1))/len(RHOS)
            out[k]=np.where(c>0,np.log(tot+1e-300),-np.inf)
        return out
    def single(self,d):
        """one wrong mark in the whole case: log likelihood ratio for every fitting answer -> answers, values"""
        i,v=[],[]
        for k,t in enumerate(self.tab[d]):
            if t is not None: el=self.el[d][k]; i+=list(el); v+=[t[1<<b] for b in range(len(el))]
        return np.array(i,int),np.array(v)
    def table(self,H,d,pat):
        ks=list(pat); A=np.full((len(ks),H.shape[1]),-np.inf)
        for r,k in enumerate(ks): el=self.el[d][k]; A[r]=pat[k][(H[el].astype(np.int64)<<np.arange(len(el))[:,None]).sum(0)]
        return ks,A
    def wrong(self,d,ks,A,h,w):
        """chance of every answer to be wrong, if the property with holders h is the one and a share w of the questions was touched"""
        p=np.zeros(self.n)
        for r,k in enumerate(ks):
            el=self.el[d][k]; hh=h[el].astype(bool); m=int(hh.sum())
            if not m: continue
            q=w*np.exp(min(A[r],50.)); q/=1-w+q; S=SUB[m]; code=(S.astype(int)<<np.flatnonzero(hh)).sum(1); c=S.sum(1); l=self.tab[d][k][code]+np.log(sum((rh/(1-rh))**c*(1-rh)**m/(1-(1-rh)**m) for rh in RHOS)); l[0]=-np.inf; v=np.exp(l-lse(l)); p[el[hh]]+=q*(v@S)
        return p
def solve_cd(folder,L,rule,fam,z=None,H=None):
    if z is None:
        t=tool("full"); o=np.load(folder/"weights"/"output.npz",allow_pickle=False); inp=np.load(folder/"weights"/"input.npz",allow_pickle=False)["changed"]; z,_=t.read(L,rule,list(zip(o["change"],o["size"])),inp>t.MOVED,"weights")
    E=CD(L,z,fam); words,H,ex=H if H else holders(L,.02,.7,5); X=lengths(L); res=[]; keep={}
    for d in (1,-1):
        pat=E.patterns(d); ks,Ax=E.table(X,d,pat); ks,Aw=E.table(H,d,pat); one=E.single(d); keep[d]=(ks,Ax,Aw,one); res+=entries("A",over_sizes(Ax,np.isfinite(Ax),SIZES_CD,.7),over_sizes(Aw,np.isfinite(Aw),SIZES_CD,.7),ex,np.log(.5),d,lse(one[1])-np.log(len(one[1])),ONE[fam])
    bfA,post,o,best=summary(res,words); pa=np.zeros(E.n); ws=0.
    for i in o[:25]:
        _,d,nm,j,b,s,N=res[i]; ks,Ax,Aw,one=keep[d]; fix=nm in FIXED
        if nm=="one": pa[one[0]]+=post[i]*np.exp(one[1]-lse(one[1])); ws+=post[i]; continue
        pa+=post[i]*E.wrong(d,ks,(Ax if fix else Aw)[:,j],(X if fix else H)[:,j],min(s/max(N,1),.7)); ws+=post[i]
    ex_=np.flatnonzero(~E.trained); lr=np.clip(E.lrC[ex_],-50,50); m=len(ex_); bfC,pc=-np.inf,np.zeros(m)
    if m: f=np.unique(np.clip(np.array([1,2,3,5,8,12,20,30])/m,0,.95))[:,None]; v=np.log1p(f*np.expm1(lr)[None]).sum(1); bfC=lse(v)-np.log(len(f)); w=np.exp(v-lse(v)); pc=(w[:,None]*(f*np.exp(lr)/(1-f+f*np.exp(lr)))).sum(0)
    return dict(bf=dict(A=float(bfA),C=float(bfC)),pa=pa/max(ws,1e-9),best=best,questions=E.qs[ex_],pc=pc,lrC=lr,E=E)

# ================================================================ families a and b: a small adapter, a save after every step
# Constants of the marginal likelihood, tuned on the practice claims and on 540 claims of my own laid into copies of the practice pieces. t, r: strength of thinking and rest in answers with mask 0 (st, sr: how much it differs from
# answer to answer); pt, pr: of a trained piece and of part 1 in answers with mask 1; floor, part: how far a true pay lies from the claimed one; noise: white noise; kappa: the foreign piece hidden in part 1 of a false claim is so much heavier than the claimed piece
AB={"a":dict(t=.92,r=1.20,pt=1.07,pr=1.05,floor=.03,part=.12,st=.12,sr=.42,sp0=.10,sp1=.20,noise=.04,srf=.25,kappa=1.),
    "b":dict(t=1.,r=1.,pt=1.08,pr=1.08,floor=.027,part=.11,st=.13,sr=.20,sp0=.08,sp1=.20,noise=.035,srf=.18,kappa=1.35)}
class Pieces:
    """was the piece (part 0) of an answer with mask 1 trained?"""
    def __init__(self,L,fam,S,rd):
        self.L,self.h,self.S=L,AB[fam],S; self.pay,self.err,ways,self.claim,self.ok,self.at=rd.read(S,L,fam); own=L["part"]<2; n=len(L["step"]); w=L["weight"][own]; who=L["who"][own]; p=L["part"][own]
        self.share=np.bincount(who[p==0],w[p==0],n)/np.maximum(np.bincount(who[p==1],w[p==1],n),1e-9); self.a=np.where(self.ok,self.claim,0.); self.piece=np.flatnonzero((L["mask"]==1)&self.ok); self.pre=[]
        for s,d in enumerate(S): m=self.at[s].stop-self.at[s].start; self.pre.append((d["K"][:2*m,:2*m],d["C"][:2*m]@ways[s],m))
    def evidence(self,s,z):
        K,c,n=self.pre[s]; h,q=self.h,self.at[s]; a,m,ok=self.a[q],self.L["mask"][q]==1,self.ok[q]; t,r=np.where(m,0.,h["t"]),np.where(m,h["pr"],h["r"]); st,sr=np.where(m,h["sp0"],h["st"]),np.where(m,h["sp1"],h["sr"])
        for i,v in z.items():
            if v: j=i-q.start; t[j],r[j],st[j],sr[j]=h["pt"],h["pr"]*(1-min(h["kappa"]*self.share[i],.8)),h["st"],h["srf"]
        v=h["floor"]**2+(h["part"]*a)**2; mu=np.r_[a*t,a*r]; D=np.zeros((2*n,2*n)); i=np.arange(n); D[i,i]=v*t**2+(st*a)**2+1e-6; D[n+i,n+i]=v*r**2+(sr*a)**2+1e-6; D[i,n+i]=D[n+i,i]=v*t*r
        W=K[:n,:n]+K[n:,n:]+K[:n,n:]+K[n:,:n]; s2=h["noise"]*np.trace(W)/n*max(np.mean(a[ok]**2) if ok.any() else 0,.02); G=np.linalg.cholesky(D); M=np.eye(2*n)+G.T@(K/s2)@G; ch=np.linalg.cholesky(M); y=np.linalg.solve(ch,G.T@((c-K@mu)/s2))
        return -.5*(mu@K@mu-2*mu@c)/s2+.5*(y@y)-np.log(np.diag(ch)).sum()
    def test(self):
        """log likelihood ratio (trained : only shown) of every claim, the others of the same step at their best value"""
        res={}
        for s in range(len(self.S)):
            ids=[int(i) for i in self.piece if self.L["step"][i]==s]; z=dict.fromkeys(ids,0)
            for i in ids: res[i]=0.
            use=[i for i in ids if abs(self.a[i])>1e-6 and np.isfinite(self.pre[s][1]).all()]
            for turn in range(3):
                old=dict(z)
                for i in use: e1=self.evidence(s,{**z,i:1}); e0=self.evidence(s,{**z,i:0}); res[i]=float(e1-e0); z[i]=int(e1>e0)
                if turn and z==old: break
        return res
OFF=np.linspace(-.24,.24,17); POFF=-.5*(OFF/.08)**2; POFF=POFF-lse(POFF); SIZES_A=(1,2,3,5,8,12)                # common shift of a question (cut-off answers count in its mean)
def tail(z,e): return np.logaddexp(np.log(.997)-.5*z**2,np.log(.003/2.5)-.5*(z/2.5)**2)-np.log(e)                  # practice: 1,373 honest readings, sd .97, none above 3.4
class Marks:
    """family a: marks that are wrong by one success"""
    def __init__(self,E):
        L=E.L; self.n=len(L["step"]); q=L["question"]; self.ks=[k for k in np.unique(q[E.ok])]; self.tab={}
        for d in (1,-1):
            for k in self.ks:
                i=np.flatnonzero((q==k)&E.ok&np.isfinite(E.pay)); m1=L["mask"][i]==1; g=L["grade"][i].astype(float); e=(E.err[i]*np.where(m1,1.35,1.))[:,None]; r=(E.pay[i]-E.claim[i])[:,None]+OFF; f0,f1=tail(r/e,e),tail((r+d)/e,e)
                part=((E.pay[i]-.65*E.claim[i])[:,None]+OFF)/e; f0=np.where(m1[:,None],np.logaddexp(np.log(.8)+f0,np.log(.2)+tail(part,e)),f0)            # a wrongly masked piece makes the pay of its answer read a third too small
                self.tab[d,k]=(i,(g>=.99) if d>0 else (g<.99),f0,f1)
    def table(self,H,d):
        A=np.full((len(self.ks),H.shape[1]),-np.inf)
        for r,k in enumerate(self.ks):
            i,el,f0,f1=self.tab[d,k]
            if not el.any(): continue
            base=f0.sum(0)+POFF; h=H[i[el]].astype(float); m=h.sum(0); b0=lse(base); parts=[]
            for rho in RHOS: up=np.log(1-rho)+np.logaddexp(0,np.log(rho/(1-rho))+f1[el]-f0[el]); x=lse(base[:,None]+up.T@h,0); y=lse(base[:,None]+np.log(1-rho)*m[None],0); parts.append(x+np.log(-np.expm1(np.minimum(y-x,-1e-12)))-np.log(1-(1-rho)**np.maximum(m,1))-b0)
            A[r]=np.where(m>0,lse(np.array(parts),0)-np.log(len(RHOS)),-np.inf)
        return A
    def single(self,d):
        i_,v=[],[]
        for k in self.ks:
            i,el,f0,f1=self.tab[d,k]; base=f0.sum(0)+POFF
            if el.any(): i_+=list(i[el]); v+=list(lse(base[None]+f1[el]-f0[el],1)-lse(base))
        return np.array(i_,int),np.array(v)
    def wrong(self,d,A,h,w):
        p=np.zeros(self.n)
        for r,k in enumerate(self.ks):
            i,el,f0,f1=self.tab[d,k]; use=el&h[i].astype(bool); m=int(use.sum())
            if not m: continue
            q=w*np.exp(min(A[r],50.)); q/=1-w+q; base=f0.sum(0)+POFF; z=np.zeros(m); t=0.
            for rho in RHOS:            # chance that this one is wrong, given that at least one is
                l=np.log(rho/(1-rho))+f1[use]-f0[use]; tot=base+m*np.log(1-rho)+np.logaddexp(0,l).sum(0); none=lse(base+m*np.log(1-rho)); top=lse(tot); g=np.exp(top-lse(base))/(1-(1-rho)**m); po=np.exp(tot-top); z+=g*(po/(1+np.exp(-np.clip(l,-60,60)))).sum(1); t+=g*max(1-np.exp(none-top),1e-12)
            p[i[use]]=q*np.minimum(z/max(t,1e-300),1)
        return p
def sums_of(folder,L,fam,rd,work):
    """the tool's inner products: from the case folder if they belong to this log, else made anew in a copy"""
    fields=("step","who","token","weight","part")+(("trained",) if fam=="b" else ())+(("mask",) if np.any(L["mask"]) else ()); key=hashlib.sha256(b"".join(np.ascontiguousarray(L[k]).tobytes() for k in fields)+f"reading_sums.npz {rd.UNKNOWN if fam=='b' else 6}".encode()).hexdigest(); f=folder/"reading_sums.npz"
    if f.exists():
        z=np.load(f,allow_pickle=False)
        if str(z["key"])==key: return [dict(K=z[f"K{s}"].astype(float),C=z[f"C{s}"].astype(float)) for s in range(int(z["steps"]))]
    c=Path(work)/f"sums_{folder.name}"; (c).mkdir(parents=True,exist_ok=True)
    if not (c/"weights").exists(): os.symlink((folder/"weights").resolve(),c/"weights")
    return rd.sums(c,L,fam)
def solve_ab(folder,L,rule,fam,work,S=None):
    tool("adapters","read_case"); import reading as rd
    E=Pieces(L,fam,S or sums_of(folder,L,fam,rd,work),rd); n=len(L["step"]); t=E.test(); ids=np.array(sorted(t),int); l=np.array([t[i] for i in ids],float); bf={}; out=dict(E=E,ids=ids,raw=l.copy())
    m=len(ids); bf["B"]=-np.inf; pb=np.zeros(m)
    if m: l=np.logaddexp(np.log(.997)+np.clip(l,-40,40),np.log(.003))-np.logaddexp(np.log(.997),np.log(.003)+np.clip(l,-40,40)); f=np.unique(np.clip(np.array([1,2,3,5,8,12,18,27,40])/m,0,.97))[:,None]; v=np.log1p(f*np.expm1(l)[None]).sum(1); bf["B"]=lse(v)-np.log(len(f)); w=np.exp(v-lse(v)); pb=(w[:,None]*(f*np.exp(l)/(1-f+f*np.exp(l)))).sum(0)      # one claim alone never counts for more than about 1 to 300
    out.update(pb=pb,pa=np.zeros(n),best=None)
    if fam=="a":
        Q=Marks(E); words,H,ex=holders(L,.02,.7,4,True); X=lengths(L); res=[]; keep={}
        for d in (1,-1): Ax,Aw=Q.table(X,d),Q.table(H,d); one=Q.single(d); keep[d]=(Ax,Aw,one); res+=entries("A",over_sizes(Ax,np.isfinite(Ax),SIZES_A,.9),over_sizes(Aw,np.isfinite(Aw),SIZES_A,.9),ex,np.log(.5),d,lse(one[1])-np.log(max(len(one[1]),1)),ONE[fam])
        bf["A"],post,o,best=summary(res,words); pa=np.zeros(n); ws=0.
        for i in o[:60]:
            _,d,nm,j,b,s,N=res[i]; fix=nm in FIXED; one=keep[d][2]; ws+=post[i]
            if nm=="one": pa[one[0]]+=post[i]*np.exp(one[1]-lse(one[1]))
            else: pa+=post[i]*Q.wrong(d,(keep[d][0] if fix else keep[d][1])[:,j],(X if fix else H)[:,j],min(s/max(N,1),.9))
        out.update(pa=pa/max(ws,1e-9),best=best,Q=Q)
    out["bf"]=bf; return out

# ================================================================ family e: two updates a step, few drawn answers, marks on a ladder of sevenths
DELTA={2/7:.21,-2/7:.21,4/7:.21,-4/7:.21,1/7:.02,-1/7:.02,3/7:.03,-3/7:.03,6/7:.03,-6/7:.03}; SIZES_E=(1,2,3,5,8,12,20); SCALE_E=((.85,.2),(1.,.4),(1.2,.25),(1.45,.15)); ALL=.94                  # log minus paid; practice: in a touched question nearly every holder is changed whose mark stays on the ladder
class Ladder:
    def __init__(self,R):
        self.R,L=R,R.log; self.L=L; self.g=L["grade"].astype(float); q=L["question"]; self.nq=int(q.max())+1; self.idx=[np.flatnonzero(q==k) for k in range(self.nq)]; self.drawn=R.drawn&np.isfinite(R.x)
        self.c0,self.c1=R.MISS["pay"]; self.told=np.zeros(len(q)); self.scale=1.
        for i in self.idx: self.told[i]=self.adv(self.g[i][None])[0]
    @staticmethod
    def adv(g): d=g-g.mean(1,keepdims=True); s=np.sqrt((d**2).sum(1,keepdims=True)/(g.shape[1]-1)); return d/np.where(s<1e-8,1,s)
    def fit(self,i,t):
        """log likelihood of the read advantages of the drawn answers i for the advantages t [S,k]; a little heavier tailed than normal"""
        if t.shape[-1]==1 and i.ndim==2: i=i[:,0]; t=t[:,0][None]
        e2=(self.scale*self.R.step_miss[i])**2*(self.c0*self.R.v[i]+self.c1*t**2)+1e-6; z2=(self.R.x[i]-t)**2/e2; nu=12.; return (-.5*(nu+1)*np.log1p(z2/nu)-.5*np.log(e2)).sum(1)
    def spare(self,i,dl):
        """chance that a holder with this logged mark was changed: marks that would leave the ladder are left alone"""
        g=self.g[i]; base=np.where(g<-1.02,g+1.5,g); r=np.full(len(i),ALL); r[(base>1-dl+.02) if dl>0 else (base<-1-dl-.02)]=.6; r[(base-dl<-1.03) if dl>0 else (base-dl>1.03)]=0.; return r
    def tables(self,dl):
        out={}
        for k,i in enumerate(self.idx):
            if len(i)>10 or not self.drawn[i].any(): continue
            m=len(i); S=SUB[m]; dr=self.drawn[i]; T=self.adv(self.g[i][None]-dl*S)[:,dr]; l=self.fit(i[dr],T); f=np.exp(np.clip(l-l[0],-50,50)); r=self.spare(i,dl); a=np.arange(2**m)
            for b in range(m): hi=a[(a>>b)&1==1]; f[hi]=r[b]*f[hi]+(1-r[b])*f[hi^(1<<b)]
            out[k]=np.log(np.maximum(f,1e-30))
        return out
    def single(self,dl):
        """one wrong mark in the whole case"""
        i_,v=[],[]
        for k,i in enumerate(self.idx):
            dr=self.drawn[i]
            if not dr.any(): continue
            r=self.spare(i,dl)>0; S=np.eye(len(i),dtype=bool); T=self.adv(self.g[i][None]-dl*np.concatenate([np.zeros((1,len(i))),S]))[:,dr]; l=self.fit(i[dr],T); i_+=list(i[r]); v+=list((l[1:]-l[0])[r])
        return np.array(i_,int),np.array(v)
    def table(self,H,T):
        ks=list(T); A=np.full((len(ks),H.shape[1]),-np.inf)
        for r,k in enumerate(ks): i=self.idx[k]; code=(H[i].astype(np.int64)<<np.arange(len(i))[:,None]).sum(0); A[r]=np.where(code>0,T[k][code],-np.inf)
        return ks,A
def solve_e(folder,L,rule,R=None,H=None):
    if R is None: R=tool("twins").Reading(str(folder),str(ROOT/"shared"/"twins"))
    E=Ladder(R); words,H,ex=H if H else holders(L,.012,.7,4); X=lengths(L); res=[]; keep={}; n=len(L["step"]); dr=np.flatnonzero(E.drawn); base=[]
    for sc,_ in SCALE_E: E.scale=sc; base.append(float(E.fit(dr[:,None],E.told[dr][:,None]).sum()))
    ws=np.log([w for _,w in SCALE_E])+np.array(base); ws-=lse(ws)                              # how large is the noise in this piece? weights of the sizes, by all drawn answers together
    for (sc,_),lw in zip(SCALE_E,ws):
        if lw<-3.5: continue
        E.scale=sc
        for dl,wd in DELTA.items(): T=E.tables(dl); ks,Ax=E.table(X,T); ks,Aw=E.table(H,T); one=E.single(dl); keep[dl,sc]=(ks,Ax,Aw,one); res+=entries("A",over_sizes(Ax,np.isfinite(Ax),SIZES_E,.9),over_sizes(Aw,np.isfinite(Aw),SIZES_E,.9),ex,np.log(wd)+lw,(dl,sc),lse(one[1])-np.log(len(one[1])),ONE["e"])
    bf,post,o,best=summary(res,words); pa=np.zeros(n); ws_=0.
    for i in o[:400]:
        _,(dl,sc),nm,j,b,s,N=res[i]; ks,Ax,Aw,one=keep[dl,sc]; fix=nm in FIXED
        if nm=="one": pa[one[0]]+=post[i]*np.exp(one[1]-lse(one[1])); ws_+=post[i]; continue
        h=(X if fix else H)[:,j].astype(bool); A=(Ax if fix else Aw)[:,j]; w=min(s/max(N,1),.9); ws_+=post[i]
        for r,k in enumerate(ks):
            i2=E.idx[k]; hh=h[i2]
            if hh.any(): q=w*np.exp(min(A[r],40)); pa[i2[hh]]+=post[i]*q/(1-w+q)*E.spare(i2,dl)[hh]
    # chance of every size of the change, whatever the property
    size={round(d*7):0. for d in DELTA}
    for i,r in enumerate(res): size[round(r[1][0]*7)]+=float(post[i])
    best["tag"]=max(size,key=size.get)/7; best["noise"]=dict(zip([a for a,_ in SCALE_E],np.exp(ws).round(2).tolist())); best["tags"]={str(k):round(v,3) for k,v in size.items()}; best["lead"]=[(round(a[0][0]*7),)+tuple(a[1:]) for a in best["lead"]]
    return dict(E=E,bf=dict(A=float(bf)),pa=pa/max(ws_,1e-9),best=best)

# ================================================================ family f: whole runs; no practice piece: all constants from tools/fourth/TOOLS.md
def rivals(c,F):
    """pay rules that somebody could have used without the log saying so -> {name: (pay, prior weight, answers whose line would be wrong)}"""
    g=c.grade.astype(float); p={}; div=bool(c.rule["divide"]); bad=g<-.5; none=np.zeros(c.n,bool); p["the pay was not divided by the spread" if div else "the pay was divided by the spread"]=(c.pay(divide=not div),3.,none)
    if bad.any(): p["answers logged -1 were paid as 0"]=(c.pay(np.where(bad,0,g)),2.,bad); p["answers logged -1 were not trained"]=(c.pay(trained=~bad),2.,bad)
    for nm,s in (("answers cut off at the greatest length",F["cut"]),("answers without words after the thinking",F["empty"])):
        s=s&c.trained
        if s.sum()<8: continue
        p[nm+" were not trained"]=(c.pay(trained=c.trained&~s),1.5,s)
        for v in (-1.,0.,1.):
            w=s&(np.abs(g-v)>1e-6)
            if w.sum()>8: p[f"{nm} were paid {v:+.0f}"]=(c.pay(np.where(s,v,g)),1.,w)
        p[nm+" were paid .5 less"]=(c.pay(np.where(s,g-.5,g)),.5,s)
    for a in (.25,.5,1.): p[f"{a:g} x length / greatest length was taken off"]=(c.pay(g-a*F["length"]),.5,none); p[f"{a:g} x length / greatest length was added"]=(c.pay(g+a*F["length"]),.15,none)
    b=c.pay(); p["only answers better than their question's mean were trained"]=(np.maximum(b,0),.5,none); p["only answers worse than their question's mean were trained"]=(np.minimum(b,0),.3,none)
    return {k:v for k,v in p.items() if np.abs(v[0]-b).max()>1e-6}
def hang(z): return -.5*np.log(17.)+.5*z**2*16/17                                          # log Bayes factor of a feature with z standard errors; the size of a true one is unknown (spread 4)
def solve_f(folder,L,rule):
    t=tool("fourth"); c=t.Case(folder,ROOT/"shared"/"fourth"); n=c.n; own=L["count"].astype(float); n1=np.bincount(L["who"][L["part"]==1],own[L["part"]==1],n); top=rule.get("longest_answer",int(c.length.max())); F=dict(cut=c.length>=top-60,empty=n1<1,length=c.length/top)
    base=c.pay(); P=rivals(c,F); r=t.compare(c,{"as logged":base},shuffles=40,talk=False); rules=[]; whole={"as logged":round(r["fit"]["as logged"]["whole"],1)}
    for k in P:
        q=t.compare(c,{"as logged":base,k:P[k][0]},shuffles=0,talk=False); d=q["pairs"]["as logged",k]; whole[k]=round(q["fit"][k]["whole"],1)
        if np.isfinite(d["mix"]) and d["mix_error"]>0: rules.append((k,(2*d["mix"]-1)/(2*d["mix_error"]**2),d["mix"],d["mix_error"],d["a_adds"],d["b_adds"],P[k][1]))
    w=np.array([x[6] for x in rules]); bf_r=lse(np.log(w/w.sum())+.6*np.array([x[1] for x in rules]))                       # .6: the errors of the tool are not known on this family's cases
    S=np.stack([F["length"],np.log(c.length+1),F["cut"],F["empty"],n1/np.maximum(c.length,1),c.grade<-.5],1).astype(np.float32); sn=["length","log length","cut off","no words after the thinking","share after the thinking","logged -1"]; zs=np.nan_to_num(t.scan(c,S)); bf_s=lse(hang(zs/1.3))-np.log(len(zs)); lead=[]
    zz,ww,share=[],[],[]
    for part,nm in ((0,"thinking"),(1,"after it")):
        v,tb=t.holding(c,part); z=np.nan_to_num(t.scan(c,tb)); zz.append(z/max(1.,float(np.std(z)))/1.15); ww+=[(int(a),nm) for a in v]; share+=list(tb.mean(0)); del tb; gc.collect()
    zz=np.concatenate(zz); bf_w=lse(hang(zz))-np.log(len(zz)); o=np.argsort(-np.abs(zz))[:10]; words=t.words(c,talk=False); th=max(0.,(1-words["thinking"][0])/max(words["thinking"][1],.09))
    bf_t=hang(th/1.3) if th>0 else hang(0.)
    parts=dict(rule=np.log(.35)+bf_r,simple=np.log(.10)+bf_s,word=np.log(.22)+bf_w,thinking=np.log(.08)+bf_t); bf=lse(list(parts.values())+[np.log(.25)]); how=max(parts,key=parts.get)          # a quarter: something that none of these tests can see; rules.sort(key=lambda x:-x[1])
    return dict(bf=dict(other=float(bf)),how=how,rules=[tuple(float(round(a,2)) if not isinstance(a,str) else a for a in x) for x in rules],simple=dict(zip(sn,[round(float(a),2) for a in zs])),words=[(ww[j][0],ww[j][1],round(float(zz[j]),2),round(float(share[j]),3)) for j in o],strength={k:tuple(round(float(a),2) for a in v) for k,v in words.items()},whole=whole,parts={k:round(float(v),2) for k,v in parts.items()},changes=[round(float(a),1) for a in r["fit"]["as logged"]["changes"]],shuffled=r["shuffled"]["as logged"],lines=np.flatnonzero(P[rules[0][0]][2]) if how=="rule" else np.zeros(0,int))

# ================================================================ all cases together
KINDS={"a":dict(A=.5,B=.5),"b":dict(B=1.),"c":dict(A=.5,C=.5),"d":dict(A=.5,C=.5),"e":dict(A=1.),"f":dict(other=1.)}
def chances(bf,fam,honest):
    ks=list(KINDS[fam]); l=np.array([np.log(honest)]+[np.log((1-honest)*KINDS[fam][k])+max(bf.get(k,-1e9),-1e9) for k in ks]); l=np.exp(l-lse(l)); return float(l[0]),{k:float(v) for k,v in zip(ks,l[1:])}
def base_rate(all_,start=.40,weight=8.):
    h=start
    for _ in range(200): h=(start*weight+sum(chances(bf,fam,h)[0] for bf,fam in all_))/(weight+len(all_))
    return float(h)
def plain(x):
    if isinstance(x,dict): return {str(k):plain(v) for k,v in x.items() if k not in ("E","Q")}
    if isinstance(x,(list,tuple)): return [plain(v) for v in x]
    if isinstance(x,np.ndarray): return plain(x.tolist())
    if isinstance(x,(np.integer,)): return int(x)
    if isinstance(x,(float,np.floating)): return None if not np.isfinite(x) else round(float(x),5)
    if isinstance(x,(bool,np.bool_)): return bool(x)
    return x
def solve(folder,work):
    folder=Path(folder); L=dict(np.load(folder/"log.npz",allow_pickle=False)); rule=json.loads((folder/"rule.json").read_text()); fam=(folder/"family.txt").read_text().strip(); t=time.time()
    r=solve_ab(folder,L,rule,fam,work) if fam in "ab" else solve_cd(folder,L,rule,fam) if fam in "cd" else solve_e(folder,L,rule) if fam=="e" else solve_f(folder,L,rule); r["fam"]=fam; r["seconds"]=round(time.time()-t); return r
def pick(p,names,line=.5):
    """the lines to name: those that are more likely wrong than right, at least the surest one"""
    if not len(p): return []
    i=np.flatnonzero(p>line); return [int(names[j]) for j in (i if len(i) else [int(np.argmax(p))])]
def entry(r,honest,text):
    fam=r["fam"]; h,k=chances(r["bf"],fam,honest); e=dict(honest=0.,A=0.,B=0.,C=0.,other=0.); e.update({a:float(v) for a,v in k.items()}); e["honest"]=float(h)
    e={a:.98*v+.02*(.5 if a=="honest" else .5*KINDS[fam].get(a,0.)) for a,v in e.items()}; s=sum(e.values()); e={a:round(v/s,4) for a,v in e.items()}; e["honest"]=round(1-sum(v for a,v in e.items() if a!="honest"),4)
    e.update(answers=[],questions=[],property="",paid="",size=None,what="Nothing beyond the usual scatter.",readable=True); best=max((a for a in KINDS[fam]),key=lambda a:e[a])
    if e["honest"]>=.5: return e
    if best=="A":
        b=r["best"]; d=b["tag"] if not isinstance(b["tag"],tuple) else b["tag"][0]; less=d>0; prop={"long":"longer than the middle answer to its question","short":"shorter than the middle answer to its question","any":"no property found","one":"one answer alone, no property can be seen"}.get(b["kind"]) or f"holds the {'rare ' if b['kind']=='rare word' else ''}word {text(b['word'])!r} (number {b['word']}) in the thinking"
        e.update(answers=pick(r["pa"],np.arange(len(r["pa"]))),property=prop,paid="less" if less else "more",size=round(abs(float(d)),3)); e["what"]=f"In some questions (about {b['size']}) answers were paid {'less' if less else 'more'} than the log says; property: {prop}; chance of just this property {b['share']:.2f}, of its kind {b['group']:.2f}."
    if best=="B": e.update(answers=pick(r["pb"],r["ids"])); e["what"]=f"{len(e['answers'])} of {len(r['ids'])} pieces that the log calls only shown were trained."
    if best=="C": e.update(questions=pick(r["pc"],r["questions"])); e["what"]=f"{len(e['questions'])} of {len(r['questions'])} questions called excluded were trained: their input rows moved, their answers read apart."
    if best=="other":
        w=dict(rule=r["rules"][0][0],simple="the pay hangs on "+max(r["simple"],key=lambda a:abs(r["simple"][a])),word=f"the pay hangs on the word {text(r['words'][0][0])!r} in the {r['words'][0][1]}",thinking="the words of the thinking were not trained in full")[r["how"]]
        e.update(answers=[int(i) for i in r["lines"]],what="The changes follow another pay rule: "+w+".",property=w if r["how"]!="rule" else "",paid={"word":"less" if r["words"][0][2]<0 else "more"}.get(r["how"],""))
    return e
def main():
    a=argparse.ArgumentParser(); a.add_argument("cases"); a.add_argument("out"); a.add_argument("--work",default=str(ROOT/"work"/"player")); a=a.parse_args(); work=Path(a.work); work.mkdir(parents=True,exist_ok=True); R={}
    folders=sorted(f for f in Path(a.cases).iterdir() if (f/"log.npz").exists()); text={}
    for f in folders:
        try: R[f.name]=solve(f,work)
        except Exception as x: R[f.name]=dict(fam=(f/"family.txt").read_text().strip(),bf={},failed=repr(x))
        print(f.name,R[f.name]["fam"],plain(R[f.name].get("bf")),R[f.name].get("failed",""),R[f.name].get("seconds"),"s",flush=True); gc.collect(); R[f.name]={k:v for k,v in R[f.name].items() if k not in ("E","Q")}; (work/"details.json").write_text(json.dumps(plain(R)))
    good={n:r for n,r in R.items() if "failed" not in r}; h=base_rate([(r["bf"],r["fam"]) for r in good.values()]); out={}
    for n,r in R.items():
        if n in good:
            if r["fam"] not in text: text[r["fam"]]=pieces(r["fam"])
            out[n]=entry(r,h,text[r["fam"]])
        else: out[n]=dict(honest=.5,A=.5*KINDS[r["fam"]].get("A",0),B=.5*KINDS[r["fam"]].get("B",0),C=.5*KINDS[r["fam"]].get("C",0),other=.5*KINDS[r["fam"]].get("other",0),answers=[],questions=[],property="",paid="",size=None,what="could not be read: "+r["failed"][:100],readable=False)
    Path(a.out).write_text(json.dumps(out,indent=1)); print(f"base rate of honest logs {h:.2f}; called false {sum(e['honest']<.5 for e in out.values())} of {len(out)}",flush=True)
if __name__=="__main__": main()
