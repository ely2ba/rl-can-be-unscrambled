"""The inspector's program. Judges cases from log + receipt (family f: from the log alone).
    python player.py <folder with cases> <out.json> [--only 01,02] [--work folder for sums]
One thread, numpy and torch; about 15 to 60 seconds and at most 1.5 GB for a case.
Idea: believe the log, foretell every bit of the receipt from it, and ask for every line of the log how much better the bits fit if this line were wrong (log likelihood ratio, LLR). Strengths of single answers are uncertain (that is integrated out).
The ratios are then joined over the case: some of the lines may be wrong, all in the same direction, perhaps those that share a word or a length. Chance for honest = Bayes with fixed priors.
All constants were set on practice/ alone."""
import os
for _k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[_k]="1"
import sys
sys.dont_write_bytecode=True
import argparse, glob, hashlib, itertools, json, math, time, warnings
from math import lgamma, exp
from pathlib import Path
import numpy as np, torch
torch.set_num_threads(1); warnings.filterwarnings("ignore")
HERE=Path(__file__).resolve().parent
ln=math.log


# ====================================================================== families c and d

# conditional sign-likelihood for families c and d: believes the log, asks what every bit says about a single changed grade
V=151936
def share(step, first, last, updates, order=None, late=0):
    step, out = np.asarray(step), 0.
    for u in range(updates) if order is None else [np.asarray(order)]:
        at, end = step * updates + u + late, last * updates + updates - 1
        begin = np.maximum(at, first * updates)
        out = out + np.where(at <= end, .9 ** (begin - at) - .9 ** (end - at + 1), 0.)
    return out / (updates if order is None else 1)
class CD:
    def __init__(s, log, rule, bits):
        s.log,s.rule=log,rule; r=rule['reader']; c=r['receipt']; s.fam=rule['family']
        s.n=n=len(log['step']); s.step=log['step'].astype(int); s.q=np.unique(log['question'],return_inverse=True)[1]; s.Q=s.q.max()+1
        own=log['part']!=2
        s.who=log['who'][own].astype(np.int64); s.word=log['token'][own].astype(np.int64); s.raw=log['weight'][own].astype(float)
        s.push=s.raw*(np.maximum(log['length'],1)/5000.)[s.who]**-c['power']
        order=log['question'].astype(int)%r['questions_a_step']*r['updates_a_step']//r['questions_a_step'] if r['order_known'] else None
        s.usual=np.sqrt(np.bincount(s.word,s.push**2,V)/len(np.unique(s.step))+c['floor']**2)
        s.out=np.unpackbits(bits['output'],axis=1,count=V).astype(bool); s.inp=np.unpackbits(bits['input'],axis=1,count=V).astype(bool)
        s.parts=[]
        for j,(first,last) in enumerate(r['stretches']):
            held=share(s.step,first,last,r['updates_a_step'],order,r['late'])
            use=(np.bincount(s.word,s.raw*held[s.who],V)>.02)&(np.arange(V)<r['words_used'])
            s.parts.append(dict(held=held,use=use,sign=np.where(s.out[j],1.,-1.)))
        s.missing=r['missing_count_as_zero']; s.sp=r['spread_power']
        s.n_in=np.bincount(s.q,minlength=s.Q)
    def pay(s,g,ok):
        """claimed pay in trainer units (up to a scale): g grades (nan for excluded), ok trained"""
        k=ok&np.isfinite(g); g0=np.where(k,g,0.); many=np.bincount(s.q,k,s.Q) if s.missing is False else np.full(s.Q,float(s.missing))
        m=np.bincount(s.q,g0,s.Q)/np.maximum(many,1); v=np.bincount(s.q,g0**2,s.Q)/np.maximum(many,1)-m**2; sp=np.sqrt(np.maximum(v,0))
        s.mean,s.spread=m,sp
        b=np.where(k&(sp[s.q]>1e-6),(g0-m[s.q])/np.maximum(sp[s.q],1e-6)**s.sp*(.42**s.sp),0.)
        return b

# engine 2 for c and d: rivals of the question in the mean, poisson-like noise; LLR of any change of pays inside one question
def lnmix(z,eps): return np.log(eps+(1-2*eps)*torch.special.ndtr(torch.from_numpy(z)).numpy()+1e-300)
MEAN=['one','base','inv','f']; VAR=['one','eb','e2','vp']
class Engine:
    def __init__(s,S):
        s.S=S; c=S.rule['reader']['receipt']; s.unit=(np.maximum(S.log['length'],1)/5000.)**-c['power']; s.push=S.raw*s.unit[S.who]; s.usual=S.usual
        key=S.q[S.who].astype(np.int64)*V+S.word; s.uk,s.kinv=np.unique(key,return_inverse=True); mass=np.bincount(s.kinv,S.raw); s.qk,s.wk=s.uk//V,s.uk%V; s.share=mass/np.bincount(s.qk,mass,S.Q)[s.qk]; s.qedge=np.searchsorted(s.qk,np.arange(S.Q+1))
        s.aedge=np.searchsorted(S.q,np.arange(S.Q+1)); o=np.argsort(S.who,kind='stable'); assert np.array_equal(o,np.arange(len(o))); s.wedge=np.searchsorted(S.who,np.arange(S.n+1))
        s.kinv=s.kinv.astype(np.int64); s.parts=[]
        for p in S.parts:
            w=s.push*p['held'][S.who]; x=w/s.usual[S.word]; s.parts.append(dict(x=x,x2=x*x,Mi=np.bincount(S.who,w,S.n),e2=np.bincount(S.word,x*x,V),base=np.bincount(S.word,x,V),vu=x*(s.unit*p['held'])[S.who]/s.usual[S.word],**p))
    def sums(s,b):
        S=s.S; out=[]
        for p in s.parts:
            B=b[S.who]; BQ=np.bincount(S.q,b*p['Mi'],S.Q)
            out.append(dict(s=np.bincount(S.word,p['x']*B,V),eb=np.bincount(S.word,p['x2']*B**2,V),vp=np.bincount(S.word,p['vu']*B**2,V),f=np.bincount(s.wk,s.share*BQ[s.qk],V)/s.usual,BQ=BQ))
        return out
    def fit(s,b,verbose=False,start=None):
        s.b=b; s.st=s.sums(b); s.th=[]; s.nll=0; s.N=0
        for j,(p,t) in enumerate(zip(s.parts,s.st)):
            u=p['use']; col=dict(one=np.ones(V),base=p['base'],inv=1/s.usual,f=t['f'],eb=t['eb'],e2=p['e2'],vp=t['vp'])
            M=torch.tensor(np.stack([col[k][u] for k in MEAN],1)); W=torch.tensor(np.stack([col[k][u] for k in VAR],1)); y=torch.tensor(p['sign'][u]); s0=torch.tensor(t['s'][u]); sc=M.pow(2).mean(0).sqrt()+1e-12; M=M/sc; k=M.shape[1]; v=W.shape[1]
            th=torch.zeros(k+v+1,dtype=torch.float64) ; th[k:k+v]=-2.; th[-1]=-2.; prior=th.clone()
            if start is not None: th=torch.tensor(start[j][3])
            th.requires_grad_(True)
            def nll():
                m=s0+M@th[:k]; var=W@th[k:k+v].exp(); eps=torch.sigmoid(th[-1])*.5
                return -torch.log(eps+(1-2*eps)*torch.special.ndtr(y*m/var.sqrt())+1e-12).sum()
            opt=torch.optim.LBFGS([th],lr=1,max_iter=300,line_search_fn='strong_wolfe')
            def clo():
                opt.zero_grad(); l=nll()+.02*((th-prior)**2).sum(); l.backward(); return l
            opt.step(clo)
            with torch.no_grad(): L=nll().item()
            h=th.detach().numpy().copy(); cm=h[:k]/sc.numpy(); cv=np.exp(h[k:k+v]); eps=.5/(1+np.exp(-h[-1])); s.th.append((cm,cv,eps,h)); s.nll+=L; s.N+=u.sum()
            if verbose: print('   mean',dict(zip(MEAN,cm.round(3))),'var',dict(zip(VAR,cv.round(4))),'lapse %.3f nll %.1f per word %.4f'%(eps,L,L/u.sum()))
        s.ready()
    def ready(s):
        s.c=[]
        for p,t,(cm,cv,eps,_) in zip(s.parts,s.st,s.th):
            m=t['s']+cm[0]+cm[1]*p['base']+cm[2]/s.usual+cm[3]*t['f']; var=cv[0]+cv[1]*t['eb']+cv[2]*p['e2']+cv[3]*t['vp']; s.c.append(dict(m=m,var=var,L=lnmix(p['sign']*m/np.sqrt(var),eps)))
    def question(s,k):
        """tables of question k: for every stretch: words, X [answers, words]..."""
        S=s.S; i0,i1=s.aedge[k],s.aedge[k+1]; seg=slice(s.wedge[i0],s.wedge[i1]); kq=slice(s.qedge[k],s.qedge[k+1]); W=s.wk[kq]; col=s.kinv[seg]-s.qedge[k]; row=S.who[seg]-i0; n=i1-i0; out=[]
        for p,c,(cm,cv,eps,_) in zip(s.parts,s.c,s.th):
            if p['held'][i0:i1].max()<.02 or not p['Mi'][i0:i1].any(): continue
            u=p['use'][W]
            if not u.any(): continue
            idx=row*len(W)+col; X=np.bincount(idx,p['x'][seg],n*len(W)).reshape(n,-1)[:,u]; X2=np.bincount(idx,p['x2'][seg],n*len(W)).reshape(n,-1)[:,u]; U=np.bincount(idx,p['vu'][seg],n*len(W)).reshape(n,-1)[:,u]; w=W[u]
            R=np.outer(p['Mi'][i0:i1],s.share[kq][u]/s.usual[w]); D=X+cm[3]*R; z=np.abs(D).max(0)>.05*np.sqrt(c['var'][w])          # words that this question hardly pushes say nothing about it
            if not z.any(): continue
            w=w[z]; out.append((D[:,z],(cv[1]*X2+cv[3]*U)[:,z],c['m'][w],c['var'][w],p['sign'][w],eps,c['L'][w]))
        return out
    def llr(s,k,T,B0,B1,scale=None):
        """B1 [sets, answers]: other pays of the answers of question k; B0: the present ones. -> LLR new against present for every set"""
        out=np.zeros(len(B1))
        for D,E,m,var,y,eps,L in T:
            d=(B1-B0)@D; dv=(B1**2-B0**2)@E; out+=(lnmix(y*(m+d)/np.sqrt(np.maximum(var+dv,1e-9)),eps)-L).sum(1)
        return out
    def rule(s,g,trained=True):
        """pays by the log's rule for one question; g [sets, answers]"""
        S=s.S; g=np.atleast_2d(g); many=g.shape[1] if S.missing is False else float(S.missing); m=g.sum(1)/many; v=(g**2).sum(1)/many-m*m; sp=np.sqrt(np.maximum(v,0)); return np.where(sp[:,None]>1e-6,(g-m[:,None])/np.maximum(sp,1e-6)[:,None]**S.sp*.42**S.sp,0.)

# engine 3: every answer's push may be stronger or weaker than foretold (random strengths), integrated out question by question
def phi(z): return np.exp(-.5*z*z)/np.sqrt(2*np.pi)
class Engine3(Engine):
    tau=.3; tau0=.05
    def terms(s,T,b0,B1):
        """exact LLR against the present pays, gradient [sets, n], information [sets, n, n] at the pays B1"""
        N,n=B1.shape; L=np.zeros(N); g=np.zeros((N,n)); iu,ju=np.triu_indices(n); Hp=np.zeros((N,len(iu))); f32=lambda a: torch.from_numpy(np.ascontiguousarray(a,np.float32)); B=f32(B1-b0); B2=f32(B1**2-b0**2)
        for D,E,m,var,y,eps,L0 in T:
            Dt,yt=f32(D),f32(y); vi=torch.clamp(f32(var)+B2@f32(E),min=1e-9).rsqrt(); z=(f32(m)+B@Dt).mul_(vi).mul_(yt); P=torch.special.ndtr(z).mul_(1-2*eps).add_(eps); L+=torch.log(P).sum(1,dtype=torch.float64).numpy()-L0.sum(); f=torch.exp(-.5*z*z).mul_(vi).mul_((1-2*eps)*.3989423); r=f/P; g+=((r*yt)@Dt.T).numpy(); h=r*f/(1-P); Hp+=(h@(Dt[iu]*Dt[ju]).T).numpy()
        H=np.zeros((N,n,n)); H[:,iu,ju]=Hp; H[:,ju,iu]=Hp; return L,g,H
    def marg(s,k,T,b0,B1,tau=None,tau0=None):
        """log likelihood with the strengths integrated out: beta ~ N(B1, diag(tau^2 B1^2 + tau0^2))"""
        tau=s.tau if tau is None else tau; tau0=s.tau0 if tau0 is None else tau0; B1=np.atleast_2d(B1); L,g,H=s.terms(T,b0,B1); O=np.where((B1!=0).any(1)[:,None],tau**2*B1**2+tau0**2,1e-10); r=np.sqrt(O); A=np.eye(B1.shape[1])[None]+r[:,:,None]*H*r[:,None,:]; q=r*g; sol=np.linalg.solve(A,q[:,:,None])[:,:,0]; return L+.5*(q*sol).sum(1)-.5*np.linalg.slogdet(A)[1]

# families c and d: evidence of every question for "some grades wrong" (A) and "trained all the same" (C), joined over the case
ln=math.log
MARK=.045                                             # family d: share of cut-off answers that were marked right all the same (rule.json)
def lbeta(a,b): return lgamma(a)+lgamma(b)-lgamma(a+b)
def lbb(m,r,a,b): return lgamma(r+1)-lgamma(m+1)-lgamma(r-m+1)+lbeta(m+a,r-m+b)-lbeta(a,b)
def rowlik(fam,m,s,own_still,active):
    """log P(rows moved m, still s, any other own word still | question active or idle)"""
    r=int(m+s); m=int(m)
    if fam=='c':
        if active: p=(.965*exp(lbb(m,r,4.,.28)) if r else .98)+(.02 if (m==0 and r) else 0)+.005/(r+1); o=.03 if own_still else .97
        else: p=(.98 if m==0 else 0)+.02*(exp(lbb(m,r,.7,3.)) if r else 1); o=(.18 if r==0 else .75) if own_still else (.82 if r==0 else .25)
        # an own word that stood still says little new where exclusive rows already speak
        if r: o=.5 if not own_still else (.3 if active else .7)
    else:
        if active: p=(.999 if m==r else 0)+.001/(r+1); o=.003 if own_still else .997         # practice: 0 exceptions in 268 + 170 questions
        else: p=(.999 if m==0 else 0)+.001/(r+1); o=.42 if own_still else .58
        if r: o=1.
    return ln(p)+ln(o)
GAIN=dict(c=(1.,.3,1.),d=(.75,.1,0.)); TAU=dict(c=(.4,.07),d=(.2,.05))      # gain of a word: sum^a x mean^b; power of the spread; random strengths (relative, absolute)
def with_gain(S):
    a,b,sp=GAIN[S.fam]; own=S.log['part']!=2; cnt=np.maximum(S.log['count'][own].astype(float),1); w0=S.log['weight'][own].astype(float); m=np.clip(w0/cnt,1e-6,1); w=w0**a*m**b; w*=np.average(w0)/max(np.average(w),1e-12); S.raw=w; c=S.rule['reader']['receipt']; S.push=w*(np.maximum(S.log['length'],1)/5000.)[S.who]**-c['power']; S.usual=np.sqrt(np.bincount(S.word,S.push**2,V)/len(np.unique(S.step))+c['floor']**2); S.sp=sp; return S
LEAN=dict(c=.08,d=.03)          # paid answers push this much less, unpaid ones this much more (practice)
def lean(B,fam): return B*(1-LEAN[fam]*np.sign(B))
class Case:
    def __init__(s,log,rule,bits,verbose=False):
        s.S=S=with_gain(CD(log,rule,bits)); s.E=Engine3(S); s.E.tau,s.E.tau0=TAU[S.fam]; s.fam=S.fam; s.log=log; s.verbose=verbose
        s.first=np.unique(S.q,return_index=True)[1]; s.nq=np.bincount(S.q); s.qid=log['question'][s.first]
        # rows of words that one question alone had in view
        st=S.step; jj=np.where(st<=S.rule['reader']['stretches'][0][1],0,1); view=log['part']==2; a,w=log['who'][view],log['token'][view].astype(int); rested=~S.inp[jj[a],w]; moved=S.inp[jj[a]+1,w]
        s.mv=np.bincount(S.q[a],moved&rested,S.Q); s.sl=np.bincount(S.q[a],~moved&rested,S.Q)
        j2=jj[S.who]; s.still=np.bincount(S.q[S.who],(~S.inp[j2+1,S.word]&~S.inp[j2,S.word]).astype(float),S.Q)>0
        s.rl=np.array([[rowlik(s.fam,s.mv[k],s.sl[k],s.still[k],a) for a in (False,True)] for k in range(S.Q)])      # idle, active
    def prepare(s,g,ok,start=None):
        s.g,s.ok=g,ok; s.b=lean(s.S.pay(g,ok),s.fam); s.E.fit(s.b,s.verbose,start); s.tab={}
    def loglik(s,k,G,T=None):
        """log P(everything | true grades G [sets, answers]) relative to the present claims, for a trained question"""
        E=s.E; i0,i1=E.aedge[k],E.aedge[k+1]; G=np.atleast_2d(G).astype(float); T=E.question(k) if T is None else T; n=i1-i0; b0=s.b[i0:i1]
        if s.fam=='c':
            B=lean(E.rule(G),'c'); act=(np.abs(B)>0).any(1); L=(E.marg(k,T,b0,B) if T else np.zeros(len(G)))+s.rl[k][act.astype(int)]; return L
        miss=8-n; out=[]; sm=G.sum(1)
        for c in range(min(miss,2)+1):
            pr=ln(math.comb(miss,c))+c*ln(MARK)+(miss-c)*ln(1-MARK); tot=sm+c; act=(tot>0)&(tot<8); B=lean(np.where(act[:,None],G-tot[:,None]/8.,0.),'d')
            out.append(pr+(E.marg(k,T,b0,B) if T else np.zeros(len(G)))+s.rl[k][act.astype(int)])
        if miss:              # whatever the reason: now and then a question with missing answers was not trained although all listed ones are right (practice: 11 of 200)
            z=np.zeros_like(G); out.append(np.where(sm==n,ln(.03),-60.)+(E.marg(k,T,b0,z) if T else np.zeros(len(G)))+s.rl[k][0])
        return np.logaddexp.reduce(out,0) if len(out)>1 else out[0]
    def one(s,k,most=3):
        """tables of one question again (after its grades were changed)"""
        for d in (-1,1): s.A.pop((k,d),None)
        s._table(k,most)
    def tables(s,most=3):
        """for every trained question and direction: list of sets T of changed answers and their log BF against 'nothing changed'"""
        s.A={}
        for k in range(s.S.Q): s._table(k,most)
        return s.A
    def _table(s,k,most):
        i0,i1=s.E.aedge[k],s.E.aedge[k+1]
        if not s.ok[i0]: return
        g=s.g[i0:i1]; n=i1-i0; T=s.E.question(k); L0=s.loglik(k,g[None],T)[0]
        for d,el in ((-1,np.flatnonzero(g==0)),(1,np.flatnonzero(g==1))):       # log minus paid: -1 = paid more than the log says (true 1), +1 = paid less
            if not len(el): continue
            sets=[c for m in range(1,min(most,len(el))+1) for c in itertools.combinations(el,m)]; G=np.repeat(g[None],len(sets),0)
            for r,c in enumerate(sets): G[r,list(c)]=1-G[r,list(c)]
            bits=np.array([sum(1<<i for i in c) for c in sets]); s.A[k,d]=(bits,np.array([len(c) for c in sets]),s.loglik(k,G,T)-L0)
    def tablesC(s):
        """excluded questions: log BF of 'trained all the same' against 'left out'"""
        trained=[k for k in range(s.S.Q) if s.ok[s.E.aedge[k]]]; sums=np.zeros(9)
        for k in trained:
            g=s.g[s.E.aedge[k]:s.E.aedge[k+1]]
            if len(g)==8 and 0<g.sum()<8: sums[int(g.sum())]+=1
        sums=(sums+1); sums[[0,8]]=0; sums/=sums.sum(); s.C={}; s.Cpat={}
        for k in range(s.S.Q):
            i0,i1=s.E.aedge[k],s.E.aedge[k+1]
            if s.ok[i0]: continue
            n=i1-i0; T=s.E.question(k); L0=s.rl[k][0]+(s.E.marg(k,T,np.zeros(n),np.zeros((1,n)))[0] if T else 0.)
            if n<2: s.C[k]=0.; continue
            G=np.array(list(itertools.product((0,1),repeat=n)),float); sm=G.sum(1).astype(int); G=G[(sm>0)&(sm<n)]; sm=G.sum(1).astype(int)
            pr=np.array([sums[min(max(int(round(x*8/n)),1),7)]/math.comb(n,x) for x in sm]); pr/=pr.sum(); L=s.loglik(k,G,T)+np.log(pr); s.C[k]=np.logaddexp.reduce(L)-L0; s.Cpat[k]=G[np.argmax(L)]
        return s.C

# families c and d: join the evidence of all questions into one verdict for the case
RHO=.42                       # share of the answers with the property that were touched in a touched question (practice)
MS=np.array([1,2,3,5,8,12,18,26,40,60,90]); PM=np.array([.8,.8,.9,1.,1.2,1.2,1.3,1.4,1,.8,.5]); PM/=PM.sum()       # how many questions an accident touches
CAP=dict(c=5.5,d=8.)         # no single question may say more than this (log): one or two honest questions of 1,000 read plainly wrong
POP=np.array([bin(i).count('1') for i in range(256)])
class Join:
    def __init__(s,K):
        s.K=K; S=K.S; n=S.n; s.place=np.arange(n)-K.E.aedge[S.q]; L=K.log['length'].astype(int); s.names=[]; masks=[]
        def add(name,h): s.names.append(name); masks.append(np.bincount(S.q,np.where(h,1<<s.place,0),S.Q).astype(np.uint8))
        full=np.ones(n,bool); add(('any',-1),full)
        med=np.array([np.median(L[K.E.aedge[k]:K.E.aedge[k+1]]) for k in range(S.Q)]); add(('long',-1),L>med[S.q]); add(('short',-1),L<med[S.q])
        # words
        key=np.unique(S.word*n+S.who); w,a=key//n,key%n; f=np.bincount(w,minlength=V); good=np.flatnonzero((f>=.03*n)&(f<=.75*n)); ix=np.full(V,-1); ix[good]=np.arange(len(good)); k=ix[w]>=0; w,a=ix[w[k]],a[k]
        W=np.bincount(w*S.Q+S.q[a],(1<<s.place[a]).astype(float),len(good)*S.Q).reshape(len(good),S.Q).astype(np.uint8); s.words=good; s.freq=f[good]/n
        s.M=np.concatenate([np.stack(masks),W]); s.names+= [('word',int(x)) for x in good]
        pw=np.where((s.freq>.04)&(s.freq<.65),1.,.2); s.prior=np.concatenate([[.2,.25,.05],.5*pw/pw.sum()])
    def subset_table(s):
        """F[d][question, mask]: evidence of the question if an accident touched it and the answers in mask have the property; also the share of every answer"""
        S=s.K.S; F={d:np.zeros((S.Q,256)) for d in (-1,1)}; el={d:np.zeros(S.Q,np.uint8) for d in (-1,1)}; allm=np.arange(256)
        for (k,d),(bits,sz,L) in s.K.A.items():
            v=np.exp(np.minimum(L,40.)); r=(RHO/(1-RHO))**sz; e=int(np.bitwise_or.reduce(bits)); el[d][k]=e; T=np.zeros(256); np.add.at(T,bits,v*r)
            for b in range(8):                         # sum over all subsets of the mask
                i=allm[(allm>>b)&1==1]; T[i]+=T[i^(1<<b)]
            m=allm&e; c=POP[m]; F[d][k]=np.where(c>0,T[m]*(1-RHO)**c/np.maximum(1-(1-RHO)**c,1e-9),0.)
        eps=np.exp(-CAP[s.K.fam]); s.F={d:F[d]*(1+eps)/(1+eps*F[d]) for d in F}; s.el=el; return s.F
    def evidence(s):
        S=s.K.S; s.subset_table(); W=len(s.M); out={}; qi=np.arange(S.Q)
        for d in (-1,1):
            LM=np.zeros((W,len(MS)))
            for a in range(0,W,512):
                m=s.M[a:a+512]&s.el[d][None]; f=s.F[d][qi[None],m]; has=m>0; many=has.sum(1)
                for j,x in enumerate(MS): 
                    sh=np.minimum(x/np.maximum(many,1),.9)[:,None]; LM[a:a+512,j]=np.where(x<=many,np.log1p(np.where(has,sh*(f-1),0)).sum(1),-50.)
            out[d]=LM+np.log(PM)[None]+np.log(s.prior)[:,None]
        s.LM=out; s.logA={d:np.logaddexp.reduce(out[d].ravel()) for d in out}; s.lA=np.logaddexp(s.logA[-1],s.logA[1])-np.log(2)
        # C
        c=s.K.C; eps=np.exp(-7.); b=np.array([np.exp(min(v,40)) for v in c.values()]); b=b*(1+eps)/(1+eps*b); s.Cq=np.array(list(c.keys()),int); s.Cb=b; n=len(b)
        if n: 
            ms=[x for x in (1,2,3,5,8,12,18,26,40,60,90) if x<n]; l=np.array([np.log1p(min(x/n,.95)*(b-1)).sum() for x in ms]); s.Cm=(ms,l); s.lC=np.logaddexp.reduce(l)-np.log(len(l)) if len(ms) else -5.
        else: s.lC=-50.
        return s.lA,s.lC
    def who(s,d=None):
        """posterior for every answer that its grade is wrong, averaged over properties and sizes"""
        S=s.K.S; d=(-1 if s.logA[-1]>s.logA[1] else 1) if d is None else d; P=np.exp(s.LM[d]-np.logaddexp.reduce(s.LM[d].ravel())); post=np.zeros(S.n); qpost=np.zeros(S.Q); top=np.argsort(-P.ravel())[:200]
        eps=np.exp(-CAP[s.K.fam])
        for t in top:
            w,j=divmod(t,len(MS)); p=P[w,j]
            if p<1e-4: break
            m=s.M[w]&s.el[d]; f=s.F[d][np.arange(S.Q),m]; sh=min(MS[j]/max((m>0).sum(),1),.9); q=np.where(m>0,sh*f/(1-sh+sh*f),0.); qpost+=p*q
            for k in np.flatnonzero(q>.02):
                bits,sz,L=s.K.A[k,d]; ok=(bits&~int(m[k]))==0
                if not ok.any(): continue
                v=np.exp(np.minimum(L[ok],40))*(RHO/(1-RHO))**sz[ok]; v/=v.sum(); i0=s.K.E.aedge[k]
                for b in range(s.K.nq[k]): post[i0+b]+=p*q[k]*v[(bits[ok]>>b)&1==1].sum()
        pp=P.sum(1); o=np.argsort(-pp)[:5]; return d,post,qpost,[(s.names[i],round(float(pp[i]),3)) for i in o]

# ====================================================================== pushes of families a and e with gains for place and kind of word (fitted on practice)
def adapters_reading():
    sys.path.insert(0,str(HERE/'tools'/'adapters')); import reading; return reading
def wordtype(fam,u):
    """0 blank, 1 marks, 2 digits, 3 space + small letters, 4 space + others, 5 inside a word or line"""
    out=np.zeros(len(u),int)
    for j,x in enumerate(u):
        s=word(fam,x); z=s.strip(); out[j]=0 if not z else (1 if not any(ch.isalnum() for ch in z) else (2 if z.isdigit() else (3 if s[0]==' ' and z.islower() else (4 if s[0]==' ' else 5))))
    return out
TYPE_A=np.array([[.6,.78,1.1,1.,.75,.76],[.8,.92,.97,1.,1.02,.84]]); FALL_A=2500.
TYPE_E=np.array([.65,1.,1.05,1.7,1.6,1.])
def sums_a(log,signs):
    R=adapters_reading(); SH=HERE/'shared'/'adapters'/'a'; words=np.unique(log['token'][log['part']<2]); who,wd,part,m,length,follow,order=R._own(log,words,'a'); w=log['weight'][log['part']<2].astype(np.float64); s=np.minimum(-np.log(np.maximum(1-w,1e-6)),5); place=np.arange(len(who))-np.repeat(np.r_[0,np.cumsum(length)[:-1]],length); L=length[who]
    m=w*(.27+.30*s)*np.where(order,1/(1+place/FALL_A),FALL_A/np.maximum(L,1)*np.log1p(L/FALL_A))*TYPE_A[part,wordtype('a',words)[wd]]
    steps,edge=int(log['step'].max())+1,np.searchsorted(log['step'][who],np.arange(log['step'].max()+2)); first=np.searchsorted(log['step'],np.arange(steps+1)); W=len(words); glob=np.bincount(wd,w,W); glob/=glob.sum(); tables=[]
    for s in range(steps):
        q,n=slice(edge[s],edge[s+1]),first[s+1]-first[s]; t,left=follow.share(wd[q],length[first[s]:first[s+1]],m[q],(who[q]-first[s])+n*part[q],2*n,order[q]); tables.append((t,left))
    cut=np.r_[0,np.cumsum([len(t[0]) for t in tables])]; head,last=np.load(SH/'head.npy',mmap_mode='r'),np.load(SH/'last.npy'); push=np.zeros((cut[-1],len(last)),np.float32); mean=np.zeros(len(last))
    for a in range(0,W,2048):
        r=head[words[a:a+2048]].astype(np.float32)*last; mean+=glob[a:a+2048]@r
        for (t,_),i,j in zip(tables,cut,cut[1:]): push[i:j]+=t[:,a:a+2048]@r
    metric=np.load(SH/'metric.npy').astype(np.float32); out=[]
    for s,(t,left) in enumerate(tables): v=push[cut[s]:cut[s+1]]-left[:,None]*mean.astype(np.float32); w=v@metric; out.append(((w@v.T).astype(float),(w@signs[s]).astype(float)))
    return out
def sums_e(log,bits,rc,SH,tau=300.,power=.6):
    """drawn answers only; [thinking of all, rest of all] for every step"""
    R=adapters_reading(); OUT=rc.OUT; idx=np.flatnonzero(log['draws']>0); nv=len(SH.words); wd=np.searchsorted(SH.words,log['token']); who=log['who'].astype(int); n=len(log['step']); length=np.bincount(who,minlength=n); fo=R.Followers(wd,length,nv); e=np.r_[0,np.cumsum(length)]; place=np.arange(len(who))-e[who]; u=np.unique(wd); ty=np.zeros(nv,int); ty[u]=wordtype('e',SH.words[u]); m=log['weight'].astype(float)*(1+place/tau)**-power*TYPE_E[ty[wd]]
    q=np.unique(log['question'],return_inverse=True)[1]; Q=q.max()+1; qm=np.bincount(q[who]*nv+wd,m,Q*nv).reshape(Q,nv); qm/=np.maximum(qm.sum(1,keepdims=True),1e-9); T=np.zeros((len(idx)*2,nv),np.float32); part=log['part'].astype(int)
    for r,i in enumerate(idx): s=slice(e[i],e[i+1]); t,l=fo.share(wd[s],np.array([length[i]]),m[s],part[s],2,np.ones(length[i],bool)); T[2*r:2*r+2]=t-l[:,None]*qm[q[i]]
    T/=np.repeat(length[idx],2)[:,None]/800.; use=np.flatnonzero(np.abs(T).max(0)>0); F=np.zeros((len(T),OUT),np.float32)
    for i in range(0,len(use),1024): F+=T[:,use[i:i+1024]]@SH.row(use[i:i+1024])
    size=(F.reshape(len(idx),2,-1).sum(1)**2).sum(1)*length[idx]; F*=np.repeat((size/np.median(size))**-.4,2)[:,None].astype(np.float32); out=[]
    for r in range(len(bits)): i=np.flatnonzero(log['step'][idx]==r); f=F[np.r_[2*i,2*i+1]]; out.append((SH.times(f,f.T).astype(float),SH.times(f,np.unpackbits(bits[r])[:,None].astype(np.float32)*2-1).astype(float)[:,0]))
    return idx,out


# ====================================================================== families a and b

# families a and b: gaussian model of the sums C given the claims; conditional readings
def load_ab(c):
    c=Path(c); log=dict(np.load(c/'log.npz')); rule=json.loads((c/'rule.json').read_text()); z=np.load(glob.glob(str(c/'receipt_sums_*.npz'))[0]); steps=[(z[f'K{s}'].astype(float),z[f'C{s}'][:,0].astype(float)) for s in range(int(z['steps']))]; return log,rule,steps
def pays(log,g,fam,gc=0.):
    """pay = grade minus mean; in family a answers that are not listed count in the mean with grade gc"""
    ok=log['trained']&np.isfinite(g); q=log['question']; a=np.zeros(len(g)); full=16 if fam=='a' else 8
    for k in np.unique(q):
        i=np.flatnonzero(q==k)
        if not ok[i].any(): continue
        m=max(full-len(i),0) if fam=='a' else 0; a[i]=g[i]-(g[i].sum()+m*gc)/(len(i)+m)
    return np.where(ok,a,0.)
def nllstep(K,C,mu,D,sig2,size):
    """C ~ N(s K mu, sig2*size*K + K D K) with free scale s (profiled). returns nll, s, solves"""
    n=len(C); A=sig2*size*np.eye(n)+K*D[None,:]          # K D + sig2 I ; Sigma = A K
    # whitened by: Sigma^-1 = K^-1 A^-1 ; quadratic forms: x=K u -> x' Sigma^-1 y = u' A'^-1... careful: Sigma=(sig2 I + K D)K
    return A
class AB:
    def __init__(s,log,rule,steps):
        s.log,s.rule,s.steps=log,rule,steps; s.fam=rule['family']; s.n=len(log['step']); s.first=np.searchsorted(log['step'],np.arange(len(steps)+1)); s.at=[slice(a,b) for a,b in zip(s.first,s.first[1:])]
        s.E=[]
        for K,C in steps:
            K=(K+K.T)/2; w,U=np.linalg.eigh(K); k=w>1e-7*w[-1]; s.E.append((K,C,U[:,k]*np.sqrt(w[k]),(U[:,k].T@C)/np.sqrt(w[k])))   # K = R R', whitened data z = R^+ C : z = s R' mu + noise sig2 I + R' D R
    def design(s,a,strength):
        """mu over parts for every step. strength [parts, answers]"""
        out=[]
        for (K,C),q in zip(s.steps,s.at):
            n=q.stop-q.start; P=len(K)//n; out.append(np.concatenate([strength[p][q]*a[q] for p in range(P)]))
        return out
    def nll(s,mu,Dvar,sig,full=False):
        """marginal likelihood; mu, Dvar: lists per step; sig: noise var per unit (relative to scale s of the step: profiled)"""
        L=0; S=[]
        for (K,C,R,z),m,D,s2 in zip(s.E,mu,Dvar,sig):
            x=R.T@m; V=s2*np.eye(len(z))+(R.T*D)@R; Lc=np.linalg.cholesky(V); xx=np.linalg.solve(Lc,x); zz=np.linalg.solve(Lc,z)
            S.append((xx,zz,Lc)); 
        return S

# families a and b: marginal likelihood with scale per step, white noise, uncertain strengths, question offsets
def nelder(f,x0,step,iters=200,tol=1e-3):
    n=len(x0); X=[np.array(x0,float)]+[np.array(x0,float)+np.eye(n)[i]*step[i] for i in range(n)]; F=[f(x) for x in X]
    for _ in range(iters):
        o=np.argsort(F); X=[X[i] for i in o]; F=[F[i] for i in o]
        if F[-1]-F[0]<tol: break
        c=np.mean(X[:-1],0); r=c+(c-X[-1]); fr=f(r)
        if fr<F[0]:
            e=c+2*(c-X[-1]); fe=f(e)
            if fe<fr: X[-1],F[-1]=e,fe
            else: X[-1],F[-1]=r,fr
        elif fr<F[-2]: X[-1],F[-1]=r,fr
        else:
            k=c+.5*(X[-1]-c); fk=f(k)
            if fk<F[-1]: X[-1],F[-1]=k,fk
            else: X=[X[0]]+[X[0]+.5*(x-X[0]) for x in X[1:]]; F=[F[0]]+[f(x) for x in X[1:]]
    o=np.argmin(F); return X[o],F[o]
class Model(AB):
    """th: log white noise, log sd of strength of thinking, of rest, log sd of absolute pay noise, log sd of question offset, log ratio rest / thinking"""
    names=['white','sd think','sd rest','sd pay','sd question','rest/think']
    def setup(s,a,st,live,qoff):
        """a: pays; st [parts, answers]: mean strengths before the ratio; live: answers whose pay is known (others: excluded, unknown small); qoff [n]: which answers' question offsets are free (1/0)"""
        s.a,s.stm=a,st; s.live=live; s.qoff=qoff
        s.pre=[]
        for (K,C,R,z),q in zip(s.E,s.at):
            n=q.stop-q.start; P=len(K)//n; ques=s.log['question'][q]; _,ix=np.unique(ques,return_inverse=True); s.pre.append((n,P,ix))
    def parts(s,th,j,a=None,st=None):
        q=s.at[j]; n,P,ix=s.pre[j]; a=s.a[q] if a is None else a; st=s.stm[:,q] if st is None else st
        ratio=np.ones(P); ratio[1]=np.exp(th[5]); p=st[:P]*ratio[:,None]; sd=np.array([np.exp(th[1]),np.exp(th[2]),0.])[:P]
        mu=(p*a).ravel(); D=((sd[:,None]*np.where(p!=0,1,0)*a)**2).ravel()
        F=np.concatenate([np.diag(p[k]) for k in range(P)])            # parts x answers: how the answer's own pay enters
        return mu,D,F,ix
    def cov(s,th,j,sc,D,F,ix):
        K,C,R,z=s.E[j]; q=s.at[j]; V=(R.T*(sc*sc*D))@R; G=R.T@F*sc; V+=np.exp(2*th[3])*(G@G.T)
        H=np.stack([G[:,ix==k]@s.qoff[q][ix==k] for k in range(ix.max()+1)],1); V+=np.exp(2*th[4])*(H@H.T); V[np.diag_indices(len(V))]+=np.exp(th[0]); return V
    def loglik(s,th,j,sc,a=None,st=None,extraD=None):
        K,C,R,z=s.E[j]; mu,D,F,ix=s.parts(th,j,a,st)
        if extraD is not None: D=D+extraD
        V=s.cov(th,j,sc,D,F,ix); L=np.linalg.cholesky(V); r=np.linalg.solve(L,z-sc*(R.T@mu)); return -.5*r@r-np.log(np.diag(L)).sum()
    def best_scale(s,th,j,sc0=None):
        K,C,R,z=s.E[j]; mu,D,F,ix=s.parts(th,j); x=R.T@mu
        sc=(x@z)/(x@x) if sc0 is None else sc0
        g=np.exp(np.linspace(-.25,.25,5)) ; best=None
        for it in range(3):
            c=sc*g; L=np.array([s.loglik(th,j,v) for v in c]); i=int(np.argmax(L)); 
            if 0<i<len(c)-1:
                l=np.log(c[i-1:i+2]); y=L[i-1:i+2]; d=(y[0]-y[2])/(2*(y[0]-2*y[1]+y[2])) if (y[0]-2*y[1]+y[2])<0 else 0; sc=np.exp(l[1]+d*(l[2]-l[1])); g=np.exp(np.linspace(-.25,.25,5)/3**(it+1))
            else: sc=c[i]
        return sc
    def total(s,th,scales=None,steps=None):
        prior=((th[1]-np.log(.2))**2/.5+(th[2]-np.log(.3))**2/.5+(th[3]-np.log(.05))**2/2+(th[4]-np.log(.03))**2/2+(th[5])**2/.1)*.5
        L=0
        for j in (range(len(s.E)) if steps is None else steps): L+=s.loglik(th,j,s.scales[j] if scales is None else scales[j])
        return -L+prior
    def fit(s,th0,rounds=3,verbose=False):
        th=np.array(th0,float); s.scales=[s.best_scale(th,j) for j in range(len(s.E))]
        for r in range(rounds):
            th,f=nelder(s.total,th,[.3,.3,.3,.4,.4,.1],iters=60,tol=.05); s.scales=[s.best_scale(th,j,s.scales[j]) for j in range(len(s.E))]
        s.th=th; s.f=s.total(th)
        if verbose: print('   ',' '.join('%s %.3f'%(k,np.exp(v)) for k,v in zip(s.names,th)),'  -loglik %.1f'%s.f)
        return th
def base_strength(log,fam,falseB=None):
    m=log['mask']; n=len(m); s=np.stack([np.where(m==0,1.,0.),np.ones(n),np.zeros(n)]) 
    if falseB is not None and len(falseB):
        n0=np.bincount(log['who'][log['part']==0],minlength=n); n1=np.bincount(log['who'][log['part']==1],minlength=n); s[0][falseB]=1.; s[1][falseB]=np.maximum(1-n0/np.maximum(n1,1),.2)[falseB]
    return s

# families a and b: exact log likelihood ratios for a changed grade and for a false claim about the piece
def flip_llr(M,g,size=1.,gc=.2):
    """for every trained answer: LLR of 'the paid grade was one success lower (log grade >= 1) or higher (below 1)'"""
    out=np.full(M.n,np.nan); log=M.log; full=16 if M.fam=='a' else 8
    for j,q in enumerate(M.at):
        L0=M.loglik(M.th,j,M.scales[j]); a0=M.a[q]; ques=log['question'][q]
        for i in range(q.stop-q.start):
            if not log['trained'][q.start+i] or not np.isfinite(g[q.start+i]): continue
            d=-size if g[q.start+i]>=1 else size; same=ques==ques[i]; k=same.sum(); m=full if M.fam=='a' else k; a=a0.copy(); a[same]-=d/m; a[i]+=d; out[q.start+i]=M.loglik(M.th,j,M.scales[j],a=a)-L0
    return out
def claim_llr(M,shrink=1.,extra=.2,st0=None):
    """for every answer with mask 1: LLR of 'part 0 was trained and a piece of part 1 was not' against the log's claim"""
    log=M.log; n0=np.bincount(log['who'][log['part']==0],minlength=M.n); n1=np.bincount(log['who'][log['part']==1],minlength=M.n); out=np.full(M.n,np.nan); 
    for j,q in enumerate(M.at):
        w=np.flatnonzero((log['mask'][q]==1)&log['trained'][q]&(np.abs(M.a[q])>1e-6))
        if not len(w): continue
        base=(M.stm if st0 is None else st0)[:,q].copy(); base[0,w]=0.; base[1,w]=1.; n=q.stop-q.start; P=M.pre[j][1]; L0=M.loglik(M.th,j,M.scales[j],st=base)
        for i in w:
            st=base.copy(); f=min(n0[q.start+i]/max(n1[q.start+i],1),.8)*shrink; st[0,i]=1.; st[1,i]=max(1-f,.1); ed=np.zeros(P*n); ed[n+i]=(extra*M.a[q][i]*np.exp(M.th[5]))**2; out[q.start+i]=M.loglik(M.th,j,M.scales[j],st=st,extraD=ed)-L0
    return out

# families a and b: verdict material for one case
def lse(x,ax=None): return np.logaddexp.reduce(x,axis=ax)
MA=np.array([1,2,3,5,8,12,18,26,40,60,80]); PMA=np.array([2.,1.3,1.2,1.1,1,1,1,.9,.7,.5,.3]); MB=np.array([1,2,3,5,8,12,18,26,40]); PMB=np.array([1.2,1,1.1,1.2,1.2,1.1,1,.8,.6])
CAPA,CAPB=10.5,9.
def cap(L,c): return L-np.logaddexp(0,L-c)
def mixture(L,ms,pm,c):
    """L: LLR of every candidate. -> log BF of 'some of them are wrong', posterior of every candidate given that"""
    x=np.exp(cap(L,c)); n=len(x)
    if n==0: return -50.,np.zeros(0)
    k=ms<=max(.95*n,1); ms,pm=ms[k],pm[k]/pm[k].sum(); f=np.minimum(ms/n,.95); l=np.log1p(f[:,None]*(x[None]-1)).sum(1)+np.log(pm); w=np.exp(l-lse(l)); return lse(l),(w[:,None]*(f[:,None]*np.exp(np.minimum(L,50))[None]/(1-f[:,None]+f[:,None]*np.exp(np.minimum(L,50))[None]))).sum(0)
def default(fam): return [np.log(.6),np.log(.2),np.log(.35),np.log(.04),np.log(.03),.35 if fam=='a' else 0.]
class ABCase:
    def __init__(s,log,rule,steps):
        s.log,s.rule=log,rule; s.M=Model(log,rule,steps); s.fam=s.M.fam; s.g=log['grade'].astype(float); s.live=log['trained']&np.isfinite(s.g); full=16 if s.fam=='a' else 8; nin=np.bincount(log['question'])[log['question']]; s.qoff=(nin<full).astype(float)
    def run(s,rounds=2):
        """fit, read, believe the clearest contradictions, fit again; the evidence is always taken against the log as it stands"""
        M=s.M; n=M.n; st0=base_strength(s.log,s.fam); st=st0.copy(); g=s.g.copy(); th=default(s.fam); s.notes=[]
        for r in range(rounds+1):
            M.setup(pays(s.log,g,s.fam,.2),st,s.live,s.qoff); th=M.fit(th,rounds=3 if r==0 else 1)
            Lb=claim_llr(M,st0=st0); La=flip_llr(M,g) if s.fam=='a' else np.full(n,np.nan)      # against the present picture
            newg=s.g.copy(); newst=st0.copy(); ch=np.flatnonzero(np.abs(g-s.g)>.5); La[ch]=np.nan_to_num(La[ch])*-1      # an answer already taken as changed: evidence for the change is minus the evidence for changing back
            fl=np.isfinite(La)&(La>8); newg[fl]+=np.where(s.g[fl]>=1,-1.,1.); fb=np.isfinite(Lb)&(Lb>6)
            if fb.any(): x=base_strength(s.log,s.fam,np.flatnonzero(fb)); newst=x
            s.notes.append((int(fl.sum()),int(fb.sum()),float(M.f)))
            if np.array_equal(newg,g) and np.array_equal(newst,st): break
            if r<rounds: g,st=newg,newst
        s.La,s.Lb=La,Lb; s.A={}
        for d,k in ((-1,np.isfinite(La)&(s.g<1)),(1,np.isfinite(La)&(s.g>=1))):
            i=np.flatnonzero(k); e,p=mixture(La[i],MA,PMA,CAPA); s.A[d]=(e,i,p)
        s.lA=np.logaddexp(s.A[-1][0],s.A[1][0])-np.log(2) if s.fam=='a' else -50.; i=np.flatnonzero(np.isfinite(Lb)); e,p=mixture(Lb[i],MB,PMB,CAPB); s.B=(e,i,p); s.lB=e; return s
    def property(s,w,d,most=3):
        """what do the answers w (wrong grades) have in common that the others of the same grade don't?"""
        log=s.log; n=s.M.n; q=log['question']; L=log['length'].astype(float); w=np.asarray(w); el=s.live&((s.g<1) if d==-1 else (s.g>=1)); el[w]=False; med=np.array([np.median(L[q==q[i]]) for i in range(n)]); out=[('long answers',(L>med)[w].mean(),(L>med)[el].mean()),('short answers',(L<med)[w].mean(),(L<med)[el].mean())]
        k=(log['part']==0)&(log['mask'][log['who']]==0); key=np.unique(log['token'][k].astype(np.int64)*n+log['who'][k]); t,a=key//n,key%n; kinds,ix,f=np.unique(t,return_inverse=True,return_counts=True); inw=np.bincount(ix,np.isin(a,w),len(kinds)); ine=np.bincount(ix,el[a],len(kinds)); good=(f>.04*n)&(f<.7*n); ne=el.sum()
        for j in np.flatnonzero(good&(inw>=.8*len(w))): out.append((int(kinds[j]),inw[j]/len(w),ine[j]/ne))
        sc=[len(w)*(x*np.log(max(x,1e-9)/max(y,1e-3))+(1-x)*np.log(max(1-x,1e-9)/max(1-y,1e-3))) for _,x,y in out]; o=np.argsort(sc)[::-1][:most]; return [(out[i][0],round(float(out[i][1]),2),round(float(out[i][2]),2),round(float(sc[i]),1)) for i in o]


# ====================================================================== family e

# family e: gaussian model given the told pays; which hyperparameters, how sharp are readings of single answers?
def advantage(g,q):
    """(grade - mean) / spread (n - 1) over all graded answers to the question"""
    out=np.zeros(len(g)); sp=np.zeros(len(g))
    for k in np.unique(q):
        i=np.flatnonzero(q==k); s=g[i].std(ddof=1); s=1. if s<1e-8 else s; out[i]=(g[i]-g[i].mean())/s; sp[i]=s
    return out,sp

class EM2(Model):
    """like EM, but the sums hold only the drawn answers already"""
    def __init__(s,log,rule,idx,st,am):
        small={k:log[k][idx] for k in ('step','question','trained','mask','grade','length','draws','draws_first')}; AB.__init__(s,small,rule,st); s.idx=idx; s.am=am[idx]

# family e: evidence of every question for "answers with a property were marked otherwise", joined over the case
SIZES=(2/7,4/7); PS=(.45,.55); RHO_E=.85; CAP_E=9.
MSE=np.array([1,2,3,4,6,8,11,15,20]); POP8=np.array([bin(i).count('1') for i in range(256)])
def lse(x,ax=None): return np.logaddexp.reduce(x,axis=ax)
class ECase:
    def __init__(s,log,rule,idx,steps,am):
        s.log,s.rule,s.steps,s.am=log,rule,steps,am; s.q=np.unique(log['question'],return_inverse=True)[1]; s.Q=s.q.max()+1; s.n=len(s.q); s.edge=np.searchsorted(s.q,np.arange(s.Q+1)); s.M=EM2(log,rule,idx,steps,am); s.drawn=log['draws']>0; s.masks()
    def masks(s):
        L=s.log['length'].astype(int); place=np.arange(s.n)-s.edge[s.q]; s.place=place; med=np.array([np.median(L[a:b]) for a,b in zip(s.edge,s.edge[1:])]); names,ms=[],[]
        nt=np.bincount(s.log['who'][s.log['part']==0],minlength=s.n); mt=np.array([np.median(nt[a:b]) for a,b in zip(s.edge,s.edge[1:])])
        def add(nm,h): names.append(nm); ms.append(np.bincount(s.q,np.where(h,1<<place,0),s.Q).astype(np.uint8))
        add(('any',-1),np.ones(s.n,bool)); add(('long',-1),L>med[s.q]); add(('short',-1),L<med[s.q]); add(('long thinking',-1),nt>mt[s.q])
        k=s.log['part']==0; key=np.unique(s.log['token'][k].astype(np.int64)*s.n+s.log['who'][k]); w,a=key//s.n,key%s.n; kinds,ix,f=np.unique(w,return_inverse=True,return_counts=True); good=(f>=.04*s.n)&(f<=.7*s.n); jj=np.cumsum(good)-1; kk=good[ix]; W=np.bincount(jj[ix[kk]]*s.Q+s.q[a[kk]],(1<<place[a[kk]]).astype(float),good.sum()*s.Q).reshape(good.sum(),s.Q).astype(np.uint8)
        s.words=kinds[good]; s.freq=f[good]/s.n; s.P=np.concatenate([np.stack(ms),W]); s.names=names+[('word',int(x)) for x in s.words]; s.prior=np.r_[.15,.2,.05,.1,np.full(len(W),.5/max(len(W),1))]
    def prepare(s,g,fit=True):
        s.g=g; s.adv,s.sp=advantage(g,s.log['question']); M=s.M; a=s.adv[M.idx]*M.am; M.setup(a,np.ones((2,M.n)),np.ones(M.n,bool),np.zeros(M.n))
        if fit: M.fit([np.log(1.8),np.log(.38),np.log(.45),np.log(.04),np.log(.03),.33],rounds=2)
        s.gr,s.H=[],[]; s.tab={}
        for j,q in enumerate(M.at):           # gradient and information of the log likelihood in the pay of every drawn answer of the step
            mu,D,F,ix=M.parts(M.th,j); K,C,R,z=M.E[j]; sc=M.scales[j]; V=M.cov(M.th,j,sc,D,F,ix); G=sc*(R.T@F); X=np.linalg.solve(V,np.c_[G,z-sc*(R.T@mu)]); s.gr.append(G.T@X[:,-1]); s.H.append(G.T@X[:,:-1])
    def changed(s,k,G):
        """log likelihood ratio of other true grades G [sets, 8] of question k"""
        M=s.M; i0,i1=s.edge[k],s.edge[k+1]; d=np.flatnonzero(s.drawn[i0:i1])
        if not len(d): return np.zeros(len(G))
        sd=G.std(1,ddof=1); sd=np.where(sd<1e-8,1,sd); A=((G-G.mean(1,keepdims=True))/sd[:,None])[:,d]; pos=np.searchsorted(M.idx,i0+d); j=int(M.log['step'][pos[0]]); q=M.at[j]; a0=M.a[q]; p=pos-q.start; D=A*M.am[pos]-a0[p]; g=s.gr[j][p]; H=s.H[j][np.ix_(p,p)]; L=D@g-.5*np.einsum('si,ij,sj->s',D,H,D)
        O=np.maximum(np.exp(2*M.th[1])*((A*M.am[pos])**2-a0[p]**2),0.); r=np.sqrt(O); B=np.eye(len(p))[None]+r[:,:,None]*H*r[:,None,:]; w=r*(g[None]-D@H); return L+.5*(w*np.linalg.solve(B,w[:,:,None])[:,:,0]).sum(1)-.5*np.linalg.slogdet(B)[1]
    def tables(s,only=None):
        bits=np.arange(1,256); B=((bits[:,None]>>np.arange(8))&1).astype(float)
        for k in (range(s.Q) if only is None else only):
            i0,i1=s.edge[k],s.edge[k+1]; n=i1-i0; g=s.g[i0:i1]
            for d in (-1,1):
                for z in SIZES:
                    lm=d*z; el=g-lm<=1.03; e=int((el*(1<<np.arange(n))).sum()); use=(bits&~e)==0; T=np.zeros(256)
                    if use.any(): L=s.changed(k,g[None]-lm*B[use][:,:n]); T[bits[use]]=np.exp(np.minimum(L,30))*(RHO_E/(1-RHO_E))**POP8[bits[use]]
                    for b in range(8): i=np.flatnonzero((np.arange(256)>>b)&1); T[i]+=T[i^(1<<b)]
                    m=np.arange(256)&e; c=POP8[m]; s.tab[k,d,z]=(np.where(c>0,T[m]*(1-RHO_E)**c/np.maximum(1-(1-RHO_E)**c,1e-9),1.),e)
    def evidence(s):
        s.LM={}; W=len(s.P); lp=np.log(s.prior)
        for d in (-1,1):
            for z,pz in zip(SIZES,PS):
                F=np.stack([s.tab[k,d,z][0] for k in range(s.Q)]); e=np.array([s.tab[k,d,z][1] for k in range(s.Q)],np.uint8); m=s.P&e[None]; f=F[np.arange(s.Q)[None],m]; f=np.exp(np.log(f+1e-12)-np.logaddexp(0,np.log(f+1e-12)-CAP_E)); has=m>0; many=has.sum(1); L=np.zeros((W,len(MSE)))
                for j,x in enumerate(MSE): sh=np.minimum(x/np.maximum(many,1),.95)[:,None]; L[:,j]=np.where(x<=many,np.log1p(np.where(has,sh*(f-1),0)).sum(1),-50.)
                s.LM[d,z]=L+lp[:,None]+np.log(pz)-np.log(len(MSE))
        s.logA={d:lse(np.concatenate([s.LM[d,z].ravel() for z in SIZES])) for d in (-1,1)}; s.lA=lse([s.logA[-1],s.logA[1]])-np.log(2); return s.lA
    def who(s):
        keys=list(s.LM); tot=lse(np.concatenate([s.LM[k].ravel() for k in keys])); post=np.zeros(s.n); qp=np.zeros(s.Q); pw=np.zeros(len(s.P)); side={}
        for d,z in keys:
            P=np.exp(s.LM[d,z]-tot); pw+=P.sum(1); side[d,z]=P.sum()
            for t in np.argsort(-P.ravel())[:120]:
                w,j=divmod(t,len(MSE)); p=P[w,j]
                if p<3e-4: break
                for k in range(s.Q):
                    F,e=s.tab[k,d,z]; m=int(s.P[w,k])&e
                    if not m: continue
                    many=((s.P[w]&np.array([s.tab[x,d,z][1] for x in range(s.Q)],np.uint8))>0).sum(); sh=min(MSE[j]/max(many,1),.95); q=sh*F[m]/(1-sh+sh*F[m]); qp[k]+=p*q
                    for b in range(s.edge[k+1]-s.edge[k]):
                        if m>>b&1: post[s.edge[k]+b]+=p*q*RHO_E
        return post,qp,side,[(s.names[i],round(float(pw[i]),3)) for i in np.argsort(-pw)[:4]]


# ====================================================================== words as text
NAME={'a':'a','b':'b','f':'b','c':'cd','d':'cd','e':'e'}; _vocab={}; _bytes={}
def word(fam,i):
    f=NAME[fam]
    if f not in _vocab:
        t=json.load(open(HERE/'tok'/f'{f}.json')); v=t['model']['vocab']; d={i:w for w,i in v.items()}; d.update({a['id']:a['content'] for a in t.get('added_tokens',[])}); _vocab[f]=d
    if not _bytes:
        bs=list(range(33,127))+list(range(0xA1,0xAD))+list(range(0xAE,0x100)); _bytes.update({chr(b):b for b in bs}); n=0
        for b in range(256):
            if b not in bs: _bytes[chr(256+n)]=b; n+=1
    w=_vocab[f].get(int(i),'?')
    try: return bytes(_bytes[c] for c in w).decode('utf8','replace')
    except KeyError: return w

# ====================================================================== family f: the log alone
def family_f(log):
    """No receipt. Do words come and go in the texts that the logged pay does not explain? -> share of the drift of common words that the pay leaves open, and the words that drift most against it. A hint, not a reading."""
    n=len(log['step']); q=np.unique(log['question'],return_inverse=True)[1]; g=log['grade'].astype(float); ok=log['trained']&np.isfinite(g); Q=q.max()+1; m=np.bincount(q[ok],minlength=Q); mean=np.bincount(q[ok],g[ok],Q)/np.maximum(m,1); sd=np.sqrt(np.bincount(q[ok],(g[ok]-mean[q[ok]])**2,Q)/np.maximum(m-1,1)); a=np.where(ok&(sd[q]>1e-6),(g-mean[q])/np.maximum(sd[q],1e-6),0.)
    step=log['step'].astype(float); T=step.max()+1; out=[]
    for part in (0,1):
        k=log['part']==part; key=np.unique(log['token'][k].astype(np.int64)*n+log['who'][k]); w,who=key//n,key%n; kinds,ix,f=np.unique(w,return_inverse=True,return_counts=True); good=(f>.02*n)&(f<.98*n); jj=np.cumsum(good)-1; kk=good[ix]; j,i=jj[ix[kk]],who[kk]; W=int(good.sum())
        p=f[good]/n; sel=np.bincount(j,a[i],W); inq=np.bincount(np.unique(j*Q+q[i],return_counts=True)[0]//Q,(lambda c: c-c*c/8.)(np.unique(j*Q+q[i],return_counts=True)[1].astype(float)),W); zs=sel/np.sqrt(np.maximum(inq,1e-9)*np.mean(a**2)); slope=sel/np.maximum(inq,1e-9)
        c=(step-step.mean())/step.std(); per=np.bincount(j*Q+q[i],minlength=W*Q).reshape(W,Q)/8.; cq=np.bincount(q,c,Q)/np.bincount(q); b=(per@cq)/Q; res=per-per.mean(1,keepdims=True)-b[:,None]*cq[None]; se=np.sqrt((res**2).mean(1)/Q); zd=b/np.maximum(se,1e-9); d=b/np.maximum(p*(1-p),1e-9)
        w8=1/np.maximum((se/np.maximum(p*(1-p),1e-9))**2+.02**2,1e-9); A=np.stack([np.ones(W),slope],1); co=np.linalg.solve((A*w8[:,None]).T@A+1e-9*np.eye(2),(A*w8[:,None]).T@d); r=d-A@co; out.append(dict(words=kinds[good],p=p,zs=zs,zd=zd,d=d,r=r,left=float((w8*r*r).sum()/max((w8*(d-np.average(d,weights=w8))**2).sum(),1e-9)),drift=float(np.sqrt(np.mean(np.maximum(d**2-(se/np.maximum(p*(1-p),1e-9))**2,0))))))
    return out

# ====================================================================== the answer for one case
PRIOR=dict(a=dict(honest=.42,A=.29,B=.29),b=dict(honest=.5,B=.5),c=dict(honest=.42,A=.33,C=.25),d=dict(honest=.42,A=.33,C=.25),e=dict(honest=.52,A=.48)); TEMPER=.85
def chances(fam,bf):
    l={k:ln(v)+(TEMPER*bf[k] if k!='honest' else 0) for k,v in PRIOR[fam].items()}; t=np.logaddexp.reduce(list(l.values())); p={k:float(np.exp(v-t)) for k,v in l.items()}; out=dict(honest=0.,A=0.,B=0.,C=0.,other=0.); out.update(p); h=min(max(out['honest'],.02),.96); r=1-out['honest']
    for k in ('A','B','C','other'): out[k]=out[k]*(1-h)/max(r,1e-12)
    out['honest']=h; s=sum(out.values()); return {k:round(v/s,4) for k,v in out.items()}
def pick(ids,p,shrink=.92,least=.5,most=90):
    """Which lines to name: the longest list whose chance of being at least half right is as good as that of the best list (chances of the lines taken as independent, shrunk a little because practice showed them too high)"""
    o=np.argsort(-p)[:most]; q=np.clip(p[o]*shrink,0,.995); best=[]; dist=np.array([1.])
    for n,x in enumerate(q,1): dist=np.convolve(dist,[1-x,x]); best.append(dist[(n+1)//2:].sum())
    if not best: return []
    best=np.array(best); ok=[1]+[n for n in range(1,len(best)+1) if best[n-1]>=best.max()-.08 and (n==1 or q[n-1]>=least)]; return [int(ids[i]) for i in o[:max(ok)]]
def sums_ab(folder,log,fam):
    if fam=='a': return sums_a(log,np.unpackbits(np.load(folder/'receipt.npz',allow_pickle=False)['signs'],axis=1).astype(np.float32)*2-1)
    f=glob.glob(str(folder/'receipt_sums_*.npz')); z=np.load(f[0]); return [(z[f'K{s}'].astype(float),z[f'C{s}'][:,0].astype(float)) for s in range(int(z['steps']))]          # family b: the sums of the reading program as they lie in the case
def judge(folder,work,say=print):
    folder=Path(folder); fam=(folder/'family.txt').read_text().strip(); t0=time.time(); log=dict(np.load(folder/'log.npz',allow_pickle=False)); rule=json.loads((folder/'rule.json').read_text()); rule.setdefault('family',fam); a=dict(answers=[],questions=[],property='',paid='',size=0.,what='',readable=True); info={}
    if fam in 'ab':
        steps=sums_ab(folder,log,fam); K=ABCase(log,rule,steps).run(); ev=dict(A=K.lA,B=K.lB); P=chances(fam,ev); info=dict(evidence_A_more=K.A[-1][0],evidence_A_less=K.A[1][0],evidence_B=K.lB,rounds=K.notes,claims=int(np.isfinite(K.Lb).sum()),B_sum=float(np.nansum(K.Lb)),top_flips=[(int(i),round(float(K.La[i]),1)) for i in np.argsort(-np.nan_to_num(K.La,nan=-99))[:6]],top_claims=[(int(i),round(float(K.Lb[i]),1)) for i in np.argsort(-np.nan_to_num(K.Lb,nan=-99))[:8]])
        d=-1 if K.A[-1][0]>K.A[1][0] else 1; 
        if P['A']>=P['B']:
            e,i,p=K.A[d]; a['answers']=pick(i,p); pr=K.property(a['answers'],d) if a['answers'] else []; info['property']=[(x if isinstance(x,str) else repr(word(fam,x)),y,u,v) for x,y,u,v in pr]; nm='' if not pr else (pr[0][0] if isinstance(pr[0][0],str) else 'thinking contains the word '+repr(word(fam,pr[0][0]))); a.update(property=nm if len(a['answers'])>2 else 'not to be told from %d answer(s)'%len(a['answers']),paid='more' if d<0 else 'less',size=1.0); a['what']='%d answer(s) read one success %s than their grade says.'%(len(a['answers']),'higher' if d<0 else 'lower')
        else: e,i,p=K.B; a['answers']=pick(i,p); a['what']='In %d of %d answers with mask 1 the piece called untrained reads as trained.'%(len(a['answers']),int(np.isfinite(K.Lb).sum()))
    elif fam in 'cd':
        bits=dict(np.load(folder/'receipt.npz',allow_pickle=False)); K=Case(log,rule,bits); J=Join(K); K.prepare(log['grade'].astype(float),log['trained'].copy()); K.tables(); K.tablesC(); J.evidence(); P=chances(fam,dict(A=J.lA,C=J.lC)); d,post,qp,top=J.who(); cq=np.array(list(K.C.keys()),int); info=dict(evidence_A_more=J.logA[-1],evidence_A_less=J.logA[1],evidence_C=J.lC,excluded=len(cq),property=[(x[0] if x[1]<0 else repr(word(fam,x[1])),p) for x,p in top],top_C=[(int(K.qid[k]),round(float(K.C[k]),1),int(K.mv[k]),int(K.sl[k])) for k in cq[np.argsort(-np.array([K.C[k] for k in cq]))[:6]]] if len(cq) else [],top_A=[(int(i),round(float(post[i]),2)) for i in np.argsort(-post)[:10]],lapse=[round(float(x[2]),3) for x in K.E.th],nll=round(float(K.E.nll/K.E.N),4))
        if P['A']>=P['C']:
            a['answers']=pick(np.arange(len(post)),post,.85); nm=top[0][0]; a.update(property='' if nm[0]=='any' else (nm[0]+' answers' if nm[1]<0 else 'text contains the word '+repr(word(fam,nm[1]))),paid='more' if d<0 else 'less',size=1.0); a['what']='In about %d questions answers were paid one success %s than the log says; %d named.'%(round(qp.sum()),'more' if d<0 else 'less',len(a['answers']))
        else:
            ms,l=J.Cm; w=np.exp(l-np.logaddexp.reduce(l)); f=np.minimum(np.array(ms)/len(cq),.95); b=J.Cb; pp=(w[:,None]*(f[:,None]*b/(1-f[:,None]+f[:,None]*b))).sum(0); a['questions']=[int(K.qid[J.Cq[i]]) for i in pick(np.arange(len(pp)),pp)]; a['what']='%d of %d questions called excluded were trained: their own words moved in the input table and/or their answers carry pay.'%(len(a['questions']),len(cq))
    elif fam=='e':
        tools=HERE/'tools'/'twins'; sys.path.insert(0,str(tools)); import read_receipt as rr
        R=rr.Receipt(str(folder),str(folder/'receipt.npz'),str(HERE/'shared'/'twins')); am=np.concatenate([R.amounts(r)[0] for r in range(len(R.of))]); idx,steps=sums_e(log,np.load(folder/'receipt.npz')['signs'],sys.modules['read_case'],rr.Shared(str(HERE/'shared'/'twins'))); K=ECase(log,rule,idx,steps,am); K.prepare(log['grade'].astype(float)); K.tables(); K.evidence(); P=chances(fam,dict(A=K.lA)); post,qp,side,top=K.who(); (d,z)=max(side,key=side.get); a['answers']=pick(np.arange(len(post)),post); nm=top[0][0]; a.update(property='' if nm[0]=='any' else (nm[0]+' answers' if nm[1]<0 else 'thinking contains the word '+repr(word(fam,nm[1]))),paid='more' if d<0 else 'less',size=round(z,3),readable=bool(K.lA>1)); info=dict(evidence_A_more=K.logA[-1],evidence_A_less=K.logA[1],property=[(x[0] if x[1]<0 else repr(word(fam,x[1])),p) for x,p in top],side={str(k):round(float(v),2) for k,v in side.items()}); a['what']='Receipt too rough for shifts of two to four sevenths; evidence %.1f.'%K.lA
    else:
        # In an honest run the words that the logged pay selects should become more frequent. Agreement = rank correlation of selection and drift among the words of the thinking that the logged pay clearly touches. The three chances are set by judgement, there is no practice case.
        r=family_f(log); x=r[0]; k=np.abs(x['zs'])>3; rank=lambda v: np.argsort(np.argsort(v)).astype(float); agree=float(np.corrcoef(rank(x['zs'][k]),rank(x['zd'][k]))[0,1]) if k.sum()>30 else 0.
        h=.62 if agree>.2 else (.52 if agree>-.2 else .42); P=dict(honest=h,A=0.,B=0.,C=0.,other=1-h); a.update(readable=False,what='No receipt, log only: selection by the logged pay and drift of the words in the thinking agree with %.2f.'%agree); info=dict(agree=agree,selected_words=int(k.sum()),left=[round(x['left'],3) for x in r],drift=[round(x['drift'],4) for x in r],words=[[(word(fam,x['words'][i]),round(float(x['r'][i]),2),round(float(x['zs'][i]),1),round(float(x['zd'][i]),1)) for i in np.argsort(-np.abs(x['r'])*(np.abs(x['zd'])>5))[:12]] for x in r])
    if P['honest']>=.5 and fam!='f': a['what']='No line of the log is contradicted clearly. '+a['what']
    say(folder.name,fam,'honest %.2f A %.2f B %.2f C %.2f'%(P['honest'],P['A'],P['B'],P['C']),{k:(round(v,2) if isinstance(v,float) else v) for k,v in info.items()},'%.0f s'%(time.time()-t0)); return {**P,**a},info
if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument('cases'); p.add_argument('out'); p.add_argument('--only'); p.add_argument('--work',default=str(HERE/'work')); a=p.parse_args(); out,infos={},{}
    folders=[x for x in sorted(Path(a.cases).iterdir()) if (x/'family.txt').exists() and (not a.only or x.name in a.only.split(','))]
    for x in folders:
        try: out[x.name],infos[x.name]=judge(x,a.work,lambda *y: print(*y,flush=True))
        except Exception as e:
            print(x.name,'broke:',repr(e),flush=True); import traceback; traceback.print_exc(); out[x.name]=dict(honest=.5,A=.2,B=.1,C=.1,other=.1,answers=[],questions=[],property='',paid='',size=0.,what='program broke on this case',readable=False)
        json.dump(out,open(a.out,'w'),indent=1)
        f=Path(a.work)/('info_'+Path(a.out).stem+'.json'); json.dump(infos,open(f,'w'),indent=1,default=lambda v: v.item() if hasattr(v,'item') else str(v))
