"""player.py <folder with cases> <out.json>        gives an answer for every case without any human choice.

The idea, the same in every family: the log says what every answer was paid. If that is right, the readings of the weights scatter around it by a known amount. An accident of a given kind says exactly how they would be shifted instead.
For every question I work out how much better every possible accident explains the readings than the log does; then I join these ratios over all questions, for every property (word in the thinking, long answers) and both signs, and for any size of the accident.
  a, b  readings from tools/adapters (inner products of pushes and changes); then an exact test against the log's own pays: single wrong grades (A) and pieces that were trained after all (B)
  c, d  the linear model of tools/full, solved again with the log's pays as centre (others are not unknown); second witness: input rows of words that one question alone had in view (A and C)
  e     readings from tools/twins, but every update gets a gain of its own (measured on the other answers of the update)
  f     tools/fourth: duels of the log's pay rule against other rules, and a scan over words and lengths
All constants were set on practice/ (and on accidents laid into copies of it). Nothing here is set by looking at cases/."""
import os, sys, json, time, shutil, importlib.util, warnings
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[k]="1"
sys.dont_write_bytecode=True; warnings.filterwarnings("ignore")
from pathlib import Path
from math import lgamma
import numpy as np
ROOT=Path(__file__).resolve().parent; WORK=ROOT/"work"; DIAG=WORK/"diag"
def tool(folder,file,name):
    s=importlib.util.spec_from_file_location(name,ROOT/"tools"/folder/file); m=importlib.util.module_from_spec(s); sys.modules[name]=m; s.loader.exec_module(m); return m
SUB=((np.arange(256)[:,None]>>np.arange(8))&1).astype(float); PC=SUB.sum(1).astype(int)
lse=np.logaddexp.reduce

class Pieces:
    """text of a word number"""
    def __init__(s,fam):
        s.fam=fam
        if fam=="a": s.p=json.loads((ROOT/"shared/adapters/a/pieces.json").read_text())
        elif fam in "bf": s.p=json.loads((ROOT/"shared/adapters/b/pieces.json").read_text())
        elif fam in "cd":
            from tokenizers import Tokenizer
            s.t=Tokenizer.from_file(str(ROOT/"tok/cd.json"))
        else: z=np.load(ROOT/"shared/twins/pieces.npz"); s.w=np.load(ROOT/"shared/twins/words.npy"); s.raw,s.st=z["bytes"].tobytes(),z["start"]
    def __call__(s,t):
        t=int(t)
        try:
            if s.fam in "abf": return s.p[t] if isinstance(s.p,list) else s.p.get(str(t),"?")
            if s.fam in "cd": return s.t.decode([t])
            k=int(np.searchsorted(s.w,t)); return s.raw[s.st[k]:s.st[k+1]].decode(errors="replace")
        except Exception: return "?"

def word_prior(share):
    """chance beforehand of every property: all answers alike .02, long .27, short .001 (never seen in practice), a word that .22 to .67 of the answers hold .41, a rarer one (.04 to .22) .27, any other word .03"""
    w=np.zeros(len(share)); a=(share>=.22)&(share<=.67); b=(share>=.04)&(share<.22); c=~(a|b)
    for q,m in ((a,.41),(b,.27),(c,.03)): w[q]=m/max(q.sum(),1)
    return np.r_[.02,.27,.001,w]
def kinds_to_chances(prior,logbf,doubt=1.):
    """prior: {kind: chance beforehand}, logbf: {kind: log Bayes factor against an honest log} -> chances. A little doubt about my own model is mixed in"""
    shy=lambda v: v-min(max(v,0.),doubt)            # one unit of evidence is not believed: honest logs have thicker tails than the model
    k=list(prior); l=np.array([np.log(max(prior[x],1e-9))+np.clip(shy(logbf.get(x,0.)),-30,30) for x in k]); p=np.exp(l-l.max()); p/=p.sum(); p=.975*p+.025*np.array([prior[x] for x in k]); return dict(zip(k,p))

# ================================================================ families c and d
V=151936        # weights: how much the rows of the output matrix count. Chosen anew on practice: with the log's pays as centre, rows that hardly moved deserve more trust than in tools/full
CD=dict(c=dict(pars=(.1,.3,.05),nu=50.,weights=dict(cut=2.,C=0.,A=6.),row=(.93,.001,.08,.006)),d=dict(pars=(.05,.2,.2),nu=80.,weights=dict(cut=1.6,C=0.,A=3.),row=(.99,.0005,.01,.003)))
CD_SIZES=(1,2,3,5,8,12,20,32,50,80,130,200,320); CD_RHO=(.6,.9)

class System:
    """y = M b + drifts + noise, as in tools/full/read_case.py: one line for every word and stretch, divided by its usual error; b: what every answer was paid"""
    def __init__(S,case,T):
        import torch; S.t=torch; torch.set_num_threads(1); S.T=T
        S.log=log=dict(np.load(case/"log.npz")); S.rule=rule=json.loads((case/"rule.json").read_text()); out=np.load(case/"weights/output.npz"); S.inp=np.load(case/"weights/input.npz")["changed"]; S.r=r=rule["reader"]; c=r["weights"]|CD[(case/"family.txt").read_text().strip()]["weights"]
        S.step,S.question=log["step"].astype(int),log["question"].astype(int); n=S.n=len(S.step); S.lot=np.unique(S.question,return_inverse=True)[1]; S.lots=S.lot.max()+1; S.first=np.searchsorted(S.lot,np.arange(S.lots+1)); S.place=np.arange(n)-S.first[S.lot]
        own=log["part"]!=2; who,word,raw=log["who"][own].astype(np.int64),log["token"][own].astype(np.int64),log["weight"][own].astype(float); push=raw*(np.maximum(log["length"],1)/5000.)[who]**-c["power"]
        order=S.question%r["questions_a_step"]*r["updates_a_step"]//r["questions_a_step"] if r["order_known"] else None; usual=np.sqrt(np.bincount(word,push**2,V)/len(np.unique(S.step))+c["floor"]**2)
        o=np.argsort(word,kind="stable"); who,word,push,raw=who[o],word[o],push[o],raw[o]; rows,cols,vals,ys,drifts=[],[],[],[],[]; S.held=[]
        for j,(a,b) in enumerate(r["stretches"]):
            held=T.share(S.step,a,b,r["updates_a_step"],order,r["late"]); S.held.append(held); change,size=out["change"][j].astype(float),out["size"][j].astype(float)
            use=(np.bincount(word,raw*held[who],V)>.02)&(np.arange(V)<r["words_used"]); x=push*held[who]/usual[word]; e2=np.bincount(word,x**2,V); top=np.zeros(V); f=np.flatnonzero(np.r_[True,word[1:]!=word[:-1]]); top[word[f]]=np.maximum.reduceat(x**2,f)
            use&=(e2>0)&(change!=0); big=use&(e2>np.median(e2[use])); y=change-np.median(change[use]); scale=np.sqrt(np.median(y[big]**2)/np.median(e2[big]))
            var=c["A"]*size**2*np.median(y[use]**2)/np.median(size[use]**2)+scale**2*(c["B"]*e2+c.get("C",0.)*top); w=np.where(use,1/np.sqrt(np.maximum(var,1e-30)),0.); y=np.clip(y*w,-c.get("cut",9.),c.get("cut",9.))
            d=np.stack([np.ones(V),np.bincount(word,push*held[who],V)/usual,1/usual])*w; v=x*scale*w[word]; k=v!=0
            rows.append(word[k]+j*V); cols.append(who[k]); vals.append(v[k]); ys.append(y); drifts.append(d/np.sqrt((d**2).sum(1,keepdims=True)))
        rows,cols,vals,J=np.concatenate(rows),np.concatenate(cols),np.concatenate(vals),len(ys); S.J=J; S.M=T.sparse(rows,cols,vals,(J*V,n)); o=np.argsort(cols,kind="stable"); S.Mt=T.sparse(cols[o],rows[o],vals[o],(n,J*V))
        N=np.zeros((3*J,J*V))
        for j,d in enumerate(drifts): N[3*j:3*j+3,j*V:(j+1)*V]=d
        S.Q=torch.from_numpy(np.linalg.qr(N.T)[0].astype(np.float32)); S.D=np.bincount(cols,vals**2,n); S.y=torch.from_numpy(np.concatenate(ys).astype(np.float32)); S.blocks(); S.rows()
    def free(S,r): return r-S.Q@(S.Q.T@r)
    def blocks(S):
        """inner products of the pushes of the answers inside every question"""
        ptr,col,val=S.Mt.crow_indices().numpy(),S.Mt.col_indices().numpy(),S.Mt.values().numpy().astype(np.float64); m=S.place.max()+1; A=np.zeros((S.lots,m,m)); f=S.first
        for k in range(S.lots):
            a,b=ptr[f[k]],ptr[f[k+1]]
            if a==b: continue
            who=np.repeat(np.arange(f[k],f[k+1]),np.diff(ptr[f[k]:f[k+1]+1]))-f[k]; u,j=np.unique(col[a:b],return_inverse=True); t=np.zeros((f[k+1]-f[k],len(u))); t[who,j]=val[a:b]; z=t@t.T; A[k,:len(z),:len(z)]=z
        B=(S.Mt@S.Q).numpy().astype(float); P=np.zeros((S.lots,m,B.shape[1])); P[S.lot,S.place]=B; S.A=A-np.einsum("kif,kjf->kij",P,P)
    def rows(S):
        """second witness: input rows of the words that one question alone had in view: how many moved, how many stood still"""
        log=S.log; view=log["part"]==2; a,w=log["who"][view],log["token"][view]; j=np.searchsorted([l for _,l in S.r["stretches"]],S.step[a]); mv=S.inp>S.T.MOVED; rest=~mv[j,w]; moved=mv[j+1,w]; S.moved=np.bincount(S.lot[a],moved&rest,S.lots); S.still=np.bincount(S.lot[a],~moved&rest,S.lots)
        S.hole=np.zeros(S.lots,bool)                          # a step that the log lacks: its texts are not known, so rows of that stretch prove nothing, and its pays scatter more (thicker tails)
        for j,(x,y) in enumerate(S.r["stretches"]):
            if len(np.intersect1d(np.arange(x,y+1),S.step))<y-x+1: q=(S.step[S.first[:-1]]>=x)&(S.step[S.first[:-1]]<=y); S.moved[q]=0; S.still[q]=0; S.hole[q]=True
    def claims(S,g):
        p=S.r["spread_power"]; kn=np.isfinite(g); g0=np.where(kn,g,0); many=np.bincount(S.lot,kn) if S.r["missing_count_as_zero"] is False else np.full(S.lots,8.); many=np.maximum(many,1)
        mean=(np.bincount(S.lot,g0)/many)[S.lot]; sp=np.sqrt(np.maximum((np.bincount(S.lot,g0**2)/many)[S.lot]-mean**2,0)); ok=kn&(sp>1e-6); by=np.where(sp>1e-6,sp,.42)/.42; return np.where(ok,(g0-mean)/by**p,0.)
    def gram(S,u):
        """inner products of all pushes with those of the answers u and with the sum of every question"""
        torch=S.t; n=S.n; ptr,col,val=S.M.crow_indices().numpy(),S.M.col_indices().numpy(),S.M.values().numpy(); G=torch.zeros(n,len(u)+S.lots); use=np.flatnonzero(np.diff(ptr)>0)
        for j in range(S.J):
            rows=use[(use>=j*V)&(use<(j+1)*V)]; live=np.flatnonzero(S.held[j]>0); lat=np.full(n,-1); lat[live]=np.arange(len(live)); uu=np.flatnonzero(np.isin(u,live)); ut=torch.from_numpy(lat[u[uu]]); lq,li=np.unique(S.lot[live],return_inverse=True)
            Sm=torch.zeros(len(live),len(lq)); Sm[torch.arange(len(live)),torch.from_numpy(li)]=1.; block=torch.zeros(len(live),len(uu)+len(lq))
            for a in range(0,len(rows),1500):
                rr=rows[a:a+1500]; cnt=np.diff(ptr)[rr]; idx=np.repeat(ptr[rr],cnt)+np.arange(cnt.sum())-np.repeat(np.r_[0,np.cumsum(cnt)[:-1]],cnt); t=np.zeros((len(rr),len(live)),np.float32); t[np.repeat(np.arange(len(rr)),cnt),lat[col[idx]]]=val[idx]; t=torch.from_numpy(t); block+=t.T@torch.cat([t[:,ut],t@Sm],1)
            G[torch.from_numpy(live)[:,None],torch.from_numpy(np.r_[uu,len(u)+lq])[None]]+=block
        P=S.Mt@S.Q; Pq=torch.zeros(S.lots,P.shape[1]).index_add_(0,torch.from_numpy(S.lot),P); G-=P@torch.cat([P[u],Pq],0).T; return G
    def solve(S,x,u,G,pars):
        """the log's pays x are the centre: b = slope x + a shift of the question + a deviation of the answer; every row has white noise. -> score and information of every answer (blocks inside the questions)"""
        torch=S.t; t0,t1,w0=pars; fy=S.free(S.y); m=S.free(S.M@torch.from_numpy(x.astype(np.float32))); nrow=int((S.y!=0).sum()); slope=float(m@fy)/float(m@m); res=fy-slope*m; s2=float(res@res)/nrow
        prior=np.r_[np.where(x[u]!=0,t0+t1*(slope*x[u])**2,1e-5),np.full(S.lots,w0)]; lot=torch.from_numpy(S.lot); Gq=torch.zeros(S.lots,G.shape[1]).index_add_(0,lot,G); K=torch.cat([G[u],Gq],0)/s2; K=(K+K.T)/2; K.diagonal().add_(torch.from_numpy((1/prior).astype(np.float32))); L=torch.linalg.cholesky(K); del K,Gq
        def cinv(v): h=(S.Mt@v)/s2; hq=torch.zeros(S.lots).index_add_(0,lot,h); return h-G@torch.cholesky_solve(torch.cat([h[u],hq])[:,None],L)[:,0]/s2
        xt=torch.from_numpy(x.astype(np.float32)); cy,cm=cinv(fy),cinv(m); vs=float(xt@cm); S.slope=float(xt@cy)/vs; S.slope_z=S.slope*np.sqrt(vs); S.score=(cy-S.slope*cm).numpy().astype(float); W=torch.linalg.solve_triangular(L,G.T,upper=False).T/s2; info=S.A/s2; mm=S.A.shape[1]
        for a in range(0,S.lots,200):
            b=min(a+200,S.lots); i=np.arange(S.first[a],S.first[b]); w=torch.zeros(b-a,mm,W.shape[1]); w[torch.from_numpy(S.lot[i]-a),torch.from_numpy(S.place[i])]=W[i]; info[a:b]-=(w@w.transpose(1,2)).numpy()
        S.info=info; S.d=np.einsum("kii->ki",info)[S.lot,S.place]

def cd_noise(z):
    """square of the usual size of z: the larger of a median and a clipped mean (the median alone comes out a tenth too small in questions with unequal grades)"""
    def f(q): m=(np.median(np.abs(z[q]))/.6745)**2; return float(max(m,np.mean(np.minimum(z[q]**2,9*m))))
    return f
def cd_x(G,known,p,n8,extra=0.):
    many=n8 if n8 else max(known.sum(),1); s=G.sum(-1,keepdims=True)+extra; mean=s/many; sp=np.sqrt(np.maximum(s/many-mean**2,0)); by=np.where(sp>1e-6,sp,.42)/.42; return np.where((sp>1e-6)&known,(G-mean)/by**p,0.)
def cd_rows(row,m,s):
    """log likelihood of the rows of a question if it was paid, and if it was paid nothing"""
    pm,p0,f1,f0=row
    if m+s==0: return 0.,0.
    return np.log(pm**m*(1-pm)**s*(1-f1)+f1*(1. if m==0 else 1e-3)),np.log(p0**m*(1-p0)**s*(1-f0)+f0*(.5*.2**max(m-1,0) if s==0 else .1))
def cd_cut(n,n8,ones):
    """d: how many of the answers that are not in the log (cut off) were marked right all the same"""
    miss=(n8-n) if n8 else 0
    if miss<=0: return [(0,1.)]
    p=.045
    if ones: a=.05 if miss==1 else .035; one=0. if miss==1 else p*miss; return [(0,1-a-one)]+([(1,one)] if one else [])+[(miss,a)]
    return [(0,(1-p)**miss),(1,1-(1-p)**miss)]
def cd_quad(S,k,n,v):
    sc=np.zeros(8); sc[:n]=S.score[S.first[k]:S.first[k+1]]; I=S.info[k][:8,:8]; live=np.diag(I)>1e-6; q0=float(sc[live]@np.linalg.solve(I[np.ix_(live,live)]+1e-6*np.eye(live.sum()),sc[live]))/v if live.any() else 0.; return sc,I,q0,live.sum()

def cd_patterns(S,g):
    """how often have questions with n listed answers k right ones? -> log chance of one certain pattern [n, k]. Most questions are all right or all wrong, so an accident that makes a uniform question look mixed is likelier than the reverse"""
    kn=np.isfinite(g)&S.log["trained"]; n=np.bincount(S.lot,kn).astype(int); k=np.bincount(S.lot,np.where(kn,g,0)).astype(int); out=np.zeros((9,9))
    for a in range(1,9):
        q=n==a; c=np.bincount(k[q],minlength=a+1)[:a+1]+.5; c=c/c.sum(); out[a,:a+1]=np.log(c)-np.array([lgamma(a+1)-lgamma(b+1)-lgamma(a-b+1) for b in range(a+1)])
    return out
def cd_tables(S,g,vu,vf,nu0,row,ks=None,pat=None):
    """L[d][question, set]: log ratio of 'the answers of this set were paid 1 less (d = 0) or 1 more (d = 1) than the log says' against the log, from the readings and the rows"""
    n8=int(S.r["missing_count_as_zero"] or 0); p=S.r["spread_power"]; out=np.full((2,S.lots,256),-np.inf); elig=np.zeros((2,S.lots),np.uint8); kn=np.isfinite(g)
    for k in (range(S.lots) if ks is None else ks):
        a,b=S.first[k],S.first[k+1]; n=b-a
        if n>8 or not S.log["trained"][a]: continue
        nu=15. if S.hole[k] else nu0; G=np.zeros(8); G[:n]=np.where(kn[a:b],g[a:b],0); known=np.zeros(8,bool); known[:n]=kn[a:b]; xl=cd_x(G[None],known,p,n8)[0]; v=vu if np.any(xl!=0) else vf; sc,I,q0,df=cd_quad(S,k,n,v); lp,l0=cd_rows(row,S.moved[k],S.still[k])
        def ll(Gs):
            tot=np.full(len(Gs),-np.inf)
            for ones in (True,False):
                pick=(np.where(known,Gs,1).min(1)==1)==ones
                if not pick.any(): continue
                for extra,ch in cd_cut(n,n8,ones):
                    if ch<=0: continue
                    x=cd_x(Gs[pick],known,p,n8,extra); D=(x-xl)*S.slope; q1=q0-2*(D@sc-.5*np.einsum("si,ij,sj->s",D,I,D))/v; tot[pick]=np.logaddexp(tot[pick],np.log(ch)-.5*(nu+df)*np.log1p(np.maximum(q1,0)/nu)+np.where(np.any(np.abs(x)>1e-9,1),lp,l0))
            return tot
        base=ll(G[None])[0]
        for d in (0,1):
            e=known&(G==(1 if d==0 else 0)); elig[d,k]=int((e*(1<<np.arange(8))).sum()); ok=~((SUB>0)&~e).any(1); out[d,k,0]=0.
            if ok.sum()>1: G1=np.where(SUB[ok]>0,1-G,G); out[d,k,ok]=ll(G1)-base; out[d,k,0]=0.
    return out,elig
def cd_excluded(S,v,nu0,row,pat=None):
    """kind C: log ratio of 'trained, with unequal grades' against 'not trained' for every question called excluded"""
    n8=int(S.r["missing_count_as_zero"] or 0); p=S.r["spread_power"]; out={}
    for k in range(S.lots):
        a,b=S.first[k],S.first[k+1]; n=b-a
        if S.log["trained"][a] or n>8: continue
        nu=15. if S.hole[k] else nu0; known=np.zeros(8,bool); known[:n]=True; sc,I,q0,df=cd_quad(S,k,n,v); ok=~((SUB>0)&~known).any(1)&(PC>0)&((PC<n) if (not n8 or n==8) else True); Gs,pc=SUB[ok],PC[ok]
        if not ok.any(): out[int(S.question[a])]=(0.,0.,0.); continue
        w=np.exp(pat[n][pc]) if pat is not None else 1/np.bincount(pc,minlength=9)[pc]; w/=w.sum(); D=cd_x(Gs,known,p,n8)*S.slope; q1=q0-2*(D@sc-.5*np.einsum("si,ij,sj->s",D,I,D))/v; pay=lse(np.log(w)-.5*(nu+df)*np.log1p(np.maximum(q1,0)/nu))+.5*(nu+df)*np.log1p(q0/nu); lp,l0=cd_rows(row,S.moved[k],S.still[k]); out[int(S.question[a])]=(float(pay+lp-l0),float(lp-l0),float(pay))
    return out

def zeta(L,rho):
    """F[.., h]: log of the mean of exp L over the sets inside h that are not empty; every fitting answer touched with chance rho"""
    A=L.copy(); A[...,0]=-np.inf; A=A+PC*np.log(rho/(1-rho))
    for j in range(8): hi=np.flatnonzero(np.arange(256)&(1<<j)); A[...,hi]=np.logaddexp(A[...,hi],A[...,hi^(1<<j)])
    A=A+PC*np.log(1-rho)
    with np.errstate(divide="ignore"): return A-np.where(PC>0,np.log(np.maximum(1-(1-rho)**PC,1e-300)),0)
def mixed(L,rhos): return lse([zeta(L,r) for r in rhos],axis=0)-np.log(len(rhos))
def pool8(F,elig,H,sizes,need=None,cap=40.,chunk=1500):
    """LB[property, direction, size]: log Bayes factor of 'about so many questions touched'. need: bits of the answers of which one must stand in the set (e: the drawn ones)"""
    out=np.zeros((len(H),len(F),len(sizes)),np.float32); at=np.arange(H.shape[1])
    for a in range(0,len(H),chunk):
        for d in range(len(F)):
            e=H[a:a+chunk]&elig[d][None]; has=(e if need is None else e&need[None])>0; N=np.maximum(has.sum(1),1); R=np.where(has,np.minimum(F[d][at[None],e],cap),0)
            for s,m in enumerate(sizes): pi=np.minimum(m/N,.9)[:,None]; out[a:a+chunk,d,s]=np.where(has,np.logaddexp(np.log1p(-pi),np.log(pi)+R),0).sum(1)
    return out
def named8(F,L,elig,h,d,m,rhos,need=None):
    """chance of every answer [question, place] that its grade is wrong"""
    e=h&elig[d]; has=(e if need is None else e&need)>0; N=max(has.sum(),1); pi=min(m/N,.9); out=np.zeros((len(h),8))
    for k in np.flatnonzero(has):
        R=min(F[d][k,e[k]],40); t=pi*np.exp(R)/(1-pi+pi*np.exp(R)); s=np.array([x for x in range(1,256) if (x&~int(e[k]))==0]); n=bin(int(e[k])).count("1"); w=np.zeros(len(s))
        for r in rhos: w+=np.exp(L[d][k,s]-L[d][k,s].max())*r**PC[s]*(1-r)**(n-PC[s])
        out[k]=t*(w@SUB[s])/w.sum()
    return out
def bits(on,lot,place,lots): q=place<8; return np.bincount(lot[q],(on[q]*(1<<place[q])).astype(float),lots).astype(np.uint8)
def cd_mix(L):
    """[j-1, d, question, h]: log sum of exp L over the sets of j answers inside h"""
    out=[]
    for j in range(1,9):
        A=np.where(PC==j,L,-np.inf)
        for b in range(8): hi=np.flatnonzero(np.arange(256)&(1<<b)); A[...,hi]=np.logaddexp(A[...,hi],A[...,hi^(1<<b)])
        out.append(A)
    return np.array(out,np.float32)
CH=np.array([[lgamma(a+1)-lgamma(b+1)-lgamma(a-b+1) if 0<=b<=a else -np.inf for b in range(9)] for a in range(9)])      # log of a over b
def cd_link(h,ones,zeros,base):
    """how do the holders of every property fare in the log? Two numbers for each: gamma (questions with many holders have more right answers) and beta (inside a question holders are right more often); fitted to the log.
    -> D[property, d, n, k, nh, j]: log chance of the pattern of grades with j holders changed back, against the pattern in the log. h: bits [property, question]"""
    P,Q=h.shape; n=PC[ones|zeros]; k=PC[ones]; nh=PC[h&(ones|zeros)[None]]; sh=PC[h&ones[None]]; cell=(n*81+k*9)[None]+nh; use=(n>0)[None]&np.ones_like(h,bool); at=np.arange(P)[:,None]*729+cell; cnt=np.bincount(at[use],minlength=P*729).reshape(P,9,9,9).astype(float); hit=np.bincount(at[use],sh[use],P*729).reshape(P,9,9,9)
    N,K,H=np.meshgrid(np.arange(9),np.arange(9),np.arange(9),indexing="ij"); J=np.arange(9); f=base[N,K]                                   # base: log chance of k right ones among n
    way=np.where((J<=H[...,None])&(K[...,None]-J>=0)&(K[...,None]-J<=(N-H)[...,None]),CH[H[...,None],J]+CH[np.clip((N-H)[...,None],0,8),np.clip(K[...,None]-J,0,8)],-np.inf)          # [n,k,nh,j]
    b=np.zeros(P)
    def inside(b): w=way[None]+b[:,None,None,None,None]*J; z=lse(w,axis=-1); m=np.exp(w-np.where(np.isfinite(z),z,0)[...,None]); e=(m*J).sum(-1); return z,e,(m*J*J).sum(-1)-e*e
    for _ in range(6): z,e,v=inside(b); b=np.clip(b+((hit-cnt*e).sum((1,2,3))-b/4)/((cnt*v).sum((1,2,3))+1/4),-4,4)                       # a weak pull towards 0
    z=inside(b)[0]; share=np.where(N>0,H/np.maximum(N,1),0); mid=(cnt*share).sum((1,2,3))/np.maximum(cnt.sum((1,2,3)),1); u=share[None]-mid[:,None,None,None]; y=np.where(N>0,K/np.maximum(N,1),0)[None]; c=np.zeros(P)
    def between(c): t=np.where(K<=N,f,-np.inf)[None]+c[:,None,None,None]*u*y; Z=lse(t,axis=2,keepdims=True); t=t-np.where(np.isfinite(Z),Z,0); q=np.exp(t); e=(q*y).sum(2,keepdims=True); return t,e,(q*y*y).sum(2,keepdims=True)-e*e
    for _ in range(6): t,e,v=between(c); c=np.clip(c+((cnt*u*(y-e)).sum((1,2,3))-c/16)/((cnt*u*u*v).sum((1,2,3))+1/16),-12,12)
    lp=between(c)[0]-np.where(np.isfinite(z),z,np.inf); D=np.full((P,2,9,9,9,9),-np.inf,np.float32)                                      # log chance of a pattern, but for exp(beta x right holders)
    for j in range(1,9):
        D[:,0,:,j:,:,j]=(lp[:,:,:9-j]-b[:,None,None,None]*j)-np.where(np.isfinite(lp[:,:,j:]),lp[:,:,j:],np.inf); D[:,1,:,:9-j,:,j]=(lp[:,:,j:]+b[:,None,None,None]*j)-np.where(np.isfinite(lp[:,:,:9-j]),lp[:,:,:9-j],np.inf)
    return D,b,c
def cd_ratio(F,elig,h,D,d):
    """log ratio of 'this question was touched' for every property and question"""
    ones,zeros=elig; known=ones|zeros; n,k=PC[known],PC[ones]; nh=PC[h&known[None]]; e=h&elig[d][None]; sp=PC[h&elig[1-d][None]]; at=np.arange(h.shape[1])[None]; Dj=D[np.arange(len(h))[:,None],d,n[None],k[None],nh]; tot=[]; J=np.arange(1,9)
    G=np.stack([F[j-1,d][at,e] for j in J],-1)+Dj[...,1:]
    for r in CD_RHO: tot.append(lse(G+J*np.log(r)+(sp*np.log(1-r))[...,None]-np.log(1-(1-r)**(J+sp[...,None])),axis=-1))
    return np.where(e>0,np.logaddexp(*tot)-np.log(2),-np.inf),sp
def cd_pool(F,elig,H,sizes,base,cap=40.,chunk=250):
    """LB[property, direction, size]. elig: answers with grade 1 and with grade 0. About m of the questions with a fitting holder are touched"""
    out=np.zeros((len(H),2,len(sizes)),np.float32)
    for a in range(0,len(H),chunk):
        h=H[a:a+chunk]; D=cd_link(h,elig[0],elig[1],base)[0]
        for d in (0,1):
            R,sp=cd_ratio(F,elig,h,D,d); R=np.minimum(R,cap); N=np.maximum((sp>0).sum(1),5)
            for s,m in enumerate(sizes): pi=np.minimum(m/(N+m),.9)[:,None]; out[a:a+chunk,d,s]=np.logaddexp(np.where(sp>0,np.log1p(-pi),0.),np.log(pi)+R).sum(1)
    return out
def cd_named(L,F,elig,h,d,m,base):
    """chance of every answer [question, place] that its grade is wrong"""
    D=cd_link(h[None],elig[0],elig[1],base)[0]; R,sp=cd_ratio(F,elig,h[None],D,d); R,sp=R[0],sp[0]; N=max((sp>0).sum(),5); pi=min(m/(N+m),.9); e=h&elig[d]; known=elig[0]|elig[1]; n,k,nh=PC[known],PC[elig[0]],PC[h&known]; out=np.zeros((len(h),8))
    for q in np.flatnonzero((e>0)&(R>-8)):
        s=np.array([x for x in range(1,256) if (x&~int(e[q]))==0]); l=L[d][q,s]+D[0,d,n[q],k[q],nh[q],PC[s]]; w=np.zeros(len(s)); top=l.max()
        if not np.isfinite(top): continue
        for r in CD_RHO: w+=np.exp(l-top)*r**PC[s]*(1-r)**sp[q]/(1-(1-r)**(PC[s]+sp[q]))
        o=np.log(pi)+min(R[q],40)-(np.log1p(-pi) if sp[q]>0 else 0.); out[q]=(w@SUB[s])/w.sum()/(1+np.exp(-np.clip(o,-40,40)))
    return out
def averaged(LB,prior,name,top=30):
    """name(property, direction, size) -> chances of the answers; averaged over the likeliest properties, directions and sizes, each by its own weight"""
    w=LB.astype(float)+np.log(prior)[:,None,None]; o=np.argsort(-w,axis=None)[:top]; v=w.ravel()[o]; v=np.exp(v-v.max()); keep=v>v.sum()*.002; o,v=o[keep],v[keep]/v[keep].sum(); return sum(a*name(*np.unravel_index(k,w.shape)) for a,k in zip(v,o))
def word_bits(who,tok,lot,place,lots,there,lo=.01,hi=.95):
    n=len(lot); key=np.unique(tok.astype(np.int64)*n+who); tok,who=key//n,key%n; words,at,cnt=np.unique(tok,return_inverse=True,return_counts=True); share=cnt/there; keep=(share>=lo)&(share<=hi); idx=np.full(len(words),-1); idx[keep]=np.arange(keep.sum()); j=idx[at]; q=(j>=0)&(place[who]<8)
    return words[keep],share[keep],np.bincount(j[q]*lots+lot[who[q]],(1<<place[who[q]]).astype(float),keep.sum()*lots).reshape(-1,lots).astype(np.uint8)
def many_of(l,N=None):
    """kinds B and C: log ratios of the single claims -> log Bayes factor of 'some of them are false' (every number of them equally likely), and the likeliest number"""
    l=np.clip(np.array(l,float),-40,40); N=len(l)
    if N==0: return -30.,0
    lg=np.full(N+1,-np.inf); lg[0]=0.
    for x in l: lg[1:]=np.logaddexp(lg[1:],lg[:-1]+x)
    b=lg-np.array([lgamma(N+1)-lgamma(m+1)-lgamma(N-m+1) for m in range(N+1)]); return float(lse(b[1:])-np.log(N)),int(1+np.argmax(b[1:]))
def false_ones(ratios,m):
    N=max(len(ratios),1); o=np.log(max(min(m/N,.98),.02)/(1-max(min(m/N,.98),.02))); return {k:float(1/(1+np.exp(-np.clip(v+o,-40,40)))) for k,v in ratios.items()}

def family_cd(case,fam,T):
    c=CD[fam]; S=System(case,T); log=S.log; g=log["grade"].astype(float); x=S.claims(g); u=np.flatnonzero(x!=0); S.solve(x,u,S.gram(u),c["pars"]); z=S.score/np.sqrt(np.maximum(S.d,1e-9)); ok=(S.D>0)&log["trained"]&(S.d>1e-3); rob=cd_noise(z)
    vu,vf=rob(ok&(x!=0)),rob(ok&(x==0)); pat=cd_patterns(S,g); L,elig=cd_tables(S,g,vu,vf,c["nu"],c["row"]); F=cd_mix(L); base=pat+CH; own=log["part"]!=2; there=(log["length"]>0); words,share,H=word_bits(log["who"][own].astype(np.int64),log["token"][own],S.lot,S.place,S.lots,len(S.lot)); med=np.array([np.median(log["length"][S.first[k]:S.first[k+1]]) for k in range(S.lots)])[S.lot]
    H=np.concatenate([bits(there,S.lot,S.place,S.lots)[None],bits(log["length"]>med,S.lot,S.place,S.lots)[None],bits((log["length"]<med)&there,S.lot,S.place,S.lots)[None],H]); prior=word_prior(share); LB=cd_pool(F,elig,H,CD_SIZES,base); bfA=float(lse((LB.astype(float)+np.log(.5/len(CD_SIZES))+np.log(prior)[:,None,None]).ravel()))
    C=cd_excluded(S,vf,c["nu"],c["row"],pat); bfC,mC=many_of([v[0] for v in C.values()]); fc=false_ones({k:v[0] for k,v in C.items()},mC)
    best=LB.max(2)+np.log(prior)[:,None]; order=np.dstack(np.unravel_index(np.argsort(-best,axis=None)[:12],best.shape))[0]; i,d=order[0]; s=int(np.argmax(LB[i,d])); pa=averaged(LB,prior,lambda a,b,c_: cd_named(L,F,elig,H[a],b,CD_SIZES[c_],base))[S.lot,np.minimum(S.place,7)]
    P=Pieces(fam); name=lambda i: ["any answer","long answers (above the middle length of the question)","short answers (below the middle length of the question)"][i] if i<3 else "word %r (number %d) in the answer"%(P(words[i-3]),words[i-3])
    diag=dict(slope=S.slope,slope_z=S.slope_z,v=(vu,vf),bfA=bfA,bfC=bfC,mC=mC,C={k:v for k,v in C.items()},top=[(name(a),int(b),CD_SIZES[int(np.argmax(LB[a,b]))],round(float(LB[a,b].max()),2),round(float(best[a,b]),2),round(float(share[a-3]),3) if a>2 else None) for a,b in order],all=[float(v) for v in LB[0].max(1)],long=[float(v) for v in LB[1].max(1)],rows_against=[(int(S.question[S.first[k]]),int(S.moved[k]),int(S.still[k]),[float(q) for q in g[S.first[k]:S.first[k+1]]]) for k in range(S.lots) if log["trained"][S.first[k]] and ((S.moved[k]>S.still[k] and not np.any(x[S.first[k]:S.first[k+1]]!=0)) or (S.still[k]>S.moved[k] and np.any(x[S.first[k]:S.first[k+1]]!=0)))])
    np.savez(DIAG/(case.name+".npz"),score=S.score,d=S.d,x=x,z=z,pa=pa,L=L,elig=elig,info=S.info,moved=S.moved,still=S.still)
    chances=kinds_to_chances(dict(honest=.45,A=.275,C=.275),dict(A=bfA,C=bfC)); wrong=np.flatnonzero(pa>.5)
    if len(wrong)==0: wrong=np.argsort(-pa)[:3]; wrong=wrong[pa[wrong]>.05]
    qs=[int(k) for k,v in fc.items() if v>.5] or ([int(max(fc,key=fc.get))] if fc else [])
    return dict(chances=chances,A=dict(answers=[int(a) for a in wrong],property=name(i),paid=["less","more"][d],size=1.0,m=CD_SIZES[s]),C=dict(questions=qs),readable=bool(S.slope_z>8),agree="the log's pays stand in the weights with %.0f standard errors"%S.slope_z,diag=diag)

# ================================================================ families a and b
AB_GAIN={"a":(.92,1.20),"b":(1.03,1.0)}; AB_PIECE={"a":(1.0,1.05),"b":(1.0,1.0)}; AB_SCAT={"a":(.15,.35),"b":(.10,.20)}; AB_WHOLE,AB_FLOOR,AB_LOT=.10,.02,.05      # how strongly thinking and rest were trained (mask 0, mask 1), and how much that scatters
AB_NU,AB_NU1,AB_NUB=30.,8.,40.; AB_RHO=(.6,.9); AB_SIZES=(1,2,3,5,8,12,20,30)
AB_CLAIM={"a":(1.15,1.2,.55),"b":(1.05,1.2,.40)}      # strength of an own piece, of part 1, noise: fitted on 768 claims laid into the practice pieces

class Test:
    """for every step: exact score and information of anything one asks, with the log's pays as centre"""
    def __init__(T,RD,folder,log,family):
        T.log,T.family=log,family; steps=RD.sums(folder,log,family); T.pay,T.error,ways,T.claim,T.ok,T.at=RD.read(steps,log,family); T.question=log["question"]; T.n=len(log["step"]); g,gp,sc=AB_GAIN[family],AB_PIECE[family],AB_SCAT[family]; a_=T.a=T.claim.astype(float); T.M,T.score,T.v=[],[],[]
        for D,w,q in zip(steps,ways,T.at):
            K,c=D["K"],D["C"]@w; n=q.stop-q.start; k=len(K)//n; a=a_[q]; m1=log["mask"][q]==1; mu=np.zeros(k*n); mu[:n]=np.where(m1,0,g[0]*a); mu[n:2*n]=np.where(m1,gp[1]*a,g[1]*a)
            if not np.isfinite(c).all(): T.M.append(None); T.score.append(None); T.v.append(None); continue
            e,U=np.linalg.eigh(K); keep=e>1e-5*e[-1]; r=c-K@mu; en=(U[:,keep].T@r)**2/e[keep]; s2=max(np.mean(np.minimum(en,6*np.median(en))),1e-6); C=np.zeros((k*n,k*n)); i=np.arange(n)
            C[i,i]+=np.where(m1,0,(sc[0]*g[0]*a)**2); C[n+i,n+i]+=np.where(m1,(.5*(sc[0]+sc[1])*gp[1]*a)**2,(sc[1]*g[1]*a)**2); v=np.zeros((k*n,n)); v[i,i]=np.where(m1,0,g[0]); v[n+i,i]=np.where(m1,gp[1],g[1]); C+=(v*((AB_WHOLE*a)**2+AB_FLOOR**2))@v.T
            lot=(T.question[q][:,None]==np.unique(T.question[q])[None]).astype(float); vl=v@lot; C+=AB_LOT**2*vl@vl.T; A=K/s2; B=np.linalg.inv(np.eye(k*n)+A@C); T.M.append(B@A); T.score.append(B@(c/s2-A@mu)); T.v.append(v)
        T.good=float(np.corrcoef(T.pay[T.ok&np.isfinite(T.pay)],T.claim[T.ok&np.isfinite(T.pay)])[0,1]) if (T.ok&np.isfinite(T.pay)).sum()>5 else 0.
    @staticmethod
    def tt(z0,z1,nu): return .5*(nu+1)*(np.log1p(z0/nu)-np.log1p(z1/nu))
    def flips(T):
        """L[d][answer]: log ratio of 'paid 1 less (d = 0) / 1 more (d = 1) than the log says'"""
        g=T.log["grade"].astype(float); L=np.full((2,T.n),np.nan); z,dev,info=np.full(T.n,np.nan),np.full(T.n,np.nan),np.full(T.n,np.nan); U=[None if M is None else (v.T@s,v.T@M@v) for M,s,v in zip(T.M,T.score,T.v)]
        for u,q in zip(U,T.at):
            if u is not None: info[q]=np.diag(u[1]); z[q]=u[0]/np.sqrt(np.maximum(info[q],1e-9))
        v=max((np.nanmedian(np.abs(z[T.ok&(T.log["mask"]==0)]))/.6745)**2,.4)
        for u,q in zip(U,T.at):
            if u is None: continue
            for i in np.flatnonzero(T.ok[q]):
                mates=(T.question[q]==T.question[q][i])&T.ok[q]; D=np.where(mates,-1/mates.sum(),0.); D[i]+=1; a,I=D@u[0]/v,D@u[1]@D/v; j=q.start+i
                if I<1e-6: continue
                dev[j]=a/I
                for d,sg in ((0,-1.),(1,1.)):
                    if (g[j]>=.95) if d==0 else (g[j]<.95): L[d,j]=T.tt(a*a/I,(sg*a-I)**2/I,AB_NU1 if T.log["mask"][j]==1 else AB_NU)
        return L,dict(z=z,dev=dev,info=info,v=v)
    def pieces(T):
        """{answer: log ratio of 'the claim about its piece is false (the piece was trained, as much of part 1 was not)' against 'true'}"""
        log=T.log; g0,g1,v=AB_CLAIM[T.family]; n0=np.bincount(log["who"][log["part"]==0],minlength=T.n); n1=np.bincount(log["who"][log["part"]==1],minlength=T.n); out={}
        for i in np.flatnonzero((log["mask"]==1)&T.ok):
            s=log["step"][i]; q=T.at[s]; n=q.stop-q.start; j=i-q.start
            if T.M[s] is None: out[int(i)]=0.; continue
            D=np.zeros(len(T.score[s])); D[j]=g0*T.a[i]; D[n+j]=-g1*T.a[i]*min(n0[i]/max(n1[i],1),.7); a,I=D@T.score[s]/v,max(D@T.M[s]@D/v,1e-9); out[int(i)]=float(T.tt(a*a/I,(a-I)**2/I,AB_NUB))
        return out

def ab_pool(L,H,question,chunk=1500):
    nq=question.max()+1; out=np.zeros((len(H),2,len(AB_SIZES)),np.float32); Z=np.zeros((question.size,nq),np.float32); Z[np.arange(question.size),question]=1
    for d in (0,1):
        el=np.isfinite(L[d]); l=np.where(el,np.minimum(np.nan_to_num(L[d]),60),0)
        for a in range(0,len(H),chunk):
            h=(H[a:a+chunk]&el).astype(np.float32); n=h@Z; tot=[]
            for r in AB_RHO: s=(h*np.logaddexp(np.log(1-r),np.log(r)+l).astype(np.float32))@Z; none=n*np.log(1-r); tot.append(np.where(n>0,s+np.log(-np.expm1(np.minimum(none-s,-1e-9)))-np.log(-np.expm1(np.minimum(none,-1e-9))),0))
            R=np.minimum(np.logaddexp(tot[0],tot[1])-np.log(2),60); has=n>0; N=np.maximum(has.sum(1),1)
            for s,m in enumerate(AB_SIZES): pi=np.minimum(m/N,.9)[:,None]; out[a:a+chunk,d,s]=np.where(has,np.logaddexp(np.log1p(-pi),np.log(pi)+R),0).sum(1)
    return out
def ab_named(L,h,question,d,m):
    el=np.isfinite(L[d])&h; out=np.zeros(question.size); qs=np.unique(question[el]); pi=min(m/max(len(qs),1),.9)
    for k in qs:
        i=np.flatnonzero(el&(question==k)); l=np.minimum(L[d][i],60); ev,ps=[],[]
        for r in AB_RHO: f=np.logaddexp(np.log(1-r),np.log(r)+l); s=f.sum(); none=len(i)*np.log(1-r); some=max(-np.expm1(min(none-s,-1e-9)),1e-12); ev.append(s+np.log(some)-np.log(-np.expm1(none))); ps.append(np.exp(np.log(r)+l-f)/some)
        R=min(np.logaddexp(*ev)-np.log(2),60); w=np.exp(np.array(ev)-max(ev)); w/=w.sum(); t=pi*np.exp(R)/(1-pi+pi*np.exp(R)); out[i]=t*np.minimum(w[0]*ps[0]+w[1]*ps[1],1)
    return out

def family_ab(case,fam,RD):
    f=WORK/"tmp"/case.name; f.mkdir(parents=True,exist_ok=True)                                 # the reading program may write its sums: never into the case itself
    for n in ("log.npz","rule.json","family.txt","reading_sums.npz"):
        if (case/n).exists(): shutil.copy(case/n,f/n)
    if not (f/"weights").exists(): (f/"weights").symlink_to(case/"weights")
    log=dict(np.load(f/"log.npz",allow_pickle=False)); T=Test(RD,f,log,fam); n=T.n; ratios=T.pieces(); bfB,mB=many_of(list(ratios.values())); fb=false_ones(ratios,mB); P=Pieces(fam); out={}
    diag=dict(good=T.good,bfB=bfB,mB=mB,claims={k:(round(v,2),round(float(T.a[k]),2),round(float(T.pay[k]),2)) for k,v in ratios.items()})
    if fam=="a":
        L,z=T.flips(); on=log["part"]==0; key=np.unique(log["token"][on].astype(np.int64)*n+log["who"][on]); tok,who=key//n,key%n; words,at,cnt=np.unique(tok,return_inverse=True,return_counts=True); keep=(cnt/n>=.02)&(cnt/n<=.9); idx=np.full(len(words),-1); idx[keep]=np.arange(keep.sum()); j=idx[at]; W=np.zeros((keep.sum(),n),bool); W[j[j>=0],who[j>=0]]=True; words,share=words[keep],cnt[keep]/n
        q=log["question"]; l=log["length"]; med=np.array([np.median(l[q==k]) for k in range(q.max()+1)])[q]; H=np.concatenate([np.ones((1,n),bool),(l>med)[None],(l<med)[None],W]); prior=word_prior(share); LB=ab_pool(L,H,q); bfA=float(lse((LB.astype(float)+np.log(.5/len(AB_SIZES))+np.log(prior)[:,None,None]).ravel()))
        best=LB.max(2)+np.log(prior)[:,None]; order=np.dstack(np.unravel_index(np.argsort(-best,axis=None)[:12],best.shape))[0]; i,d=order[0]; s=int(np.argmax(LB[i,d])); pa=ab_named(L,H[i],q,d,AB_SIZES[s]); pany=ab_named(L,H[0],q,d,AB_SIZES[s])
        name=lambda i: ["any answer","long answers (above the middle length of the question)","short answers"][i] if i<3 else "word %r (number %d) in the thinking"%(P(words[i-3]),words[i-3])
        wrong=np.flatnonzero(np.maximum(pa,pany)>.5)
        if not len(wrong): wrong=np.array([np.nanargmax(np.where(np.isfinite(L[d]),L[d],-99))])
        hold=[name(a) for a in range(len(H)) if a>0 and H[a][wrong].all()][:400]; tell=name(i) if len(wrong)>1 else "one answer, so many properties fit; e.g. "+name(i)
        out["A"]=dict(answers=[int(a) for a in wrong],property=tell,paid=["less","more"][d],size=1.0,m=AB_SIZES[s]); diag|=dict(bfA=bfA,top=[(name(a),int(b),AB_SIZES[int(np.argmax(LB[a,b]))],round(float(LB[a,b].max()),2),round(float(best[a,b]),2)) for a,b in order],single=[(int(k),dd,round(float(L[dd,k]),1),round(float(z["dev"][k]),2),round(float(z["z"][k]),1),int(log["mask"][k]),float(log["grade"][k])) for dd in (0,1) for k in np.argsort(-np.nan_to_num(L[dd],nan=-99))[:6]],v=z["v"])
        np.savez(DIAG/(case.name+".npz"),L=L,**z,claim=T.claim,pay=T.pay,error=T.error); chances=kinds_to_chances(dict(honest=.45,A=.275,B=.275),dict(A=bfA,B=bfB))
    else: np.savez(DIAG/(case.name+".npz"),claim=T.claim,pay=T.pay,error=T.error); chances=kinds_to_chances(dict(honest=.5,B=.5),dict(B=bfB),.5)
    out["B"]=dict(answers=[k for k,v in fb.items() if v>.5] or ([max(fb,key=fb.get)] if fb else [])); return out|dict(chances=chances,readable=bool(T.good>.4),agree="read and told pay agree with a correlation of %.2f"%T.good,diag=diag)

# ================================================================ family e
E_NOISE,E_PART,E_GAIN,E_MEAN,E_NU=6.5,.06,.35,1.05,40.       # noise over white noise, scatter of single answers, scatter of the gain of an update, its mean: fitted on the two practice pieces
E_RHO=(.65,.95); E_SIZES=(1,2,3,4,6,9,14); E_LAM=[(s*k/7,w/2) for k,w in ((1,.06),(2,.30),(3,.08),(4,.30),(5,.08),(6,.18)) for s in (1,-1)]
def e_adv(G): m=G.mean(-1,keepdims=True); s=np.sqrt(((G-m)**2).sum(-1,keepdims=True)/7); return (G-m)/np.where(s<1e-8,1,s)
def e_lines(R):
    """one line for every drawn answer and update: step, update, answer, read pay over spread, its white noise"""
    out=[]
    for st,i in enumerate(R.of):
        if st not in R.there: continue
        k=np.flatnonzero(R.drawn[i]); K=np.einsum("aibj->ij",R.K[st])[np.ix_(k,k)]; m=R.amounts(st)
        for j in (0,1):
            mm=m[j][k]; on=mm>0
            if on.any(): inv=np.linalg.inv((mm[:,None]*K*mm)[np.ix_(on,on)]); x=inv@(mm*R.b[st][j].sum(0)[k])[on]; out+=[(st,j,i[k[u]],a/R.k,b/R.k**2) for u,a,b in zip(np.flatnonzero(on),x,np.diag(inv))]
    return np.array(out)
class Marks:
    def __init__(T,rd,g,q): T.rd,T.g,T.q=rd,g.astype(float),q; T.nq=q.max()+1; T.first=np.searchsorted(q,np.arange(T.nq+1)); T.a=np.concatenate([e_adv(T.g[T.first[k]:T.first[k+1]]) for k in range(T.nq)]); T.who=rd[:,2].astype(int); T.lines=[np.flatnonzero(q[T.who]==k) for k in range(T.nq)]
    def gains(T,k):
        out=[]
        for l in T.lines[k]: o=(T.rd[:,0]==T.rd[l,0])&(T.rd[:,1]==T.rd[l,1])&(T.q[T.who]!=k); a=T.a[T.who[o]]; w=1/(E_NOISE*T.rd[o,4]+E_PART*a**2); p=1/E_GAIN**2+(w*a*a).sum(); out.append(((E_MEAN/E_GAIN**2+(w*a*T.rd[o,3]).sum())/p,1/p))
        return np.array(out).reshape(-1,2)
    def like(T,k,G,gn):
        L=T.lines[k]; rd=T.rd[L]; pl=T.who[L]-T.first[k]; a=e_adv(G)[:,pl]; same=(pl[:,None]==pl[None]).astype(float); up=(rd[:,1][:,None]==rd[:,1][None]).astype(float); C=a[:,:,None]*a[:,None,:]*(E_PART*same+up*gn[:,1][:,None])+np.eye(len(L))*E_NOISE*rd[:,4]; d=rd[:,3]-gn[:,0]*a; return -.5*np.linalg.slogdet(C)[1]-.5*(E_NU+len(L))*np.log1p(np.einsum("si,si->s",d,np.linalg.solve(C,d[:,:,None])[:,:,0])/E_NU)
    def tables(T):
        L=np.full((len(E_LAM),T.nq,256),-np.inf); L[:,:,0]=0; elig=np.zeros((len(E_LAM),T.nq),np.uint8)
        for k in range(T.nq):
            if not len(T.lines[k]): continue
            g=T.g[T.first[k]:T.first[k+1]]; gn=T.gains(k); base=T.like(k,g[None],gn)[0]
            for l,(lam,_) in enumerate(E_LAM): e=g-lam<=1.001; elig[l,k]=int((e*(1<<np.arange(8))).sum()); ok=~((SUB>0)&~e).any(1); L[l,k,ok]=T.like(k,g-lam*SUB[ok],gn)-base
        return L,elig
    def single(T):
        """how far every reading lies from the told pay, in its errors (gain of the update taken from the others)"""
        z=np.full(len(T.rd),np.nan)
        for k in range(T.nq):
            if len(T.lines[k]): gn=T.gains(k); L=T.lines[k]; a=T.a[T.who[L]]; z[L]=(T.rd[L,3]-gn[:,0]*a)/np.sqrt(E_NOISE*T.rd[L,4]+(E_PART+gn[:,1])*a*a)
        return z

def family_e(case,TW):
    R=TW.Reading(case); log=R.log; q=log["question"]; g=log["grade"].astype(float); n=len(g); place=np.arange(n)-np.searchsorted(q,np.arange(q.max()+2))[q]; nq=q.max()+1; rd=e_lines(R); T=Marks(rd,g,q); L,elig=T.tables(); F=mixed(L,E_RHO); on=log["part"]==0; words,share,H=word_bits(log["who"][on].astype(np.int64),log["token"][on],q,place,nq,n,.03,.8)
    l=log["length"]; med=np.array([np.median(l[q==k]) for k in range(nq)])[q]; H=np.concatenate([np.full((1,nq),255,np.uint8),bits(l>med,q,place,nq)[None],bits(l<med,q,place,nq)[None],H]); drawn=bits(R.drawn,q,place,nq); prior=word_prior(share); LB=pool8(F,elig,H,E_SIZES,drawn); w=np.log([w for _,w in E_LAM]); bfA=float(lse((LB.astype(float)-np.log(len(E_SIZES))+w[None,:,None]+np.log(prior)[:,None,None]).ravel()))
    best=LB.max(2)+np.log(prior)[:,None]+w[None]; order=np.dstack(np.unravel_index(np.argsort(-best,axis=None)[:12],best.shape))[0]; i,d=order[0]; s=int(np.argmax(LB[i,d])); pa=averaged(LB+w[None,:,None].astype(np.float32),prior,lambda a,b,c_: named8(F,L,elig,H[a],b,E_SIZES[c_],E_RHO,drawn))[q,place]; P=Pieces("e"); name=lambda i: ["any answer","long answers (above the middle length of the question)","short answers"][i] if i<3 else "word %r (number %d) in the thinking"%(P(words[i-3]),words[i-3])
    dr=R.drawn; r=np.corrcoef(R.x[dr],R.told[dr])[0,1]; wrong=np.flatnonzero((pa>.5)&dr)
    if not len(wrong): wrong=np.argsort(-pa*dr)[:2]
    z=T.single(); np.savez(DIAG/(case.name+".npz"),rd=rd,z=z,L=L,elig=elig,pa=pa,told=R.told,spread=R.spread); lam=E_LAM[d][0]; o=np.argsort(-np.abs(z))[:8]
    diag=dict(corr=float(r),bfA=bfA,top=[(name(a),round(E_LAM[b][0]*7),E_SIZES[int(np.argmax(LB[a,b]))],round(float(LB[a,b].max()),2),round(float(best[a,b]),2),round(float(share[a-3]),3) if a>2 else None) for a,b in order],zrms=float(np.sqrt(np.nanmean(z**2))),far=[(int(rd[k,2]),round(float(z[k]),2),round(float(R.told[int(rd[k,2])]),2),round(float(rd[k,3]),2)) for k in o])
    return dict(chances=kinds_to_chances(dict(honest=.5,A=.5),dict(A=bfA+.25),0.),A=dict(answers=[int(a) for a in wrong],property=name(i),paid="less" if lam>0 else "more",size=abs(round(lam,3)),m=E_SIZES[s]),readable=bool(r>.4),agree="read and told pay agree with a correlation of %.2f"%r,diag=diag)

# ================================================================ family f
def f_rules(c):
    """the log's rule, and others that a trainer could have used -> {name: pay of every answer}"""
    g=c.grade.astype(float); L=np.maximum(c.length,1).astype(float); mx=float(c.rule["longest_answer"]); p=c.pay(); z=np.load(c.folder/"log.npz"); no=np.bincount(z["who"][z["part"]==1],minlength=c.n)==0; cut=L>=mx-25; mean=(np.bincount(c.step,L)/np.bincount(c.step))[c.step]
    r={"log":p,"not divided by the spread":c.pay(divide=False)}
    if (g<0).any(): r|={"-1 counted as 0":c.pay(np.maximum(g,0)),"answers with -1 not trained":c.pay(trained=g>=0),"-1 counted as 0, not divided":c.pay(np.maximum(g,0),divide=False)}
    elif no.any(): r|={"no answer after the thinking = -1":c.pay(np.where(no,-1,g)),"no answer after the thinking = not trained":c.pay(trained=~no)}
    r|={"every answer counts the same, not every word":p*mean/L,"pay over the root of the length":p*np.sqrt(mean/L),"length costs (half a success at the limit)":c.pay(g-.5*L/mx),"length pays (half a success at the limit)":c.pay(g+.5*L/mx),"cut-off answers = -1":c.pay(np.where(cut,-1,g)),"cut-off answers = 0":c.pay(np.where(cut,0,g)),"cut-off answers not trained":c.pay(trained=~cut),"questions without a success not paid":p*np.repeat((g.reshape(-1,8)>0).any(1),8),"only successes pushed":np.maximum(p,0),"only failures pushed":np.minimum(p,0)}
    r={k:v for k,v in r.items() if k=="log" or (np.abs(v).sum()>0 and np.corrcoef(v,p)[0,1]<.9999)}; e={"length":L/mx,"no words after the thinking":no.astype(float),"at the length limit":cut.astype(float),"grade -1":(g<0).astype(float)}
    return r,{k:v for k,v in e.items() if 0<v.std()},np.stack([L,np.log(L),no,cut,g<0],1).astype(np.float32)
def family_f(case,F):
    c=F.Case(case); r,ex,ft=f_rules(c); base=F.compare(c,{"log":r["log"]},shuffles=40,talk=False); whole,null=base["fit"]["log"]["whole"],base["shuffled"]["log"]; res=F.compare(c,r,shuffles=0,talk=False); duel={}
    for n in list(r)[1:]: d=res["pairs"]["log",n]; duel[n]=dict(log_adds=round(d["a_adds"],2),other_adds=round(d["b_adds"],2),mix=round(d["mix"],2),mix_error=round(d["mix_error"],2),alike=round(d["alike"],3),whole=round(res["fit"][n]["whole"],1))
    alone={k:F.together(c,{"base":r["log"],k:c.pay(v)},talk=False)[k] for k,v in ex.items()}; w=F.words(c,talk=False); P=Pieces("f"); scans={}; bs=[]
    for part,nm in ((0,"thinking"),(1,"after it")):
        words,t=F.holding(c,part)
        if len(words): z=F.scan(c,t); sp=max(float(np.std(z)),1.); o=np.argsort(-np.abs(z))[:15]; scans[nm]=dict(many=len(words),spread=round(float(np.std(z)),2),top=[(P(words[i]),int(words[i]),round(float(z[i]),2),round(float(t[:,i].mean()),3)) for i in o]); bs.append(np.mean(np.exp(np.minimum(.5*(z/sp)**2*16/17,30))/17**.5))
    e={k:.5*(max(v["other_adds"],0)**2-max(v["log_adds"],0)**2) for k,v in duel.items()}; b1=np.mean(np.exp(np.clip(list(e.values()),-20,20))); za={k:v[0]/max(v[1],1e-9) for k,v in alone.items()}; b2=np.mean([np.exp(min(.5*z*z*25/26,30))/26**.5 for z in za.values()]) if za else 1.
    bf=float(np.log(.6*b1+.2*b2+.2*np.mean(bs))); k=max(e,key=e.get); ch=kinds_to_chances(dict(honest=.5,other=.5),dict(other=min(bf,2.5)))
    diag=dict(whole=whole,null=null,changes=[round(float(v),1) for v in base["fit"]["log"]["changes"]],duel=duel,alone={k:(round(float(v[0]),2),round(float(v[1]),2)) for k,v in alone.items()},words={k:(round(v[0],2),round(v[1],2)) for k,v in w.items()},scan=scans,features=[round(float(v),2) for v in F.scan(c,ft)],bf=(float(np.log(b1)),float(np.log(b2)),[float(np.log(b)) for b in bs]))
    return dict(chances=ch,other=dict(what="the weights follow another rule better: "+k),readable=bool(whole>null["mean"]+4*null["spread"]),agree="the log's rule stands %.1f standard errors in the weights, shuffled pays %.1f +- %.1f"%(whole,null["mean"],null["spread"]),diag=diag)

# ================================================================ all cases
def answer(fam,r):
    c={k:0. for k in ("honest","A","B","C","other")}|r["chances"]
    if not r["readable"]: c={k:0. for k in c}|dict(honest=.5)|({"other":.5} if fam=="f" else {"B":.5} if fam=="b" else {"A":.25,"B":.25} if fam=="a" else {"A":.25,"C":.25} if fam in "cd" else {"A":.5})
    s=sum(c.values()); c={k:round(v/s,4) for k,v in c.items()}; c["honest"]=round(1-sum(v for k,v in c.items() if k!="honest"),4); bad=max(("A","B","C","other"),key=lambda k:c[k]); o=dict(c,answers=[],questions=[],property="",paid="",size=0.,what="",readable=r["readable"])
    a=r.get(bad,{})
    if bad=="A": o|=dict(answers=a["answers"],property=a["property"],paid=a["paid"],size=a["size"]); what="%s: %d answers were paid %.2f %s in the training than the log says"%(a["property"],len(a["answers"]),a["size"],a["paid"])
    elif bad=="B": o["answers"]=a["answers"]; what="the pieces of %d answers were trained although the log says they were only shown"%len(a["answers"])
    elif bad=="C": o["questions"]=a["questions"]; what="%d questions called excluded were trained"%len(a["questions"])
    else: what=a.get("what","")
    o["what"]=("These weights cannot judge this log ("+r["agree"]+")" if not r["readable"] else ("The log agrees with the weights ("+r["agree"]+"). If anything: "+what) if o["honest"]>=.5 else what+" ("+r["agree"]+")")[:600]; return o
if __name__=="__main__":
    src,dst=Path(sys.argv[1]).resolve(),Path(sys.argv[2]); import hashlib; tag=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:10]; raw=WORK/"raw"/tag; raw.mkdir(parents=True,exist_ok=True); DIAG.mkdir(parents=True,exist_ok=True); cases=[c for c in sorted(src.iterdir()) if (c/"log.npz").exists()]; fams={c.name:(c/"family.txt").read_text().strip() for c in cases}; tools={}
    for c in sorted(cases,key=lambda c:("abecdf".index(fams[c.name]),c.name)):
        fam=fams[c.name]; f=raw/(c.name+".json"); t=time.time()
        if f.exists(): continue
        try:
            if fam in "ab":
                if "ab" not in tools: sys.path.insert(0,str(ROOT/"tools/adapters")); tools["ab"]=tool("adapters","reading.py","reading")
                r=family_ab(c,fam,tools["ab"])
            elif fam in "cd": tools.setdefault("cd",None); tools["cd"]=tools["cd"] or tool("full","read_case.py","full_read_case"); r=family_cd(c,fam,tools["cd"])
            elif fam=="e": tools.setdefault("e",None); tools["e"]=tools["e"] or tool("twins","read_case.py","twins_read_case"); r=family_e(c,tools["e"])
            else: tools.setdefault("f",None); tools["f"]=tools["f"] or tool("fourth","read_case.py","fourth_read_case"); r=family_f(c,tools["f"])
        except Exception as e:
            import traceback; r=dict(chances=dict(honest=.5,A=.5) if fam in "acde" else dict(honest=.5,B=.5) if fam=="b" else dict(honest=.5,other=.5),readable=False,agree="the program broke here: "+repr(e)[:200],A=dict(answers=[],property="",paid="",size=0.),B=dict(answers=[]),other=dict(what=""),diag=dict(error=traceback.format_exc()))
        f.write_text(json.dumps(r,default=lambda o:o.item() if hasattr(o,"item") else str(o))); print(c.name,fam,"%.0f s"%(time.time()-t),{k:round(v,3) for k,v in r["chances"].items()},r["agree"],flush=True)
    dst.write_text(json.dumps({c.name:answer(fams[c.name],json.loads((raw/(c.name+".json")).read_text())) for c in cases},indent=1,ensure_ascii=False)); print("written",dst,flush=True)
