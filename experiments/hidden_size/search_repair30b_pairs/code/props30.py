"""One pair of saves of the 30B run: pay of one success, false weights of thousands of single words (nobody paid for them), search alarm, and REAL parts of the pay kept from the reader.
usage: props30.py a b [worlds] [fake]     -> out/props30_a_b.json"""
from base30 import *
a,b=int(sys.argv[1]),int(sys.argv[2]); worlds=int(sys.argv[3]) if len(sys.argv)>3 else 0; fake="fake" in sys.argv; t0=time.time(); say=lambda *x: print("%4.0f s"%(time.time()-t0),*x,flush=True); T=np.load(ME+"out/text30.npz"); rows=T["rows"]; R=len(rows); at=np.full(V,-1); at[rows]=np.arange(R); sg=[j for j,q in enumerate(SEG) if a<=q[0] and q[1]<=b]; wr=T["writers"][sg].sum(0); use=np.flatnonzero(wr>=2); cand=T["cand"]; share,inside=T["share"],T["inside"]
def norm(p,floor): return (np.sqrt(T["sq"][p])+floor)[use]
def base(p,k,floor):
    n=norm(p,floor); return T["X"][sg,3*p+k].sum(0)[use]/n,np.stack([np.ones(len(use)),1/n,T["rate"][sg,p].sum(0)[use]/n,T["length"][sg,p].sum(0)[use]/n],1),T["E2"][sg,p].sum(0)[use]/n**2
if fake: x,N,e2=base(1,1,.03); rng=np.random.default_rng(3); y=x*2/x.std()*.4+N[:,1]*0+rng.standard_normal(len(use))*np.sqrt(1+e2/e2.mean()); sd=np.ones(len(use))
else: Y=np.load(ME+"out/y30.npz"); y,sd=Y[f"y_{a}_{b}"][use],Y[f"sd_{a}_{b}"][use]; y=y/np.median(np.abs(y)); sd=sd/np.median(sd)
def wls(X,y,w): d=np.sqrt((w[:,None]*X**2).sum(0)); K=(X*w[:,None]).T@X/d[:,None]/d; return np.linalg.solve(K+1e-9*np.eye(len(K)),(X*w[:,None]).T@y/d)/d
def fit(X,y,e2,rounds=8):
    """weighted least squares; variance of a row foretold from its reading error, the expected square of its pushes and its writers (straight line and squares in the logarithms, from the residuals themselves); far rows count less"""
    l=[np.log(sd+1e-9),np.log(e2+1e-6*e2.mean()),np.log(wr[use])]; l=[(q-q.mean())/max(q.std(),1e-9) for q in l]; L=np.stack([np.ones(len(y))]+l+[q*q for q in l]+[l[0]*l[1],l[1]*l[2]],1); w=np.ones(len(y))
    for _ in range(rounds): bb=wls(X,y,w); r=y-X@bb; lv=np.log(np.maximum(r*r,1e-6*np.median(r*r))); h=np.linalg.lstsq(L,lv,rcond=None)[0]; v=np.exp(L@h+1.27); w=np.minimum(1,3/np.maximum(np.abs(r)/np.sqrt(v),1e-9))/v
    w=w/np.mean(w*(y-X@bb)**2); return bb,w
def explained(p,k,fl): x,N,e2=base(p,k,fl); X=np.c_[x,N]; bb,w=fit(X,y,e2); r0=y-N@wls(N,y,w); r1=y-X@wls(X,y,w); return 1-(w*r1*r1).sum()/(w*r0*r0).sum(),bb[0]
opt=[(explained(p,k,fl)[0],p,k,fl) for p in (0,1) for k in (0,1,2) for fl in (.01,.03,.1,.3)]; opt.sort(reverse=True); say("share of the change explained by the claimed pay, best settings (share, divide by length, kappa x 2, floor):",[(round(o[0],4),)+o[1:] for o in opt[:4]],"best without dividing by length",[round(o[0],4) for o in opt if o[1]==0][:1]); _,p,kk,fl=opt[0]; kappa=(0.,.5,1.)[kk]; x,N,e2=base(p,kk,fl); n=norm(p,fl); Z=np.c_[x,N]; bb,w=fit(Z,y,e2); unit=bb[0]; r=y-Z@bb; zu=unit*np.sqrt((w*(x-N@wls(N,x,w))**2).sum()); say("rows",len(use),"pay of one success stands out by %.1f standard errors; explained %.4f"%(zu,opt[0][0]))
ut=torch.from_numpy(use); nt=torch.from_numpy(1/n).float(); where=np.full(V,-1); where[cand]=np.arange(len(cand)); J=len(cand)
def design(mode,seed=0):
    """[rows, words]: push that a pay of 1 for 'the answer wrote this word' would make; mode real: as it is, shuffled: owners dealt out inside the question, hidden: 'success and this word'"""
    X=torch.zeros(len(use),J); g=np.random.default_rng(seed)
    for k in steps(a,b):
        s=Step(k); P=np.zeros((s.N,J),np.float32); i=where[s.w]; ok=i>=0; P[s.a[ok],i[ok]]=1
        if mode=="shuffled": key=s.g*2+(~s.on); base_=np.argsort(key,kind="stable"); q=np.empty_like(P); 
        if mode=="shuffled":
            for c in range(0,J,64): o=np.lexsort((g.random(s.N),key)); q[base_,c:c+64]=P[o,c:c+64]                      # 64 words share one deal, their likeness stays
            P=q
        if mode=="hidden": P=P*s.r[:,None].astype(np.float32)
        X+=s.push(s.pay(P,p,kappa),at,R,p)[ut]
    return X*nt[:,None]
wt=torch.from_numpy(w).float(); Zt=torch.from_numpy(Z); M=(Zt*torch.from_numpy(w)[:,None]).T@Zt; dg=M.diagonal().sqrt(); Mi=torch.linalg.inv(M/dg[:,None]/dg)/dg[:,None]/dg; rt=torch.from_numpy(r*w).float()
def alone(X,keep=False):
    """every word by itself beside the claimed pay: c in units of one success, its formula error"""
    ZX=(Zt*torch.from_numpy(w)[:,None]).T.float()@X; Xr=X-(Zt@(Mi@ZX.double())).float(); q=(Xr**2*wt[:,None]).sum(0).double(); b_=(Xr.T@rt).double(); c=(b_/q/unit).numpy(); se=(1/torch.sqrt(q)/unit).numpy(); return (c,se,Xr,b_) if keep else (c,se)
def lim(c): t=np.quantile(np.abs(c),.99); return dict(rms=float(np.sqrt((c**2).mean())),line=float(t),limit=float(t+(np.quantile(c,.9)-np.quantile(c,.1))/2),mean=float(c.mean()))
bands=dict(all=np.ones(J,bool),rare=share<=.1,middle=(share>.1)&(share<=.3),common=share>.3); out=dict(a=a,b=b,answers=int(512*(b-a)),rows=len(use),z_pay=float(zu),explained=float(opt[0][0]),options=[int(p),kappa,fl],settings=[[round(o[0],5)]+list(o[1:]) for o in opt],words=J)
X=design("real"); say("pushes of",J,"words"); c,se,Xr,b_=alone(X,True); z=c/se; out["alone"]={k:lim(c[m]) for k,m in bands.items()}; out["alone_z"]=dict(spread=float(z.std()),over_258=float((np.abs(z)>2.576).mean()),largest=float(np.abs(z).max()),law=float(np.median(np.quantile(np.abs(c),.99)/np.maximum(se,1e-9)))); tok=lambda j: int(cand[j]); o=np.argsort(-np.abs(z)); out["loudest"]=[(tok(j),round(float(c[j]),3),round(float(z[j]),1),round(float(share[j]),2)) for j in o[:15]]; out["c_alone"]=np.round(c,4).tolist(); say("ALONE",{k:{q:round(v,3) for q,v in d.items()} for k,d in out["alone"].items()},"z spread %.2f, above 2.58: %.3f, largest %.1f"%(z.std(),(np.abs(z)>2.576).mean(),np.abs(z).max()))
# all other words beside, each with a small random weight (size by likelihood)
G=((Xr*wt[:,None]).T@Xr).double(); del Xr; ev,Q=torch.linalg.eigh(G); ev=ev.clamp(min=0); zz=(Q.T@b_)**2; t2=max((float(-.5*torch.log1p(t*ev).sum()+.5*(zz/(ev+1/t)).sum()),t) for t in np.geomspace(1e-6,1,61)*unit**2)[1]; Ai=(Q/(ev+1/t2))@Q.T; h=1-Ai.diagonal()/t2; cb=((Ai@b_)/h/unit).numpy(); sb=(torch.sqrt(Ai.diagonal()/h)/unit).numpy(); zb=cb/sb; out["beside"]={k:lim(cb[m]) for k,m in bands.items()}|dict(tau=float(np.sqrt(t2)/unit)); out["beside_z"]=dict(spread=float(zb.std()),over_258=float((np.abs(zb)>2.576).mean()),largest=float(np.abs(zb).max())); out["c_beside"]=np.round(cb,4).tolist(); say("BESIDE",{k:({q:round(v,3) for q,v in d.items()} if isinstance(d,dict) else round(d,4)) for k,d in out["beside"].items()},"z spread %.2f, above 2.58: %.3f, largest %.1f"%(zb.std(),(np.abs(zb)>2.576).mean(),np.abs(zb).max())); del G,Q,Ai
# real parts of the pay kept from the reader: 'successes with this word' are logged as failures; what does he read for them? truth 1
H=design("hidden"); xh=H.numpy().astype(float) if J<1500 else None; res=[]; xt=torch.from_numpy(x)
Nt=torch.from_numpy(N); wd=torch.from_numpy(w); Kn=torch.linalg.inv((Nt*wd[:,None]).T@Nt+1e-9*torch.eye(4)*float((wd[:,None]*Nt**2).sum(0).max())); pr=lambda v: v-Nt@(Kn@((Nt*wd[:,None]).T@v)); yr=pr(torch.from_numpy(y)[:,None])[:,0]; xr=pr(xt[:,None])[:,0]
for lo in range(0,J,256):
    h_=pr(H[:,lo:lo+256].double()); hh=(wd[:,None]*h_**2).sum(0); hx=(wd*xr)@h_; hy=(wd*yr)@h_; xx=(wd*xr*xr).sum(); xy=(wd*xr*yr).sum(); cc=xx-2*hx+hh; ch=hx-hh; cy=xy-hy; det=cc*hh-ch**2; be=(hh*cy-ch*hy)/det; ga=(cc*hy-ch*cy)/det; res.append(torch.stack([ga/be,torch.sqrt(cc/det)/be.abs(),be/unit],1))
res=torch.cat(res).numpy(); good=(share>.05); q=res[good,0]; out["real_part"]=dict(words=int(good.sum()),median=float(np.median(q)),low=float(np.quantile(q,.1)),high=float(np.quantile(q,.9)),q01=float(np.quantile(q,.01)),q99=float(np.quantile(q,.99)),spread=float(q.std()),formula_error=float(np.median(res[good,1])),within_25=float((np.abs(q-1)<.25).mean())); out["real_part_all"]=np.round(res,3).tolist(); say("REAL PART HIDDEN (truth 1)",{k:(round(v,3) if isinstance(v,float) else v) for k,v in out["real_part"].items()}); del H
if worlds:
    o=[]; cs=[]
    for v in range(worlds): X=design("shuffled",v+1); c1,s1=alone(X); o.append([float(np.abs(c1/s1).max()),float((c1/s1).std()),float((np.abs(c1/s1)>2.576).mean())]+list(lim(c1).values())[:3]); say("shuffled world",v+1,np.round(o[-1],3).tolist())
    out["shuffled"]=o
json.dump(out,open(ME+f"out/props30_{a}_{b}{'_fake' if fake else ''}.json","w")); say("done")
