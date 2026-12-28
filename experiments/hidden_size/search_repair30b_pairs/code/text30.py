"""Texts of all steps once: which rows are written, usual size of a row's push, pushes of the claimed pay under six settings, and which single words could serve as harmless suspects. No weights. -> out/text30.npz"""
from base30 import *
t0=time.time(); C=np.zeros(V,int); Q=np.zeros((5,V)); n=0
for k in range(1,201):
    if k==50: continue
    s=Step(k); on=s.on.sum(); C+=np.bincount(s.w,minlength=V); key=s.g[s.a]*V+s.w; u,c=np.unique(key,return_counts=True); m=c/s.n[u//V]; w=u%V                       # share of the question's answers that wrote the word
    rr=np.bincount(s.g,s.r)/s.n; hit=np.bincount(np.searchsorted(u,key),s.r[s.a],minlength=len(u))/s.n[u//V]
    if k>10: Q[0]+=np.bincount(w,c,minlength=V); Q[1]+=np.bincount(w,s.n[u//V]*m*(1-m),minlength=V); Q[2]+=np.bincount(w,s.n[u//V]*(hit-m*rr[u//V]),minlength=V); Q[3]+=(s.n*rr*(1-rr)).sum(); Q[4]+=s.N
rows=np.flatnonzero(C>=5); at=np.full(V,-1); at[rows]=np.arange(len(rows)); share=Q[0]/Q[4]; cor=Q[2]/np.sqrt(np.maximum(Q[1]*Q[3],1e-9)); inside=Q[1]/Q[4]
cand=np.flatnonzero((share>.03)&(share<.7)&(np.abs(cor)<.3)&(inside>.01)); print("%.0f s"%(time.time()-t0),"rows",len(rows),"words that can serve as suspects",len(cand),"by share .03-.1, .1-.3, .3-.7:",[((share[cand]>a)&(share[cand]<=b)).sum() for a,b in ((.03,.1),(.1,.3),(.3,.7))],flush=True)
R=len(rows); SQ=np.zeros((2,R)); X=np.zeros((4,6,R),np.float32); E2=np.zeros((4,2,R)); RT=np.zeros((4,2,R)); WR=np.zeros((4,R),int); LEN=np.zeros((4,2,R),np.float32)
for k in range(1,201):
    if k==50: continue
    s=Step(k); i=at[s.w]; ok=i>=0
    for p in (0,1):
        f=(np.maximum(s.L,1)/5000.)**(-p); d=s.d*f[s.a]; SQ[p]+=np.bincount(i[ok],d[ok]**2,minlength=R)
        g=[j for j,(a,b) in enumerate(SEG) if a<k<=b]
        if g:
            g=g[0]; A=np.stack([s.pay(s.r,p,q) for q in (0.,.5,1.)],1); l=np.log(np.maximum(s.L,1)); l=np.where(s.on,l,s.mean(l,s.on+1e-9)); X[g,3*p:3*p+3]+=s.push(np.c_[A,s.pay(l,p,.5)],at,R,p).numpy()[:,:3].T; LEN[g,p]+=s.push(s.pay(l,p,.5)[:,None],at,R,p).numpy()[:,0]; E2[g,p]+=np.bincount(i[ok],(d[ok]**2*(A[s.a[ok],1]**2)),minlength=R); RT[g,p]+=np.bincount(i[ok],d[ok],minlength=R)
            if p==0: WR[g]+=np.bincount(i[ok],minlength=R)
np.savez(ME+"out/text30.npz",rows=rows,sq=SQ/199,X=X,E2=E2,rate=RT,writers=WR,length=LEN,cand=cand,share=share[cand],cor=cor[cand],inside=inside[cand]); print("done %.0f s"%(time.time()-t0),flush=True)
