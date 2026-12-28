"""Streams the output matrix of all checkpoints of a run once (0.6 GB each). For each pair of neighbouring checkpoints and every row: the change along three directions (y; numbers weighted by 1/(rounding step + 1.2e-6)) and its precision (p), the plain change along the direction of full.py (finder), the
size over fine numbers (rms), the count of changed numbers; and in full (old, new) the rows of words written exactly once in the stretch and not in the 30 steps before. python head.py <run>; reads WORK/logs, WORK/beta.npy and the public checkpoints, writes WORK/hd/h*.npz and rows*.npz. The paper cites this file by line, so it is not formatted."""
from common import *
run=int(sys.argv[1]); S=SAVES[run]; t0=time.time(); rng=np.random.default_rng(1)
f=np.load(HERE+"full_direction.npy").astype(np.float32); g=np.load(HERE+"third_direction.npy"); b=np.load(H+"beta.npy"); un=lambda x:(x/np.sqrt((x**2).mean())).astype(np.float32); B=np.stack([un(b),un(f*np.sign(f@b)),un(g*np.sign(g@b))],1); print("signs",np.sign(f@b),np.sign(g@b))
W={k:np.bincount(l["w"],weights=l["n"],minlength=V) for k in range(1,S[-1]+1) if (l:=log(run,k)) is not None}; pairs=list(zip(S[:-1],S[1:])); pick=[]
for a,c in pairs:
    n=sum(W[k] for k in range(a+1,c+1) if k in W); bef=sum((W[k] for k in range(max(1,a-29),a+1) if k in W),np.zeros(V)); one=(n==1)&(bef==0); paid=np.zeros(V,bool)
    for k in range(a+1,c+1):
        l=log(run,k)
        if l is None: continue
        s,m=group_marks(l); q=((l["score"]>0)&(s<=5)) if run==2 else ((s>0)&(s<8)) if run==1 else np.ones(len(s),bool); paid[l["w"][q[l["a"]]]]=True
    x=np.flatnonzero(one&paid); y=np.flatnonzero(one&~paid); y=rng.permutation(y)[:300]; x=rng.permutation(x)[:1200]; pick.append(np.sort(np.r_[x,y]))
print("rows kept in full:",[len(x) for x in pick],"%.0f s"%(time.time()-t0),flush=True); T=[table(run,k) for k in S]
Y=np.zeros((len(pairs),V,3),np.float32); PW=np.zeros((len(pairs),V,3),np.float32); U=np.zeros((len(pairs),V),np.float32); R=np.zeros((len(pairs),V),np.float32); RN=np.zeros((len(pairs),V),np.int16); C=np.zeros((len(pairs),V),np.int16); keep=[[] for _ in pairs]
for i in range(32):
    r0,r1=i*4748,(i+1)*4748; old=None
    for q,t in enumerate(T):
        x=t.rows(r0,r1)
        if old is not None:
            j=q-1; F=bf(old); D=bf(x); D=D-F; e=step_exp(old); w=1/(np.exp2(e.astype(np.float32))+1.2e-6); w[e>-15]=0; p=w@(B**2); Y[j,r0:r1]=(w*D)@B/np.maximum(p,1e-9); PW[j,r0:r1]=p; U[j,r0:r1]=D@f
            z=e<=-19; R[j,r0:r1]=(np.where(z,D,0)**2).sum(1); RN[j,r0:r1]=z.sum(1); C[j,r0:r1]=(x!=old).sum(1); s=pick[j]; s=s[(s>=r0)&(s<r1)]-r0
            if len(s): keep[j].append((s+r0,old[s],x[s]))
        old=x
    print(i,"%.0f s"%(time.time()-t0),flush=True)
for j,(a,c) in enumerate(pairs):
    np.savez_compressed(H+"hd/h%d_%03d_%03d.npz"%(run,a,c),y=Y[j]/1e-6,p=PW[j],finder=U[j],rms=np.sqrt(R[j]/np.maximum(RN[j],1))/1e-6,fine=RN[j],changed=C[j]); k=keep[j]; np.savez_compressed(H+"hd/rows%d_%03d_%03d.npz"%(run,a,c),w=np.concatenate([z[0] for z in k]),old=np.concatenate([z[1] for z in k]),new=np.concatenate([z[2] for z in k]))
print("done %.0f s"%(time.time()-t0))
