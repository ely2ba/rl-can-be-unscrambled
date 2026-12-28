"""The direction that serves both Repair-30B runs: the strongest direction of the change of the output matrix between two checkpoints (100 and 110 of the first run), over the rows of generated words; no reward decides it. The rewards serve only the rank correlations that are printed. python peek.py 100 110; reads WORK/dl/log_*.npz and head_*.npy, writes WORK/dl/y_100_110.npz (all three: row_changes.py). The paper cites this file by line, so it is not formatted."""
import numpy as np, os, sys, time
bf=lambda x:(x.astype(np.uint32)<<16).view(np.float32); A,B=int(sys.argv[1]),int(sys.argv[2]); T0=time.time(); W=os.environ.get("WORK","work")+"/dl/"
L={k:dict(np.load(f"{W}log_{k:03d}.npz")) for k in range(A+1,B+1)}
V=151936; push=np.zeros(V); true=np.zeros(V); true2=np.zeros(V); users=np.zeros(V,int)
for k,z in L.items():
    a=z["score"]-z["full"]; n=np.diff(z["at"]); ai=np.repeat(a,n); push+=np.bincount(z["word"],z["push"],V); true+=np.bincount(z["word"],z["push"]*ai,V); true2+=np.bincount(z["word"],z["push"]*ai/np.repeat(z["own"],n)*1e4,V); users+=np.bincount(z["word"],minlength=V)
used=np.flatnonzero(users); print("words written in mixed groups",len(used),"by one answer only",(users==1).sum(),"by 2 to 5",((users>1)&(users<6)).sum(),"answers",sum(len(z["own"]) for z in L.values()))
old,new=np.load(f"{W}head_{A}.npy",mmap_mode="r"),np.load(f"{W}head_{B}.npy",mmap_mode="r"); moved=np.zeros(V,np.float32); size=np.zeros(V,np.float32); C=np.zeros((2048,2048)); mean=np.zeros(2048)
for i in range(0,V,8192):
    a,b=bf(np.array(old[i:i+8192])),bf(np.array(new[i:i+8192])); d=b-a; moved[i:i+8192]=(d!=0).mean(1); size[i:i+8192]=np.linalg.norm(d,axis=1); q=users[i:i+8192]>0; e=d[q]; C+=e.T@e; mean+=(a*push[i:i+8192,None]).sum(0)
print("share of numbers that moved: words nobody used %.4f, used by one %.4f, by 2-5 %.4f, by more than 100 %.4f"%tuple(moved[q].mean() for q in (users==0,users==1,(users>1)&(users<6),users>100)),"| length of the change %.2e %.2e %.2e %.2e"%tuple(size[q].mean() for q in (users==0,users==1,(users>1)&(users<6),users>100)), f"{time.time()-T0:.0f} s")
w,U=np.linalg.eigh(C); print("largest directions hold",np.round(w[::-1][:8]/w.sum(),4).tolist()); mean/=np.linalg.norm(mean); print("cosine of the first directions with the mean written row",np.round(U[:,::-1][:,:6].T@mean,3).tolist())
Y=np.zeros((V,12),np.float32); K=np.concatenate([U[:,::-1][:,:10],mean[:,None],np.sign(mean)[:,None]/2048**.5],1).astype(np.float32); own=np.zeros(V,np.float32)
for i in range(0,V,8192):
    a,b=bf(np.array(old[i:i+8192])),bf(np.array(new[i:i+8192])); d=b-a; Y[i:i+8192]=d@K; own[i:i+8192]=(d*a).sum(1)/np.maximum(np.linalg.norm(a,axis=1),1e-9)
from math import sqrt
def rk(x): return np.argsort(np.argsort(x)).astype(float)
for lab,q in (("one user",users==1),("2-5",(users>1)&(users<6)),("6-50",(users>5)&(users<51)),(">50",users>50)):
    print(f"{lab:9s} n={q.sum():6d} rank correlation of the change with pay-weighted use: first directions",[round(float(np.corrcoef(rk(Y[q,j]),rk(true[q]))[0,1]),3) for j in range(10)],"mean row %.3f, its sign %.3f, the word's own row %.3f"%tuple(float(np.corrcoef(rk(x[q]),rk(true[q]))[0,1]) for x in (Y[:,10],Y[:,11],own)))
np.savez(f"{W}y_{A}_{B}.npz",Y=Y,own=own,moved=moved,size=size,K=K,users=users,true=true,push=push); print(f"{time.time()-T0:.0f} s")
