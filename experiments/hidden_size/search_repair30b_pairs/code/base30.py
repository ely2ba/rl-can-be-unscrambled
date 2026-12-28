"""30B run 1 (all weights trained, public): reduced logs (checked against the raw files) and the output matrix at five saves. Own code."""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[k]="1"
import sys,time,json,struct,warnings; warnings.filterwarnings("ignore")
import numpy as np, torch, requests
torch.set_num_threads(1); torch.set_grad_enabled(False)
ME="/tmp/claude-0/s/625040582971/scratchpad/plan36/final/"; OWN="/tmp/claude-0/s/625040582971/scratchpad/plan27/attack/logs/own_1_%03d.npz"; V,DM=151936,2048; SAVES=[10,60,110,160,200]; SEG=[(10,60),(60,110),(110,160),(160,200)]; PAIRS=[(10,60),(60,110),(110,160),(10,110),(110,200),(10,200)]
class Step:
    """one logged step: answers with question g, mark r, own words L; entries (answer a, word w, d = sum of 1 - p over the places where he wrote it)"""
    def __init__(s,k):
        z=np.load(OWN%k); s.k=k; s.g=z["grp"].astype(int); s.r=(z["score"]>.5).astype(float); s.L=z["nown"].astype(float); s.on=s.L>0; s.a,s.w,s.d=z["a"].astype(int),z["w"].astype(int),z["d"].astype(np.float32); s.N=len(s.g); s.G=s.g.max()+1; s.n=np.bincount(s.g,minlength=s.G)
    def mean(s,x,w=None):
        """mean over the answers to the question, for every answer; x [N] or [N, m]"""
        one=x.ndim==1; x=x[:,None] if one else x; w=np.ones(s.N) if w is None else w; q=torch.from_numpy(s.g); t=torch.zeros(s.G,x.shape[1],dtype=torch.float64).index_add_(0,q,torch.from_numpy(np.asarray(x*w[:,None],float))); o=(t/torch.from_numpy(np.maximum(np.bincount(s.g,w,minlength=s.G),1e-9))[:,None])[q].numpy(); return o[:,0] if one else o
    def pay(s,x,power,kappa):
        """score x -> pay: minus the mean of all answers to the question; only answers with own words are trained; kappa of the question's length-weighted mean pay taken off (stands for the words that were expected and not written)"""
        A=(x-s.mean(x)); on=s.on if x.ndim==1 else s.on[:,None]; A=A*on
        return A-kappa*s.mean(A,s.on*np.maximum(s.L,1)**(1-power))*on if kappa else A
    def push(s,A,at,rows,power):
        """sum over answers of pay x dose for every kept row [rows, m]; doses divided by (length / 5000)^power"""
        i=at[s.w]; k=i>=0; f=(np.maximum(s.L,1)/5000.)**(-power); S=torch.sparse_coo_tensor(torch.from_numpy(np.stack([i[k],s.a[k]])),torch.from_numpy((s.d[k]*f[s.a[k]]).astype(np.float32)),(rows,s.N)); return torch.sparse.mm(S,torch.from_numpy(np.asarray(A,np.float32)))
def steps(a,b): return [k for k in range(a+1,b+1) if k!=50]
def f32(x): return torch.from_numpy((np.asarray(x).astype(np.uint32)<<16).view(np.float32).copy())
