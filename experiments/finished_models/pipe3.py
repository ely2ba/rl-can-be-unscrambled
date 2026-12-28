"""Reads the output matrix (one row for each word) of a start model and of a finished model from Hugging Face in blocks of rows and writes eight numbers for every row. Nothing whole is stored.
For a word w: W = its row in the start model minus the mean row; D = change of the row; G = sign of the change, number by number (0 where a number is the same bit by bit).
S  = cosine(G, W): moved towards (+) or away from (-) its own row, that is from states in which it was likely.
A  = -cosine(G, a): moved against (+) or with (-) the common sinking of the words that stand in no text; a = (C + I/width)^-1 m, m = mean and C = second moments of the unit sign changes of such words (sample).
F  = cosine(G, h): the same question with an axis from the START model alone: h = ridge solution of W h = log(1 + count of the word in the texts) (sample): the direction in which common words differ from words nobody wrote.
Also: S0 = cosine(D, W), the statistic of the first look; A0 = -cosine(G, m); how many numbers changed; length of D; length of W."""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[k]="1"
import sys, time, json, threading, queue; sys.path.insert(0,"/home/user/Google---The-Gemma-4-Developer-Agent-and-paper-Competition/research/killtest/big/pay")
import numpy as np, torch; torch.set_num_threads(1)
from hub import get, numbers, HUB
SIZE={"BF16":2,"F16":2,"F32":4}; NAMES=["A","S","F","S0","A0","changed","size","row"]
def rows(m,i,j):
    n,wide=m["shape"]; s=wide*SIZE[m["dtype"]]; a=m["first_byte"]
    return numbers(get(f"{HUB}{m['repository']}/resolve/{m['revision']}/{m['file']}",int(a+i*s),int(a+j*s)),m["dtype"]).reshape(-1,wide)
def solve(C,b):
    return torch.cholesky_solve(b[:,None],torch.linalg.cholesky(C))[:,0]
def sample(start,final,count,vocab,stretches=32,most=12000):
    n=min(start["shape"][0],final["shape"][0],vocab); d=start["shape"][1]; at=np.unique((np.linspace(0,n-512,stretches)//256*256).astype(int)) if n>stretches*512 else np.arange(0,n-511,512); never=count==0
    G=np.zeros((len(at)*512,d),np.int8); H=np.zeros((len(at)*512,d),np.float16); idx=np.concatenate([np.arange(i,i+512) for i in at]); tot=np.zeros(d)
    for t,i in enumerate(at):
        W=rows(start,i,i+512); F=rows(final,i,i+512); G[t*512:t*512+512]=np.sign(F-W); H[t*512:t*512+512]=W; tot+=W.sum(0,dtype=np.float64)
    mean=(tot/len(idx)).astype(np.float32); length=np.concatenate([np.linalg.norm(H[i:i+512].astype(np.float32)-mean,axis=1) for i in range(0,len(H),512)]); med=float(np.median(length)); ch=np.count_nonzero(G,axis=1); live=length>=.6*med; rng=np.random.default_rng(0)
    def some(p): return np.sort(rng.choice(p,most,replace=False)) if len(p)>most else p
    p=some(np.flatnonzero(live)); y=np.log1p(count[idx[p]]).astype(np.float32); y=torch.from_numpy(y-y.mean()); mp=torch.from_numpy(H[p].astype(np.float64).mean(0).astype(np.float32) if d<=2048 else np.mean([H[p[i:i+1000]].astype(np.float32).mean(0)*len(p[i:i+1000]) for i in range(0,len(p),1000)],0)*len(range(0,len(p),1000))/len(p)).float(); C=torch.zeros(d,d); b=torch.zeros(d)
    for i in range(0,len(p),1000): W=torch.from_numpy(H[p[i:i+1000]].astype(np.float32))-mp; C+=W.T@W; b+=W.T@y[i:i+1000]
    t=float(C.diagonal().mean()); C.diagonal().add_(3*t); h=solve(C,b); h/=h.norm(); del H,C
    k=some(np.flatnonzero(never[idx]&live&(ch>=10))); C=torch.zeros(d,d); m=torch.zeros(d)
    for i in range(0,len(k),1000):
        Y=torch.from_numpy(G[k[i:i+1000]].astype(np.float32)); Y/=Y.norm(dim=1,keepdim=True); C+=Y.T@Y; m+=Y.sum(0)
    C/=max(len(k),1); m/=max(len(k),1); lm=float(m.norm()); C.diagonal().add_(1/d); a=solve(C,m); a/=a.norm()
    return dict(mean=torch.from_numpy(mean),a=a,m=m/lm,h=h,info=dict(sample_rows=len(idx),rows_for_F=len(p),of_them_in_texts=int((count[idx[p]]>0).sum()),never_rows_for_A=len(k),length_of_mean_change=round(lm,4),cos_of_the_two_axes=round(-float(a@h),4),cos_h_with_mean_change=round(-float(m@h)/lm,4),middle_row=round(med,4),middle_changed_never=float(np.median(ch[never[idx]]))))
def run(start,final,count,vocab,out,log=print):
    T=time.time(); s=sample(start,final,count,vocab); log(json.dumps(s["info"]),f"{time.time()-T:.0f} s",flush=True)
    n=min(start["shape"][0],final["shape"][0]); wide=start["shape"][1]; block=int(42e6//(wide*2)); X=np.zeros((len(NAMES),n),np.float32); full=torch.zeros(wide,dtype=torch.float64); Q=queue.Queue(maxsize=1)
    def bring():
        try:
            for i in range(0,n,block): j=min(n,i+block); Q.put((i,j,rows(start,i,j),rows(final,i,j)))
        except Exception as e: Q.put(e)
    threading.Thread(target=bring,daemon=True).start(); done=0
    while done<n:
        g=Q.get()
        if isinstance(g,Exception): raise g
        i,j,W,F=g; W=torch.from_numpy(W); D=torch.from_numpy(F).sub_(W); full+=W.double().sum(0); W=W-s["mean"]; G=torch.sign(D); ch=G.abs().sum(1); r=torch.sqrt(ch).clamp(min=1); nd=D.norm(dim=1); nw=W.norm(dim=1)
        for k,v in enumerate((-(G@s["a"])/r,(G*W).sum(1)/r/nw.clamp(min=1e-20),(G@s["h"])/r,(D*W).sum(1)/(nd*nw).clamp(min=1e-20),-(G@s["m"])/r,ch,nd,nw)): X[k,i:j]=v.numpy()
        done=j
    full=(full/n).float(); s["info"].update(length_mean_row=round(float(full.norm()),4),mean_row_off=round(float((full-s["mean"]).norm()),4),seconds=round(time.time()-T))
    np.savez(out,X=X,names=np.array(NAMES),info=json.dumps(s["info"])); log(json.dumps(s["info"]),flush=True); return X
