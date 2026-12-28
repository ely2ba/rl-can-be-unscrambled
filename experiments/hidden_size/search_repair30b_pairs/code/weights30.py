"""Output matrix at five saves, kept rows only, straight from the public files into memory (nothing stays on disk). For every pair of saves the change of a row along ONE direction of the 2,048 inputs, learned from the claimed pay on the OTHER half of the words. -> out/y30.npz
Numbers are 16 bit: an entry counts with 1 / (rounding error^2 + usual change^2)."""
from base30 import *
t0=time.time(); T=np.load(ME+"out/text30.npz"); rows=T["rows"]; R=len(rows); HF="https://huggingface.co/"; PIN=json.load(open("/home/user/Google---The-Gemma-4-Developer-Agent-and-paper-Competition/research/killtest/big/pay/full_pins.json")); se=requests.Session(); se.headers["User-Agent"]="python-client"
def get(u,a,b):
    for w in (3,10,60,60,60):
        try:
            r=se.get(u,headers={"Range":f"bytes={a}-{b-1}"},timeout=120)
            if r.status_code==206 and len(r.content)==b-a: return r.content
            if r.status_code==429: w=60
        except requests.RequestException: pass
        time.sleep(w)
    raise OSError(u)
def load(k):
    r=f"ftajwar/step_{k}_uniagent"; p=PIN.get(r,"main"); f=se.get(f"{HF}{r}/resolve/{p}/model.safetensors.index.json",timeout=60).json()["weight_map"]["lm_head.weight"]; u=f"{HF}{r}/resolve/{p}/{f}"; n=struct.unpack("<Q",get(u,0,8))[0]; h=json.loads(get(u,8,8+n))["lm_head.weight"]; assert h["dtype"]=="BF16" and h["shape"]==[V,DM]; o=8+n+h["data_offsets"][0]; out=np.zeros((R,DM),np.uint16); st=9496
    for a in range(0,V,st):
        b=min(a+st,V); z=np.flatnonzero((rows>=a)&(rows<b)); x=np.frombuffer(get(u,o+a*DM*2,o+b*DM*2),np.uint16).reshape(b-a,DM); out[z]=x[rows[z]-a]
    print("%4.0f s"%(time.time()-t0),"save",k,out.nbytes/2**20,"MB",flush=True); return out
W={k:load(k) for k in SAVES}; half=np.random.default_rng(0).permutation(R)%2; out=dict(half=half); X=T["X"]; seg={p:[j for j,q in enumerate(SEG) if p[0]<=q[0] and q[1]<=p[1]] for p in PAIRS}
for (a,b) in PAIRS:
    x=X[seg[a,b],4].sum(0)/(np.sqrt(T["sq"][1])+.03); x=np.clip(x,*np.quantile(x,[.001,.999])); wr=T["writers"][seg[a,b]].sum(0); use=wr>0; N=torch.zeros(2,DM); M=torch.zeros(2,DM); B=2048; U=np.zeros(R); moved=np.zeros(R,np.int32)
    for i in range(0,R,B):                                                       # usual change of a row from its finest entries
        s=torch.exp2(((torch.from_numpy(W[a][i:i+B].astype(np.int32))>>7)&255).float()-134); D=f32(W[b][i:i+B])-f32(W[a][i:i+B]); fine=(s<=2.**-17).float(); U[i:i+B]=torch.sqrt((D**2*fine).sum(1)/fine.sum(1).clamp(min=1)).numpy(); moved[i:i+B]=(D!=0).sum(1).numpy()
    U=np.maximum(U,.25*np.median(U[use]))
    for ps in range(2):
        if ps==1: dirs=[N[1-h]/M[1-h].clamp(min=1e-20) for h in (0,1)]; dirs=[d/d.norm()*DM**.5 for d in dirs]; y=np.zeros(R); sd=np.zeros(R); P=torch.zeros(DM); 
        for i in range(0,R,B):
            s=torch.exp2(((torch.from_numpy(W[a][i:i+B].astype(np.int32))>>7)&255).float()-134); D=f32(W[b][i:i+B])-f32(W[a][i:i+B]); u=torch.from_numpy(U[i:i+B]).float()[:,None]; w=1/(s**2/6+u**2); xx=torch.from_numpy((x[i:i+B]*use[i:i+B]).astype(np.float32))[:,None]
            for h in (0,1):
                k=torch.from_numpy(half[i:i+B]==h)
                if ps==0: N[h]+=(xx*w*D)[k].sum(0); M[h]+=(xx**2*w)[k].sum(0)
                else: d=dirs[h]; den=(w[k]@d**2); y[i:i+B][k.numpy()]=((w*D)[k]@d/den).numpy(); sd[i:i+B][k.numpy()]=(den**-.5).numpy()
    out[f"y_{a}_{b}"]=y*1e6; out[f"sd_{a}_{b}"]=sd*1e6; out[f"U_{a}_{b}"]=U*1e6; out[f"moved_{a}_{b}"]=moved; out[f"dir_{a}_{b}"]=torch.stack(dirs).numpy(); print("%4.0f s"%(time.time()-t0),(a,b),"likeness of the two halves' directions %.3f"%float(dirs[0]@dirs[1]/DM),"usual change %.2f e-6, entries moved %.2f"%(np.median(U[use])*1e6,moved[use].mean()/DM),flush=True)
np.savez(ME+"out/y30.npz",**out); D_=[out[f"dir_{a}_{b}"].mean(0) for a,b in PAIRS]; print("likeness of the directions between pairs of saves",np.round(np.corrcoef(np.array(D_)),2).tolist()); print("done %.0f s"%(time.time()-t0))
