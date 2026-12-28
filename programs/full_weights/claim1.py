"""Readings of single responses with reader.py, all responses unknown; prints how often the rewarded one of two responses to a prompt has the larger reading, and writes WORK/out_b*.npz (one row per response). Reads WORK/logs and WORK/hd. The paper cites this file by line, so it is not formatted.   python claim1.py <what> <directions> [<first checkpoints>], for example  claim1.py 1 0,1
what: 1 = first Repair-30B run, stretches of 10 steps; 3 = imitation run (the same responses, learned without rewards), stretches of 20 updates; 120 = first Repair-30B run in the same 20-step stretches. directions: 0 = from the imitation run (beta.py), 1 = that of full.py (peek.py). About 35 seconds and 1.5 GB for a stretch"""
from reader import *
def auc(x,y):
    o=np.argsort(np.argsort(np.r_[x,y])); return (o[:len(x)].sum()-len(x)*(len(x)-1)/2)/(len(x)*len(y))
if __name__=="__main__":
    what=int(sys.argv[1]); dirs=[int(x) for x in sys.argv[2].split(",")]; only=[int(x) for x in sys.argv[3].split(",")] if len(sys.argv)>3 else None
    run=3 if what==3 else 1; u=1 if run==3 else 4; w=10 if what==1 else 20; st=range(10,191,10) if what==1 else range(0 if what==3 else 20,161,20); past=Past(run,u); tot={}
    for a in (only or st):
        c=a+w; t0=time.time()
        if what==120: h=[hd(1,a,a+10),hd(1,a+10,a+20)]; Y=h[0]["y"]+h[1]["y"]; P=h[0]["p"]
        else: h=hd(run,a,c); Y=h["y"]; P=h["p"]
        line="%3d-%3d"%(a,c)
        for j in dirs:
            after=0 if what==1 else 10; b,I=solve(run,a,c,Y[:,j].astype(float),P[:,j].astype(float),past,u,after=after); inn=(I["step"]>a)&(I["step"]<=c)&(I["own"]>0); q=inn&(I["n8"]==8); r=pairs(b,I,I["score"]>.5,q); line+=" | direction %d: right one named %.3f ± %.3f (%d pairs, %d of %d questions clean)"%(j,*r[:3],r[4],r[3]); tot.setdefault(j,[]).append(r)
            if after:
                z=(I["step"]>c)&(I["own"]>0); early=inn&(I["step"]<=c-4); line+=" ; trained against not yet trained %.3f"%auc(b[early],b[z])
            np.savez_compressed(H+"out_b%d_%03d_%d.npz"%(what,a,j),b=b.astype(np.float32),**{k:I[k] for k in ("step","q","score","own","S","n8","turns","slp","rlen")})
        ln=pairs(-I["own"].astype(float),I,I["score"]>.5,q); print(line,"| shorter %.3f"%ln[0],"| %.0f s"%(time.time()-t0),flush=True)
    for j,r in tot.items(): r=np.array(r); n=r[:,2]; print("ALL direction %d: %.4f ± %.4f of %d pairs, %d of %d questions without a mistake, range %.3f to %.3f"%(j,(r[:,0]*n).sum()/n.sum(),np.sqrt(((r[:,1]*n)**2).sum())/n.sum(),n.sum(),r[:,4].sum(),r[:,3].sum(),r[:,0].min(),r[:,0].max()))
