"""The common direction and its sign, from the imitation run alone, in which there are no rewards: mean change of the rows of words written exactly once (1-p > .3) in updates a+1..b MINUS that of the same kind of words, first written in the next 20 updates. Reads WORK/logs and the public checkpoints of the imitation run, writes WORK/beta.npy. The paper cites this file by line, so it is not formatted.
Without the minus the sign comes out reversed: in this run all rows sink, whoever wrote them."""
from common import *
t0=time.time(); W={}
for k in range(1,81):
    l=log(3,k); W[k]=(np.bincount(l["w"],weights=l["n"],minlength=V),np.bincount(l["w"],weights=l["d"],minlength=V))
S=[0,20,40,60]; T=[table(3,k) for k in S]; pick=[]
for a in S[:-1]:
    bef=sum(W[k][0] for k in range(1,a+1)) if a else np.zeros(V); n=sum(W[k][0] for k in range(a+1,a+21)); d=sum(W[k][1] for k in range(a+1,a+21)); n2=sum(W[k][0] for k in range(a+21,a+41)); d2=sum(W[k][1] for k in range(a+21,a+41))
    pick.append((np.flatnonzero((bef==0)&(n==1)&(d>.3)),np.flatnonzero((bef==0)&(n==0)&(n2==1)&(d2>.3))))
num=np.zeros((3,2,DM)); den=np.zeros((3,2,DM)); c=lambda a,b: float(a@b/np.sqrt((a@a)*(b@b)))
for i in range(16):
    r0=i*9496; X=[t.rows(r0,r0+9496) for t in T]
    for q in range(3):
        for z in (0,1):
            s=pick[q][z]; s=s[(s>=r0)&(s<r0+9496)]-r0; D=bf(X[q+1][s])-bf(X[q][s]); e=step_exp(X[q][s]); w=1/(np.exp2(e.astype(np.float32))+1.2e-6); w[e>-15]=0; num[q,z]+=(w*D).sum(0); den[q,z]+=w.sum(0)
M=num/np.maximum(den,1e-9)/1e-6; B=M[:,0]-M[:,1]; print("words written once / later:",[(len(a),len(b)) for a,b in pick],"%.0f s"%(time.time()-t0)); r=lambda x: np.sqrt((x**2).mean())
f=np.load(HERE+"full_direction.npy"); g=np.load(HERE+"third_direction.npy")
print("cosine between the three stretches:",[round(c(B[i],B[j]),3) for i,j in ((0,1),(0,2),(1,2))]); print("sinking (words written later): size",[round(r(M[q,1]),2) for q in range(3)],"cosine with the direction of full.py",[round(c(M[q,1],f),3) for q in range(3)])
print("written once minus later: size",[round(r(B[q]),2) for q in range(3)],"cosine with the direction of full.py",[round(c(B[q],f),3) for q in range(3)],"with the third direction",[round(c(B[q],g),3) for q in range(3)])
b=B.sum(0); b/=r(b); np.save(H+"beta.npy",b.astype(np.float32)); np.save(H+"beta_parts.npy",M.astype(np.float32)); print("all three together: full.py %.3f, third direction %.3f"%(c(b,f),c(b,g)))
