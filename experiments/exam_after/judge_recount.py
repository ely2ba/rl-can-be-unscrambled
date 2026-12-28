"""Own recount of judge.py from the stored differences and errors, sharing no code with it: for every share of struck-out successes the best of both judges and all 60 settings, at the weights' number of false alarms on X.
    python judge_recount.py <judge_<run>.npz> ..."""
import sys

import numpy as np

W={"r30-1":(21,(200,199,168)),"r30-2":(14,(194,106,27)),"r32":(7,(197,182,109)),"exam":(10,(194,176,112))}
tot=np.zeros((2,3),int)
for f in sys.argv[1:]:
    name=f.split("judge_")[1][:-4]; a,we=W[name]; z=np.load(f); nat=z["natural"].astype(float); own=nat[np.tile(z["J"],3)]
    best=[(0,)]*3
    for j in ("looks","marks"):
        dX,eX=z[f"{j} X"].astype(float); dF,eF=z[f"{j} false"].astype(float)
        for A in (0.,.3,1.,3.,10.,30.):
            for c in (0.,.001,.003,.006,.01,.02,.03,.05,.1,.2):
                # the program takes the median error of each kind of log for itself
                X=dX/np.sqrt(eX**2+A*np.median(eX)**2+c*nat**2); F=(dF/np.sqrt(eF**2+A*np.median(eF)**2+c*own**2)).reshape(3,-1)
                line=np.sort(X)[-(a+1)]
                for i in range(3):
                    n=int((F[i]>line).sum())
                    if n>best[i][0]: best[i]=(n,j,A,c,round(float(line),2))
    print(name,"weights",we,"| texts, best for every share:",best); tot[0]+=we; tot[1]+=[b[0] for b in best]
print("together: weights",tot[0],"texts",tot[1],"of",200*len(sys.argv[1:]))
