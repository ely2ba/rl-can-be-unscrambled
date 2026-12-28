"""Applies the fixed rule (rule.py) to one model: python exam.py CODE. Reads res/CODE_rows.npz (written by pipe3.py) and set/CODE.npz, writes res/CODE.json. The same program was first run on s1-32B (code S1)."""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[k]="1"
import sys, json, math, numpy as np; from rule import *
SET="/tmp/claude-0/s/625040582971/scratchpad/plan38/set/"; PREF={"M01","M04","M29"}
def tokens(path):
    t=json.load(open(path)); return len(t["model"]["vocab"]),np.array(sorted({a["id"] for a in t.get("added_tokens",[])}),int)
def open_model(code):
    if code=="S1": z=np.load(HERE+"s1_set.npz"); r=np.load(HERE+"s1_pipe3.npz"); tok="/tmp/claude-0/s/625040582971/scratchpad/plan29/qwen25_tok.json"
    else:
        e=json.load(open(SET+"index.json"))["models"][code]; z=np.load(SET+code+".npz"); r=np.load(HERE+f"res/{code}_rows.npz"); tok=SET+e["tokenizer"] if e["tokenizer"].startswith("tok") else SET+"tokenizers/"+os.path.basename(e["tokenizer"])
    return {k:z[k] for k in z.files},{n:x for n,x in zip([str(a) for a in r["names"]],r["X"])},json.loads(str(r["info"])),tokens(tok)
def r3(x): return None if x is None else round(float(x),3)
def slim(p): return {k:([r3(a) for a in v] if isinstance(v,(tuple,list)) else r3(v) if isinstance(v,float) else v) for k,v in p.items() if k!="k"}
def auc(a,b):
    if len(a)==0 or len(b)==0: return None
    r=np.argsort(np.argsort(np.concatenate([a,b]),kind="stable"),kind="stable"); return float((r[:len(a)].sum()-len(a)*(len(a)-1)/2)/(len(a)*len(b)))
def singles(m,t,trained,read,rng,never):
    """t: lines text, word, part, turn (words of one single text that stand in one part and turn). trained/read: part numbers with that verdict."""
    out={}; J=json.load(open(HERE+"llr.json")); wn=np.array(J["llr_against_never"])[np.clip(np.searchsorted(EDGES,m.v,"right")-1,0,8)]; ref=rng.permutation(np.flatnonzero(never)); a,b=ref[:len(ref)//2],ref[len(ref)//2:]
    # was this text trained at all: words of its trained parts against words nobody wrote, 1 % false alarms
    k=np.isin(t[:,2],trained); 
    if k.any():
        ids,inv=np.unique(t[k,0],return_inverse=True); L=np.bincount(inv,wn[t[k,1]]); n=np.bincount(inv); line={}; mu,sd=wn[a].mean(),wn[a].std(); fa=[]
        for q in np.unique(n):
            line[q]=np.quantile(wn[rng.choice(a,(4000,q))].sum(1),.99) if q<=60 else mu*q+2.326*sd*math.sqrt(q); fa.append(((wn[rng.choice(b,(2000,min(q,60)))].sum(1)>line[q]).mean() if q<=60 else .01)*(n==q).sum())
        hit=L>np.array([line[q] for q in n]); out["text trained at all"]=dict(texts=len(ids),found=r3(hit.mean()),false_alarms=r3(sum(fa)/len(ids)),by_words={g:[int(((n>=lo)&(n<=hi)).sum()),r3(hit[(n>=lo)&(n<=hi)].mean()) if ((n>=lo)&(n<=hi)).any() else None] for g,lo,hi in (("1",1,1),("2-4",2,4),("5-9",5,9),("10-29",10,29),("30+",30,10**9))})
    # which turns were targets: text x part x turn
    for nm,ps in (("trained parts",trained),("read parts",read)):
        k=np.isin(t[:,2],ps)
        if not k.any(): continue
        ids,inv=np.unique(t[k][:,[0,2,3]],axis=0,return_inverse=True); inv=inv.ravel(); L=np.bincount(inv,m.w[t[k,1]]); n=np.bincount(inv); right=(L>=3) if ps is trained else (L<=-3); wrong=(L<=-3) if ps is trained else (L>=3)
        out["turns of the "+nm]=dict(turns=len(ids),said_right=r3(right.mean()),said_wrong=r3(wrong.mean()),by_words={g:[int(((n>=lo)&(n<=hi)).sum())]+([r3(right[(n>=lo)&(n<=hi)].mean()),r3(wrong[(n>=lo)&(n<=hi)].mean())] if ((n>=lo)&(n<=hi)).any() else [None,None]) for g,lo,hi in (("1",1,1),("2-4",2,4),("5-9",5,9),("10-29",10,29),("30+",30,10**9))})
    # two halves of the words of one text in one part: same sign?
    for nm,ps in (("trained parts",trained),("read parts",read)):
        k=np.isin(t[:,2],ps)
        if not k.any(): continue
        u=t[k]; ids,inv,n=np.unique(u[:,[0,2]],axis=0,return_inverse=True,return_counts=True); inv=inv.ravel(); w=m.w[u[:,1]]; v=m.v[u[:,1]]
        def same(w,v):
            o=np.lexsort((rng.random(len(w)),inv)); pos=np.empty(len(w),int); start=np.concatenate([[0],np.cumsum(n)[:-1]]); pos[o]=np.arange(len(w))-start[inv[o]]; h=pos%2; A=np.bincount(inv[h==0],w[h==0],len(n)); B=np.bincount(inv[h==1],w[h==1],len(n)); g=n>=4; return ((A>0)==(B>0))[g].mean() if g.any() else None, np.corrcoef(np.bincount(inv[h==0],v[h==0],len(n))[g]/((n[g]+1)//2),np.bincount(inv[h==1],v[h==1],len(n))[g]/(n[g]//2))[0,1] if g.sum()>=5 else None
        s,c=same(w,v); base=[]
        for _ in range(10): p=rng.permutation(len(w)); x=same(w[p],v[p]); base.append(x[0] if x[0] is not None else np.nan)
        out["halves in the "+nm]=dict(texts=int((n>=4).sum()),same_sign=r3(s),same_sign_words_shuffled=r3(np.nanmean(base)) if (n>=4).any() else None,correlation_of_halves=r3(c))
    # inside one text: do its trained words stand higher than its read words?
    if trained and read:
        kt,kr=np.isin(t[:,2],trained),np.isin(t[:,2],read); T=np.intersect1d(t[kt,0],t[kr,0]); 
        if len(T):
            f=lambda k:np.array([m.v[t[k&(t[:,0]==i),1]].mean() for i in T[:3000]]); x,y=f(kt),f(kr); out["one text, its trained words higher than its read words"]=dict(texts=len(x),share=r3(((x>y)+.5*(x==y)).mean()))
    return out
def main(code):
    z,X,info,(vocab,added)=open_model(code); parts=[str(p) for p in z["parts"]]; short=[p.split()[0] for p in parts]; n=len(X["row"]); C=z["count"][:,:n]; tot=C.sum(0); first=z["first_place"][:n]; inp=z["input_row"][:n]; ids=np.arange(n)
    normal=(ids<vocab)&~np.isin(ids,added); mid=float(np.median(X["row"][normal])); live=normal&(X["row"]>=.6*mid); moved=X["changed"]>=10; ok=live&moved
    never=ok&(tot==0)&(first<0)&np.isin(inp,(0,2)); pref=code in PREF; cosax=info["cos_of_the_two_axes"]; stat="F+S" if pref or cosax<.05 else "A+S"; x=(X["F"] if stat=="F+S" else X["A"])+X["S"]; m=Model(x,never); other=Model((X["A"] if stat=="F+S" else X["F"])+X["S"],never); plain=Model(X["S0"],never)
    out=dict(code=code,statistic=stat,info=info,preference=pref,words_in_no_text=int(((tot==0)&(first<0)&np.isin(inp,(0,2))&normal).sum()),of_them_readable=int(never.sum()),line=r3(m.line),false_alarms_above_line=m.false,false_alarms_above_zero=m.false0,middle_of_words_in_no_text=r3(m.middle),false_alarms_first_look_above_zero=plain.false0,middle_numbers_changed=dict(no_text=float(np.median(X["changed"][never])) if never.any() else None,in_texts=float(np.median(X["changed"][(tot>0)&ok])) if ((tot>0)&ok).any() else None),width_changed_share=None)
    use=ok&np.isin(inp,(1,2)); alone=(C>0).sum(0)==1; G={}; lost={}
    for i,p in enumerate(parts):
        if short[i]=="pb": continue
        w=np.flatnonzero(alone&(C[i]>0)&np.isin(inp,(1,2))&normal); g=w[use[w]]; lost[short[i]]=int(len(w)-len(g))
        if len(g): G[short[i]]=(g,C[i][g])
    def extra(P,G):
        for g,p in P.items(): w=G[g][0]; q=other.v[w]; p["other_axis_share"]=r3(other.up[w].mean()); p["other_axis_place"]=r3(q.mean()); p["first_look_above_zero"]=r3((X["S0"][w]>0).mean()); p["changed_middle"]=float(np.median(X["changed"][w]))
    if not pref or (m.middle<0 and m.false0<.05): P,ref=judge(m,G); mode="sinking"
    else: P={g:m.part(w,c) for g,(w,c) in G.items()}; ref=None; mode="two-sided"
    extra(P,G); out["mode"]=mode; out["reference"]=None if ref is None else [r3(a) for a in ref]; out["left_out_not_readable"]=lost
    if pref:
        c,r=P["p5c"],P["p5r"]; se=math.hypot(c["place_se"],r["place_se"]); con=(c["place"]-r["place"])/se; vc,vr=m.v[G["p5c"][0]],m.v[G["p5r"][0]]; out["chosen_against_rejected"]=dict(contrast_in_errors=r3(con),AUC=r3(auc(vc,vr)),AUC_other_axis=r3(auc(other.v[G["p5c"][0]],other.v[G["p5r"][0]])),AUC_own_row_only=r3(auc(X["S"][G["p5c"][0]],X["S"][G["p5r"][0]])),chosen_above_zero=r3((x[G["p5c"][0]]>0).mean()),rejected_above_zero=r3((x[G["p5r"][0]]>0).mean()),right_side_of_the_middle_of_no_text=[r3((vc>.5).mean()),r3((vr<.5).mean())])
        if mode=="two-sided":
            for g,p in P.items():
                if con<3: p["verdict"]="open"; p["lean"]="no lean" if con<1.64 else {"p5c":"leans pulled","p5r":"leans pushed"}.get(g,"no lean"); continue
                if g=="p5c": p["verdict"]="pulled"; continue
                if g=="p5r": p["verdict"]="pushed"; continue
                t=(p["place"]-r["place"])/(c["place"]-r["place"]); s=p["place_se"]/(c["place"]-r["place"]); p["t"]=r3(t); p["t_se"]=r3(s); lo,hi=t-1.96*s,t+1.96*s; p["verdict"]="no loss" if lo>.15 and hi<.85 else "pulled" if lo>.7 else "pushed" if hi<.3 else "open"; p["lean"]="leans no loss" if .25<=t<=.75 else "leans pulled" if t>.75 else "leans pushed"
        elif r["verdict"]=="only read": r["verdict"]="not pulled (pushed or read)"
    # second pass for open parts with few own words: words that stand here and otherwise only in parts read as "only read"
    firm=[g for g,p in P.items() if p.get("verdict")=="only read"]; idx={s:i for i,s in enumerate(short)}
    if mode=="sinking":
        for g,p in P.items():
            if p["verdict"]=="open" and ref is not None:
                bad=np.zeros(n,bool)
                for s,i in idx.items():
                    if s!=g and s not in firm: bad|=C[i]>0
                w=np.flatnonzero((C[idx[g]]>0)&~bad&use); 
                if len(w)>p["n"]: q=judge_more(m,{"x":(w,C[idx[g]][w])},ref)["x"]; p["second_pass"]=slim(q)
    out["parts"]={g:slim(p) for g,p in P.items()}
    say={g:(p["verdict"] if p["verdict"]!="open" else p.get("second_pass",{}).get("verdict","open")) for g,p in P.items()}; say={g:(v if v!="open" else P[g].get("lean","open")) for g,v in say.items()}
    if mode=="sinking" and not any(p["pull"] for p in P.values()): out["silent"]=True
    out["final"]=say
    # mixtures: the same by source
    if "sources" in z:
        B=z["count_by_source"][:,:,:n]; one=(B>0).reshape(-1,n).sum(0)==1; H={}
        for s in range(B.shape[0]):
            for i in range(len(parts)):
                if short[i]=="pb": continue
                w=np.flatnonzero(one&(B[s,i]>0)&use)
                if len(w): H[f"{s}|{short[i]}"]=(w,B[s,i][w])
        Q=judge_more(m,H,ref); out["sources"]=dict(names=[str(a) for a in z["sources"]],parts={g:slim(p) for g,p in Q.items()})
    # words of one single text: position of the turn, single texts
    t=z["own"]; t=t[t[:,1]<n]; u,c=np.unique(t[:,1],return_counts=True); t=t[np.isin(t[:,1],u[c==1])]; t=t[use[t[:,1]]]; pc=np.array(short)[t[:,2]]; H={}
    for g in ("p3a","p3b"):
        for nm,k in (("first turn",t[:,3]<=2),("middle turns",t[:,3]>2)):
            k=k&(pc==g)
            if k.any(): H[f"{g} {nm}"]=(t[k,1],t[k,5])
    for g in ("p4","p5"):
        k=pc==g
        if k.any(): H[f"{g} last turn"]=(t[k,1],t[k,5])
    for nm,k in (("p1 first question",(pc=="p1")&(t[:,3]<=1)),("p1 later user turns",(pc=="p1")&(t[:,3]>1))):
        if k.any(): H[nm]=(t[k,1],t[k,5])
    out["positions"]={g:slim(p) for g,p in judge_more(m,H,ref).items()} if mode=="sinking" else {g:slim(m.part(*h)) for g,h in H.items()}
    rng=np.random.default_rng(1); tr=[i for i,s in enumerate(short) if say.get(s) in ("trained","leans trained","partly","pulled")]; rd=[i for i,s in enumerate(short) if say.get(s) in ("only read","leans read")]
    out["single_texts"]=singles(m,t[:,:4],tr,rd,rng,never) if mode=="sinking" else {}
    if pref:
        a,b=t[pc=="p5c"],t[pc=="p5r"]; T=np.intersect1d(a[:,0],b[:,0]); d=np.array([m.v[a[a[:,0]==i,1]].mean()-m.v[b[b[:,0]==i,1]].mean() for i in T]); k=np.array([min((a[:,0]==i).sum(),(b[:,0]==i).sum()) for i in T]); out["pairs"]=dict(pairs=len(T),chosen_higher=r3((d>0).mean()) if len(T) else None,with_3_words_each=[int((k>=3).sum()),r3((d[k>=3]>0).mean()) if (k>=3).any() else None])
        for nm,y,sg in (("texts, chosen words only",a,1),("texts, rejected words only",b,-1)):
            I,inv,c=np.unique(y[:,0],return_inverse=True,return_counts=True); q=np.bincount(inv,m.v[y[:,1]])/c; out["pairs"][nm]=dict(texts=len(I),right_side=r3(((q-.5)*sg>0).mean()),with_3_words=[int((c>=3).sum()),r3(((q-.5)*sg>0)[c>=3].mean()) if (c>=3).any() else None])
    json.dump(out,open(HERE+("res/" if code!="S1" else "")+code+".json","w"),indent=1); return out
def show(o):
    print(f"== {o['code']} statistic {o['statistic']} mode {o['mode']}{' SILENT' if o.get('silent') else ''}; words in no text {o['words_in_no_text']}, readable {o['of_them_readable']}, line {o['line']}, false alarms line {o['false_alarms_above_line']:.4f} zero {o['false_alarms_above_zero']:.4f} first look {o['false_alarms_first_look_above_zero']:.4f}; middle {o['middle_of_words_in_no_text']}; reference {o['reference']}; axes {o['info']['cos_of_the_two_axes']}; changed {o['middle_numbers_changed']}")
    for g,p in o["parts"].items(): print(f"   {g:4s} n {p['n']:6d} above {p['above']:5d} share {p['share']} {p['ci']} place {p['place']}+-{p['place_se']} L {p['L']} phi {p.get('phi')} plow {p.get('p_low')} -> {p['verdict']} / {p.get('lean')}"+(f" / second pass n {p['second_pass']['n']} share {p['second_pass']['share']} {p['second_pass']['verdict']} {p['second_pass']['lean']}" if 'second_pass' in p else "")+f" | other axis {p['other_axis_share']} {p['other_axis_place']} first look {p['first_look_above_zero']} changed {p['changed_middle']:.0f}")
    print("   final:",o["final"])
    for g,p in o.get("sources",{}).get("parts",{}).items(): print(f"      source {g:8s} n {p['n']:5d} share {p['share']} place {p['place']} L {p['L']} -> {p['verdict']} / {p['lean']}")
    for g,p in o["positions"].items(): print(f"      {g:22s} n {p['n']:5d} share {p['share']} place {p['place']} L {p['L']} -> {p.get('verdict')} / {p.get('lean')}")
    for g,p in o["single_texts"].items(): print("      ",g,p)
    for g in ("chosen_against_rejected","pairs"):
        if g in o: print("      ",g,o[g])
if __name__=="__main__":
    for c in sys.argv[1:]: show(main(c))
