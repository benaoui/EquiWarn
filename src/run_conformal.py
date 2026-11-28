"""Step 2: marginal, Mondrian-group and EquiWarn (group x class) prediction sets; LTT and naive alerts; repeated splits.
Run after src/run_models.py:  python src/run_conformal.py"""
import nbformat, numpy as np, pandas as pd, pickle, math, sys, time
from scipy.stats import binom, wilcoxon
nb=nbformat.read('notebooks/equiwarn_pilot.ipynb',4)
code=[c.source for c in nb.cells if c.cell_type=='code']
g={}
exec(code[0].replace('OUT_DIR  = "/kaggle/working" if os.path.isdir("/kaggle/working") else "./outputs_sujet2"','OUT_DIR = "results"'), g)
# find conformal function cell
cf=[c for c in code if 'def lac_sets' in c][0]; exec(cf, g)
lac_sets, ltt_alert, GRID = g['lac_sets'], g['ltt_alert'], g['GRID']
GROUPS=["disability","gender","imd3","age2"]
PRED=pickle.load(open("results/pred.pkl","rb"))
def naive_alert(p,y,alpha):
    best=None
    for lam in GRID:
        f=p>=lam; n=f.sum()
        if n and (y[f]==0).mean()<=alpha: best=lam if best is None else min(best,lam)
    return best
def run(model, nsplit, seed=2026):
    rng=np.random.default_rng(seed); S=[]; A=[]
    for w in [2,4,6,8,10,12]:
        ev=PRED[(w,model)].reset_index(drop=True); ids=ev.id_student.unique(); p=ev.p.to_numpy(); y=ev.y.to_numpy()
        for s in range(nsplit):
            cal=set(rng.choice(ids,size=len(ids)//2,replace=False)); c=ev.id_student.isin(cal).to_numpy(); t=~c
            for grp in GROUPS:
                gv_=ev[grp].astype(str).to_numpy()
                for mode in ("marginal","groupe","groupe×classe"):
                    Sm=lac_sets(p[c],y[c],gv_[c],p[t],gv_[t],0.10,mode); cov=Sm[np.arange(t.sum()),y[t]]; dec=Sm.sum(1)==1
                    for v in np.unique(gv_[t]):
                        m=gv_[t]==v; mr=m&(y[t]==1)
                        S.append((model,w,s,grp,v,mode,m.sum(),cov[mr].mean(),cov[m].mean(),dec[m].mean()))
                for alpha in (0.10,0.20):
                    lg=ltt_alert(p[c],y[c],alpha); ln=naive_alert(p[c],y[c],alpha)
                    lby={v:ltt_alert(p[c][gv_[c]==v],y[c][gv_[c]==v],alpha) for v in np.unique(gv_[t])}
                    for v in np.unique(gv_[t]):
                        m=gv_[t]==v; yt=y[t][m]; pt=p[t][m]
                        for rule,lam in (("naive",ln),("LTT global",lg),("LTT per group",lby[v])):
                            f=(pt>=lam) if lam is not None else np.zeros(m.sum(),bool); nf=f.sum()
                            fdr=(yt[f]==0).mean() if nf else 0.0
                            A.append((model,w,s,grp,v,alpha,rule,fdr,float(fdr>alpha),(f&(yt==1)).sum()/max(1,(yt==1).sum()),f.mean()))
                # also overall alerts (all students)
            for alpha in (0.10,0.20):
                lg=ltt_alert(p[c],y[c],alpha); ln=naive_alert(p[c],y[c],alpha)
                for rule,lam in (("naive",ln),("LTT global",lg)):
                    f=(p[t]>=lam) if lam is not None else np.zeros(t.sum(),bool); nf=f.sum(); yt=y[t]
                    fdr=(yt[f]==0).mean() if nf else 0.0
                    A.append((model,w,s,"all","all",alpha,rule,fdr,float(fdr>alpha),(f&(yt==1)).sum()/max(1,(yt==1).sum()),f.mean()))
        print(model,"week",w,"done",flush=True)
    S=pd.DataFrame(S,columns=["model","week","split","group","value","mode","n","cov_atrisk","cov_all","decided"])
    A=pd.DataFrame(A,columns=["model","week","split","group","value","alpha","rule","fdr","violation","recall","flagged"])
    return S,A
S1,A1=run("LightGBM",100); S2,A2=run("Logistic regression",50,seed=7); S3,A3=run("Random forest",50,seed=11)
S=pd.concat([S1,S2,S3]); A=pd.concat([A1,A2,A3])
S.to_csv("results/sets_splits.csv",index=False); A.to_csv("results/alerts_splits.csv",index=False)
print("saved")
