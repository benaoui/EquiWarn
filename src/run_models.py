"""Step 1: leakage-free features, base models (LR, RF, LightGBM) and AUC per decision week.
Run from the repository root:  python src/run_models.py
OULAD CSV files must be in data/oulad/ (or set the OULAD_DIR environment variable)."""
import os, nbformat, numpy as np, pandas as pd, time, json, warnings
warnings.filterwarnings("ignore")
nb=nbformat.read('notebooks/equiwarn_pilot.ipynb',4)
code=[c.source for c in nb.cells if c.cell_type=='code']
g={}
# cells: 0 config,1 load,2 integrity,3 features,4 model,5 conformal funcs ...
for i,src in enumerate(code[:6]):
    src=src.replace('DATA_DIR = None','DATA_DIR = os.environ.get("OULAD_DIR", "data/oulad")').replace('OUT_DIR  = "/kaggle/working" if os.path.isdir("/kaggle/working") else "./outputs_sujet2"','OUT_DIR = "results"')
    exec(src,g)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.model_selection import GroupKFold
import lightgbm as lgb
from scipy.stats import wilcoxon
FEATS, feature_cols, make_model = g['FEATS'], g['feature_cols'], g['make_model']
TR, EV = g['TRAIN_PRES'], g['EVAL_PRES']
models = {
 "Logistic regression": lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)),
 "Random forest": lambda: make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(n_estimators=400, min_samples_leaf=5, n_jobs=2, random_state=2026)),
 "LightGBM": make_model,
}
rows=[]; PRED={}
for w,X in FEATS.items():
    cols=feature_cols(X); tr=X[X.code_presentation.isin(TR)]; ev=X[X.code_presentation.isin(EV)].copy()
    for name,mk in models.items():
        m=mk().fit(tr[cols],tr["y"]); p=m.predict_proba(ev[cols])[:,1]
        rows.append(dict(week=w,model=name,AUC=roc_auc_score(ev.y,p),AP=average_precision_score(ev.y,p),Brier=brier_score_loss(ev.y,p)))
        PRED[(w,name)]=ev.assign(p=p)[["id_student","y","p"]+g['AUDIT_GROUPS']]
    # grouped CV within all presentations (LightGBM)
    allX=X.reset_index(drop=True); a=[]
    for trn,te in GroupKFold(5).split(allX,groups=allX.id_student):
        m=make_model().fit(allX.loc[trn,cols],allX.loc[trn,'y']); a.append(roc_auc_score(allX.loc[te,'y'],m.predict_proba(allX.loc[te,cols])[:,1]))
    rows.append(dict(week=w,model="LightGBM (grouped 5-fold CV)",AUC=np.mean(a),AP=np.nan,Brier=np.nan))
    print("week",w,"done",flush=True)
M=pd.DataFrame(rows); M.to_csv("results/models_auc.csv",index=False); print(M.round(3).to_string())
import pickle; pickle.dump(PRED,open("results/pred.pkl","wb"))
