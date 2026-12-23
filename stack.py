"""Array interface derived from review12_791/repair.py and phase1_791/phase1_ml.py.
Only B0, B3 and B2-add scores. Threshold estimation is a separate analysis.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.preprocessing import StandardScaler
from local_features import hgb_scores

def fold(clinical, roi, local, hit, labels, sites, groups, k):
    """One outer fold. groups=-1 for test, 0..2 for the inner validation blocks."""
    if set(groups) != {-1,0,1,2} or any(len(set(groups[sites==s]))!=1 for s in np.unique(sites)):
        raise ValueError("A site cannot occur in more than one group")
    tr, te = np.flatnonzero(groups>=0), np.flatnonzero(groups<0)
    regional = np.empty((len(groups),2))
    score = np.empty(len(groups), np.float32)
    for j in [0,1,2,-1]:
        a, b = (tr,te) if j==-1 else (tr[groups[tr]!=j],tr[groups[tr]==j])
        sc = StandardScaler().fit(roi[a])
        x, z = (sc.transform(roi[i]).clip(-5,5) for i in (a,b))
        regional[b,0] = Ridge(alpha=roi.shape[1]).fit(x,labels[a]).predict(z)
        model = ExtraTreesRegressor(n_estimators=128,min_samples_leaf=5,max_features=32,
                                    random_state=791+10*k+(5 if j==-1 else j),n_jobs=1)
        regional[b,1] = model.fit(x,labels[a]).predict(z)
        score[b] = hgb_scores(local,hit,a,b,791+k if j==-1 else 5000+10*k+j).max(1)
    missing = np.isnan(clinical)
    base = np.c_[np.where(missing,np.nanmedian(clinical[tr],axis=0),clinical),missing,regional]
    def stack(q):
        x = StandardScaler().fit(q[tr]).transform(q).clip(-5,5)
        return LogisticRegression(C=1,max_iter=2000).fit(x[tr],labels[tr]).predict_proba(x[te])[:,1]
    return te, stack(base), score[te], stack(np.c_[base,score])
