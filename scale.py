"""Fixed native centres. No padding. Use 24 precomputed features per candidate."""
import numpy as np
from sklearn.metrics import roc_auc_score
from primary import splits
from statistics_site import contrast,transitions
from local_features import hgb_scores
from threadpoolctl import threadpool_limits

def fixed(features,hit,sites):
    if features.shape!=(*hit.shape,24) or hit.dtype!=bool:
        raise ValueError("Expected 24 features and aligned Boolean hits")
    v=np.full(hit.shape,np.nan,dtype=np.float32)
    with threadpool_limits(1):
        for k,g in enumerate(splits(sites).T):
            tr,te=np.flatnonzero(g>=0),np.flatnonzero(g==-1)
            v[te]=hgb_scores(features,hit,tr,te,791+k)
    if not np.isfinite(v).all():raise ValueError("Invalid scores")
    return v

def summary(native,coarse,hit,sites,marks):
    y=(marks>0).astype(int)
    x,z=native.max(1),coarse.max(1)
    print("native and coarse AUROC",roc_auc_score(y,x),roc_auc_score(y,z))
    print("native minus coarse",contrast(y,sites,x,z))
    print("both, lost, gained, neither",transitions(native,coarse,hit,marks))
