"""Rebuild the primary microbleed comparison from aligned, authorized arrays.
Only aggregate metrics are printed. Inputs must be stored outside this repository.
"""
import argparse
import numpy as np
from pathlib import Path
from threadpoolctl import threadpool_limits
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score
from stack import fold
from statistics_site import contrast

def splits(sites):
    result=np.full((len(sites),5),-2)
    for k,(tr,te) in enumerate(GroupKFold(5).split(sites,groups=sites)):
        result[te,k]=-1
        for j,(_,val) in enumerate(GroupKFold(3).split(tr,groups=sites[tr])):
            result[tr[val],k]=j
    return result

def run(clinical,roi,local,hit,labels,sites):
    n=len(labels)
    if clinical.shape!=(n,6) or len(roi)!=n or local.shape[:2]!=hit.shape or len(hit)!=n or sites.shape!=(n,):
        raise ValueError('Input alignment or clinical width')
    if hit.dtype!=bool or not np.isin(labels,[0,1]).all() or hit[labels==0].any() or (~hit).sum(1).min()<64:
        raise ValueError('Invalid binary labels or insufficient unmatched candidates')
    v=np.full((n,3),np.nan)
    with threadpool_limits(1):
        for k,g in enumerate(splits(sites).T):
            te,b0,b3,b2=fold(clinical,roi,local,hit,labels,sites,g,k)
            v[te]=np.column_stack((b0,b3,b2))
    if not np.isfinite(v).all():raise ValueError('Incomplete OOF output')
    for a,x in zip(['B0','B3','B2-add'],v.T):
        print(a,'AUROC %.8f AP %.8f'%(roc_auc_score(labels,x),average_precision_score(labels,x)))
    print("B2-add minus B0, paired 95% interval",contrast(labels,sites,v[:,2],v[:,0]))
    return v

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path)
    args=parser.parse_args()
    if args.data:
        if args.data.resolve().is_relative_to(Path(__file__).resolve().parent):
            raise ValueError('Keep data outside this repository')
        run(*(np.load(args.data/(x+'.npy'),mmap_mode='r',allow_pickle=False)
              for x in ['clinical','roi','local','hit','labels','sites']))
    else:
        print('Synthetic validation only')
        r=np.random.default_rng(91)
        y=np.tile([1,0,0,0],10)
        hit=np.zeros((40,80),bool)
        hit[y==1,0]=True
        run(r.normal(size=(40,6)),r.normal(size=(40,40)),r.normal(size=(40,80,5)),
            hit,y,np.repeat(np.arange(10),4))
