"""Paired fixed-prediction site bootstrap and single-mark rank transitions."""
import numpy as np

def contrast(y, sites, first, second, draws=10000, seed=791):
    groups,g=np.unique(sites,return_inverse=True)
    n=len(groups)
    i,j=np.flatnonzero(y==1),np.flatnonzero(y==0)
    if not len(i)*len(j):raise ValueError("Two classes required")
    w=np.vstack([np.ones(n),np.random.default_rng(seed).multinomial(n,np.ones(n)/n,draws)])
    denom=(w@np.bincount(g[i],minlength=n))*(w@np.bincount(g[j],minlength=n))
    def auc(x):
        h=np.zeros((n,n))
        d=x[i,None]-x[j]
        np.add.at(h,(g[i,None],g[j]),(d>0)+.5*(d==0))
        return ((w@h)*w).sum(1)[denom>0]/denom[denom>0]
    delta=auc(first)-auc(second)
    return delta[0],*np.quantile(delta[1:],[.025,.975])

def transitions(scores_a,scores_b,hit,mark_count):
    """First rank for all single-mark scans. Check both extremes of tied scores."""
    keep=mark_count==1
    def first(s):
        top=s[keep]==s[keep].max(1,keepdims=True)
        best=(top & hit[keep]).any(1)
        worst=~(top & ~hit[keep]).any(1)
        if not np.array_equal(best,worst):raise ValueError('Ambiguous top-score ties')
        return best
    a,b=first(scores_a),first(scores_b)
    return np.array([(a&b).sum(),(a&~b).sum(),(~a&b).sum(),(~a&~b).sum()])
