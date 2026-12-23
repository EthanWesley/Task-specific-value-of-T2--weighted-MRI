import numpy as np
import pandas as pd
def _dist(*args):
    raise ValueError("Supply a Ddict of per-scan distances in mm.")

def assign_one_to_one(s, h, m, Ddict=None):
    """Return tp matrix (791,2048) bool. Ddict: optional {str(i): (marks,2048) distance}."""
    n = len(m)
    tp = np.zeros_like(h, bool)
    for i in range(n):
        if m.marks.values[i] == 0:
            continue
        if Ddict is not None:
            D = Ddict[str(i)]
            assert D.shape == (m.marks.values[i], 2048)
        else:
            D = _dist(int(m.id.values[i]), int(m.marks.values[i]))
        used = np.zeros(m.marks.values[i], bool)
        for j in np.argsort(-s[i], kind='stable'):
            if not h[i, j]:
                continue
            c = np.flatnonzero((D[:, j] <= 2) & ~used)
            if c.size:
                used[c[np.argmin(D[c, j])]] = True
                tp[i, j] = True
    return tp

def froc_table(s, h, m, tp=None, targets=(0.5, 1.0, 2.0, 4.0), label='', Ddict=None):
    if tp is None:
        tp = assign_one_to_one(s, h, m, Ddict=Ddict)
    M = m.M.values.astype(int)
    mk = m.marks.values
    rows = []
    for nm, mask in [('all', np.ones(len(m), bool)), ('positive_only', M == 1), ('eval_without_max', mk < 458)]:
        sc = s[mask].ravel()
        o = np.argsort(-sc, kind='stable')
        ss = sc[o]
        tt = tp[mask].ravel()[o].astype(np.int64)
        ends = np.flatnonzero(np.r_[np.diff(ss) != 0, True])
        cum = tt.cumsum()[ends]
        fp = (ends + 1) - cum
        nscan = int(mask.sum())
        for t in targets:
            ok = np.flatnonzero(fp <= t * nscan)
            if len(ok) == 0:
                continue
            j = ok[-1]
            thr = ss[ends[j]]
            sel = (s >= thr) & mask[:, None]
            tps = tp & sel
            rec = tps.sum() / max(1, mk[mask].sum())
            pt = [tps[i].sum() / mk[i] for i in np.flatnonzero(mask & (mk > 0))]
            rows.append([label, nm, t, fp[j] / nscan, int(tps.sum()), int(mk[mask].sum()),
                         float(rec), float(np.mean(pt)) if pt else np.nan, float(thr),
                         int((sel & (M[:, None] == 0)).sum())])
    return pd.DataFrame(rows, columns=['score', 'scope', 'target_fp', 'achieved_fp', 'tp', 'marks',
                                        'recall', 'patient_balanced', 'thr', 'fp_negative_scans'])

def weighted_auc(y,x,w):
 mat=(x[y,None]>x[None,~y])+.5*(x[y,None]==x[None,~y])
 n=w[:,y].sum(1)*w[:,~y].sum(1)
 return ((w[:,y]@mat)*w[:,~y]).sum(1)/np.where(n>0,n,np.nan)

def interp(x,z):
 if abs(z-4)<.01:return x
 assert z>=4
 y=x.astype('f')
 y[:,[0,2]]=y[:,[0,2]]*(4/z)+y[:,1:2]*(1-4/z)
 return y.astype('f2')

def ecdf(ref,p):
 ref=np.sort(ref)
 return (np.searchsorted(ref,p)+np.searchsorted(ref,p,'right'))/(2*len(ref))

def fuse(r,p):
 return sum(w*ecdf(sign*r[:,:,j][:,k],sign*p[:,:,j][:,k])[:,None]*np.eye(4)[k] for j,(sign,w) in enumerate(zip([1,-1,-1,-1],[.44,.12,.24,.2])) for k in range(4))

def youden(p,y):
 y=np.asarray(y,dtype=np.int64)
 th=np.unique(np.r_[.5,p])
 votes=p[None,:]>=th[:,None]
 num=(votes@y)*sum(1-y)-(votes@(1-y))*sum(y)
 return th[np.argmax(num)]
