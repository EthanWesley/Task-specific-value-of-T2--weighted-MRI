import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
_y, _x = np.mgrid[-7:8,-7:8]
_r = np.hypot(_y, _x)

def features(v):
    v = v.astype('f'); f = []
    for j in range(3):
        im = v[:, j]; c = im[:, 7, 7]; f.append(c)
        for lo, hi in [(0, 1.5), (1.5, 3), (3, 5), (5, 7.1)]:
            a = im[:, (_r >= lo) & (_r < hi)]
            f.extend([a.mean(1) - c, a.std(1), a.min(1) - c])
        if j == 1:
            for k in (2, 4, 6):
                a = np.stack([im[:, 7 + dy, 7 + dx] for dy, dx in [(k, 0), (0, k), (k, k), (k, -k)]], 1)
                b = np.stack([im[:, 7 - dy, 7 - dx] for dy, dx in [(k, 0), (0, k), (k, k), (k, -k)]], 1)
                f.extend([(a + b).min(1) - 2 * c, abs(a - b).mean(1)])
    return np.stack(f, 1)

def hgb_scores(F, h, tr, te, seed):
    rng = np.random.default_rng(seed)
    xx = []; yy = []; ww = []
    for i in tr:
        pos = np.flatnonzero(h[i]); neg = rng.choice(np.flatnonzero(~h[i]), 64, replace=False)
        jj = np.r_[pos, neg]
        xx.append(F[i, jj]); yy.append(h[i, jj])
        if len(pos):
            ww.extend([64 / len(pos)] * len(pos))
        ww.extend([1] * 64)
    model = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, l2_regularization=1,
                                           early_stopping=False, random_state=seed)
    model.fit(np.vstack(xx), np.concatenate(yy), sample_weight=np.array(ww))
    return model.decision_function(F[te].reshape(-1, F.shape[-1])).reshape(len(te), -1)

EDGES = [0, 1.2, 2.4, 3.6, 5.0, 6.6]

def _geom(shape, sp):
    D, H, W = shape
    oz = (np.arange(D) - (D - 1) / 2) * sp[0]
    oy = (np.arange(H) - (H - 1) / 2) * sp[1]
    ox = (np.arange(W) - (W - 1) / 2) * sp[2]
    R = np.sqrt(oz[:, None, None] ** 2 + oy[None, :, None] ** 2 + ox[None, None, :] ** 2)
    return R

def feat3d(P, sp):
    """P: (N,D,H,W) float32. Returns (N, 24)."""
    D, H, W = P.shape[1:]
    R = _geom(P.shape[1:], sp)
    c = P[:, D // 2, H // 2, W // 2]
    fs = [c]
    for i in range(5):
        m = (R >= EDGES[i]) & (R < EDGES[i + 1]) & (R > 0)
        if m.sum() == 0:
            fs += [np.zeros(len(P), np.float32)] * 3
            continue
        a = P[:, m]
        fs += [a.mean(1) - c, a.std(1), a.min(1) - c]
    # mirror pairs (exact centre-symmetric voxel pairs)
    idx = np.argwhere(np.ones((D, H, W), bool))
    mir = np.array([D - 1, H - 1, W - 1])[None, :] - idx
    keep = (idx < mir).any(1)
    i1 = idx[keep]; i2 = mir[keep]
    rp = R[i1[:, 0], i1[:, 1], i1[:, 2]]
    for i in range(4):
        sel = (rp >= EDGES[i]) & (rp < EDGES[i + 1]) & (rp > 0)
        if sel.sum() == 0:
            fs += [np.zeros(len(P), np.float32)] * 2
            continue
        a = P[:, i1[sel, 0], i1[sel, 1], i1[sel, 2]]
        b = P[:, i2[sel, 0], i2[sel, 1], i2[sel, 2]]
        fs += [(a + b).min(1) - 2 * c, np.abs(a - b).mean(1)]
    return np.stack(fs, 1).astype(np.float32)

def hgb_arm(F, h, folds):
    n = len(F); p = np.full(n, np.nan)
    for k in range(5):
        tr = np.flatnonzero(folds[:, k] >= 0); te = np.flatnonzero(folds[:, k] < 0)
        rng = np.random.default_rng(791 + k)
        xx = []; yy = []; ww = []
        for i in tr:
            pos = np.flatnonzero(h[i]); neg = rng.choice(np.flatnonzero(~h[i]), 64, replace=False)
            jj = np.r_[pos, neg]
            xx.append(F[i, jj]); yy.append(h[i, jj])
            if len(pos):
                ww.extend([64 / len(pos)] * len(pos))
            ww.extend([1] * 64)
        model = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, l2_regularization=1,
                                               early_stopping=False, random_state=791 + k)
        model.fit(np.vstack(xx), np.concatenate(yy), sample_weight=np.array(ww))
        s = model.decision_function(F[te].reshape(-1, F.shape[-1])).reshape(len(te), -1)
        p[te] = s.max(1)
    return p
