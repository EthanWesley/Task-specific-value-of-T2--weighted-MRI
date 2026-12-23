import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
DEV = torch.device("cpu")

def _gn(o):
    for g in (8, 4, 2, 1):
        if o % g == 0:
            return nn.GroupNorm(g, o)
    return nn.GroupNorm(1, o)

def _blk(i, o, s=2):
    return nn.Sequential(nn.Conv3d(i, o, 3, s, 1, bias=False), _gn(o), nn.GELU())

class S0VoxelCNN(nn.Module):
    """S0 64^3 IronMap-style 3D CNN. No explicit attention module."""
    def __init__(self, w=16, dropout=0.3, cdim=6, clin=True, n_out=3):
        super().__init__()
        self.clin = clin
        self.enc = nn.Sequential(_blk(3, w), _blk(w, 2 * w), _blk(2 * w, 4 * w),
                                 _blk(4 * w, 4 * w), nn.AdaptiveAvgPool3d(2))
        self.cl = nn.Sequential(nn.Linear(cdim, 32), nn.GELU()) if clin else None
        feat = 4 * w * 8 + (32 if clin else 0)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(feat, 64), nn.GELU(), nn.Dropout(dropout), nn.Linear(64, n_out))

    def forward(self, v, c):
        z = self.enc(v).flatten(1)
        g = torch.cat([z, self.cl(c)], 1) if self.clin else z
        return self.head(self.drop(g))

class ClinicalMLP(nn.Module):
    """Clinical-only control using the same clinical branch + 64-wide head as S0."""
    def __init__(self, dropout=0.3, cdim=6, n_out=3):
        super().__init__()
        self.cl = nn.Sequential(nn.Linear(cdim, 32), nn.GELU())
        self.head = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Dropout(dropout), nn.Linear(64, n_out))

    def forward(self, v, c):
        return self.head(self.cl(c))

def fold_scalers(mom, dataset_rows, tr_idx):
    """Estimate per-modality scalers from training-fold patients only.
    dataset_rows maps manifest sample rows to 791 cache row indices."""
    rows = np.asarray(dataset_rows)[tr_idx]
    out = {}
    for k, mname in enumerate(('T1', 'T2')):
        mu = float(mom['sus_mean'][rows, k].mean())
        var = float(mom['sus_ms'][rows, k].mean() - mu * mu)
        out[f'sus_{mname}'] = (mu, float(np.sqrt(max(var, 1e-8))))
    mu = float(mom['disp_mean'][rows].mean())
    var = float(mom['disp_ms'][rows].mean() - mu * mu)
    out['disp_T1'] = (mu, float(np.sqrt(max(var, 1e-8))))
    return out

def prep_clin(raw, tr_idx, sample):
    """Train-fold-only median/mode imputation + missing indicators and z-score."""
    tr = raw[tr_idx]
    med = np.nanmedian(tr, 0)
    miss = np.isnan(raw).astype(np.float32)
    X = np.where(np.isnan(raw), med[None, :], raw).astype(np.float32)
    mu = X[tr_idx].mean(0); sd = X[tr_idx].std(0) + 1e-6
    Xn = np.clip((X - mu) / sd, -5, 5).astype(np.float32)
    if sample == 'main':
        return Xn
    return np.concatenate([Xn, miss], 1).astype(np.float32)

def arm_batch(T, idx, arm, sc, rng=None):
    x1 = T['T1'][idx]; z = torch.zeros_like(x1)
    s1n = torch.clamp((T['S1'][idx] - sc['sus_T1'][0]) / sc['sus_T1'][1], -5, 5)
    s2n = torch.clamp((T['S2'][idx] - sc['sus_T2'][0]) / sc['sus_T2'][1], -5, 5)
    d1n = torch.clamp((T['D1'][idx] - sc['disp_T1'][0]) / sc['disp_T1'][1], -5, 5)
    if arm in ('C1', 'C4'):
        out = torch.stack([x1, z, z], 1)
    elif arm == 'C2':
        out = torch.stack([z, T['T2'][idx], s2n], 1)
    elif arm in ('C3', 'M1'):
        out = torch.stack([x1, T['T2'][idx], s2n], 1)
    elif arm == 'C5':
        out = torch.stack([x1, x1, s1n], 1)
    elif arm == 'C6':
        out = torch.stack([x1, d1n, s1n], 1)
    else:
        raise ValueError(arm)
    if rng is not None and rng.random() < 0.5:
        out = torch.flip(out, dims=(int(rng.integers(2, 5)),))
    return out

def fit_s0(T, arm, tr_idx, pred_idx, seed, Y, Cnorm, sc, epochs=25, w=16, dropout=0.3,
           lr=1e-3, wd=1e-2, bs=16, use_clin=True, return_state=False):
    torch.manual_seed(seed); np.random.seed(seed); rng = np.random.default_rng(seed)
    cdim = Cnorm.shape[1] if use_clin else 0
    net = S0VoxelCNN(w=w, dropout=dropout, cdim=cdim, clin=use_clin).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    Yt = torch.from_numpy(Y).to(DEV); Ct = torch.from_numpy(Cnorm).to(DEV)
    tr_t = torch.tensor(tr_idx, device=DEV)
    net.train()
    for ep in range(epochs):
        perm = torch.tensor(rng.permutation(len(tr_idx)), device=DEV)
        for st in range(0, len(tr_idx), bs):
            idx = tr_t[perm[st:st + bs]]
            v = arm_batch(T, idx, arm, sc, rng)
            c = Ct[idx] if use_clin else Ct[idx][:, :0]
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.binary_cross_entropy_with_logits(net(v, c), Yt[idx])
            loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step()
        sched.step()
    net.eval(); outs = []
    with torch.no_grad():
        pr = torch.tensor(pred_idx, device=DEV)
        for st in range(0, len(pred_idx), 32):
            idx = pr[st:st + 32]
            v = arm_batch(T, idx, arm, sc, None)
            c = Ct[idx] if use_clin else Ct[idx][:, :0]
            outs.append(net(v, c).cpu().numpy())
    out = np.concatenate(outs, 0).astype(np.float32)
    return (out, {k: v.cpu() for k, v in net.state_dict().items()}) if return_state else out

def fit_mlp(tr_idx, pred_idx, seed, Y, Cnorm, epochs=25, dropout=0.3, lr=1e-3, wd=1e-2, bs=32):
    torch.manual_seed(seed); np.random.seed(seed); rng = np.random.default_rng(seed)
    net = ClinicalMLP(dropout=dropout, cdim=Cnorm.shape[1]).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    Yt = torch.from_numpy(Y).to(DEV); Ct = torch.from_numpy(Cnorm).to(DEV)
    tr_t = torch.tensor(tr_idx, device=DEV)
    for ep in range(epochs):
        perm = torch.tensor(rng.permutation(len(tr_idx)), device=DEV)
        for st in range(0, len(tr_idx), bs):
            idx = tr_t[perm[st:st + bs]]
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.binary_cross_entropy_with_logits(net(None, Ct[idx]), Yt[idx])
            loss.backward(); opt.step()
        sched.step()
    net.eval()
    with torch.no_grad():
        pr = torch.tensor(pred_idx, device=DEV); outs = []
        for st in range(0, len(pred_idx), 64):
            outs.append(net(None, Ct[pr[st:st + 64]]).cpu().numpy())
    return np.concatenate(outs, 0).astype(np.float32)
