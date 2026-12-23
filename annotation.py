import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import time

BS = 4

LR = 1e-3

WD = 1e-4

EPOCHS = 60

class MilNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv3d(1, 8, 3, padding=1), nn.GroupNorm(4, 8), nn.ReLU(), nn.MaxPool3d((1, 2, 2)),
            nn.Conv3d(8, 16, 3, padding=1), nn.GroupNorm(4, 16), nn.ReLU(), nn.MaxPool3d((1, 2, 2)),
            nn.Conv3d(16, 32, 3, padding=1), nn.GroupNorm(8, 32), nn.ReLU(),
            nn.AdaptiveAvgPool3d(1), nn.Flatten(), nn.Linear(32, 64), nn.ReLU())
        self.head = nn.Linear(64, 1)
        self.att = nn.Sequential(nn.Linear(64, 32), nn.Tanh(), nn.Linear(32, 1))
        self.cls = nn.Linear(64, 1)

    def forward(self, x):
        B = x.shape[0]
        e = self.enc(x.reshape(B * 2048, 1, *x.shape[2:]))
        e = e.view(B, 2048, -1)
        s = self.head(e).squeeze(-1)
        a = torch.softmax(self.att(e).squeeze(-1), 1)
        z = (a.unsqueeze(-1) * e).sum(1)
        pl = self.cls(z).squeeze(-1)
        return pl, s, a

def subset_for_level(perm, Pk, frac):
    """perm: global permutation of positive patient indices; Pk: sorted array of positives in fold train."""
    if frac <= 0:
        return np.array([], int)
    if frac >= 1:
        return np.asarray(Pk)
    ordered = [p for p in perm if p in set(Pk.tolist())]
    n = int(round(frac * len(Pk)))
    return np.sort(np.array(ordered[:n], int))

def train_cell(A, tr, y, hit, hasloc, dev, seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    model = MilNet().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    yt = torch.tensor(y, dtype=torch.float32)
    pos_weight = torch.tensor((1 - y[tr]).sum() / max(y[tr].sum(), 1), dtype=torch.float32, device=dev)
    hl = torch.tensor(hasloc.astype(np.float32))
    loss_curve = np.zeros(EPOCHS, np.float32)
    for ep in range(EPOCHS):
        model.train()
        perm = rng.permutation(tr)
        tot = 0.0
        nstep = 0
        for s in range(0, len(perm), BS):
            b = perm[s:s + BS]
            if len(b) == 0:
                continue
            xb = torch.from_numpy(np.asarray(A[b]).astype(np.float32)).to(dev, non_blocking=True)
            yb = yt[b].to(dev)
            pl, sl, _ = model(xb)
            loss = F.binary_cross_entropy_with_logits(pl, yb, pos_weight=pos_weight)
            hb = torch.from_numpy(hit[b].astype(np.float32)).to(dev)
            mb = hl[b].to(dev)
            if float(mb.sum()) > 0:
                npos = hb.sum(1, keepdim=True)
                w = torch.where(hb > 0, (64.0 / npos.clamp(min=1)), torch.ones_like(hb))
                le = F.binary_cross_entropy_with_logits(sl, hb, reduction='none')
                sw = w.sum(1)
                per = (le * w).sum(1) / sw
                loss = loss + (per * sw * mb).sum() / (sw * mb).sum().clamp(min=1e-8)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss)
            nstep += 1
        sched.step()
        loss_curve[ep] = tot / nstep
    return model, loss_curve
