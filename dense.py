import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

VARIANT = 'abmil'   # 'abmil' = Ilse attention-MIL (z=sum a_i e_i -> cls); 'logitatt' = sum a_i s_i

class MilNet(nn.Module):
    """Small 3-D CNN encoder (size-agnostic: MaxPool + global avg pool), identical across scales."""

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
        """x: (B, 2048, D, H, W) float tensor -> patient logit (B,), candidate logit (B,2048), attention (B,2048)"""
        B = x.shape[0]
        e = self.enc(x.reshape(B * 2048, 1, *x.shape[2:]))
        e = e.view(B, 2048, -1)
        s = self.head(e).squeeze(-1)
        a = torch.softmax(self.att(e).squeeze(-1), 1)
        if VARIANT == 'abmil':
            z = (a.unsqueeze(-1) * e).sum(1)
            pl = self.cls(z).squeeze(-1)
        elif VARIANT == 'topk':
            pl = torch.topk(s, 8, dim=1).values.mean(1)
        else:
            pl = (a * s).sum(1)
        return pl, s, a
