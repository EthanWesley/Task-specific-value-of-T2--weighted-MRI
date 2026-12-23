import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import annotation as a
dev="cpu"

class Sparse(nn.Module):
 def __init__(self):
    super().__init__(); self.enc=a.MilNet().enc
    self.head=nn.Linear(64,1);self.gate=nn.Linear(64,32);self.val=nn.Linear(64,32);self.att=nn.Linear(32,1,bias=False)
 def forward(self,x):
    b=x.shape[0];e=self.enc(x.flatten(0,1).unsqueeze(1)).view(b,2048,64)
    s=self.head(e).squeeze(-1);top,i=s.topk(8,dim=1)
    v=e.gather(1,i.unsqueeze(-1).expand(-1,-1,64))
    w=self.att(torch.sigmoid(self.gate(v))*torch.tanh(self.val(v))).squeeze(-1).softmax(1)
    return (w*top).sum(1),s,w
