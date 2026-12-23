import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

class Local(nn.Module):
 def __init__(self):
  super().__init__()
  self.net=nn.Sequential(nn.Conv2d(5,16,3,padding=1),nn.GroupNorm(4,16),nn.SiLU(),
     nn.Conv2d(16,24,3,stride=2,padding=1),nn.GroupNorm(4,24),nn.SiLU(),
     nn.Conv2d(24,32,3,stride=2,padding=1),nn.GroupNorm(8,32),nn.SiLU(),
     nn.Conv2d(32,32,3,padding=1),nn.GroupNorm(8,32),nn.SiLU(),
     nn.Flatten(),nn.Linear(512,48),nn.SiLU(),nn.Linear(48,1))
 def forward(self,x):return self.net(x).flatten()

def grid(x):
 xy=torch.linspace(-1,1,15,device=x.device)
 return torch.stack(torch.meshgrid(xy,xy,indexing='xy'),-1)

def views(x,sp,physical,plane=None):
 center=x[:,1:2]
 g=grid(x)[None]
 if physical and plane is not None:
  wide=plane[:,None]
  narrow=F.grid_sample(wide,(g*.5).expand(len(x),-1,-1,-1),align_corners=True)
 else:
  r=5/7/sp[:,None,None,:] if physical else 5/7
  gr=(g*r).expand(len(x),-1,-1,-1)
  wide=F.grid_sample(center,gr,align_corners=True)
  narrow=F.grid_sample(wide,(g*.5).expand(len(x),-1,-1,-1),align_corners=True)
 return torch.cat([x,narrow,wide],1)

def aug(x):
 def u(n=1):return torch.rand((len(x),n,1,1),device=x.device)
 g=grid(x)
 xy=(g[None]*(.80+.42*u())*torch.where(u(2)<.5,-1.,1.).permute(0,2,3,1))
 x=F.grid_sample(x,xy,align_corners=True,padding_mode='reflection')
 w=u()*.8*(u()<.6)
 x=x.lerp(F.avg_pool2d(F.pad(x,(1,1,1,1),mode='reflect'),3,1),w)
 w=u()*.45
 x=torch.cat([x[:,:1].lerp(x[:,1:2],w),x[:,1:2].lerp((x[:,:1]+x[:,2:3])*.5,w*.5),x[:,2:3].lerp(x[:,1:2],w),x[:,3:]],1)
 return ((.65+.8*u())*x+(u()-.5)*2.4+(u()-.5)*.5*g[:,:,0]+(u()-.5)*.5*g[:,:,1]+torch.randn_like(x)*u()*.14).clamp(-5,5)

def objective(logits,valid,hard):
 n=F.softplus(logits[:,:128])
 neg=n.sum(1)
 if hard:neg=.5*neg+4*n.topk(16,1).values.sum(1)
 pos=(F.softplus(-logits[:,128:])*valid).sum(1)/valid.sum(1).clamp(min=1)
 return (neg+64*pos).sum()/(128*len(n)+64*(valid.any(1)).sum())

def test():
 torch.manual_seed(42)
 x=torch.randn(144,3,15,15);sp=torch.ones(144,2)
 a=views(x,sp,True);b=views(x,sp,False)
 assert torch.allclose(a,b,atol=1e-5) and torch.equal(x,b[:,:3])
 assert torch.allclose(a[:,3:,7,7],x[:,1:2,7,7].expand(-1,2),atol=1e-5)
 assert not torch.allclose(a,views(x,sp*.8,True))
 m=Local();v=torch.ones(1,16,dtype=torch.bool);z=m(aug(a)).view(1,-1)
 loss=objective(z,v,True);loss.backward()
 assert all(torch.isfinite(p.grad).all() for p in m.parameters())
 assert objective(z,v,True)>=objective(z,v,False)
 assert torch.isfinite(objective(z,~v,True))
 print('selftest PASS',sum(p.numel() for p in m.parameters()))
