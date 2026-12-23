"""Synthetic smoke tests. No study files, GPU or downloads required."""
import numpy as np, torch, pandas as pd
import voxel as v, plane, dense, sparse, annotation, local_features as lf, scoring as s, stack
from threadpoolctl import threadpool_limits
torch.manual_seed(33)
torch.set_num_threads(2)
rng=np.random.default_rng(52)
def count(m):return sum(x.numel() for x in m.parameters())
for n,total in [(3,216851),(2,216786)]:
 model=v.S0VoxelCNN(cdim=12,n_out=n)
 print('voxel',n,count(model));assert count(model)==total
 z=model(torch.randn(1,3,64,64,64),torch.zeros(1,12))
 assert z.shape==(1,n);z.sum().backward()
for net,total in [(dense.MilNet(),22019),(sparse.Sparse(),24033),(annotation.MilNet(),22019)]:
 print(type(net),count(net));assert count(net)==total
 p,q,w=net(torch.randn(1,2048,5,5,5))
 assert q.shape==(1,2048) and torch.allclose(w.sum(1),torch.ones(1))
 p.sum().backward()
 if isinstance(net,dense.MilNet):assert net.head.weight.grad is None and net.cls.weight.grad is not None
 if isinstance(net,sparse.Sparse):assert net.head.weight.grad is not None
plane.test()
x=np.array([[1,np.nan],[2,3],[5,8]],float)
c=v.prep_clin(x,[0,1],'csf');x[2]=200
assert np.array_equal(c[:2],v.prep_clin(x,[0,1],'csf')[:2])
a=np.array([[0.,2],[2.,4],[999.,999]])
sc=v.fold_scalers(dict(sus_mean=a,sus_ms=a*a,disp_mean=a[:,0],disp_ms=a[:,0]**2),np.arange(3),[0,1])
assert sc=={'sus_T1':(1,1),'sus_T2':(3,1),'disp_T1':(1,1)}
t={k:torch.full((1,2,2,2),float(j)) for j,k in enumerate(['T1','T2','S1','S2','D1'],1)}
for arm,val in [('C4',[1,0,0]),('C5',[1,1,2]),('C6',[1,4,2]),('M1',[1,2,1]),('C2',[0,2,1])]:
 assert v.arm_batch(t,[0],arm,sc)[0,:,0,0,0].tolist()==val
x=rng.normal(size=(24,5,5,5)).astype('f')
f=lf.feat3d(x,[3]*3)
assert f.shape==(24,24);print('constant columns at 3 mm',sum(f.std(0)==0))
assert lf.features(rng.normal(size=(8,3,15,15))).shape==(8,45)
assert np.allclose(s.ecdf(np.array([1,2,2,3]),np.array([0,2,4])),[0,.5,1])
assert np.allclose(s.weighted_auc(np.array([True,False]),np.array([1,1]),np.ones((1,2))),.5)
assert np.allclose(s.interp(np.array([[0,4,8]]),8),[[2,4,6]])
m=pd.DataFrame({'marks':[1,0],'M':[1,0]})
scores=np.zeros((2,2048));scores[0,:2]=2;scores[1,0]=2
dist=np.full((1,2048),3.);dist[0,:2]=2
tp=s.assign_one_to_one(scores,scores>0,m,{'0':dist})
assert tp.sum()==1
tab=s.froc_table(scores,scores>0,m,tp)
assert tab.query("scope=='all' and target_fp==1").tp.iloc[0]==1
assert not len(tab.query("scope=='all' and target_fp==0.5"))
with threadpool_limits(1):
 g=np.repeat([-1,0,1,2],6);sites=np.arange(24)//2
 a=rng.normal(size=(24,6));r=rng.normal(size=(24,36));l=rng.normal(size=(24,80,3))
 h=np.zeros((24,80),bool);h[::2,1]=True;y=h.any(1).astype(int)
 q=stack.fold(a,r,l,h,y,sites,g,0)
 y[:6]=1-y[:6];h[:6]=False
 b=stack.fold(a,r,l,h,y,sites,g,0)
 assert all(np.allclose(i,j) for i,j in zip(q,b))
 try:stack.fold(a,r,l,h,y,np.zeros(24),g,0)
 except ValueError:pass
 else:raise AssertionError
print('PASS synthetic CPU checks only')
import regional, fusion
x=rng.normal(size=(24,6));a=rng.normal(size=(24,1320));h=rng.normal(size=a.shape)
y=np.tile(np.arange(24)[:,None]%2,(1,4));u=rng.uniform(1,1.5,24)
tr=np.arange(18);te=np.arange(18,24)
with threadpool_limits(1):
 for module in (regional,fusion):module.configure(x,a,h,sites,y,u)
 assert np.isfinite(regional.reg(tr,te,4,791)).all()
 scores=fusion.comps(tr,te)
 assert scores.shape==(6,4,5) and np.isfinite(scores).all()
 assert np.allclose(scores[:,:,3],.5*scores[:,:,4]+.5*scores[:,1:2,4])
 assert np.isfinite(fusion.fuse(scores[:3],scores[3:])).all()
print("PASS separate regional and fusion synthetic fits")
from statistics_site import contrast, transitions
from scale import fixed
from primary import splits
mock=np.zeros((24,80),bool)
mock[::2,0]=True
scores=fixed(rng.normal(size=(24,80,24)),mock,sites)
assert scores.shape==mock.shape
truth=mock.any(1).astype(int)
assert np.allclose(contrast(truth,sites,truth,1-truth,draws=150),[1,1,1])
assert transitions(mock.astype(int),~mock,mock,truth).tolist()==[0,12,0,0]
assert np.all((splits(sites)==-1).sum(1)==1)
print("PASS held-out site folds, fixed-position tree and bootstrap")
