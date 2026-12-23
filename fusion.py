import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import ExtraTreesRegressor, ExtraTreesClassifier
from sklearn.model_selection import GroupKFold
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from scoring import ecdf

def configure(clinical,t1,t2,sites,targets,uptake):
    # This adapter binds one dataset per process. Never mix datasets.
    global X,A,H,G,Y,Z,M,W
    X,A,H,G,Y = clinical,t1,t2,sites,targets
    M = np.arange(len(X))
    if A.shape!=H.shape or A.shape!=(len(M),1320) or Y.shape!=(len(M),4) or X.shape!=(len(M),6):
        raise ValueError("Expected six clinical variables, 110 x 12 features, four binary outcomes.")
    Z=np.c_[Y,uptake]
    W=np.abs(A.reshape(-1,110,12)-A.reshape(-1,110,12).mean(1,keepdims=True)).reshape(A.shape)


def sub(a,n):
 for t,v in GroupKFold(n).split(a,groups=G[a]):yield a[t],a[v]

def lr(x,a,b,y):return LogisticRegression(C=1,max_iter=2000).fit(x[a],y[a]).decision_function(x[b])

def std(x,a,imaging=False):
 mu=x[a].mean(0)
 sd=np.maximum(x[a].std(0),1e-5)
 z=np.clip((x-mu)/sd,-4,4)
 return z*(.5/np.sqrt((z[a]**2).sum()/len(a)) if imaging else 1.)

def cli(a):return std(np.c_[np.where(np.isnan(X),np.nanmedian(X[a],0),X),np.isnan(X)],a)

def comps(a,b):
 c=cli(a);m1=std(A,a).reshape(-1,110,12);s=m1.mean(1)
 base=np.zeros(len(M))
 for u,v in [*sub(a,4),(a,b)]:
  q=np.c_[cli(u),std(A,u,True)]
  base[v]=Ridge(alpha=1,solver='cholesky').fit(q[u],Z[u,4]).predict(q[v])
 def svr(x,C):return base[b]+SVR(C=C,epsilon=.001).fit(x[a],Z[a,4]-base[a]).predict(x[b])
 def et(x,leaf=10,mf=.3):
  return np.mean([ExtraTreesClassifier(n_estimators=250,min_samples_leaf=leaf,max_features=mf,random_state=sd,n_jobs=1).fit(x[a],Y[a,0]).predict_proba(x[b])[:,1] for sd in [10,20,30]],0)
 def join(u,v):return np.c_[c,u,v,v-u]
 def zn(x):return (x-x.mean(1,keepdims=True))/(x.std(1,keepdims=True)+1e-8)
 def rn(x):return (x.argsort(1).argsort(1)-5.5)/5.5
 def calc(m,k):
  v=m.mean(1);h=m-m1
  w=np.sort(zn(h),1)
  r=np.hstack([c,s,h.mean(1),h.std(1),w[:,0],w[:,-1],w[:,-5:].mean(1),w[:,:5].mean(1),*np.percentile(zn(h),[10,25,50,75,90],axis=1)])
  if k==1:r=np.c_[c,s,np.tile(s,(1,11))]
  x=join(s,v);short=np.c_[c,s,v[:,[0,3,5,6]]]
  if k==0:x=short=np.c_[c,s];r=np.c_[c,s,np.zeros((len(M),132))]
  p=.08*(et(x)+et(short))+.12*(et(x if k==0 else join(zn(s),zn(v)))+et(x if k==0 else join(rn(s),rn(v))))+.3*(et(x,20,.2)+et(x,10,.15))
  return np.c_[p,svr(x,.2),svr(r,.3),svr(r,.4)]
 ar=np.stack([calc(m,k) for k,m in enumerate([m1,m1,std(abs(m1-s[:,None]).reshape(A.shape),a).reshape(m1.shape),std(H,a).reshape(m1.shape)])],1)
 raw=(ar[:,:,1]+ar[:,:,3])/2
 return np.concatenate([ar[:,:,:3],(.5*raw+.5*raw[:,1:2])[:,:,None],raw[:,:,None]],2)

def fuse(r,p):
 return sum(w*ecdf(sign*r[:,:,j][:,k],sign*p[:,:,j][:,k])[:,None]*np.eye(4)[k] for j,(sign,w) in enumerate(zip([1,-1,-1,-1],[.44,.12,.24,.2])) for k in range(4))
