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


def std(x,a):return StandardScaler().fit(x[a]).transform(x).clip(-5,5)

def cli(a):return std(np.c_[np.where(np.isnan(X),np.nanmedian(X[a],0),X),np.isnan(X)],a)

def sub(a,n):
 for t,v in GroupKFold(n).split(a,groups=G[a]):yield a[t],a[v]

def lr(x,a,b,y):return LogisticRegression(C=1,max_iter=2000).fit(x[a],y[a]).decision_function(x[b])

def reg(a,b,arm,seed):
 x=[None,A,np.c_[A,A],np.c_[A,W],np.c_[A,H]][arm]
 c=cli(a)
 if arm:
  r=np.zeros((len(M),5,2))
  for j,(u,v) in enumerate([*sub(a,3),(a,b)]):
   q=std(x,u)
   r[v,:,0]=Ridge(alpha=x.shape[1]).fit(q[u],Z[u]).predict(q[v])
   for e in range(5):r[v,e,1]=ExtraTreesRegressor(n_estimators=128,min_samples_leaf=5,max_features=32,random_state=seed+j,n_jobs=1).fit(q[u],Z[u,e]).predict(q[v])
 out=[]
 for e in range(5):
  t=std(np.c_[c,r[:,e]],a) if arm else c
  out.append(lr(t,a,b,Z[:,e]) if e<4 else Ridge(alpha=1).fit(t[a],Z[a,e]).predict(t[b]))
 return np.array(out).T
