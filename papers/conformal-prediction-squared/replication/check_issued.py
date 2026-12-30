"""Direct chronologically ordered calculation with fixed archive and midpoints."""
import numpy as np
from issued import evaluate

def check(z,n,d):
    rows=[[] for _ in range(d+1)]
    fast=evaluate(z,n,d,len(z)-n*d,True)
    for t,u in enumerate(z):
        cur=z[max(t-n,0):t]
        knots=np.unique(np.r_[0,1,u,cur])
        mid=(knots[1:]+knots[:-1])/2
        q=np.r_[mid,u]
        rows[0].append(u)
        for layer in range(1,min(t//n,d)+1):
            ref=np.array(rows[layer-1][-n-1:-1])
            assert len(ref)==n
            a=np.array([(ref<v).sum() for v in q])/(n+1)
            b=np.array([1+(ref<=v).sum() for v in q])/(n+1)
            q=(a+b)/2
            rows[layer].append(q[-1])
            if t>=d*n:
                loss=np.diff(knots)@((q[:-1]-(mid>=u))**2+((b[:-1]-a[:-1])**2)/12)
                cov=max(0,min(.95,b[-1])-max(.05,a[-1]))/(b[-1]-a[-1])
                cells=len(np.unique(q[:-1]))
                assert np.allclose(fast[layer-1,t-d*n],[loss,cov,cells,cells==1],atol=1e-11,rtol=0)
if __name__=='__main__':
    rng=np.random.default_rng(3831)
    for z in [rng.random(460),np.round(rng.random(460),1),np.load('data/m4.npz')['u'][0],np.load('data/victoria.npz')['u'][:460]]:check(z,15,16)
    print('Direct chronological recursion matches all levels, including repeated observations')
