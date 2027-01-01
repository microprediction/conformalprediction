"""Check shared randomization, all ties and repeated full CPS calls via crepes 0.9.1."""
import numpy as np
import crepes
from crepes import ConformalPredictiveSystem as CPS,WrapRegressor
from sklearn.linear_model import LinearRegression
from system import statistics

def actual(score,s,seed):
    # One shared random number for the whole curve. Reset seed for each
    # scalar query so the package evaluates the same randomized function.
    c=CPS().fit(score.copy())
    t=np.random.RandomState(seed).rand()
    values=np.array([c.predict(np.zeros(1),y=float(z),smoothing=True,seed=seed).item() for z in s])
    a=np.sort(score);l=np.searchsorted(a,s,'left');h=np.searchsorted(a,s,'right')
    ref=(l+t*(h-l+1))/(len(score)+1)
    assert np.max(abs(ref-values))<1e-14
    return values

def check(x,y):
    D,n=x.shape
    anchors=np.unique(np.r_[0,x[0],y,1])
    gap=(anchors[:-1]+anchors[1:])/2
    w=np.diff(anchors)
    grid=np.unique(np.r_[gap,x.ravel(),y])
    g=grid.copy()
    tab=list(statistics(x[None,:,:],np.array([y])))
    for i,row in enumerate(x):
        vals=g[np.searchsorted(grid,row)]
        prev=g.copy()
        g=actual(vals,g,831+i)
        u=np.sort(vals)
        lo=np.searchsorted(u,prev,side='left')/(n+1)
        hi=(1+np.searchsorted(u,prev,side='right'))/(n+1)
        mid=(lo+hi)/2
        target=(gap>=y).astype(float)
        ix=np.searchsorted(grid,gap)
        crps=w@((mid[ix]-target)**2+(hi[ix]-lo[ix])**2/12)
        j=grid.searchsorted(y)
        hit=max(0,min(.95,hi[j])-max(.05,lo[j]))/(hi[j]-lo[j])
        cells=len(np.unique(g[ix]))
        assert np.max(abs(tab[i][0]-[crps,hit,cells]))<1e-12
    return g

def nested():
    rng=np.random.default_rng(309)
    X=rng.normal(size=(5000,3)); y=X[:,0]+rng.normal(size=len(X))
    base=LinearRegression().fit(X[:500],y[:500])
    for cps in [False,True]:
        for refresh in [False,True]:
            model=base
            for j in range(32):
                a=500+128*(j if refresh else 0); b=a+128
                model=WrapRegressor(model).calibrate(X[a:b],y[a:b],cps=cps)
                last=WrapRegressor(base).calibrate(X[a:b],y[a:b],cps=cps)
                def query(w):
                    if cps:return w.predict_cps(X[-100:],return_cpds=True)
                    return w.predict_int(X[-100:],confidence=.9)
                assert np.array_equal(query(model),query(last))
                assert np.array_equal(model.predict(X[-100:]),base.predict(X[-100:]))
    print('Pass-through point predictions and last-batch equivalence verified through 32 levels')
def main():
    print('crepes',crepes.__version__)
    nested()
    rng=np.random.default_rng(82300)
    tests=[]
    for k in range(12):
        z=rng.random((6,7))
        tests.extend([(z,rng.random()),(np.round(z,1),.5),(np.tile(z[0],(6,1)),.31)])
    for name in ['victoria','m4']:
        u=np.load('data/'+name+'.npz')['u'].ravel()
        for k in range(4):
            x=u[k*160:k*160+150].reshape(10,15)
            tests.append((x,u[k*160+150]))
    for x,y in tests:check(x,y)
    print('Exact count / package agreement on',len(tests),'paths and',sum(len(x) for x,y in tests),'layers, including ties')
    x=np.array([.1,.3,.55,.8])
    grid=np.unique(np.r_[x,np.linspace(0.,1.,23)])
    orig=grid.copy()
    for k in range(32):
        grid=actual(grid[np.searchsorted(orig,x)],grid,1030+k)
        assert np.array_equal(grid,actual(x,orig,1030+k))
    print('Same-sample idempotence verified, including queries at calibration points')
if __name__=='__main__':main()
