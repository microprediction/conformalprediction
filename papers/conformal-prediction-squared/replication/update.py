"""Exact integration on the common refinement of the updates in original PIT space."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

def windows(u,n,parts=2,slot=None,begin=None):
    # n+1 divisible by parts. Empirical quantiles are integer order statistics.
    assert (n+1)%parts==0
    k=np.arange(1,parts)*((n+1)//parts)-1
    slot=np.zeros(len(u),int) if slot is None else slot
    cuts=np.full((len(u),len(k)),np.nan)
    for v in np.unique(slot):
        where=np.flatnonzero(slot==v)
        if len(where)>n:
            x=sliding_window_view(u[where[:-1]],n)
            cuts[where[n:]]=np.partition(x,k,axis=1)[:,k]
    ok=np.isfinite(cuts[:,0])
    if begin is not None:ok[:begin]=False
    return np.flatnonzero(ok),cuts[ok]

# Columns are density or reported-bin log ratio, middle-third probability,
# probability of the next observation lying below the fitted median (indicator),
# and conditional KL under a uniform base.
def run(u,cuts,lo=None,hi=None,mode='carry',mix=.05):
    n,d=cuts.shape
    assert len(u)==n and d%2==1
    bins=lo is not None
    assert np.all(cuts[:,0]>0) and np.all(cuts[:,-1]<1)
    assert d==1 or np.all(np.diff(cuts,axis=1)>0)
    # Including evaluation boundaries only subdivides flat cells. Current outcomes
    # never enter the choice of a cut, a mass or a density multiplier.
    a=1/3;b=2/3;h=d+1
    grid=np.unique(np.r_[0.,a,b,1.,cuts.ravel(),lo if bins else [],hi if bins else []])
    dx=np.diff(grid)
    ind=np.searchsorted(grid,cuts)
    ia,ib=np.searchsorted(grid,[a,b])
    if bins:
        il,ir=np.searchsorted(grid,lo),np.searchsorted(grid,hi)
    else:
        loc=np.searchsorted(grid,u,side='right')-1
        assert ((0<=loc)&(loc<len(dx))).all()
    result=np.empty((n,4))
    result[:,2]=u<=cuts[:,d//2]
    if mode=='reset':
        # One new fit to the uniform distribution. Linear CDF between cuts.
        br=np.column_stack((np.zeros(n),cuts,np.ones(n)))
        dif=np.diff(br,axis=1)
        result[:,3]=(dif*np.log(dif*h)).sum(1)
        def cdf(q):
            q=np.broadcast_to(q,(n,))
            j=(cuts<q[:,None]).sum(axis=1); rows=np.arange(n)
            return (j+(q-br[rows,j])/dif[rows,j])/h
        result[:,1]=cdf(b)-cdf(a)
        if bins:
            # Intersect [lo,hi] with each cell to avoid CDF cancellation.
            v=np.maximum(0.,np.minimum(hi[:,None],br[:,1:])-np.maximum(lo[:,None],br[:,:-1]))
            result[:,0]=np.log(np.maximum(1e-15,(v/(dif*h)).sum(1)))-np.log(np.maximum(hi-lo,1e-15))
        else:
            j=(cuts<=u[:,None]).sum(axis=1)
            result[:,0]=-np.log(h*dif[np.arange(n),j])
        return result
    m=dx.copy()
    loss=0.
    base=mix*dx
    for t in range(n):
        if mode=='anchor':
            m*=1-mix
            m+=base
        if h==2:
            j=ind[t,0]
            left=m[:j].sum();right=m[j:].sum()
            m[:j]*=.5/left
            m[j:]*=.5/right
            if mode=='carry':
                z=cuts[t,0]
                loss+=z*np.log(2*left)+(1-z)*np.log(2*right)
        else:
            starts=[0,*ind[t]]
            mult=(1/h)/np.add.reduceat(m,starts)
            for j,k,f in zip(starts,[*ind[t],len(m)],mult):
                m[j:k]*=f
            if mode=='carry':
                loss-=np.diff(np.r_[0.,cuts[t],1.])@np.log(mult)
        if bins:
            score=np.log(max(m[il[t]:ir[t]].sum(),1e-15))-np.log(max(hi[t]-lo[t],1e-15))
        else:
            score=np.log(m[loc[t]]/dx[loc[t]])
        result[t,0]=score
        result[t,1]=m[ia:ib].sum()
        result[t,3]=loss if mode=='carry' else np.nan
    assert abs(m.sum()-1)<1e-10 and np.all(m>0)
    if mode=='carry':assert abs((dx*np.log(dx/m)).sum()-loss)<1e-8
    assert np.isfinite(result[:,:3]).all()
    return result
