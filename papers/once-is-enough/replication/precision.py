"""Follow midpoint values through actual floating-point refits.

Each run has two probes at the trisection points of the first middle
gap and starts with independent uniform batches of 15 scores. All scores in a row use the same
preceding map. The equalities tested are between entire floating-point
numbers, not between ranks. We average the bin probabilities at ties.
"""
import numpy as np


def advance(batch, queries, dtype, c=.25):
    # Batch and queries have shape (runs,n) and (runs,m).
    # Couplings are random rank -> uniform draw from its bin.
    n=batch.shape[1]
    N=n+1
    a=np.sort(batch,axis=1)
    lo=np.zeros_like(queries,dtype=np.int32)
    hi=lo.copy()
    for j in range(n):
        lo+=queries>a[:,j,None]
        hi+=queries>=a[:,j,None]
    # Quantile at 1/2 of a uniform mixture of rows lo..hi. All interior
    # boundaries cancel in the mixture; only its outer edges exchange.
    ix=np.arange(len(a))[:,None]
    padded=np.pad(a,((0,0),(2,2)),constant_values=(0,1))
    left=padded[ix,lo+1]
    right=padded[ix,hi+2]
    down=c*(lo>0)*((left-padded[ix,lo])+(padded[ix,lo+2]-queries))
    up=c*(hi<n)*((queries-padded[ix,hi+1])+(padded[ix,hi+3]-right))
    single=lo==hi
    # For a tied block, the first bin carries 1-down units and the
    # last 1-up, with one unit in every intervening bin. The median
    # lies between the end of the first and the start of the last
    # (on their common boundary for length two).
    frac=(.5-down)/(1-down-up)
    return ((lo+np.where(single,frac,(hi-lo+1)*.5))/N).astype(dtype)


def check():
    from adjacent import kernel,quantile
    rng=np.random.default_rng(194)
    for n in [1,2,3,7,15]:
        x=rng.integers(0,10,(10,n))/10
        y=np.broadcast_to(np.arange(11)/10,(10,11))
        calc=advance(x,y,np.float64)
        ref=np.array([[quantile(kernel(b,u,.25),.5) for u in row] for b,row in zip(x,y)])
        np.testing.assert_allclose(calc,ref,rtol=0,atol=1e-14)
    print('Floating-point midpoint step agrees with explicit tie-block kernel.')


def trial(nruns=3000):
    rng=np.random.default_rng(20261231)
    n=15
    maxdepth=24
    raw=rng.random((nruns,n*maxdepth+2))
    # Two probes in the middle gap of the first sample, at one third and two thirds.
    first=np.sort(raw[:,:n])
    l,r=first[:,7],first[:,8]
    raw[:,-2]=(2*l+r)/3
    raw[:,-1]=(l+2*r)/3
    for dtype in [np.float32,np.float64]:
        for mode in ['reuse','fresh']:
            x=raw.astype(dtype)
            if mode=='reuse':
                x=np.column_stack((x[:,:n],x[:,-2:]))
            out=[]
            for j in range(maxdepth):
                x=advance(x[:,:n],x if mode=='reuse' else x[:,n:],dtype)
                out.append(np.mean(x[:,-1]==x[:,-2]))
            print(dtype.__name__,mode,'fraction of equal pairs by depth')
            print(' '.join(f'{z:.4f}' for z in out))
    return raw


def exact_iteration():
    from fractions import Fraction as F
    from adjacent import kernel, quantile
    from random import Random
    rng = Random(82515)
    def midpoint(b,u):
        return quantile(kernel(b,u),F(1,2))
    for N in (3,4,7,16):
        b = sorted(F(i,500) for i in rng.sample(range(1,500),N-1))
        updated = [midpoint(b,u) for u in b]
        assert updated == [F(i,N) for i in range(1,N)]
        for i in range(2,N):
            r = F(2*i-1,2*N)
            first = midpoint(b,(b[i-2]+2*b[i-1])/3)
            y = first
            for k in range(1,26):
                y=midpoint(updated,y)
                assert (y-r) == (first-r)*F(1,4*N-3)**k
    print("Exact contraction and fixed calibration knots checked through layer 26.")


if __name__=='__main__':
    exact_iteration()
    check()
    trial()
