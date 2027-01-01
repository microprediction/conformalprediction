"""A finite-precision randomized rank forecast. All handoffs use analytic means.

Rows are independent forecast problems. Matrices have a common number of
columns within a call. Indices refer to the same fixed underlying forecast.
"""
from itertools import combinations_with_replacement
import numpy as np


def grid(u, M):
    u = np.asarray(u)
    assert np.isfinite(u).all() and u.min() >= 0 and u.max() <= 1
    return np.minimum((M*u).astype(np.int64), M-1)


def params(batch, x, M, q):
    """Parameters of the continuous rank law. Scores may share any common offset."""
    n = batch.shape[1]
    assert n > 0 and M > 1 and q >= 1
    below = np.zeros_like(x, dtype=np.int64)
    above = below.copy()
    for b in batch.T:
        below += x > b[:, None]
        above += x >= b[:, None]
    # Use integer differences before the division, to remove the common offset.
    d = (n*x-batch.sum(axis=1, keepdims=True))/(n*M)
    assert np.max(np.abs(d)) < 1
    return below/(n+1), (above+1)/(n+1), d, 1/(1+q*(n+1))


def mean_rank(l, r, d, a):
    return (1-a)*(l+r)/2 + a*(.5 + d/4)


def law(z, l, r, d, a):
    """CDF of the issued random rank at z in [0,1]."""
    return (1-a)*np.clip((z-l)/(r-l),0,1) + a*(z-d*np.minimum(z,1-z))


def quantile(tau, l, r, d, a):
    """Invert the full CDF with a common tau for every candidate."""
    left = np.zeros_like(d)
    right = np.ones_like(d)
    for _ in range(55):
        z = (left+right)/2
        move = law(z,l,r,d,a) < tau
        left, right = np.where(move,z,left), np.where(move,right,z)
    return np.where((tau==0)|(tau==1),tau,(left+right)/2)


def read(means, N, M, q):
    """Only see the old mean responses and shared public settings. Anchor on column 0."""
    z = means.astype(np.float64)
    d = 4*M*(1+q*N)
    period = 2*M*q
    k = np.rint(d*(z-z[:,:1])).astype(np.int64)
    return (k+period//2) % period - period//2


def oracle(N,M,q):
    a = 1/(1+q*N)
    hard = 1/(6*N) + (N-1)/(6*N*M*M)
    tilt = 1/8 + 1/(24*M*M)
    return (1-a)*hard + a*tilt


def check():
    count = 0
    for M in (3,4,7):
        for N in range(2,7):
            for q in (1,8):
                bags = np.array(list(combinations_with_replacement(range(M),N)),dtype=np.int64)
                batch = np.vstack([np.delete(bags,j,axis=1) for j in range(N)])
                x = np.broadcast_to(np.arange(M),(len(batch),M))
                p = params(batch,x,M,q)
                m = mean_rank(*p)
                np.testing.assert_array_equal(read(m,N,M,q),x)
                # The breakpoints of every CDF are in this union.
                idx = np.tile(np.arange(len(bags)),N)+np.repeat(np.arange(N)*len(bags),len(bags))
                for z in np.unique(np.r_[np.arange(N+1)/N,.5]):
                    f = law(z,*p)
                    assert np.max(np.diff(f,axis=1)) < 1e-14
                    held = f[idx,bags.T.ravel()].reshape(N,-1).mean(axis=0)
                    np.testing.assert_allclose(held,z,rtol=0,atol=1e-14)
                count += len(bags)
    print('Uniformity at every breakpoint, monotonicity and decoding, bags:',count)
    # Independent oracle risk calculation, enumerating ordered grid samples.
    for M in (2,3,5):
        for N in (2,3,4,5):
            bags = np.indices([M]*N).reshape(N,-1).T
            for q in (1,8,256):
                mean = mean_rank(*params(bags[:,1:],bags[:,:1],M,q))
                # U is uniform within its grid cell.
                risk = 2/3-2*np.mean(mean*(bags[:,:1]+.5)/M)
                assert abs(risk-oracle(N,M,q)) < 1e-14
    print('Oracle risk verified by enumeration.')
    b = np.array([[0,0,2,4,7],[7,7,7,7,7]])
    x = np.tile(np.arange(8),(2,1))
    p = params(b,x,8,4)
    for tau in np.linspace(0,1,65):
        z = quantile(tau,*p)
        assert np.min(np.diff(z,axis=1)) >= -1e-15
        np.testing.assert_allclose(law(z,*p),tau,atol=1e-14,rtol=0)


def handoff(M, q, storage, depth=1000):
    rng = np.random.default_rng(38182)
    # 16 panels of 512 scores, including the endpoints, neighboring cells and ties.
    x = rng.integers(M,size=(16,512))
    x[:,:8] = [0,1,2,2,M-2,M-1,M-1,M//2]
    state = x.copy()
    expected = x-x[:,:1]
    largest = 0.
    for j in range(depth):
        n = [15,15,240,30][j%4]
        if j%4 != 1:
            which = rng.choice(x.shape[1],n,replace=False)
        p = params(state[:,which],state,M,q)
        m = mean_rank(*p)
        stored = m.astype('float32') if storage=='single' else np.round(m,storage)
        largest = max(largest,np.max(abs(stored-m)))
        state = read(stored,n+1,M,q)
        assert np.array_equal(state,expected)
        if j==depth-1:
            direct = params(x[:,which],x,M,q)
            for a,b in zip(p,direct):
                np.testing.assert_array_equal(a,b)
    print('M, q, storage',M,q,storage,':',state.size*depth,'decoded, no errors. Max rounding error',largest)


def stress():
    rng = np.random.default_rng(1209)
    M, q, N = 65536,256,241
    x = rng.integers(M,size=(256,512))
    m = mean_rank(*params(x[:,:N-1],x,M,q))
    for digits in (12,11,10,9,8,6):
        z = read(np.round(m,digits),N,M,q)
        print('N=241, decimal places',digits,'fraction wrong away from anchor',
              np.mean(z[:,1:] != x[:,1:]-x[:,:1]))


if __name__ == '__main__':
    check()
    for M,q,storage in [(65536,256,12),(1024,8,'single')]:
        for N in (16,241):
            print('M q N',M,q,N,'tolerance',1/(16*M*(1+q*N)),
                  'risk',oracle(N,M,q),'extra',oracle(N,M,q)-1/(6*N))
        handoff(M,q,storage)
    stress()
