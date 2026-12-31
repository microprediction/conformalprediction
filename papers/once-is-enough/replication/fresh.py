"""Check the fresh-batch bound by integration and conditional Monte Carlo."""
import numpy as np
from scipy.special import comb
from scipy.integrate import quad


def neighbors(t,N):
    # h(t) jumps at t. Its mass falls into gap K, where K is Binomial(N,t).
    total=0.
    for k in range(N+1):
        prob=comb(N,k)*t**k*(1-t)**(N-k)
        total+=prob*((t/(k+1) if k>=2 else 0.)+
                     ((1-t)/(N-k+1) if k<=N-2 else 0.))
    return total


def check():
    rng=np.random.default_rng(812)
    for N in (2,4,16,24):
        upper=2/(N+1)
        values=[neighbors(t,N) for t in np.linspace(0,1,151)]
        assert max(values)<=upper+1e-13
        x=quad(lambda t:neighbors(t,N),0.,1.)[0]
        assert abs(x-2*(N-1)/((N+1)*(N+2)))<1e-13
    print("Conditional integration bound and identity-map equality checked.")
    N=16
    u=np.sort(rng.random((50000,N)),axis=1)
    g=np.diff(u,axis=1)
    for label,q in [('identity',u),('u^5',u**5),('nearly flat',.4999+.0002*u),
                    ('steep',np.where(u>.5,.9,.0)+.1*u)]:
        h=np.diff(q,prepend=0.,append=1.,axis=1)
        s=.5/N**2*(g*(h[:,:-2]+h[:,2:])).sum(axis=1)
        print('N=16',label,'mean cost',s.mean(),'MC SE',s.std()/len(s)**.5)
        assert s.mean() <= 1/(N*N*(N+1))+5*s.std()/len(s)**.5


if __name__=='__main__':
    check()
