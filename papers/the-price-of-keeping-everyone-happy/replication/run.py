"""The Price of Keeping Everyone Happy. Rebuild tables and verify analytical results."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import csv
import numpy as np
from scipy.special import ndtr, roots_legendre
from scipy.optimize import linear_sum_assignment, brentq
from scipy.stats import binom
from scipy.special import betainc

def save(name,header,rows):
    with (Path('results')/(name+'.csv')).open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(header.split())
        w.writerows(rows)

def grid(n,lo=0,hi=1):
    x,w=roots_legendre(n)
    return lo+(x+1)*(hi-lo)/2,w*(hi-lo)/2
def exact(n,Q):
    return ((n-1)*Q+1/3)/(n+1)**2

def risk90(n,t):
    r=(n+1)*t%1
    return (t*(1-t)+r*(1-r)/(n+1))/(n+2)
def prior(n,d=.12,M=200):
    # Fourier quadrature for the posterior variance. Also checked by Monte Carlo.
    u,w=grid(M)
    t,p=grid(M,0,32)
    z=d*np.cos(2*np.pi*u)
    a=np.cos(np.outer(t,np.arctanh(z)))@(w*np.sqrt(1-z*z))
    return d*d/(8*np.pi**2)*(p@(a**n/np.cosh(np.pi*t/2)))
def finite(n,eps):
    # Conditional on rank cell i, the test percentile is Beta(i,N+1-i).
    # Integrating the randomizer gives the difference of two truncated
    # cubics, reflected to account for both tails.
    N=n+1
    i=np.arange(1,N+1)
    def P(t):
        z=np.maximum(t,0.)
        total=0.
        moment=1.
        for d,coef in enumerate([1.,-3.,3.,-1.]):
            total+=coef*z**(3-d)*moment*betainc(i+d,N+1-i,z)
            moment=moment*(i+d)/(N+1+d)
        return total
    return 2/3*np.sum(P(i/N-eps)-P((i-1)/N-eps))

def by_quadrature(n,eps):
    # Independent check by conditioning on x and integrating the binomial.
    N=n+1
    a,w=grid((n+5)//2)
    knots=np.arange(N+1)/N
    cuts=np.unique(np.clip(np.r_[0.,knots-eps,knots+eps,1.],0,1))
    x=(cuts[:-1,None]+np.diff(cuts)[:,None]*a).reshape(-1,1)
    b=(np.diff(cuts)[:,None]*w).ravel()
    r=np.arange(N)
    lo=r/N-x
    hi=(r+1)/N-x
    pos=lambda y:np.maximum(y-eps,0.)**3
    v=N/3*(pos(hi)-pos(lo)+pos(-lo)-pos(-hi))
    return b@np.sum(v*binom.pmf(r,n,x),axis=1)
def bounds(c,M=128):
    if c==0:return 1.,1.
    t,w=grid(M)
    sd=np.sqrt(t*(1-t))
    z=c/sd
    upper=2*((sd**2+c**2)*ndtr(-z)-c*sd*np.exp(-z**2/2)/np.sqrt(2*np.pi))
    # Maximize (a*sd-c)^2/sinh(a^2), where a>z, by a scalar root.
    a=np.array([brentq(lambda y:y*(y-r)-np.tanh(y*y),r,r+1.1) for r in z])
    lower=2*(a*sd-c)**2*np.exp(-a*a)/(-np.expm1(-2*a*a))
    assert np.all(lower<=upper+1e-12)
    return 6*w@lower,6*w@upper

def checks():
    rng=np.random.default_rng(14543)
    # Direct assignment checks with 7 different grids and both validity classes.
    for N in [2,3,5,8,11,20,41]:
        for is_sym in [False,True]:
            for d in [-.12,0,.12]:
                for _ in range(10):
                    x=rng.uniform(size=N)
                    if is_sym:x=np.r_[x/2,1-x/2]
                    x.sort()
                    f=1+d*np.cos(2*np.pi*x)
                    F=x+d*np.sin(2*np.pi*x)/(2*np.pi)
                    a=(np.arange(len(x)*4)+.5)/(len(x)*4)
                    loss=(a[None,:]-F[:,None])**2/f[:,None]
                    C=np.repeat(loss,4,axis=0)
                    i,j=linear_sum_assignment(C)
                    np.testing.assert_allclose(C[i,j].sum(),C.trace(),rtol=1e-12,atol=1e-12)
    # Full enumeration over the N possible held-out magnitudes and signs.
    for N in range(2,40):
        low=[];high=[]
        for k in range(N):
            low.append(N-1-k)
            high.append(N+k)
        assert sorted(low+high)==list(range(2*N))
    # Direct simulation of a prior, the two exact procedures, and clipping.
    d=.12
    n=39;N=n+1
    draws=[]
    for _ in range(80):
        theta=d*rng.choice([-1,1],size=(4000,1))
        u=rng.random((len(theta),N));x=u.copy()
        for i in range(7):
            x-=(x+theta*np.sin(2*np.pi*x)/(2*np.pi)-u)/(1+theta*np.cos(2*np.pi*x))
        assert np.allclose(x+theta*np.sin(2*np.pi*x)/(2*np.pi),u,atol=1e-13,rtol=0)
        data=x[:,:-1]
        t=rng.random((len(theta),1))
        test=rng.random((len(theta),1))
        truth=test+theta*np.sin(2*np.pi*test)/(2*np.pi)
        R=(((data<test).sum(1,keepdims=True))+t)/N
        H=((abs(2*data-1)<abs(2*test-1)).sum(1,keepdims=True)+t)/N
        S=.5+.5*np.sign(test-.5)*H
        post=np.tanh(np.arctanh(d*np.cos(2*np.pi*data)).sum(1))
        A=d*d/(8*np.pi**2)*(1-post**2)
        U=(((u[:,:-1]<test).sum(1,keepdims=True))+t)/N
        clip=np.maximum(abs(U-test)-.05,0)**2
        draws.append(np.stack([A,((R-truth)**2).ravel(),((S-truth)**2).ravel(),clip.ravel()],1))
    y=np.vstack(draws)
    expected=[prior(n),exact(n,1/6-d*d/(8*np.pi**2)),exact(n,1/6-d*d/(2*np.pi**2))/4,finite(n,.05)]
    z=(y.mean(0)-expected)/(y.std(0,ddof=1)/np.sqrt(len(y)))
    assert np.max(abs(z))<5
    save('simulation','rule computed simulated standard_errors',zip(['Bayes','universal','symmetric','clip'],expected,y.mean(0),z))
    print('assignment and Monte Carlo checks',z)

def tails():
    # For the last row F_s is uniform. The absolute reflection
    # discrepancy is piecewise linear on this symmetric grid.
    x=np.array([0,.06,.14,.50,.86,.94,1])
    y=np.array([0,.07,.13,.50,.85,.95,1])
    np.testing.assert_allclose(x,1-x[::-1],atol=1e-15)
    assert np.all(np.diff(y)>0)
    np.testing.assert_allclose((1+y-y[::-1])/2,x,atol=1e-15)
    np.testing.assert_allclose(np.max(abs(y+y[::-1]-1)),.02)
    out=[]
    for name,k,d in [('ordinary',90,0),('folded_symmetric',80,0),('folded_worst',80,.02)]:
        l,h=(.85,.95) if k==90 else (.70+d,.90-d)
        low=betainc(k,100-k,l)
        high=betainc(100-k,k,1-h)
        # Separately count calibration values falling below each
        # quantile or inside its reflected interval using the actual CDF.
        F=y if name=='folded_worst' else x
        q=np.interp([.85,.95],F,x)
        mass=np.interp(q,x,F)
        if k==80:
            mass-=np.interp(1-q,x,F)
        np.testing.assert_allclose([low,high],
            [binom.sf(k-1,99,mass[0]),binom.cdf(k-1,99,mass[1])],
            rtol=1e-12,atol=1e-15)
        out.append([name,low,high,low+high])
    assert 2*out[2][-1]<out[0][-1]
    save('tails','rule below_85 above_95 either',out)

def independent_check(r):
    # Check the unscaled inequality with decimal arithmetic.  Use the
    # endpoints of the three linear pieces to integrate f and f squared.
    from decimal import Decimal as D,localcontext
    with localcontext() as ctx:
        ctx.prec=60
        t=D('.90')
        lo,hi=D('.99998'),D('1.00018')
        mid=(lo+hi)/2
        K=(hi-lo)/D('.1')
        gap=t-(D('.85')*lo+D('.05')*(lo+mid)/2)
        f2=D('.85')*lo**2+D('.1')*(lo**2+lo*hi+hi**2)/3+D('.05')*hi**2
        assert gap==D('.0000155')
        def posroot(f_at_t,integral_sq,slope,maximum):
            a=slope*maximum**99/2
            b=f_at_t*(integral_sq**99-1).sqrt()
            return 2*gap/(b+(b*b+4*a*gap).sqrt())
        exact=posroot(mid,f2,K,hi)
        assert abs(exact-D(str(r)))<D('1e-14')
        # Worst allowed variance for the centered displacement.
        eta_max=gap/(D('.155')-10*D('1e-8'))
        smooth=posroot(1+D('.8')*eta_max,1+D(22)/75*eta_max**2,
                       20*eta_max,1+D('1.8')*eta_max)
        assert exact>smooth>D('.02734')
        save('smooth_check','case rms_lower mse_ratio_lower',
             [[label,value,value**2*101/D('.09')] for label,value in
              [('linear_pieces',exact),('smooth_lower_bound',smooth)]])
        print('independent and smoothed checks',exact,smooth)

def comparison():
    from scipy.integrate import quad
    def h(x):
        return max(-.2,min(1.8,20*(x-.86)))
    def integrate(g,b):
        return quad(g,0,b,points=[x for x in [.85,.95] if x<b])[0]
    n=99
    H=integrate(h,.90)
    v=integrate(lambda x:h(x)**2,1.)
    np.testing.assert_allclose([integrate(h,1.),v,H],[0,22/75,-.155],atol=1e-14)
    rows=[]
    for d in [.001,.0001,.00001,1.e-7,1.e-10]:
        s=np.sqrt(np.expm1(n*np.log1p(d*d*v)))/d
        b=(1+d*h(.90))*s
        a=10*(1+1.8*d)**n
        r=brentq(lambda r:a*r*r+b*r+H,0,.1,xtol=1.e-15)
        correction=-d*H
        alt=.90+d*H
        q=.90+correction
        assert q+d*integrate(h,q)>=.90-1e-15
        ratio=r*r/risk90(n,.90)
        if d==.0001:
            assert r>.02734 and ratio>.839
            independent_check(r)
            np.testing.assert_allclose(alt,.8999845,atol=1e-14,rtol=0)
        rows.append([d,alt,r,ratio,q,q+d*integrate(h,q)])
    save('two_laws','eta original_alt rms_lower mse_ratio_lower conservative_cutoff conservative_alt_coverage',rows)
    print('two laws',rows[1])

def harmonics():
    from scipy.integrate import quad
    rows=[]
    running=0.
    for j in range(1,62):
        h=lambda x:np.sqrt(2)*np.cos(j*np.pi*x)
        H=lambda t:quad(h,0,t,limit=200,epsabs=1e-12)[0]
        # Compute the squared norm by independent nested quadrature.
        grid_t,w=grid(192)
        c=w@np.array([H(t)**2 for t in grid_t])
        np.testing.assert_allclose(c,1/(j*np.pi)**2,rtol=1e-10)
        running+=c
        rows.append([j,c,6*c,6*running])
    save('frequencies','j cost share cumulative_share',rows)
    print('six directions',rows[5][-1])

def fixed_point(n,d):
    # The likelihood is a function of the binomial count K. Work on the
    # support of K, using its probability under each of the two laws.
    k=np.arange(n+1)
    p=binom.pmf(k,n,.5)
    q=binom.pmf(k,n,(1+d)*.5)
    p/=p.sum()
    q/=q.sum()
    s=np.sqrt(np.expm1(n*np.log1p(d*d)))/d
    z=np.expm1(k*np.log1p(d)+(n-k)*np.log1p(-d))/(d*s)
    w=np.where(abs(z)<=n**.25,z,0)
    w-=p@w
    Y=w/s
    M=p@(w*z)
    np.testing.assert_allclose(q@Y,d*M,atol=1.e-13)
    t=np.linspace(0.,1.,501)
    b=np.zeros_like(t)
    contraction=q@abs(Y)/M
    assert contraction+max(abs(Y))/M<1  # ensures all curves increase
    for _ in range(70):
        Q=t[None,:]-Y[:,None]*b[None,:]
        H=np.minimum(Q,1-Q)
        bn=(q@H)/M
        if max(abs(bn-b))<2.e-14:
            break
        b=bn
    else:
        raise ArithmeticError("No convergence")
    assert np.min(np.diff(Q,axis=1))>0
    assert np.min(Q)>=0 and np.max(Q)<=1
    err0=max(abs(p@Q-t))
    err1=max(abs(q@(Q+d*H)-t))
    assert max(err0,err1)<1.e-12
    risk=np.trapezoid(p@((Q-t)**2),t)
    return [n,d,contraction,err0,err1,n*risk]

def finite_list():
    records=[]
    for n in [99,399,1599]:
        for d in [1/n,1/np.sqrt(n)]:
            rec=fixed_point(n,d)
            target=(1. if d==1/n else 1./np.expm1(1.))/12
            records.append(rec+[target])
    save('construction','n eta contraction uniform_error second_error scaled_risk limit',records)
    print('largest coverage residual',np.max(np.array(records)[:,3:5]))


def main():
    Path('results').mkdir(exist_ok=True)
    comparison()
    harmonics()
    finite_list()
    tails()
    out=[]
    for n in [9,39,99,239,999,4095]:
        N=n+1;d=.12
        B=prior(n)
        assert abs(B-prior(n,M=350))<2e-14
        U=exact(n,1/6-d*d/(8*np.pi**2))
        S=exact(n,1/6-d*d/(2*np.pi**2))/4
        assert abs(U-S-1/(8*N))<1e-14
        out.append([n,B,S,U,S-B,U-B,U-S,risk90(n,.9),risk90(n,.8)/4])
        print('prices',n,np.round(np.array(out[-1][1:])*1e6,5))
    save('prior','n Bayes symmetric universal price_s price_u difference upper90_u upper90_s',out)
    out=[]
    for c in [0,.025,.05,.1,.125,.2,.25,.375,.5,.625,.75,.875,1.,1.25,1.5]:
        l,r=bounds(c)
        assert np.max(np.abs(np.array([l,r])-bounds(c,256)))<1e-6
        out.append([c,l,r])
        print('critical',c,l,r)
    save('limiting','c iid_lower exchangeable',out)
    save("figure","c iid_lower exchangeable",[[c,*bounds(c)] for c in np.linspace(0,1,101)])
    out=[]
    for n in [39,99,239]:
        for e in [0,.0025,.005,.01,.02,.025,.05,.075,.1]:
            v=finite(n,e)
            if e==0:np.testing.assert_allclose(v,1/(6*(n+1)),atol=1e-12,rtol=0)
            if n==39 or (n==99 and e==.01):np.testing.assert_allclose(v,by_quadrature(n,e),rtol=0,atol=1e-12)
            out.append([n,e,v,v*6*(n+1)])
            if n==99:print('finite',out[-1])
    save('finite','n epsilon exchangeable_risk fraction',out)
    checks()
if __name__=='__main__':main()
