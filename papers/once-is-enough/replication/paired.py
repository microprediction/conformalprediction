"""Affine neighbor rules and the minimum-risk pairing with a sensitivity constraint."""
from fractions import Fraction as F
from itertools import combinations_with_replacement
from bisect import bisect_left, bisect_right
from random import Random
import numpy as np
from scipy.optimize import linprog
from adjacent import quantile, mean


def paired_rows(s, c=F(1,4)):
    a = sorted(s)
    N = len(a)
    gaps = [b-d for b,d in zip(a+[1],[0]+a)]
    p = [F(0)]*(N+1)
    for j in range(1,N,2):
        p[j] = c*(gaps[j-1]+gaps[j+1])
    if N%2:
        p[N-1] = c*gaps[-1]
    mat = [[F(0)]*N for _ in range(N)]
    for i in range(N):
        mat[i][i] = 1-p[i]-p[i+1]
        if i: mat[i][i-1] = p[i]
        if i<N-1: mat[i][i+1] = p[i+1]
    return mat


def kernel(batch,x):
    a = sorted(list(batch)+[x])
    l,h = bisect_left(a,x),bisect_right(a,x)
    return [sum(col)*F(1,h-l) for col in zip(*paired_rows(a)[l:h])]


def verify():
    count=0
    grid=[F(i,5) for i in range(6)]
    for N in range(2,9):
        for a in combinations_with_replacement(grid, N):
            laws = [kernel(a[:i]+a[i+1:],v) for i,v in enumerate(a)]
            assert all(min(p)>=0 and sum(p)==1 for p in laws)
            assert all(sum(col)==1 for col in zip(*laws))
            count += 1
        for a in combinations_with_replacement(grid[1:-1],N-1):
            laws=[kernel(a,x) for x in grid]
            for l,r in zip(laws[:-1],laws[1:]):
                assert all(sum(l[:k])>=sum(r[:k]) for k in range(1,N))
                assert mean(r)-mean(l)>=F(1,20*N)
            for i,(left,right) in enumerate(zip((F(0),)+a,a+(F(1),))):
                if left == right:
                    continue
                u = (left+right)/2
                L,R = [paired_rows(list(a)+[x])[i] for x in (left,right)]
                assert (mean(R)-mean(L))*4*N == right-left
                if N%2 == 0:
                    def position(row):
                        z = N*quantile(row,F(1,2))-i
                        return 1-F(1,2)/(z if i%2==0 else 1-z)
                    assert abs(position(R)-position(L))*4 == right-left
                    assert abs(position(kernel(a,u))-position(L))*4 == u-left
    print('Paired rule. Exact checks on',count,'augmented bags including ties and odd N.')


def affine_lp(N):
    """Relax all matrix constraints except nonnegative coefficients and slope.
    Variables are gap coefficients of the N-1 symmetric edge probabilities.
    """
    cost=np.ones((N-1,N+1))
    for j in range(1,N):
        cost[j-1,j]+=1
    A=np.zeros((N,N-1,N+1))
    for i in range(1,N+1):
        if i<N:
            A[i-1,i-1,i-1]+=1
            A[i-1,i-1,i]-=1
        if i>1:
            A[i-1,i-2,i-1]-=1
            A[i-1,i-2,i]+=1
    opt=linprog(cost.ravel(),A_ub=-A.reshape(N,-1),b_ub=-.25*np.ones(N),bounds=(0,None))
    assert opt.success and abs(opt.fun-.25*N)<1e-9
    return opt.fun


def empirical():
    from experiment import HERE, sliding_window_view
    d=np.load(HERE/'percentiles.npz')
    s=np.load(HERE/'times.npz')['slot']
    t=np.arange(len(s))
    ix=np.vstack([sliding_window_view(t[s==k],16) for k in range(48)])
    a=d['victoria'][ix[ix[:,-1]>=17520]]
    b=sliding_window_view(d['m4'],16,axis=1)[:,-48:].reshape(-1,16)
    for dataset,full in [('Victoria',a),('M4',b)]:
        N=16
        y=full[:,-1:]
        edges=np.column_stack([np.zeros(len(full)),np.sort(full[:,:-1],axis=1),np.ones(len(full))])
        left,right=edges[:,:-1],edges[:,1:]
        w=right-left
        k=np.arange(N)
        split=np.clip(y,left,right)
        score=np.zeros(w.shape)
        for l,r,hit in [(left,split,0),(split,right,1)]:
            x=(l+r)/2
            down=.25*(k%2==1)*(np.roll(w,1,axis=1)+right-x)
            up=.25*(k%2==0)*(x-left+np.roll(w,-1,axis=1))
            base=((k+.5)/N-hit)**2+1/(12*N**2)
            score+=(r-l)*(base+2/N*(down*(hit-k/N)+up*((k+1)/N-hit)))
        print(dataset,'paired 15',score.sum(1).mean())


if __name__ == '__main__':
    verify()
    for N in [2,3,4,7,8,15,16,32,64]:
        print('N / LP optimum / predicted optimum',N,affine_lp(N),N/4)
    empirical()
