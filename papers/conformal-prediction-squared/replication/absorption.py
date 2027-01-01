"""Simulate the finite partition of the unit interval. Each state is a vector of true masses."""
import numpy as np,pandas as pd
def chain(n,reps,stages):
    rng=np.random.default_rng(32630+n)
    # First batch gives n order statistics with n+1 uniform spacings.
    m=rng.dirichlet(np.ones(n+1),size=reps)
    out=[]
    def record(depth,widths):
        cubes=np.sum(widths**3,axis=1)
        k=(widths>0).sum(1)
        factor=1+n*cubes
        out.append([n,reps,depth,k.mean(),k.std(ddof=1)/np.sqrt(reps),(k==2).mean(),cubes.mean(),factor.mean(),factor.std(ddof=1)/np.sqrt(reps),factor.mean()/(6*(n+1))])
    record(1,m)
    for j in range(2,max(stages)+1):
        # The latest layer's expected regret depends on the PRECEDING partition.
        # Its own new partition is used only at the next step.
        old=m
        counts=rng.multinomial(n,m)
        sep=(counts[:,:-1]+counts[:,1:])>0
        ends=((m[:,1:]>0)&sep)
        labels=np.cumsum(np.column_stack([np.zeros(reps,int),ends]),axis=1)
        h=int(labels.max()+1)
        groups=labels+h*np.arange(reps)[:,None]
        m=np.bincount(groups.ravel(),weights=m.ravel(),minlength=h*reps).reshape(reps,h)
        assert np.allclose(m.sum(1),1) and ((m>0).sum(1)>=2).all()
        if j in stages:record(j,m)
    return out
if __name__=='__main__':
    out=[]
    for n in [3,7,15,39,128]:
        out.extend(chain(n,3000 if n<100 else 1200,[1,2,3,4,8,16,32,64,128,256,512]))
    df=pd.DataFrame(out,columns=['n','runs','after','cells','se_cells','absorbed','cube','next_excess_ratio','se_ratio','next_excess'])
    df.to_csv('results/absorption.csv',index=False)
    print(df[df.n.isin([15,128])].round(6).to_string(index=False))
