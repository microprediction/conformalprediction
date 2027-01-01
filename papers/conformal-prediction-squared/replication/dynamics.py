"""Exact orbit checks and crossed quantiles from two calibration samples."""
from fractions import Fraction as F
from math import comb,log
import numpy as np,pandas as pd
def move(m,q,cut):
    z=sum(m[:cut])
    return [x*(q/z if j<cut else (1-q)/(1-z)) for j,x in enumerate(m)]
def exact():
    out=[]
    for p,q in [(F(15,32),F(17,32)),(F(1,2),F(1,2)),(F(17,32),F(15,32))]:
        x=move([F(1,3)]*3,p,1)
        for k in range(101):
            out.append([float(p),float(q),k,*map(float,x)])
            if p==q:assert 1/x[1]==4*k+4
            y=move(move(x,q,2),p,1)
            assert y[1]==q*(1-p)*x[1]/(p*(1-q)+x[1])
            x=y
    pd.DataFrame(out,columns=['p','q','cycle','left','middle','right']).to_csv('results/orbits.csv',index=False)
    for t in [1,2,3,32]:
        prob=[.5,1/(2*t+2),t/(2*t+2)]
        print('season',t,sum(s*log(3*a) for a,s in zip(prob,[.5,1/3,1/6])))
def crossing():
    prob=F(sum(comb(31,i)**2 for i in range(15)),comb(62,31))
    print('crossing probability',float(prob),prob,'log rate',2*log(17/15))
    d=np.load('data/victoria.npz')
    u,s,year=d['u'],d['slot'],d['year']
    rows=[]
    for v in range(48):
        ix=np.flatnonzero(s==v)
        for i in range(62,len(ix)):
            if year[ix[i]]!=2014:continue
            prev=u[ix[i-62:i]]
            x=np.sort(prev[::2]);y=np.sort(prev[1::2]);target=u[ix[i]]
            rows.append([ix[i],v,x[14],y[16],int(target<=x[14]),int(target<=y[16]),int(x[14]>y[16]),int(y[14]>x[16])])
    df=pd.DataFrame(rows,columns=['index','slot','a','b','hit_a','hit_b','crossed','reverse_samples'])
    df.to_csv('results/crossed.csv',index=False)
    print(df.mean().to_string(),df.crossed.sum(),len(df))
    print('mean crossing width',np.maximum(df.a-df.b,0).mean())
if __name__=='__main__':exact();crossing()
