"""Independent dynamic replay. Only previously cut cells are represented.
Store log density, splitting a cell only when the current order statistic arrives.
"""
import numpy as np,pandas as pd
from collections import deque
from statistics import median
from scipy.special import logsumexp

def replay(u,slot):
    past=[deque(maxlen=31) for _ in range(48)]
    grid=np.array([0.,1/3,2/3,1.])
    logq=np.zeros(3)
    cuts=[];times=[];score=[];middle=[];rscore=[];rmiddle=[]
    err=0; masserr=0
    for t,(z,s) in enumerate(zip(u,slot)):
        if len(past[s])==31:
            a=median(past[s])
            j=grid.searchsorted(a)
            if grid[j]!=a:
                grid=np.insert(grid,j,a)
                logq=np.insert(logq,j,logq[j-1])
            masses=logq+np.log(np.diff(grid))
            # logaddexp along the sorted cells. No subtraction of close CDF values.
            left=logsumexp(masses[:j]);right=logsumexp(masses[j:])
            masserr=max(masserr,abs(np.logaddexp(left,right)))
            logq[:j]-=np.log(2)+left
            logq[j:]-=np.log(2)+right
            ja,jb=grid.searchsorted([1/3,2/3])
            middle.append(np.exp(logsumexp(logq[ja:jb]+np.log(np.diff(grid[ja:jb+1])))))
            score.append(logq[grid.searchsorted(z,side='right')-1])
            rscore.append(-np.log(2*(a if z<a else 1-a)))
            rmiddle.append(.5*((max(a-1/3,0)-max(a-2/3,0))/a+(max(2/3-a,0)-max(1/3-a,0))/(1-a)))
            times.append(t);cuts.append(a)
        past[s].append(z)
    print('normalization error',masserr,'final cells',len(logq))
    return pd.DataFrame(dict(ix=times,cut=cuts,score=score,middle=middle,reset=rscore,rmiddle=rmiddle))

def main():
    d=np.load('data/victoria.npz')
    z=replay(d['u'],d['slot'])
    ix=z.ix.to_numpy()
    z['day']=d['day'][ix]
    z['year']=d['year'][ix]
    z['month']=d['month'][ix]
    z['event']=(abs(d['u'][ix]-.5)<1/6)
    z['binary']=np.where(z.event,np.log(z.middle/z.rmiddle),np.log((1-z.middle)/(1-z.rmiddle)))
    x=z.query('year==2014')
    print('2014',x.mean(), 'min and max middle',x.middle.min(),x.middle.max())
    print('events',x.event.sum(),'event group',x.groupby('event')[['score','reset','binary']].mean())
    ref=pd.read_csv('results/demand_day.csv',float_precision='round_trip').query("design=='slot-31-2' and method=='carry'")
    alt=z.groupby(['year','day'])[['score','middle']].mean()
    diff=np.abs(ref.set_index(['year','day'])[['gain','middle']].values-alt.values)
    print('max day diff in score and probability',diff.max(axis=0))
    assert np.all(diff<1e-9)
    z.groupby(['year','month']).agg(observations=('ix','size'),gain=('score','mean'),reset=('reset','mean'),
        middle=('middle','mean'),reset_middle=('rmiddle','mean'),observed=('event','mean'),
        binary_gap=('binary','mean')).to_csv('results/monthly_check.csv')
    print('early blocks')
    for size in [1,2,6,12,24,48,96,336,1440,8760,16032]:
        j=z.iloc[:size]
        print(size,j.score.mean(),j.reset.mean(),j.middle.mean(),j.event.mean())
if __name__=='__main__':main()
