"""Calendar resets and a pooled expanding calibration sample on the electricity data."""
import numpy as np,pandas as pd
from update import run,windows
from bisect import insort
def main():
    d=np.load('data/victoria.npz')
    u,s,yr,day=[d[x] for x in ['u','slot','year','day']]
    ix,c=windows(u,31,slot=s)
    ix,c=ix[yr[ix]==2014],c[yr[ix]==2014]
    ans=[]
    for name,group in [('one update',ix),('six hours',np.arange(len(ix))//12),
                       ('one day',day[ix]),('seven days',(day[ix]-1)//7),
                       ('month',d['month'][ix]),('year',yr[ix])]:
        if name=='one update': v=run(u[ix],c,mode='reset')
        else:
            start=np.r_[0,1+np.flatnonzero(np.diff(group)),len(ix)]
            v=np.vstack([run(u[ix[l:r]],c[l:r]) for l,r in zip(start,start[1:])])
        ans.append([name,*v.mean(0)[:3]])
    # Expanding within-slot median. For even sample sizes we use the lower median.
    def allpast(slot):
        past=[[] for i in range(48)];cuts=[]
        for j,x in enumerate(u):
            a=past[slot[j]]
            if yr[j]==2014:cuts.append(a[(len(a)-1)//2])
            insort(a,x)
        return run(u[ix],np.array(cuts).reshape(-1,1),mode='reset')
    ans.append(['all past same slot',*allpast(s).mean(0)[:3]])
    ans.append(['all past any slot',*allpast(np.zeros_like(s)).mean(0)[:3]])
    df=pd.DataFrame(ans,columns=['restart','gain','middle','hit'])
    df.to_csv('results/history.csv',index=False)
    print(df.to_string())
if __name__=='__main__':main()
