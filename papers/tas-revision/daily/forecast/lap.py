import os,sys
for v in('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'): os.environ[v]='1'
R=sys.argv[1]; sys.path[:0]=[R+'/src',R+'/benchmarks']
import numpy as np, arm_adapters as aa, run
from concurrent.futures import ProcessPoolExecutor
def job(a):
    s,c=a; c=[float(x) for x in c[-2600:]]; B=aa.laplace_dists(c,1,nsteps=1064); y=c[-1064:]; return s,[min(max(d.cdf(v),1e-9),1-1e-9) for d,v in zip(B,y)],[d.logpdf(v) for d,v in zip(B,y)]
if __name__=='__main__':
    with ProcessPoolExecutor(4) as ex: Z=list(ex.map(job,run.series(sys.argv[2]),chunksize=2))
    np.savez(sys.argv[3],ids=np.array([z[0] for z in Z]),u=np.array([z[1] for z in Z]),lp=np.array([z[2] for z in Z])); print('laplace saved',len(Z))
