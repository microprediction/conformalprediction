import sys,os,time,inspect,numpy as np
R,d,part=sys.argv[1],sys.argv[2],int(sys.argv[3]); sys.path[:0]=[R+'/src',R+'/benchmarks']; import run, arm_adapters as aa
src=inspect.getsource(aa.tirex2_quantiles_from_contexts); a='raise ValueError("TiRex-2 produced crossing quantiles")'; assert a in src
exec(src.replace(a,'_x.append((int((np.diff(quantiles,axis=1)<0).any(1).sum()),float((-np.diff(quantiles,axis=1)).max(1).clip(0).__truediv__(np.maximum(quantiles[:,-1]-quantiles[:,0],1e-12)).max()))); quantiles=np.sort(quantiles,axis=1)'),aa.__dict__); aa.__dict__['_x']=[]
Z=run.series(d)[:100]; K=564; t=time.time(); os.makedirs('tx',exist_ok=True)
for i in range(part,100,2):
    p=f'tx/{i}.npy'
    if os.path.exists(p): continue
    c=Z[i][1]; X=np.array([c[t_-128:t_] for t_ in range(len(c)-K,len(c))],dtype=np.float32); np.save(p,aa.tirex2_quantiles_from_contexts(X)); print(i,round(time.time()-t),'crossed',aa._x[-1:] ,flush=True)
print('done part',part,'crossing contexts',sum(x[0] for x in aa._x),flush=True)
