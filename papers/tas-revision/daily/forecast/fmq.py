import sys,time,numpy as np
R,d,m,o=sys.argv[1:5]; n=int(sys.argv[5]) if len(sys.argv)>5 else 0
sys.path[:0]=[R+'/src',R+'/benchmarks']; import run, arm_adapters as aa
F={'timestral':(lambda x:aa.timestral_quantiles_from_contexts(x,size='209M'),21),'toto2':(lambda x:aa.toto2_quantiles_from_contexts(x,size='313m'),9),'t0':(aa.t0_quantiles_from_contexts,21),'tirex2':(aa.tirex2_quantiles_from_contexts,9),'moirai2':(aa.moirai2_quantiles_from_contexts,9)}
f,nq=F[m]; Z=run.series(d)[:100]; K=564; X=np.array([c[t-128:t] for _,c in Z for t in range(len(c)-K,len(c))],dtype=np.float32); Y=np.array([c[-K:] for _,c in Z])
if n:
    i=np.random.default_rng(0).choice(len(X),n,False); t=time.time(); f(X[i[:64]]); t1=time.time(); q=np.asarray(f(X[i])); print(m,'ok',q.shape,'contexts/s',round(n/(time.time()-t1)),'load',round(t1-t),'s; below q10',round(float((Y.ravel()[i]<=q[:,2 if nq==21 else 0]).mean()),3),'device',aa.DEVICE); sys.exit()
Q=[]; t=time.time()
for i in range(0,len(X),2048): Q.append(np.sort(np.asarray(f(X[i:i+2048]),float),1)); print(i,round(time.time()-t),flush=True)
np.savez(o,ids=np.array([s for s,_ in Z]),y=Y,q=np.concatenate(Q).reshape(len(Z),K,-1)); print('saved',flush=True)
