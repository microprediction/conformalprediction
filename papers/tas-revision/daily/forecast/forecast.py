"""One-step forecasts of the frozen panel by one forecaster.

    python forecast.py STORE MODEL SKATERS [LIMIT [PART NPARTS]]

STORE holds panel.npz (see panel.py). SKATERS is a checkout of the skaters repository at commit 28365ac, whose
benchmarks/arm_adapters.py loads the pinned checkpoints. The device is the environment variable FM_DEVICE (cpu or mps).
Every forecast of change t uses only changes before t: the 128 before it for the foundation models, and up to 2600
before the end of the series, fed in order, for laplace.

One file per series is written to STORE/out/MODEL/<id>.npy as it finishes, so a stopped run resumes. When all LIMIT
series exist they are assembled into STORE/out/MODEL.<LIMIT>.npz:
    ids (N), y (N x 564 changes), and q (N x 564 x K sorted quantiles) or, for laplace, u and lp (transform and log density).
PART and NPARTS split the series between processes; the process with PART 0 assembles.
"""
import inspect, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import panel

CTX, BLOCK = 128, 564
L21 = [.01, .05] + [round(.1 + .05 * i, 2) for i in range(17)] + [.95, .99]


def loader(model, skaters, device):
    """A function from a float32 array of contexts (n x 128) to quantiles (n x K), K = 21 or 9."""
    if model in ('bolt', 'chronos3'):
        import torch, chronos_generations as G
        q, _ = G.load(model, device)
        def f(x):
            with torch.no_grad(): return np.asarray(q(torch.tensor(x)), float)
        return f
    if model == 'chronos2':
        import torch
        from chronos import Chronos2Pipeline as P
        p = P.from_pretrained('amazon/chronos-2', revision='29ec3766d36d6f73f0696f85560a422f50e8498c', device_map=device)
        assert np.allclose([float(a) for a in p.quantiles], L21)
        def f(x):
            with torch.no_grad():
                return np.stack([np.asarray(a.cpu(), float)[0, :, 0] for a in p.predict(torch.from_numpy(x[:, None, :]), prediction_length=1, batch_size=512, cross_learning=False, limit_prediction_length=False)])
        return f
    sys.path[:0] = [skaters + '/src', skaters + '/benchmarks']
    import arm_adapters as aa
    assert aa.DEVICE == device, (aa.DEVICE, device)
    if model == 'tirex2':      # its adapter refuses quantiles that cross. We sort them, as for every other model, and count the crossings.
        src = inspect.getsource(aa.tirex2_quantiles_from_contexts); a = 'raise ValueError("TiRex-2 produced crossing quantiles")'; assert a in src
        aa.__dict__['_crossed'] = []
        exec(src.replace(a, '_crossed.append(int((np.diff(quantiles,axis=1)<0).any(1).sum())); quantiles=np.sort(quantiles,axis=1)'), aa.__dict__)
    return {'timestral': lambda x: aa.timestral_quantiles_from_contexts(x, size='209M'), 'toto2': lambda x: aa.toto2_quantiles_from_contexts(x, size='313m'),
            't0': aa.t0_quantiles_from_contexts, 'tirex2': lambda x: aa.tirex2_quantiles_from_contexts(x), 'moirai2': aa.moirai2_quantiles_from_contexts}[model]


def laplace_job(a):
    skaters, c = a; sys.path[:0] = [skaters + '/src', skaters + '/benchmarks']
    import arm_adapters as aa
    c = [float(x) for x in c]; B = aa.laplace_dists(c, 1, nsteps=BLOCK); y = c[-BLOCK:]
    return np.array([[min(max(d.cdf(v), 1e-9), 1 - 1e-9) for d, v in zip(B, y)], [d.logpdf(v) for d, v in zip(B, y)]])


if __name__ == '__main__':
    store, model, skaters = sys.argv[1:4]; limit = int(sys.argv[4]) if len(sys.argv) > 4 else None
    part, nparts = (int(sys.argv[5]), int(sys.argv[6])) if len(sys.argv) > 6 else (0, 1)
    device = os.environ.get('FM_DEVICE', 'cpu'); Z = panel.load(store, limit); out = f'{store}/out/{model}'; os.makedirs(out, exist_ok=True)
    todo = [(s, c) for i, (s, c) in enumerate(Z) if i % nparts == part and not os.path.exists(f'{out}/{s}.npy')]; t0 = time.time(); print(model, device, 'to do', len(todo), 'of', len(Z), flush=True)
    if model == 'laplace':
        for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[v] = '1'
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(int(os.environ.get('LAPLACE_PROCS', 4))) as ex:
            for k, ((s, _), r) in enumerate(zip(todo, ex.map(laplace_job, [(skaters, c) for _, c in todo], chunksize=1))):
                np.save(f'{out}/{s}.tmp.npy', r); os.replace(f'{out}/{s}.tmp.npy', f'{out}/{s}.npy')
                if k % 10 == 0: print(k, round(time.time() - t0), flush=True)
    elif todo:
        f = loader(model, skaters, device); G = 4 if device == 'mps' else 1      # on the CPU, one series per call is faster and saves sooner
        for k in range(0, len(todo), G):
            grp = todo[k:k + G]; X = np.array([c[t - CTX:t] for _, c in grp for t in range(len(c) - BLOCK, len(c))], dtype=np.float32)
            q = np.sort(np.asarray(f(X), float), 1).reshape(len(grp), BLOCK, -1); assert np.isfinite(q).all(), [s for s, _ in grp]
            for (s, _), a in zip(grp, q): np.save(f'{out}/{s}.tmp.npy', a); os.replace(f'{out}/{s}.tmp.npy', f'{out}/{s}.npy')
            print(k + len(grp), round(time.time() - t0), flush=True)
        if model == 'tirex2':
            import arm_adapters as aa; print('contexts with crossing quantiles', sum(aa._crossed), flush=True)
    if part == 0:
        while not all(os.path.exists(f'{out}/{s}.npy') for s, _ in Z): time.sleep(20)      # wait for the other parts
        A = np.array([np.load(f'{out}/{s}.npy') for s, _ in Z]); ids = np.array([s for s, _ in Z]); y = np.array([c[-BLOCK:] for _, c in Z])
        if model == 'laplace': np.savez_compressed(f'{out}.{len(Z)}.npz', ids=ids, y=y, u=A[:, 0], lp=A[:, 1])
        else: np.savez_compressed(f'{out}.{len(Z)}.npz', ids=ids, y=y, q=A)
        print('saved', A.shape, round(time.time() - t0), flush=True)
