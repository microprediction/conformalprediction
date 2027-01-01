"""Recreate the small input arrays from the two companion refits in a NEW directory."""
from pathlib import Path
import sys
import numpy as np

if __name__ == '__main__':
    if len(sys.argv)!=3:
        raise SystemExit('python prepare.py path/to/replication/data new-directory')
    data, out = map(Path,sys.argv[1:])
    with np.load(data/'victoria.npz') as v, np.load(data/'m4.npz') as m:
        assert v['u'].shape == v['slot'].shape == (35040,)
        assert m['u'].shape == (414,496)
        out.mkdir(parents=True,exist_ok=False)
        np.savez_compressed(out/'times.npz',slot=v['slot'])
        np.savez_compressed(out/'percentiles.npz',victoria=v['u'],m4=m['u'])
    for name in ['percentiles.npz','times.npz']:
        with np.load(out/name) as z, np.load(Path(__file__).resolve().with_name(name)) as ref:
            for k in z.files:
                print(k,'max absolute discrepancy',abs(z[k]-ref[k]).max())
