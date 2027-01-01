"""Regenerate the numerical results from the forecast arrays."""
from pathlib import Path
import os,subprocess,sys
os.chdir(Path(__file__).parent)
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
for name in ['compose','verify_risk','check_cps','check_issued','absorption','system','issued','dynamics','demand','history','verify']:
    print('Running',name,flush=True)
    subprocess.run([sys.executable,name+'.py'],check=True)
