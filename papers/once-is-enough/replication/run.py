"""Run from any location. Write results to stdout without modifying reference files."""
from pathlib import Path
import os
import subprocess
import sys

if __name__ == '__main__':
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    for program in ['adjacent','recover','paired','fresh','precision','experiment','overlap','portable','working','race','replay']:
        file = Path(__file__).resolve().with_name(program+'.py')
        print('\n'+file.name, flush=True)
        subprocess.run([sys.executable, str(file)], env=env, check=True)
