#!/bin/zsh
# Every forecast in the paper, from the frozen panel.   run_all.sh STORE SKATERS ENVS N
#   STORE    working directory; panel.py must already have written STORE/panel.npz
#   SKATERS  checkout of the skaters repository at commit 28365ac
#   ENVS     directory of Python environments, one per line of env/*.txt:
#            ENVS/chronos2 (env/chronos2_bolt_laplace.txt), ENVS/chronos3, ENVS/moirai2, ENVS/t0, ENVS/timestral, ENVS/tirex2, ENVS/toto2
#   N        number of series, the first N of the panel
# Three lanes run side by side: one on the GPU and two on the CPU. Each model resumes from its per-series files.
STORE=$1; SK=$2; ENVS=$3; N=$4; HERE=${0:A:h}; mkdir -p $STORE/log
run() { m=$1; env=$2; dev=$3; shift 3; [ -f $STORE/out/$m.$N.npz ] && return
        FM_DEVICE=$dev PYTORCH_ENABLE_MPS_FALLBACK=1 OMP_NUM_THREADS=${THREADS:-4} nice $ENVS/$env/bin/python $HERE/forecast.py $STORE $m $SK $N "$@" >> $STORE/log/$m.$N.log 2>&1; echo "$m $N rc $?"; }
( run bolt chronos2 mps; run chronos2 chronos2 mps; run t0 t0 mps; run toto2 toto2 mps; run chronos3 chronos3 mps ) &
( while pgrep -f "forecast.py $STORE tirex2" > /dev/null; do sleep 60; done      # an earlier TiRex-2 run on this store finishes first
  THREADS=2; run tirex2 tirex2 cpu 1 4 & run tirex2 tirex2 cpu 2 4 & run tirex2 tirex2 cpu 3 4 & run tirex2 tirex2 cpu 0 4; wait; run tirex2 tirex2 cpu ) &
( THREADS=1 run laplace chronos2 cpu; THREADS=3; run moirai2 moirai2 cpu; run timestral timestral cpu ) &
wait; echo "all lanes done for $N"
