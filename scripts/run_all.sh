#!/bin/bash
# Reproduce all results and figures from the stored data: NPROC=8 bash scripts/run_all.sh (TRAIN=1 also retrains the networks).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}; N=${NPROC:-4}; L=logs
export OMP_NUM_THREADS=1 JOB_THREADS=1 TRAIN_THREADS=4 PYTHONUNBUFFERED=1
mkdir -p $L results
step() { echo "$(date '+%H:%M:%S') $1"; shift; "$@"; }

step "self-test" $PY src/common.py > $L/selftest.txt 2>&1
if [ "${TRAIN:-0}" = 1 ]; then
  step "train networks" bash -c "
    for s in 0 1 2 3 4; do
      $PY src/train.py 4 full \$s full_s\$s; $PY src/train.py 4 a_only \$s aonly_s\$s
      $PY src/train.py 4 A_only \$s polonly_s\$s; $PY src/train.py 4 iso \$s iso_s\$s
    done
    for s in 0 1 2; do
      $PY src/train.py 8 full \$s full_e8_s\$s; $PY src/train.py 4 full \$s lowT_s\$s kT0.003
      for h in c12_d6_lr1e-3 c48_d6_lr1e-3 c24_d4_lr1e-3 c24_d8_lr1e-3 c24_d6_lr3e-4 c24_d6_lr3e-3; do
        $PY src/train.py 4 full \$s hp_\${h}_s\$s
      done
    done" > $L/train.txt 2>&1
fi
step "timing, band gap"       bash -c "$PY scripts/cellprops.py timing > $L/timing.txt 2>&1; $PY scripts/cellprops.py gap > $L/gap.txt 2>&1"
step "baseline fits"          bash -c "$PY scripts/newton.py fit > $L/fit.txt 2>&1; $PY scripts/newton.py fitclip > $L/fitclip.txt 2>&1"
step "test trajectories"      $PY scripts/newton.py testtraj $N > $L/testtraj.txt 2>&1
step "linear-response ref."   $PY scripts/newton.py floor $N > $L/floor.txt 2>&1
step "condition numbers"      $PY scripts/condition.py $N > $L/condition.txt 2>&1
step "cell properties"        bash -c "$PY scripts/cellprops.py ldosfrac > $L/ldosfrac.txt 2>&1; $PY scripts/cellprops.py kmesh > $L/kmesh.txt 2>&1"
step "fragment densities"     $PY scripts/bench.py frag_fl $N > $L/frag_fl.txt 2>&1
step "tuning"                 bash -c "$PY scripts/bench.py sweep $N > $L/sweep.txt 2>&1; $PY scripts/bench.py rule $N > $L/rule.txt 2>&1
  $PY scripts/tune.py > $L/tune.txt 2>&1; $PY scripts/bench.py sweep_fl $N > $L/sweep_fl.txt 2>&1; $PY scripts/tune.py fl > $L/tune_fl.txt 2>&1"
step "benchmarks"             bash -c "for s in fresh_fl hlstep_fl fresh hlstep; do $PY scripts/bench.py \$s $N > $L/\$s.txt 2>&1; done"
step "fragment test, clip"    bash -c "$PY scripts/bench.py frag $N > $L/frag.txt 2>&1; $PY scripts/bench.py extra $N > $L/extra.txt 2>&1"
step "step statistics"        $PY scripts/newton.py stats $N > $L/stats.txt 2>&1
step "hyperparameters"        bash -c "$PY scripts/bench.py hp_fl $N > $L/hp_fl.txt 2>&1; $PY scripts/hp.py > $L/hp_select.txt 2>&1
  $PY scripts/bench.py hptest_fl $N > $L/hptest_fl.txt 2>&1; $PY scripts/hp.py > $L/hp.txt 2>&1"
step "insulator response"     bash -c "$PY scripts/insulator_ldos.py > $L/insulator_ldos.txt 2>&1; $PY scripts/insulator_eps.py > $L/insulator_eps.txt 2>&1"
step "temperature"            bash -c "$PY scripts/bench.py frag_temp $N > $L/frag_temp.txt 2>&1; $PY scripts/bench.py temp_fl $N > $L/temp_fl.txt 2>&1; $PY scripts/temp.py > $L/temp.txt 2>&1"
step "exact inner solve"      bash -c "$PY scripts/bench.py exact_fl $N > $L/exact_fl.txt 2>&1; $PY scripts/exact.py > $L/exact.txt 2>&1"
step "analysis"               bash -c "$PY scripts/analyze.py && $PY scripts/analyze_extra.py && $PY scripts/floor_analysis.py" > $L/analyze.txt 2>&1
step "figures"                $PY scripts/make_figures.py > $L/figures.txt 2>&1
step "done" true
