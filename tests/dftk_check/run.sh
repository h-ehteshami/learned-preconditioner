#!/bin/bash
# DFTK comparison on the 48 test cells; needs Julia >= 1.10. Run from this folder: NPROC=8 bash run.sh
set -e
NPROC=${NPROC:-4}
julia --project=. -e 'using Pkg; Pkg.instantiate()'
python export_cells.py "$NPROC" > export.log 2>&1
ls cells/test_*.npz | xargs -n 1 -P "$NPROC" sh -c \
  'env -u LD_LIBRARY_PATH julia --project=. run_dftk.jl "$0" > "cells/log_$(basename "$0" .npz).txt" 2>&1'
python compare.py | tee compare.txt
