#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export CUDA_VISIBLE_DEVICES=""
export SPT_GPU=false
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg

python spt-train.py ohlc 20250530 sample
python spt-train.py ohlc-eval 20250530 sample
python spt-train.py uofm-voltage 1000 01
# This task uses scikit-learn models with CPU workers.
python spt-train.py supercapacitor sample
python spt-train.py iris sample
(
    cd examples/ohlc-direction
    python ../../spt-train.py ohlc-direction 20250530 sample
)
