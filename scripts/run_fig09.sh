#!/bin/bash

set -e
export LC_ALL=C

FRAMES=20
IMAX=1000
SEED=1234

SNR_MIN=-22
SNR_MAX=-12
SNR_STEP=1

for N in 2000 20000 200000; do

    echo "========================================"
    echo "Figure 9 - R=0.02 - N=${N}"
    echo "========================================"

    python -u -m experiments.fer_vs_snr \
        --matrix "H_MET_R002_N${N}.npz" \
        --snr-convention legacy --snr-db $(seq "$SNR_MIN" "$SNR_STEP" "$SNR_MAX") \
        --frames "$FRAMES" \
        --max-iter "$IMAX" \
        --seed "$SEED" \
        --backend jax \
        --output "results/csv/fig09_R002_N${N}.csv"

done

echo "Figure 9 simulations completed successfully."
