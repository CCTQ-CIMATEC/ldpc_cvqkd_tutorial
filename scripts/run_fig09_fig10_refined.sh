#!/bin/bash

set -e
export LC_ALL=C

FRAMES=200
IMAX=1000
SEED=1234

MATRICES=(
    H_MET_R002_N2000
    H_MET_R002_N20000
    H_MET_R002_N200000
    H_QC_MET_R002_N20000_q10
    H_QC_MET_R002_N200000_q100
)

for MATRIX in "${MATRICES[@]}"; do

    echo "========================================"
    echo "Simulating ${MATRIX}"
    echo "========================================"

    python -u -m experiments.fer_vs_snr \
        --matrix "${MATRIX}.npz" \
        --snr-convention physical \
        --snr-db $(seq -16.5 0.25 -13) \
        --frames "$FRAMES" \
        --max-iter "$IMAX" \
        --seed "$SEED" \
        --backend jax \
        --output "results/csv/FER_${MATRIX}_refined.csv"

done

echo "All refined simulations completed successfully."
