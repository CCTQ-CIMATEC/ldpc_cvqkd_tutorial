#!/bin/bash

set -e

export LC_ALL=C

FRAMES=200
IMAX=1000
SEED=1234

run_simulation() {
    local rate=$1
    local snr_min=$2
    local snr_max=$3

    echo "========================================"
    echo "Starting simulation: R${rate}"
    echo "========================================"

    python -u -m experiments.fer_vs_snr \
        --matrix "H_MET_R${rate}_N32000.npz" \
        --snr-convention legacy --snr-db $(seq "$snr_min" 0.25 "$snr_max") \
        --frames "$FRAMES" \
        --max-iter "$IMAX" \
        --seed "$SEED" \
        --output "results/csv/FER_R${rate}_N32000_refined.csv"
}

run_simulation 001 -23 -18
run_simulation 002 -21 -16
run_simulation 005 -17 -12
run_simulation 010 -13 -8

echo "All simulations completed successfully."