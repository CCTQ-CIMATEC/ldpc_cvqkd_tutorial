#!/bin/bash

set -e
export LC_ALL=C

FRAMES=20
IMAX=1000
SEED=1234

# Physical SNR convention.
# Same physical SNR points as Figure 9.
SNR_VALUES=$(python -c '
import numpy as np
for snr in np.arange(-22, -11):
    print(snr + 10*np.log10(2))
')

run_qc_simulation() {

    local N=$1
    local Q=$2

    echo "========================================"
    echo "Figure 10 - QC-MET-LDPC"
    echo "R=0.02 | N=${N} | q=${Q}"
    echo "========================================"

    python -u -m experiments.fer_vs_snr \
        --matrix "H_QC_MET_R002_N${N}_q${Q}.npz" \
        --snr-convention physical \
        --snr-db $SNR_VALUES \
        --frames "$FRAMES" \
        --max-iter "$IMAX" \
        --seed "$SEED" \
        --backend jax \
        --output "results/csv/fig10_QC_R002_N${N}_q${Q}.csv"
}

run_qc_simulation 20000 10
run_qc_simulation 200000 100

echo "Figure 10 simulations completed successfully."
