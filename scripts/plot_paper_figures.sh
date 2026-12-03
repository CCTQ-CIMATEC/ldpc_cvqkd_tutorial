#!/bin/bash

set -e
export LC_ALL=C

# Move to repository root
cd "$(dirname "${BASH_SOURCE[0]}")/.."

export MPLBACKEND=Agg

CSV="results/csv"

MODE="${1:-refined}"

case "$MODE" in

    refined)

        N2000="$CSV/FER_H_MET_R002_N2000_refined.csv"
        N20000="$CSV/FER_H_MET_R002_N20000_refined.csv"
        N200000="$CSV/FER_H_MET_R002_N200000_refined.csv"

        QC10="$CSV/FER_H_QC_MET_R002_N20000_q10_refined.csv"
        QC100="$CSV/FER_H_QC_MET_R002_N200000_q100_refined.csv"

        ;;

    preliminary)

        N2000="$CSV/fig09_R002_N2000.csv"
        N20000="$CSV/fig09_R002_N20000.csv"
        N200000="$CSV/fig09_R002_N200000.csv"

        QC10="$CSV/fig10_QC_R002_N20000_q10.csv"
        QC100="$CSV/fig10_QC_R002_N200000_q100.csv"

        ;;

    *)

        echo "Usage: $0 [preliminary|refined]"
        exit 1

        ;;

esac

# Validate input files before plotting
for FILE in "$N2000" "$N20000" "$N200000" "$QC10" "$QC100"; do

    if [[ ! -f "$FILE" ]]; then
        echo "Missing results file: $FILE"
        exit 1
    fi

    if [[ "$MODE" == "refined" ]]; then

        if [[ $(wc -l < "$FILE") -ne 16 ]]; then
            echo "Incomplete simulation: $FILE"
            exit 1
        fi

    fi

done

echo "========================================"
echo "Generating Figure 8"
echo "========================================"

python -m plots.plot_fer_vs_snr \
    --files "$CSV"/FER_R*_N32000_refined.csv \
    --snr-column snr_power_db \
    --output fig08_physical

echo "========================================"
echo "Generating Figure 9"
echo "========================================"

python -m plots.plot_fer_vs_snr \
    --files "$N2000" "$N20000" "$N200000" \
    --snr-column snr_power_db \
    --output "fig09_${MODE}"

echo "========================================"
echo "Generating Figure 10(a)"
echo "========================================"

python -m plots.plot_fer_vs_snr \
    --files "$N2000" "$N20000" "$QC10" \
    --snr-column snr_power_db \
    --output "fig10a_${MODE}"

echo "========================================"
echo "Generating Figure 10(b)"
echo "========================================"

python -m plots.plot_fer_vs_snr \
    --files "$N2000" "$N200000" "$QC100" \
    --snr-column snr_power_db \
    --output "fig10b_${MODE}"

echo "========================================"
echo "Generating Figure 11"
echo "========================================"

python -m plots.plot_fer_capacity \
    --files "$N2000" "$N200000" \
    --shannon-limit \
    --output "fig11_${MODE}"

echo "========================================"
echo "All paper figures generated successfully."
echo "========================================"
