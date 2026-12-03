# Numerical Results

This directory contains numerical simulation results
and generated figures for the LDPC performance studies
associated with the RBEF manuscript.

## Refined results

The refined simulations constitute the main numerical
results distributed with this repository.

| Figure | Description |
|---|---|
| 8 | FER comparison for different code rates. |
| 9 | FER comparison for different block lengths. |
| 10(a) | MET-LDPC and QC-MET-LDPC comparison, q = 10. |
| 10(b) | MET-LDPC and QC-MET-LDPC comparison, q = 100. |
| 11 | FER and AWGN channel capacity. |

## CSV files

The numerical results are stored in `csv/`.

The refined simulations use 200 frames per SNR point
and a maximum of 1000 decoding iterations.

Preliminary simulations are also provided to support
comparisons with the refined numerical evaluations.

The MDR simulation files provide supplementary results
for multidimensional reconciliation in dimensions 2,
4 and 8.

## SNR convention

The `snr_power_db` column represents the physical
signal-to-noise ratio in decibels.

Some earlier simulation files retain legacy SNR
labels in the `snr_db` column.

Use `snr_power_db` for consistent comparisons.

## Figure generation

From the repository root, run:

```bash
bash scripts/plot_paper_figures.sh refined
```

To generate the preliminary comparisons, run:

```bash
bash scripts/plot_paper_figures.sh preliminary
```

Figures are generated in PNG and PDF formats.

## Reproducibility

The supplied CSV files allow the figures to be
regenerated without repeating the decoding simulations.

These results represent new numerical evaluations
corresponding to the studies presented in the manuscript.
Exact numerical identity with the historical simulation
results is not claimed.

Rerunning the simulation scripts may overwrite
existing CSV files.
