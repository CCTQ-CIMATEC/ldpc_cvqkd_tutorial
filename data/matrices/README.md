# Precomputed LDPC Parity-Check Matrices

This directory contains the precomputed parity-check
matrices used by the simulation and educational
examples provided in this repository.

## Available matrices

| Filename | Design rate | N | M | Edges | QC factor |
|---|---:|---:|---:|---:|---:|
| H_MET_R001_N32000.npz | 0.01 | 32000 | 31680 | 105920 | - |
| H_MET_R002_N2000.npz | 0.02 | 2000 | 1960 | 6450 | - |
| H_MET_R002_N20000.npz | 0.02 | 20000 | 19600 | 64500 | - |
| H_MET_R002_N32000.npz | 0.02 | 32000 | 31360 | 103200 | - |
| H_MET_R002_N200000.npz | 0.02 | 200000 | 196000 | 645000 | - |
| H_QC_MET_R002_N20000_q10.npz | 0.02 | 20000 | 19600 | 64500 | 10 |
| H_QC_MET_R002_N200000_q100.npz | 0.02 | 200000 | 196000 | 645000 | 100 |
| H_MET_R005_N32000.npz | 0.05 | 32000 | 30400 | 107600 | - |
| H_MET_R010_N32000.npz | 0.10 | 32000 | 28800 | 120000 | - |

## Storage format

The matrices are stored in the SciPy sparse NPZ format.

They can be loaded directly without performing any
matrix construction procedure.

```python
from scipy.sparse import load_npz

H = load_npz(
    "data/matrices/H_MET_R002_N2000.npz"
).tocsr()

print("Shape:", H.shape)
print("Number of edges:", H.nnz)
```

Alternatively, the repository provides a dedicated
matrix loading function:

```python
from src.matrix_utils import load_matrix

H = load_matrix("H_MET_R002_N2000.npz")
```

## Naming convention

The filenames identify:

- MET or QC-MET structure.
- Design code rate.
- Codeword length N.
- QC lifting factor q, when applicable.

For example, H_QC_MET_R002_N20000_q10.npz identifies
a QC-MET-LDPC matrix with design rate 0.02,
codeword length 20000 and lifting factor 10.

## Matrix metadata

The metadata.csv file provides:

- Matrix dimensions.
- Design code rate and dimension.
- Number of edges.
- Matrix density.
- Variable-node degree statistics.
- Check-node degree statistics.
- Number of degree-one variable nodes.
- Declared QC lifting factor.
- File size.
- SHA-256 file hash.
- Associated ensemble specification.

To regenerate the metadata catalog, run:

```bash
python scripts/generate_matrix_metadata.py
```

## Validation

From the repository root, run:

```bash
python scripts/validate_ensembles.py
```

This verifies binary matrix entries, design rates,
edge counts and total-degree distributions.

## Design rate

The design code rate is defined as:

R_design = 1 - M/N

The actual code dimension depends on the rank of H
over GF(2). Full row rank is not assumed or independently
verified in this repository.

The QC lifting factors are identified from the original
matrix naming convention. The circulant-block structure
has not been independently verified.

## Reproducibility

The supplied matrices allow the simulation experiments
to be executed without reconstructing the parity-check
matrices.

The SHA-256 hashes recorded in metadata.csv provide
a mechanism for checking file integrity against the
distributed matrix files.

Exact historical construction provenance and identity
with the matrices used in the original published results
have not been independently established.
