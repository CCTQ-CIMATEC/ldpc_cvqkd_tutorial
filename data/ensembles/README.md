# MET-LDPC Ensemble Specifications

This directory contains the multi-edge type LDPC ensemble
specifications associated with the precomputed parity-check
matrices provided in this repository.

## Available ensembles

| File | Design rate |
|---|---:|
| MET_R001.json | 0.01 |
| MET_R002.json | 0.02 |
| MET_R005.json | 0.05 |
| MET_R010.json | 0.10 |

## File format

Each JSON file contains:

- Design code rate.
- Number of edge types.
- Variable-node fractions and degree vectors.
- Check-node fractions and degree vectors.
- Original implementation source.
- Associated parity-check matrix filenames.
- Matrix provenance status.

Both variable-node and check-node fractions are
normalized by the codeword length N.

## Validation

The ensemble specifications are validated according to
the following mathematical properties:

- Normalization of variable-node fractions.
- Consistency of the design code rate.
- Conservation of sockets for each edge type.
- Agreement between theoretical and observed edge counts.
- Agreement between theoretical and observed total-degree
  distributions.

From the repository root, run:

```bash
python scripts/validate_ensembles.py
```

All four ensembles and nine precomputed matrices have
passed these consistency checks.

## Scope and limitations

The binary parity-check matrices do not explicitly store
individual edge-type assignments.

Agreement in total-degree distributions and edge counts
establishes structural compatibility with the corresponding
ensemble specification, but does not independently establish
the original construction provenance.

This repository provides ensemble specifications for
documentation, educational purposes and reproducibility.
Matrix construction algorithms are outside its scope.
