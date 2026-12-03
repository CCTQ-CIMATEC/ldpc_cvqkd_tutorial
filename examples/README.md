# Educational Jupyter Notebooks

This directory contains educational notebooks introducing
the mathematical and computational foundations of LDPC
codes and multidimensional reconciliation for CV-QKD.

## Learning sequence

| Notebook | Description |
|---|---|
| [01 - Syndrome Computation](01_syndrome_computation.ipynb) | Binary arithmetic, parity-check matrices and syndrome computation. |
| [02 - LDPC Sum-Product Decoding](02_ldpc_sum_product_decoding.ipynb) | Tanner graphs, log-likelihood ratios and iterative decoding. |
| [03 - Multidimensional Reconciliation](03_multidimensional_reconciliation.ipynb) | Gaussian variables, Hurwitz-Radon matrices, orthogonal mappings and LLR computation. |
| [04 - MET-LDPC Ensembles](04_met_ldpc_ensembles.ipynb) | Multi-edge type distributions, edge balance and parity-check matrix validation. |
| [05 - Channel Capacity](05_channel_capacity.ipynb) | AWGN and BI-AWGN capacities, Shannon limits and reconciliation efficiency. |

## Installation

From the repository root, install the required dependencies:

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-notebooks.txt
```

## Running the notebooks

Launch JupyterLab from the repository root:

```bash
python -m jupyterlab
```

Open the notebooks in the `examples/` directory.

Alternatively, the notebooks can be executed directly
using Visual Studio Code with the Jupyter extension.

## Computational requirements

All notebooks can be executed on a CPU.
No GPU is required.

The notebooks reuse the implementations provided in `src/`,
the precomputed parity-check matrices in `data/matrices/`,
the ensemble specifications in `data/ensembles/`,
and the simulation results in `results/csv/`.

The notebooks do not generate new parity-check matrices
or require the full simulation pipeline to be executed.

## Recommended background

- Linear algebra
- Probability and statistics
- Digital communications
- Basic Python programming

The notebooks are designed to be studied sequentially,
although each notebook can be executed independently.
