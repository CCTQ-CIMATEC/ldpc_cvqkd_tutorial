# IRLDPC-RBEF

**Information Reconciliation with LDPC Codes for
Continuous-Variable Quantum Key Distribution**

This repository provides computational and educational
resources supporting a manuscript submitted to the
Revista Brasileira de Ensino de Física (RBEF).

The project focuses on the mathematical foundations,
implementation and performance evaluation of low-density
parity-check (LDPC) codes for information reconciliation
in continuous-variable quantum key distribution (CV-QKD).

It provides precomputed parity-check matrices,
multi-edge type LDPC ensemble specifications,
syndrome-based decoding algorithms, multidimensional
reconciliation routines, simulation results and
educational Jupyter notebooks.

## Features

- Multi-edge type LDPC (MET-LDPC) codes.
- Quasi-cyclic MET-LDPC (QC-MET-LDPC) codes.
- Syndrome-based Sum-Product decoding.
- NumPy and JAX decoder implementations.
- CPU and GPU simulation support.
- Binary-input AWGN channel simulations.
- Multidimensional reconciliation in dimensions 2, 4 and 8.
- Bit error rate (BER) and frame error rate (FER) analysis.
- AWGN and BI-AWGN channel capacity calculations.
- Reconciliation efficiency analysis.
- Precomputed sparse parity-check matrices.
- Automated ensemble and matrix validation.
- Automated generation of research figures.
- Educational Jupyter notebooks.

## Repository structure

```text
irldpc_rbef/
├── src/
│   ├── channel.py
│   ├── decoder.py
│   ├── decoder_jax.py
│   ├── matrix_utils.py
│   ├── metrics.py
│   ├── mdr.py
│   └── mdr_matrices.py
├── data/
│   ├── ensembles/
│   └── matrices/
├── examples/
├── experiments/
├── plots/
├── results/
│   ├── csv/
│   └── figures/
├── scripts/
├── requirements.txt
├── requirements-notebooks.txt
└── README.md
```

| Directory | Description |
|---|---|
| `src/` | Core mathematical and computational implementations. |
| `data/ensembles/` | MET-LDPC ensemble specifications in JSON format. |
| `data/matrices/` | Precomputed sparse parity-check matrices and metadata. |
| `examples/` | Educational Jupyter notebooks. |
| `experiments/` | Numerical simulation programs. |
| `plots/` | Figure generation programs. |
| `results/csv/` | Numerical simulation results. |
| `results/figures/` | Generated figures in PNG and PDF formats. |
| `scripts/` | Automation and validation scripts. |

## Installation

### Clone the repository

```bash
git clone https://github.com/CCTQ-CIMATEC/irldpc_rbef.git
cd irldpc_rbef
```

### Create a Python environment

Python 3.12 is recommended.

Using Conda:

```bash
conda create -n irldpc_rbef python=3.12 -y
conda activate irldpc_rbef
```

Install the computational dependencies:

```bash
python -m pip install -r requirements.txt
```

### GPU support (optional)

The JAX decoder supports GPU acceleration.

For NVIDIA GPUs with a compatible CUDA 13 environment,
install the corresponding JAX distribution:

```bash
python -m pip install "jax[cuda13]==0.12.1"
```

Verify the available computational devices:

```bash
python -c "import jax; print(jax.devices())"
```

GPU acceleration is recommended for large-scale
simulations but is not required for the educational
notebooks or figure generation from existing results.

## Educational notebooks

The repository includes five educational notebooks
covering the mathematical and computational foundations
of information reconciliation.

| Notebook | Topic |
|---|---|
| [01 - Syndrome Computation](examples/01_syndrome_computation.ipynb) | Binary arithmetic and parity-check matrices. |
| [02 - LDPC Sum-Product Decoding](examples/02_ldpc_sum_product_decoding.ipynb) | Tanner graphs, LLRs and iterative decoding. |
| [03 - Multidimensional Reconciliation](examples/03_multidimensional_reconciliation.ipynb) | Gaussian variables, orthogonal mappings and virtual channel LLRs. |
| [04 - MET-LDPC Ensembles](examples/04_met_ldpc_ensembles.ipynb) | Edge-type distributions and matrix validation. |
| [05 - Channel Capacity](examples/05_channel_capacity.ipynb) | Shannon limits and reconciliation efficiency. |

Install the optional notebook dependencies:

```bash
python -m pip install -r requirements-notebooks.txt
```

Register the Python kernel:

```bash
python -m ipykernel install --user --name irldpc_rbef \
    --display-name "Python (irldpc_rbef)"
```

Launch JupyterLab:

```bash
python -m jupyterlab
```

All notebooks can be executed on a CPU.

See the [educational examples documentation](examples/README.md)
for additional information.

## LDPC codes

Four MET-LDPC ensemble specifications are provided,
with design rates ranging from 0.01 to 0.10.

| Design rate | Available block lengths |
|---:|---|
| 0.01 | 32000 |
| 0.02 | 2000, 20000, 32000, 200000 |
| 0.05 | 32000 |
| 0.10 | 32000 |

Additionally, two QC-MET-LDPC matrices are provided
for design rate 0.02.

| Block length | Declared lifting factor |
|---:|---:|
| 20000 | 10 |
| 200000 | 100 |

The matrices are stored in SciPy sparse NPZ format
and can be loaded directly without executing any
matrix construction algorithm.

Further information is available in:

- [MET-LDPC ensemble specifications](data/ensembles/README.md)
- [Precomputed parity-check matrices](data/matrices/README.md)
- [Matrix metadata catalog](data/matrices/metadata.csv)

## Mathematical conventions

### Syndrome computation

All parity-check operations are performed over GF(2).

The syndrome of a binary sequence b is defined as:

$$
\mathbf{s}=H\mathbf{b}^{T}\pmod{2}.
$$

The decoder estimates the reference binary sequence
using channel LLRs and the target syndrome.

### Signal-to-noise ratio

The physical SNR convention adopted in this repository is:

$$
\gamma=\frac{\sigma_X^2}{\sigma_Z^2}.
$$

The corresponding logarithmic representation is:

$$
\mathrm{SNR}_{\mathrm{dB}}=10\log_{10}(\gamma).
$$

Some simulation files retain an alternative legacy SNR
labeling for compatibility with earlier experiments.

The `snr_power_db` column provides the physical SNR
and is used for the standardized research figures.

### Log-likelihood ratios

The LLR convention is:

$$
L(y)=\ln\frac{p(y\mid b=0)}{p(y\mid b=1)}.
$$

Positive LLRs favor bit 0, while negative LLRs favor
bit 1.

### Channel capacity

For the real Gaussian-input AWGN channel:

$$
C_{\mathrm{AWGN}}=
\frac{1}{2}\log_2(1+\gamma).
$$

The repository also provides numerical evaluation
of the binary-input AWGN channel capacity.

### Reconciliation efficiency

For the idealized Gaussian-channel reconciliation model,
the nominal reconciliation efficiency is:

$$
\beta=\frac{R}{C_{\mathrm{AWGN}}}.
$$

This quantity is distinguished from the information
efficiency of multidimensional reconciliation and
from the actual decoding performance.

## Running simulations

### Binary-input AWGN channel

The following example evaluates a MET-LDPC code
with design rate 0.02 and block length 2000:

```bash
python experiments/fer_vs_snr.py \
    --matrix H_MET_R002_N2000.npz \
    --snr-db -16 -15 -14 -13 \
    --frames 20 \
    --max-iter 1000 \
    --backend jax
```

For the NumPy CPU decoder, replace `--backend jax`
with `--backend numpy`.

### Multidimensional reconciliation

```bash
python experiments/fer_vs_snr_mdr.py \
    --matrix H_MET_R002_N2000.npz \
    --dimension 8 \
    --snr-db -16 -15 -14 -13 \
    --frames 20 \
    --max-iter 1000
```

The numerical results are stored in `results/csv/`.

## Research figures

The repository provides simulation results and
figure-generation routines corresponding to the
LDPC performance studies in Figures 8 through 11
of the associated manuscript.

| Figure | Description |
|---|---|
| Figure 8 | FER for different MET-LDPC code rates. |
| Figure 9 | FER for different codeword lengths. |
| Figure 10(a) | MET-LDPC and QC-MET-LDPC comparison with lifting factor 10. |
| Figure 10(b) | MET-LDPC and QC-MET-LDPC comparison with lifting factor 100. |
| Figure 11 | FER and AWGN channel capacity. |

### Generate figures from existing results

To generate the figures using the supplied refined
simulation results:

```bash
bash scripts/plot_paper_figures.sh refined
```

No new decoding simulations are required.

The figures are saved in `results/figures/`
in PNG and PDF formats.

### Figure 8 - Code rate comparison

![FER for different code rates](results/figures/fig08_physical.png)

### Figure 9 - Block length comparison

![FER for different block lengths](results/figures/fig09_refined.png)

### Figure 10(a) - QC-MET-LDPC with q = 10

![QC-MET-LDPC comparison q10](results/figures/fig10a_refined.png)

### Figure 10(b) - QC-MET-LDPC with q = 100

![QC-MET-LDPC comparison q100](results/figures/fig10b_refined.png)

### Figure 11 - FER and channel capacity

![FER and channel capacity](results/figures/fig11_refined.png)

### Repeat the numerical experiments

To repeat the refined code-rate simulations:

```bash
bash scripts/run_simulations.sh
```

To repeat the refined block-length and QC comparisons:

```bash
bash scripts/run_fig09_fig10_refined.sh
```

Then regenerate the research figures:

```bash
bash scripts/plot_paper_figures.sh refined
```

These simulations are computationally more demanding
than the educational examples.

**Warning:** rerunning the simulation scripts may
overwrite existing CSV files. Back up the supplied
results before executing new simulations.

## Data validation

The ensemble specifications and parity-check matrices
can be validated using:

```bash
python scripts/validate_ensembles.py
```

The validation includes:

- Ensemble normalization.
- Design code rate.
- Edge-type socket balance.
- Binary parity-check matrix entries.
- Matrix edge counts.
- Variable-node and check-node total-degree distributions.

To regenerate the matrix metadata catalog:

```bash
python scripts/generate_matrix_metadata.py
```

The metadata catalog includes SHA-256 hashes for
checking the integrity of the distributed matrix files.

## Reproducibility and limitations

The repository provides precomputed parity-check
matrices, simulation configurations and numerical
results to support computational reproducibility.

The matrix construction algorithms are intentionally
outside the scope of this repository.

The ensemble specifications and matrices have passed
mathematical consistency checks. However, agreement
in total-degree distributions does not independently
establish individual edge-type assignments or exact
historical construction provenance.

The declared QC lifting factors are documented,
but the circulant-block structure has not been
independently verified.

The reported code rates are design rates.
Full row rank over GF(2) is not independently assumed.

The supplied results constitute new numerical
evaluations corresponding to the manuscript studies.
They are not claimed to be bit-for-bit reproductions
of the original simulation files.

Syndrome convergence is measured separately from
frame error rate, since a valid syndrome does not
necessarily imply successful recovery of the
reference binary sequence.

## Citation

If you use this repository in academic work,
please cite the associated RBEF manuscript.

The complete bibliographic information and DOI
will be included when available.

## Research context

This repository was developed in the context of
research on information reconciliation and
continuous-variable quantum key distribution
at SENAI CIMATEC.

## License

Licensing information will be provided after
confirmation of the applicable institutional
software and data distribution permissions.
