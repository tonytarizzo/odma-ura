# ODMA-URA

Research testbed for unsourced random access, with structured encoders and learned or model-based receivers.

## Current research

[Current state and assumptions](docs/CURRENT_STATE.md) · [Research guide](docs/README.md) · [Research tasks](docs/TODO.md) · [Experiment bank](docs/EXPERIMENT_BANK.md)

The [frozen receiver](jobs/054_fading/closure.md) recovers 100-bit reports over 3,200 complex channel uses with eight independent Rayleigh antennas. It estimates activity, noise and channel gains from one frame. [Paper comparisons](jobs/055_comparisons/README.md) separate published settings from transfers. The [unit-gain reference](jobs/052_blind_noise/stability.md) uses 30,000 real channel uses.

[Count loss and the October metric correction](docs/reports/07_polar_decoding_from_posterior.tex) explain how to interpret historical IID results with repeated messages.

## Repository Layout

- `src/`: original ODMA scenario, classical/model-based decoders, sweeps, metrics, and bounds.
- `framework/`: factorised encoders, hash-skeleton generators, section-domain backend, the D0--D4 decoder ladder, outer
  code/BP, training, and analysis.
- `baselines/`: separate ODMA–polar, dynamic-CS and CCS-AMP native encoder/receiver chains.
- `benchmarks/`: matched native/explicit comparisons, result checks, plots and labelled bound calculations.
- `tests/`: executable experiments, merge/plot scripts, smoke tests, and algebraic regression tests.
- `jobs/`: numbered HPC manifests, scripts, logs, checkpoints, and returned outputs.
- `results/`: detailed result ledgers and generated local outputs.
- `docs/reports/`: LaTeX reports: exact Bayesian foundations in 7, fixed encoder in 8, approximation algebra in 9, decoder catalogue in 10.

## Setup

```bash
uv sync
```

## Core Verification

```bash
uv run python -m compileall src framework baselines benchmarks tests
uv run python -m tests.framework_sectioned_refactor_test
uv run python -m tests.framework_sectioned_energy_test
uv run python -m tests.framework_hash_skeleton_test
uv run python -m tests.framework_prototype_amplitude_test
uv run python -m tests.framework_early_stopping_test
uv run python -m tests.single_test --decoders NNOMP SIC BlockMAP \
  --n 32 --d 8 --num-blocks 4 --num-codewords 16 \
  --num-devices-active 4 --num-antennas 2 --esn0-db 5
```

Generated results, local environment files and private scheduler notes stay outside version control. Check completed rows and merged scores before drawing conclusions from a run.
