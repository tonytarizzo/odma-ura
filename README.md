# ODMA-URA

Research testbed for unsourced random access, with structured encoders and learned or model-based receivers.

## Current research

[Start with the current state and assumptions](docs/CURRENT_STATE.md). Each active terminal sends 100 useful bits in a shared frame of 30,000 real channel uses. The receiver must recover messages and their multiplicities without knowing how many terminals transmitted. The latest study measures when successive cancellation stops early and which wrong messages can be corrected.

- [Research guide](docs/README.md) links the mathematical reports and older experiments.
- [Experiment bank](docs/EXPERIMENT_BANK.md) locates the jobs, their comparisons and reproduction instructions.
- [Receiver study](jobs/051_stalls/README.md) includes the research map, mathematical results and comparison against DEC-38. For Jobs 049–051 use the [single focused array](jobs/051_stalls/README.md#running-job-051-on-pbs).
- [Count loss and the October metric correction](docs/reports/07_polar_decoding_from_posterior.tex) explain how to interpret historical IID results with repeated messages.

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
