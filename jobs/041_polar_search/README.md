# Study 041 — search for a tractable complete B100 improvement

The broad search met its early stopping condition on 23 November. DEC-36 changed native chip reliability and reduced 192→107 misses on 96 fresh frames, with 6.0% less complete time. One stalled frame accounts for 70 of 85 saved copies. DEC-37 used the code rate to decide when to reopen an occupied placement, reducing 274→249 misses on 256 other fresh frames for 0.74% additional time. On those same 256 frames, two ordinary wide searches with a refit between them reduced 274→195 misses for 2.26% additional complete time. A separate bounded terminal scan with DEC-35 reduced 61→41 on another 64 fresh frames for 3.55% more decoder time on supplied scenarios. Each comparison has its own matched incumbent, controls, population and costs. DEC-36 and the terminal policies have no tested combination or common ranking across their different panels. The original paper-curve Job 039 and its scientific source hashes are preserved.

```python
from framework.polar_catalogue import run
counts, meta = run("DEC-36", scenario)
counts, meta = run("DEC-37", scenario)
counts, meta = run("DEC-35", scenario, terminal_policy="scan")
counts, meta = run("DEC-35", scenario, terminal_policy="two_raw")
```

| Receiver decision | Construction and comparison |
|---|---|
| How reliable is this physical sample in the first SIC rounds? | [Held-resource likelihood and measured attribution](fold_results.md), [complete receiver](chip_receiver_design.md), [separate 0.4 dB test](waterfall_design.md) |
| Does one explicit BPSK collider explain more than its power? | [Three-atom channel with exactly matched mean and variance](mixture_design.md) |
| Can complementary cancellation histories protect early discoveries? | [Two-path union and charged conventional portfolio](union_design.md) |
| Which occupied or outstanding placement should receive the next wide query? | [Restoration and two-query sequence](provisional_results.md), [code-rate test](provisional_rate_design.md) |
| What can two SCL lists or reliable physical parities force? | [Constraint search results and controls](hull_results.md), [two-list affine constraints](hull_design.md), [physical chip agreements](hull_chip_design.md) |
| What can be found without another SCL traversal? | [Search results](alternative_results.md), [physical parity join](alternative_design.md), [disjoint parity measurements](alternative_pairs_design.md), [odd XORs of failed survivors](alternative_sparse_design.md) |

Reproducible receipts live under the ignored `results/dec35_search_study/` directory. Terminal development tests sharing the archived 7101–7228 frames measure different interventions on those same observations.

### Reproduce the held-resource receiver

Use a new output directory for a new replay. Study 041 measures complete paired receivers in independent processes; each receiver uses one compute thread. Both parts of a fresh panel read its frozen source hashes and seed list. Replaying the same seed reproduces one sample.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
study=jobs/041_polar_search
out=results/dec35_search_study_replay
mkdir -p "$out"
uv run python "$study/fold_algebra.py"
uv run python "$study/chip_trial.py" "$out/chip"
uv run python "$study/fold_attribution.py" "$out/chip"
for panel in development fresh_a fresh_b; do
  uv run python "$study/chip_complete.py" "$panel" "$out/$panel" --prepare || exit 1
  uv run python "$study/chip_complete.py" "$panel" "$out/$panel" --worker 0 --workers 1 || exit 1
  uv run python "$study/chip_complete.py" "$panel" "$out/$panel" --reduce || exit 1
done
uv run python "$study/validate_receiver.py" "$out/fresh_a" "$out/fresh_b"
```

## Initial declaration

Started 23 November 2026 at 20:27:57 UTC. Stop by 24 November 00:27:57 UTC, or earlier on a consistent complete-receiver improvement. Work at the established balanced B100/87 payload, CRC16, N512/P8192/n30000/K100 known-noise IID reference unless an experiment specifies a separate control. Preserve the upcoming Job 039 paper runs. Studies 037, 039 and 040 distinguish computational savings, conditional discovery, and complete count actions. Study 040's terminal magnitude endpoint is the incumbent. Compare against paid conventional search as well.

A mechanism gate can use archived observations. Complete validation uses two disjoint fresh cohorts, at least 32 frames each. Require strictly fewer aggregate missed copies than both the incumbent and the relevant paid control in each cohort, with gains on multiple frames and a positive difference after removal of the best frame in the pooled sample. Track false copies, less than or equal to twice complete common-accounting time, bank coverage and actual call widths. With concentrated outcomes or unresolved sampling uncertainty, report the measured evidence accordingly. Predeclare stricter path-specific gates as appropriate. An algebraic capability can be worth documenting even when these criteria fail.
