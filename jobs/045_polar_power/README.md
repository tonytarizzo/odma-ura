# Job 045 — effect of packet power on four K250 receivers

## Question and comparison

How does a known three-level packet-power allocation change the energy required to recover 95% of the transmitted reports? Compare the complex-magnitude Özates reconstruction, its shortlist-based per-chip interference-variance variant, the class-aware DEC-38 transfer, and the scalar full-user soft-output polar receiver adapted from Li et al. Each receiver runs on both equal-energy packets and the three pattern-indexed packet energies 0.64, 0.92 and 1.44, normalized to unit population mean. All chips within a packet have equal magnitude. This changes between-packet energy allocation. Earlier within-packet chip balancing is a separate experiment.

Use the original Job 044 B100/K250 single-antenna channel, 30,000 uses, a 14-bit index and a 256-chip polar code carrying the other 86 bits and 16 CRC bits. Compare arms with identical public support dictionaries, reports and standardized noise. Power comparisons change the transmitted samples. Score complete observation-driven outputs, including count misses, false copies and missed membership in the same three prefix classes under either power policy. The soft receiver selects K distinct placements from the real observation and uses width-64 soft-output decoding for up to five passes. Fixed-pattern discovery can limit it even at high energy. Li's published multi-antenna fading result has its own observation and error definition. [Scalar adaptation](../042_polar_combinations/paper_comparison.md) · [Özates reconstruction](../044_polar_matched/reference.md)

## Prospective grid and inference

Twelve scout geometries (1146000–1146011), separate from prior scouts and confirmations, run every arm from 1.70 through 6.20 dB at 0.50 dB spacing, followed by 7.20, 8.20 and 10.20 dB. Keep every scout energy and the fourteen original Job 044 confirmation energies. Within every adjacent scout interval whose pooled membership miss rate straddles or touches 5% in any arm, add energies spaced 0.10 dB apart. Upward straddles also enter the grid. A cell which stays above target has a right-censored crossing. Report the tested range; extrapolation or declaring a noise-independent error floor would need further evidence.

The independent confirmation uses the 256 Job 044 confirmation seeds, 1144100–1144355. These are fresh relative to the grid-selection pilots and shared with Job 044. The first 144 were previously examined at 2.70 dB on the Mac for the three-power control/DEC-38 comparison. The cluster rerun adds zero independent geometries to those already examined. The new grid rule is frozen before inspecting any Job 045 research outcomes. Each of the eight cells has 64,000 reports per energy. Report the first persistent downward crossing, measured brackets and paired, geometry-level intervals (5,000 draws); open and ambiguous outcomes carry through the intervals. The tables compare power within each receiver and receivers within each power policy. Intervals across the multiple contrasts are pointwise. Charge setup plus complete receiver time, and retain calls by SCL width. The per-geometry pairing covers sources and energy points. The frozen Job 044 calibration and cost criteria are separately reproduced on its original 14 points.

## HPC submission

From your normal repository checkout on the CX3 login node:

```sh
git pull --ff-only origin main && bash jobs/045_polar_power/submit.sh
```

The wrapper loads the environment, syncs the locked dependencies and prints the PBS IDs for all four stages. The first array (16 tasks) regenerates the 96 original design-scout and 16 supplemental pilot receipts from the Job 044 seeds. Job 045 verifies the original 14-point confirmation grid and the supplemental advancement gate. The next array (12 tasks) chooses the extended power-comparison grid. The 256-task confirmation array measures all arms on CX3, followed by one analysis job. The three-power receivers share validated Job 044 calls at the original energies. Each task requests one CPU, 12 GB and 12 hours; concurrency is set by PBS.

Use one submission at a time per checkout. Logs are in `results/dec45_power/logs/`. If an array fails, its successors wait on successful completion. After the old chain is terminal and the cause is resolved, the wrapper validates saved rows and resumes missing work. The original Mac partial confirmation stays separate from CX3 timings.

The report and figure are `results/dec45_power/analysis.md` and `results/dec45_power/matched_power_pupe.pdf`. The merge also writes `analysis.json`, `grid.json` and the Job 044 readback under `results/dec44_matched/`. For a cluster checkout at `$HOME/odma-ura`, pull the compact outputs from the laptop repository root:

```sh
mkdir -p results/dec45_power
rsync -av --partial --include='analysis.*' --include='grid.json' --include='matched_power_pupe.pdf' --exclude='*' \
  at5424@dtn-c.cx3.hpc.ic.ac.uk:/rds/general/user/at5424/home/odma-ura/results/dec45_power/ results/dec45_power/
```
