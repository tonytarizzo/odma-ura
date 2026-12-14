# Job 047 · Overlap and discovery in ODMA–polar URA

The second loop runs from 13:25:02 London time on 13 December 2026 until at most 17:25:02, including wrap-up. Keep the [unknown-load contract](../../docs/explorations/unknown_load/README.md) and [Job 046](../046_unknown_load/README.md) stopping rules. Count every copy, including duplicates. The receiver sees the public waveform, observation and physical noise. The source is IID, 100 bits on 30,000 synchronous scalar AWGN uses with unit gain, and 0–320 users. Keep mean and peak budgets from Job 045. Report times including setup and search. Oracle rows use true load. Unknown-load rows never get the schedule. Generated files stay in `results/dec47_overlap/`.

**Closed early on the mathematical criterion, 13 December 2026.** [Report](../../results/dec47_overlap/report.pdf) · [Reproduction](#reproduction) · [New DEC-38 comparison in Job 046](../046_unknown_load/report.tex). The energy goal remains open. Work stayed local.

## Outcomes and stop

- On 24 paired K=250 frames at 2.50 dB, fitted blind DEC-38 with a +6 search margin missed 791 of 6,000, the revised +6 receiver missed 331. Difference 7.67 percentage points with paired frame bootstrap interval 3.73–11.95. Both emitted 39 extras. The mean frame false percentages were 0.816 and 0.695. Mean / p95 seconds including bank setup were 10.09 / 12.96 and 9.34 / 12.60. Complete DEC-38 given K missed 777 with 104 extras. Of 460 fewer misses under the matched blind comparison, 426 were in the weakest class. Early correct cancellations failed to predict the improvement.
- The separate 24-frame K=250 grid gave 6.03, 1.92 and 1.05% misses at 2.40, 2.60 and 2.70 dB vs 16.68, 5.65 and 3.05% for the strongest DEC-38 control (+12). False fractions stayed below 2%. In 10,000 paired frame resamples, reselecting the first persistent pass of the best fixed control, the 95% envelope using opposing grid endpoints ran from −0.20 dB to an open upper end. No proof of a 0.30 dB saving. The four K=200 frames at each point are exploratory. For the next empirical test, freeze both receivers, use the same frames across a finer grid and give DEC-38 an extra-work control. The grid comparison does not exhaust alternatives. Time comparisons vary with local process load.
- On 50 trials per load at 2.50 dB, the combined rule and scan plus DEC-38 both missed 1/50, 4/100, 5/200 and 1/500 at 1, 2, 4 and 10 users. One extra appeared at four. Neither emitted on idle. All 256 paired high-load +6 observations in repeat and grid necessarily routed to the heavy path. At 3.30 dB, scan and DEC-38 +6 on Job 045 matched all 250 true-count reference actions. This is the cleanest control for the sparse Job 046 finding.
- At equal labeled mask Grams and class moments, a coupling proves the complement design minimizes convex clean-chip losses among the symmetric orientations of the eight-site construction. It improves binary decisions with known erasures and random interleaving. This ordering did not carry into the full decoding scout. Section 6 and `erasure.py` quantify the mismatch.
- On the fixed 046 bank, the best separation for two unmatched reports on each side scales linearly in RMS waveform change, with explicit lower and upper coefficients 0.31593 and 2.000000012. The bounded-amplitude cubic construction attains the lower guarantee. The equal-mask ambiguity appears in only 10/100,000 IID suffix differences. This cannot explain the much larger practical decoding gains. A separate marker and integer construction handles unknown K through 320 with a 99% confidence upper bound of 2.542% on frame failure at 56 dB. All 1,024 independent conditional prefix draws passed the rank test. The noise bound makes this a high-SNR existence result only.
- The displacement argument, private-site cases, rank-test heredity and the erasure transfer received separate mathematical review. The checks include all ordered distinct mask pairs, exact field and rank tests, and actual noisy recovery including repeated suffixes on one mask. Nearest prior work and assumptions appear with the report proofs. Priority remains provisional. Verified 3,444 saved records and 36 unit tests across 047, 046 and 044. Only the final DEC-38 comparison was added to the existing 046 report.

## DEC-38 reference comparison

At 3.30 dB use the same messages and Gaussian noise as the 046 test. Sparse reference uses all 250 alternating light-load examples. High reference uses the first 40 seeds of the fixed panel, 4603001–4603040, interleaving 250 with 249, 251 and 200. This retrospective subset is for context and excluded from any fresh confirmation. Fix public dictionary seed 4601000. Compare both the original Job 045 transmitter with energy-inverse loading and the Job 046 two-region transmitter with pilot loading and scalar DEC-38 after pilot projection. Show true-K as an oracle. Separate raw DEC-38 and fitted readout, sharing computation. Use the 046 class-aware fitted actions on exactly these frames. Compare errors at the same SNR without claiming any energy crossing.

## What to investigate

Job 046 exposed a failure of covariance as a sufficient predictor. Try changing pattern overlap at comparable resource degrees, logging initial weak discoveries and errors before cancellation fails. Separately test a tractable interference or coding modification against the same search with the incumbent waveform. Decide on full decoding, including severe-frame and false-copy rates. Seek a mathematical explanation that predicts which design should work. Use small scouts for falsification. Do not promote a candidate on a single favorable frame. The separate mathematical stopping condition requires a new result with proof, useful consequence, independent checks, tightness or achievability and B100 numerical evidence, with prior art checked.

**First placement scout.** Freeze seeds 4700101–116 at 2.50 dB, loads [250,249,250,250,251,250,250,250] twice. Compare pilot-free original, independent slot, affine and bundled-slot geometries with the exact same packet powers and the energy-estimated DEC-38 fitted readout. Estimate load once, no extra margin. All three slot arms share every class's site counts and constant-sign locations. Narrowing overlap should help the weakest packets if concentrated interference is harmful. Bundling eight selections tests the opposite idea, helping some users start cancellation unusually early. Compare early and final discoveries to decide what survives. Charge setup, all searches and count fitting.

**Interference scout.** At 2.50 dB reuse the placement scout's original-waveform frames. A drop in progress when the high-load rule switches to batch SIC near 82 users may be avoidable. Extend held-out placement weighting down to 16 estimated outstanding reports and test whether treating the strongest likely interferer on each chip as a discrete signed contribution helps. Compare an ablation keeping Gaussian moments in the same search. This updates only native acquisition, preserving DEC-38 rollback and fitting. Compare discoveries and elapsed costs. The threshold at 16 is a trial choice. Stop this direction if extra work cannot reduce native misses.

**Overlap follow-up.** The two GF(127) sweeps used by the affine bank repeat the same grouping. Their paired clean-chip probabilities can therefore concentrate even when mask intersections are narrow. Test a fourth arm, split, on the same 16 seeds by independently permuting users within each class before the second sweep. The codegree calculation predicts lower clean-chip dispersion. Use the same decoder and summarize all arms regardless of direction.

**Combine two measurable effects.** On the original 16 frames the independent slot geometry cut mean misses from 52.63 to 32 at 2.50 dB and keeping soft interference at lower residual counts reduced the original to 23 with the discrete option. Run independent/late_mix on the same panel to check interaction. This is model selection at a fixed energy. Avoid inferring a crossing. The full-frame discrete arm with no second placement update lost many early discoveries, so restore that update before testing it again.

**Likelihood test.** Restore DEC-38's second placement update at high load and use the strongest held-out rival as a three-state signed mixture atop the remaining Gaussian interference. Compare this refined arm with a Gaussian-only version (soft) and a guard that requires a positive log ratio for the candidate versus blank after adding log(remaining) − 100 log 2. This is an approximate score. Reuse the same 16 development frames for diagnosis.

**Matched pair intersections.** Aligned and complement use four-slot blocks. They match the full labeled placement Gram matrix exactly, as well as all class degrees and first chip locations. The count of interference-free chips should be more variable for aligned masks. Test both on the same 16 seeds at 2.50 dB with the original DEC-38 receiver. Treat as a check of what the moment identity does or does not predict, with no prespecified receiver advantage.

**Fresh 2.50 dB check.** Run 32 new seeds 4700201–232 with the same repeated eight-load sequence. Compare the original DEC-38 energy inverse, DEC-38 with six extra slots, and the refined discrete receiver with blank guard and six extra slots on both original and independent supports. Use fitted outputs in all four rows. Primary paired contrast is the new receiver versus DEC-38 at the same margin on the original waveform. Resample frames, never packets. These new observations test reproducibility of a fixed-energy effect. They cannot certify an energy gain.

**Algebraic branch.** Understand whether ambiguity can be removed at all at B=100. On a separately identified, high-SNR transmitter derived from the 046 two-region geometry, use a small integer marker, one pilot and 254 polar signs whose magnitudes carry a balanced cubic checksum. Check level budgets, an explicit old collision, and identifiability by rank peeling. For the finalized construction before large validation, test 1,024 fresh IID 320-prefix draws conditional on no prefix appearing three times, seed 4705601. Use a one-sided exact binomial 99% upper bound for failure of the rank certificate conditional on this event, plus the analytic union bounds for triples and lattice errors. Prove why successful prefixes protect all their submultisets, hence why testing 320 is sufficient for this monotone certificate. Also run actual noisy decoding at varied loads, keeping oracle-free estimation. This is a high-SNR feasibility question, not a competitive energy test.

**Energy check.** On the fresh 2.50 dB panel with 24 frames at 250 users the guarded receiver missed 5.52% vs 13.18% for fitted DEC-38 with the same +6 margin. Freeze the two receivers on the original bank. Check 2.40, 2.60 and 2.70 dB on a separate 32 seeds 4700301–332 with loads [250,249,250,250,200,250,250,250] alternating with 251 in place of 249. Add two DEC-38 controls with fitted readout, +12 on the original and +6 on independent slots. Use the same source and Gaussian field at each energy. Inspect 250 and 200 separately. This coarse screen can reject a large advantage but cannot establish a 0.30 dB win. For familiarity also replay true-K complete DEC-38 on the 32 seeds of the preceding 2.50 dB comparison as a labeled diagnostic.

**Frequency of the algebraic failure.** For the unmodified 86-bit linear suffix take 100,000 new independent uniform XORs, seed 4705801. Count exactly the XORs whose supporting coordinates contain a second independent codeword, making the unordered pair ambiguous even if its mask and noiseless contribution were given. Use a one-sided exact binomial 99% upper confidence limit, then a union bound over report pairs with the same prefix. This limits how much can be blamed on this particular obstruction. It cannot bound the benefit of a changed waveform under noise.

**One operational rule.** Pair the 2.50 dB guarded +6 arm and the matched DEC-38 +6 arm with the same observation-only sparse scan on Job 045. Prove that this routes every recorded high-load observation to the unchanged heavy branch using its stored public energy estimate. Test the full rule on 250 new seeds 4704001–4250 cycling through 0, 1, 2, 4, 10 on bank 4601000 at 2.50 dB. Score each load separately. The primary heavy comparison remains the unmodified timing of the full receiver before this common routing test.

## Reproduction

[Report](../../results/dec47_overlap/report.pdf) · [LaTeX](report.tex). Use the locked environment from the repository root. The optional compiled SCL kernel from Job 046 is required to regenerate the timed panels. No generated records, binaries or LaTeX intermediates belong in git.

The combined receiver is `import_module("jobs.047_overlap.hybrid").run(observation)`. Pass the Job 046 `radio.Observation` with the Job 045 public bank and zero pilot slots. Use `guarded=False` for fitted DEC-38 with the same scan and margin. Both return counts and metadata. Public calibration is fixed. Both perform a maximum of 16 sparse cancellations or invoke the full heavy decoder. The heavy method updates placement likelihoods for at most 30 native rounds, then retains all incumbent repair work. The sparse rule has a 0.02% analytic idle alarm bound. A held-out score is still an approximation, especially after ranking and cancelling on the same observation.

Run the following tests without regenerating simulations.

```bash
job=jobs/047_overlap
for path in "$job" jobs/046_unknown_load jobs/044_polar_matched; do
  uv run python -m unittest discover -s "$path"
done
for script in occupancy erasure ambiguity collisions rank_test; do
  uv run python "$job/$script.py"
done
mkdir -p results/dec47_overlap
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=results/dec47_overlap "$job/report.tex"
```

For the following audits, the 046 sparse and fixed panels and the 047 local records must already exist. Regeneration instructions follow. Every audit reads complete panels and checks the stored decisions against regenerated IID messages. The comparison with the 046 class-aware row reuses the original records.

```bash
job=jobs/047_overlap
uv run python "$job/reference.py"
uv run python "$job/reference.py" --margin
uv run python "$job/high.py"
uv run python "$job/summarize.py"
uv run python "$job/hybrid.py" --heavy
```

To regenerate in an empty trial directory use Bash. Scripts refuse to overwrite data. Run the [046 reproduction](../046_unknown_load/README.md#reproduction) first for its sparse and fixed records. Each call to study runs one receiver at a time and rotates arm order. The original experiment used concurrent local workers. Timings will vary. Choose the absolute Unix stop time for the local run. The one below provides a fresh four-hour safety limit for the trial scripts.

```bash
job=jobs/047_overlap
uv run python jobs/046_unknown_load/fast_scl.py
until_time=$(( $(date +%s) + 14400 ))
uv run python "$job/reference.py" --run
uv run python "$job/reference.py" --run --margin
for bank in original regions; do
  uv run python "$job/high.py" "$bank" "$until_time"
done
trial=(uv run python "$job/study.py" --until "$until_time")
for i in 0 1; do
  args=(--seed $((4700101+8*i)) --db 2.5)
  "${trial[@]}" geometry$i "${args[@]}" --arms original independent affine bundled
  "${trial[@]}" split$i "${args[@]}" --arms split
  "${trial[@]}" gram$i "${args[@]}" --arms aligned complement
  "${trial[@]}" late$i "${args[@]}" --arms original/late original/late_mix original/moments original/mix
  "${trial[@]}" combined$i "${args[@]}" --arms independent/late_mix
  "${trial[@]}" refine$i "${args[@]}" --arms original/soft original/refined original/guard
done
for i in 0 1 2 3; do
  args=(--seed $((4700201+8*i)) --db 2.5)
  "${trial[@]}" repeat$i "${args[@]}" --arms original original/base6 original/guard6 independent/guard6
  "${trial[@]}" oracle$i "${args[@]}" --arms original/oracle
  "${trial[@]}" grid$i --seed $((4700301+8*i)) --loads 250 $((249+2*(i%2))) 250 250 200 250 250 250 \
    --db 2.4 2.6 2.7 --arms original/base6 original/guard6 independent/base6 original/base12
done
uv run python "$job/hybrid.py" --run --heavy
```
