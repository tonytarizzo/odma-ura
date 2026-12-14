# Job 046 · Unknown-load ODMA–polar research

Started 13 December 2026 at 12:21:59 London time. The four-hour limit was 16:21:59. **Closed early on the mathematical result** after the verification runs. [Research note](../../results/dec46_unknown_load/report.pdf) · [LaTeX](report.tex) · [Outcomes](#outcomes-and-stop). [Background and derivations](../../docs/explorations/unknown_load/README.md). All trials are local. Generated records live in `results/dec46_unknown_load/`.

## Decision before testing

Keep 100 IID uniform bits per active device, 30,000 uses, one synchronized unit-gain Gaussian sum, known noise and no feedback. Use the real signal coordinate of the circular-noise model. The nominal activity range is 0–320. A receiver sees the public encoder, observation and noise variance. Do not reveal true load, frame seeds, transmitted patterns or labels. The independent known-load and class-total diagnostics are oracles. All devices use one fixed public profile across loads. Match the Job 045 mean packet energy, maximum packet energy and global peak chip energy. Account for pilots and training.

**Success.** A complete receiver saves at least 0.30 dB at 250 users relative to the strongest matched unknown-load control. Score the first persistent crossing of mean missed-copy fraction ≤5% and mean false copies among outputs ≤2%, with probability of a nonempty output on idle frames ≤1%. Average per-frame fractions at each load, define the empty-output false fraction as zero, and score idle separately. Require fresh paired confirmation, positive lower 95% gain bound accounting for energy brackets, confirmation of direction at another high load and a mechanism ablation. In addition to the absolute false limit, allow at most 0.5 percentage points extra false fraction at respective targets. Charge all work, require mean and p95 time within 2× and compare against using extra work for the incumbent. Keep known-load DEC-38 and the published point separate. Report activity errors, class misses and severe-frame incidence. A separate mathematical stopping condition requires a substantive independently checked result with operational consequence, prior-art check, tightness or achievability and B100 verification. No inference from a diagnostic alone qualifies.

**First question.** Does knowing the remaining class mix improve weak-packet recovery? Start with Job 045 DEC-38 and an energy estimate, compare with one or three dedicated count measurements reusing the constant chip, then compare scalar and class-aware cancellation on the same observations. Give the receiver true initial class counts only in a labeled diagnostic. If that information buys little, pivot to the interference mechanism. Test cheap controls before larger trials. Development examples and selection data are excluded from confirmation.

## Development and first repeat

The pilot encoder spends one out of 256 occupied positions on the constant chip. Both pilot designs draw 255 positions from the other 29,997, uniformly without replacement. One common chip uses the global peak for every device. Three use one per class at the original class amplitude. Project out these samples after estimating the counts and rescale data and noise by the same factor, so the normalized data model still has unit population energy. All three reserved locations are then zero. DEC-38 retains its scalar approximation over 30,000 coordinates. The original encoder remains untouched. A noise-energy gate common to all blind receivers bounds the idle output probability by 0.5% exactly under this model. It can hurt sparse activity, so measure this separately.

Scouts A/C used seeds 4600001–12 at 2.70 dB with loads 250 249 250 200 250 250 251 250 250 100 250 250. On the ten high frames, estimated activity MAE went from 3.1 for energy to 0.3 for one and 0.9 for three. Misses out of 2,500 were 162, 118 and 109. On the identical three-pilot observations the class-aware receiver missed 77, and the true initial class-count diagnostic missed 55. A single favorable frame accounted for more than the apparent net gain from class tracking. Scout B used seeds 4600021–32 with loads 250 251 250 250 200 250 249 250 250 250 100 250. On ten high frames the original-waveform energy estimate, six extra slots in the receiver's count budget, and true-K diagnostics missed 178, 153, 182 respectively. False copies were 24, 35, 29. All are exploratory. The fitted counts before support completion gave far fewer false reports on these frames, with very similar misses.

**Freeze before repeating.** Compare energy, margin (+6), one, three and classes on 24 fresh paired frames (4600101–124, loads 250 249 250 250 251 250 250 250 repeated three times) at 2.50 and 2.70 dB. Three vs classes isolates the class prior given exactly the same count budget. Compare both final action and fitted action with no forced completion. Treat this as a mechanism test. A frozen result at two energies cannot resolve an energy crossing. Jobs run serially per worker and concurrently across workers, so times are descriptive.

## Covariance experiment frozen before full decoding

A design at nominal load 250 and 2.70 dB maximizes a particular surrogate under ideal cancellation of stronger classes. Its prediction concerns the **mean whitened matched-filter output SNR** for a supplied true template and no knowledge of other active positions. Actual PUPE can move in either direction. Hold this design fixed across true loads and energies. Compare four three-pilot arms with the same class-aware receiver on seeds 4600201–216 (250 249 250 250 251 250 250 250, twice), at 2.70 dB. Uniform and powers have the same balanced supports. Placement and regions have the same two-region supports. Uniform and placement use Job 045 powers. Powers and regions use the new powers. The two-region design concentrates about 18 and 30 chips of a weak and middle packet respectively in 682 positions avoided by the strongest class. For a separate comparison to an impossibility bound at identical second moments, test the complete two-region receiver on fresh data at 3.30 dB. The initial comparison tests a mechanism at one operating point.

**Fixed public dictionary test specified before scoring.** On dictionary 4601000 (regions) a separate deterministic rewiring preserves every class covariance and creates 2,400 pairs per class differing at one data chip. It has an all-receiver testing obstruction. To see whether the original member of this pair actually works, run the class-aware receiver with fitted counts, keeping all DEC-38 work charged. Use 3.30 dB, independent message/noise seeds 4603001–4603400, loads [250,250,249,250,250,250,250,200,250,250] alternating with the same block replacing 249 by 251. The 320 frames at 250 form the primary fixed-dictionary test. Do not use the intervening loads to select a method. Check every saved action. For each of the two active-frame criteria use an upper confidence limit with a joint coverage of at least 95% under the IID frame model. For frame loss X in [0,1], set b=.99, alpha=.025, and use U = [1−(alpha product(1−b X))^(1/N)]/b. Under E X ≥ m the test statistic product((1−b X)/(1−b m)) has expectation at most one by independence. Markov and a union bound give the guarantee. This tests one operating point on one chosen dictionary and does not estimate any crossing. Idle false output is bounded analytically by the public gate. The unknown-K receiver sees neither the source schedule nor the seed. It has no lower load bound.

Early development runs monitored the Job 043 positive-sum variance recovery in the pre-existing untracked file. No calls to recovery were recorded. Later workers directly expose any arithmetic failure without that dependency. The compiled decoder is opt-in, checked against NumPy, and used in every timed comparison. Compiled execution on historical Job 044 frames 1144100 and 1144101 at 2.70 dB exactly reproduced both complete DEC-38 count actions and round histories.

## Follow-up on sparse activity

The fixed test has closed. Its K=250 mean misses and false fraction were 1.934% and 0.112% at 3.30 dB. A noncentral chi-square calculation shows that the same idle gate discards 76.05% of singletons. As a separate extension, reserve a probability of 0.0001 for routing a singleton to the heavy branch and another 0.0001 for a maximum-over-masks test on noise. Below the routing threshold, scan data energies and decode one CRC-valid word at a time with a limit of 16, trying SC before SCL128. This makes the one-user proof relevant to a receiver that does not know if there are other users. Check routing on all saved high-load inputs. Compare to the frozen gate on dictionary 4601000 at 3.30 dB with seeds 4604001–4604250 cycling through 0, 1, 2, 4, 10. Use the same fitted heavy receiver. Score all loads separately and disclose transition failures. Do not add these data to the primary test.

## Outcomes and stop

- At 2.70 dB on the 18 repeat frames at 250, one pilot cut load MAE from 5.28 to 0.44 and increased misses from 4.29% to 7.29%. Tracking three classes reduced the three-pilot miss rate from 6.38% to 5.20%. The paired interval included zero. On the original waveform the fitted decision had 0.29% false reports versus 1.13% after completion, both with 193 misses. Keep that decision as a control.
- At the same energy on the 12 geometry frames at 250, the two-region design lost 23.67% compared with 6.40% on balanced supports and reference powers. Reject the optimized linear score as a sufficient design objective. At the ideal uniform 2.70 dB score the best possible three-class saving in this *idealized* problem is 0.263–0.264 dB. The score assumes a known template and perfect earlier cancellations.
- At 3.30 dB the primary fixed-bank receiver had 1,547 misses among 80,000 copies, 84 extras and no severe frames. Simultaneous 95% upper bounds on the frame means are 3.154% and 1.269%. Mean and p95 full processing times were 5.31 and 7.29 s including setup. At identical class covariances the deliberately rewired bank forces at least 40.3% misses for any decoder at ≤2% false. This comparison uses an adversarial construction, with no evidence of a new competitive energy crossing.
- The follow-up routed all 400 fixed inputs to the original rule. At 3.30 dB the scan reduced misses from 40 to 2 of 50 singletons, 39 to 1 of 100 copies at K=2, and 24 to 11 of 200 at K=4. Both missed 37 of 500 at K=10. Both returned no extras. The new idle upper bound is 0.02%. At 7 dB an analytical argument for this blind receiver separates the same two dictionaries with a single active user.
- Stopped on the mathematical criterion. Independent agents rederived the optimization and checked the converse, binary risks and sparse-load argument. Rational checks enclose the finite optimum and certify the energy bracket. The [report](report.tex) gives the full derivations, nearest related work, limitations and numerical checks. Priority remains provisional. The empirical goal is open. Next vary overlap while holding degrees and powers fixed, measuring weak discoveries before the first wrong cancellation.

## Reproduction

From the repository root, use the locked environment. The compiled SCL check requires clang++. The first block verifies the study against local records. Omit the last two commands without saved trials and rerun them after generating the data. For an end-to-end NumPy replay of the first row, append `--replay` to a readback command.

```bash
job=jobs/046_unknown_load
uv run python "$job/fast_scl.py"
uv run python -m unittest discover -s "$job"
uv run python -m unittest discover -s jobs/044_polar_matched
uv run python "$job/certificate.py"
uv run python "$job/design.py"
uv run python "$job/twins.py"
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=results/dec46_unknown_load "$job/report.tex"
for panel in scoutA scoutB scoutC repeat shape fixed; do uv run python "$job/readback.py" "$panel"; done
uv run python "$job/sparse.py"
```

The following Bash commands regenerate all 800 original actions and 500 sparse comparisons in a fresh output directory after building SCL. Existing trial files are protected against overwrite. The original run used separate local processes with different timing overlap. Wall times will vary. Source and noise use independent streams keyed by the listed seeds.

```bash
job=jobs/046_unknown_load
trial=(uv run python "$job/trial.py")
a=(250 249 250 200 250 250 251 250 250 100 250 250)
"${trial[@]}" scoutA --fast --start 4600001 --db 2.7 --loads "${a[@]}" --arms energy one three
"${trial[@]}" scoutC --fast --start 4600001 --db 2.7 --loads "${a[@]}" --arms classes oracle
"${trial[@]}" scoutB --fast --start 4600021 --db 2.7 --loads 250 251 250 250 200 250 249 250 250 250 100 250 --arms energy margin known
h=(250 249 250 250 251 250 250 250)
for i in 0 1 2; do
    "${trial[@]}" repeat$i --fast --start $((4600101+8*i)) --db 2.5 2.7 --loads "${h[@]}" --arms energy margin one three classes
done
"${trial[@]}" shape0 --fast --start 4600201 --db 2.7 --loads "${h[@]}" "${h[@]}" --arms uniform powers placement regions
block=(250 250 249 250 250 250 250 200 250 250 250 250 251 250 250 250 250 200 250 250)
loads=()
for i in 1 2 3 4 5; do loads+=("${block[@]}"); done
for i in 0 1 2 3; do
    "${trial[@]}" fixed$i --fast --start $((4603001+100*i)) --db 3.30 --loads "${loads[@]}" --arms regions --dictionary 4601000 --fitted
done
uv run python "$job/sparse.py" --run
```
