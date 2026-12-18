# Job 051 · Recovering from cancellation stalls

Sixth bounded study. 14 December 2026, 19:07:46–23:07:46 UTC, budget including analysis. Use the [physical contract](../../docs/explorations/unknown_load/README.md), the 048 interference model and 049 receiver, with 050's public fixed powers as the main development case. Leave earlier jobs and results intact.

The receiver sees the public model, one vector of 30,000 real samples and its known thermal variance. Uniform IID 100-bit reports, 0–320 active, unit gain, no feedback. No realized load, transmitting identities, active mask indices, simulation seed, true class counts, frame normalization or additional power. Match the 045 mean and peak packet and chip limits. Test complete blind count outputs, charging formation of the bank, failed work, search, cancellation, review and readout. Per frame use unmatched copies divided by transmitted copies and excess copies divided by outputs (zero if empty). Score idle separately. Keep the existing 5%, 2%, 1% references and look at raw errors, tails and nearby targets. Early performance success requires a persistent 0.30 dB at 250 against the best fair blind control, positive paired lower bound including the grid, no material false penalty, no more than twice mean and p95 time, a budget control, fresh confirmation and broad transfer. A separate mathematical stop needs a substantial new result checked independently, tightness or a construction, prior art, operational consequences and B100 validation. No cluster submission.

## Results at a glance

[Three-page research map](../../results/dec51_stalls/research-map.pdf) · [Full report](../../results/dec51_stalls/report.pdf) · [Map source](contributions.tex) · [Report source](report.tex) · [Proofs](gaps.tex) · [Assumption comparison](../../docs/CURRENT_STATE.md)

**Use 049 with the short final check as a low-cost option near 250 users.** At 2.10 dB on 24 fresh frames it reduced missed copies from 5.13% to 4.97% and false among outputs from 0.86% to 0.69%. On the combined 2.10 and 2.15 dB test it corrected 17 of 75 false copies for 0.135 seconds extra per frame. The guarantee bounds harm to a fully correct action. It allows harm to a partial action, and does little for a frame in which cancellations never start.

| Blind system, 250 active | Required dB | 051 saving, paired 95% including grid | Mean / p95 seconds at first passing node |
|---|---:|---:|---:|
| Original 14-bit DEC-38 +24 | 2.616 | 0.496 [0.35, 0.70] | 13.16 / 17.27 |
| 048 | 2.405 | 0.285 [0.10, 0.50] | 9.08 / 12.96 |
| 049 | 2.121 | 0.001 [−0.20, 0.20] | 18.55 / 41.45 |
| 050 fixed | 2.211 | 0.091 [−0.10, 0.20] | 15.16 / 26.89 |
| 051 one rival | 2.147 | 0.027 [−0.10, 0.20] | 13.45 / 19.10 |
| 051 all signed rivals | 2.120 | — | 14.44 / 23.12 |

**Holding the transmitter fixed matters.** On the original 14-bit bank the new receiver required 2.238 dB. This saves 0.378 [0.15, 0.50] dB over blind DEC-38 +24 on the same waveform and 0.010 [−0.20, 0.20] over 051 with one rival. At 300/3.00 and 320/3.50 the same receiver on 14 bits missed 3.11% and 3.89% across 32 independent draws. The headline 15-bit setup missed 10.20% and 10.88%. The separate 24-frame replication on 14 bits gave 3.82% and 5.05%. The 14-bit one-rival option missed 3.11% and 1.66% over the same 32 draws. Its advantage against the all-rival version is unresolved. Keep both transmitters on the cluster. This is a design comparison without runtime switching.

The same 16 independent frames at 250 are paired across energies and arms. These estimates include encoder changes. There is no resolved incremental energy win over 049. The [published curve](https://repository.bilkent.edu.tr/server/api/core/bitstreams/8f945603-60c8-4ac2-bbf3-ce194fce9025/content#page=4) is near 2.70 dB with the true activity count. The older local reconstruction is near 3.2 dB. The difference remains unexplained. Neither is a paired measure of the published method here.

**What might be worth sharing.** The [finite and repeated interference theorems](gaps.tex) characterize exactly when increasing a scalar sample cannot reduce the odds of a positive chip, for all independent priors and noise levels. At fixed noise there are sharp tests for one and two rivals. In 1.83 million initial all-rival chip queries without a fixed-sign rival, the 14,036 observed negative slopes all involved a stronger rival. Designing disjoint pools to guarantee order cost almost all first-pass decodes at high load. The [receiver](receiver.py) keeps the mixed layout. Its independent signed messages and Gaussian background are approximations. Neither the formulas nor the experiment establish priority.

## Does the extra placement bit cause the stalls?

Follow-up after the bounded study. Compare the one-rival 051 receiver on the same 32 independent frames per load, including failed and retried calls. The missing control gives 15 bits the original powers. Repeating each original class label twice preserves the energy of **every** 100-bit report. Moving one bit from the polar payload to the prefix still changes the placement, code and search. These are diagnostic comparisons at two fixed energies.

| Public transmitter | 300 users, 3.00 dB, miss / false | Severe frames | 320 users, 3.50 dB, miss / false | Severe frames |
|---|---:|---:|---:|---:|
| 14 bits, 045 powers | 3.11% / 0.61% | 1/32 | 1.66% / 0.37% | 0/32 |
| 15 bits, 045 powers | 6.58% / 1.65% | 2/32 | 1.04% / 0.25% | 0/32 |
| 15 bits, 050 powers | 9.49% / 2.62% | 3/32 | 6.88% / 1.94% | 3/32 |

With 045 powers the 14 minus 15 bit miss differences have paired 95% intervals of [−11.07, 1.97] and [−1.16, 2.81] percentage points. Neither establishes a prefix preference. At 300 the median miss rate actually falls from 1.0% to 0.5% with 15 bits. A few severe stalls reverse the means. At 320 the change from 050 back to 045 powers with 15 bits saves 5.83 points [0.08, 13.16]. This comparison was selected after observing the failures. Confirm on fresh frames. Severe means at least half the frame missed.

## Job 051 results on PBS

**16 December 2026. Keep the fixed 052 receiver with the conditional retry as the blind reference for 053.** Job 051 is the array number. It evaluates the four-level design from 052 with no load or noise input. No collision check or 053 joint recovery was run. [Comparison](../../results/dec51_stalls/cluster/91f247cd4f8280370302014341fd1cbbd718745e7993fb3b9da3a8f54fc8e3ed/comparison.png) · [All measured curves](../../results/dec51_stalls/cluster/91f247cd4f8280370302014341fd1cbbd718745e7993fb3b9da3a8f54fc8e3ed/curves.png) · [Paired statistics](../../results/dec51_stalls/cluster/91f247cd4f8280370302014341fd1cbbd718745e7993fb3b9da3a8f54fc8e3ed/summary.txt)

All 96 indices returned both files, for 960 primary calls. We checked seeds, placement banks, release, grids and full-message scores, including the 480 original actions before any retry. All 5,216 paired 048 decisions at 250 were available. The local merge reproduced the HPC summary and all 208 rows of the node table. All 3,648 archived decisions used by 053 passed validation.

### How much energy is needed?

Each estimate interpolates the last failing-to-passing transition for at most 5% missed copies and 2% false among returns on 32 paired frames per energy. Lower is better. The last columns are measurements at the first passing node for the blind design with retry. Count error is the mean absolute error after rounding and clipping to 0–320. Variance error is the mean absolute relative error before decoding.

| Users | Supplied variance, dB | Blind primary, dB | Blind + retry, dB | Measured dB | Miss / false | Count error | Variance error | Mean / p95 seconds |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 250 | 2.146 | 2.136 | **2.135** | 2.15 | 3.41% / 0.43% | 2.22 | 3.79% | 29.8 / 52.5 |
| 300 | 2.948 | 2.976 | **2.946** | 3.00 | 0.92% / 0.03% | 2.34 | 5.23% | 36.3 / 75.4 |
| 320 | 3.499 | 3.457 | **3.421** | 3.50 | 2.96% / 0.46% | 1.03 | 3.23% | 39.1 / 58.6 |

Only the 250-user control isolates the variance input. Blind primary minus supplied was −0.009 dB, with a paired 95% range of −0.30 to +0.20 including grid uncertainty. At 2.07 dB misses rose from 9.28% to 12.59% without that input. At 2.15 dB they fell from 4.75% to 3.41%. At 300 and 320 the supplied reference uses the original 14-bit 051 design. The count ceiling helps at 320, where the raw count error at 3.50 dB was 1.74.

At 250 the 052 retry receiver saves **0.545 dB** against DEC-38 +24 (2.681 dB), with a paired 95% interval including grid uncertainty of 0.37–0.65. Savings against 048 (2.420 dB) were 0.285 dB and against 049 (2.098 dB) were −0.037 dB. The 049 difference is unresolved. The local paper reconstruction required 3.300 dB under both constraints and 3.247 dB under membership alone. See the [Figure 3 audit](../052_blind_noise/reference.md).

### Why are the dB gains from retries small?

At 300 users the retry saved 207 reports in one frame at 3.00 dB. Misses fell from 3.07% to 0.92%. Both pass. At 2.80 dB both fail with 19.10% and 16.03% missed. The [two steep segments](../../results/dec51_stalls/cluster/91f247cd4f8280370302014341fd1cbbd718745e7993fb3b9da3a8f54fc8e3ed/crossing.png) cross 5% only 0.030 dB apart. This is smaller than the measurement spacing. The grid alone puts both thresholds between 2.80 and 3.00 dB.

Across all energies the conditional path ran 68 times in 480 trials and changed 35 outputs. It reduced misses on 33 and increased them on two. It added 30% to total blind runtime on this deliberately difficult grid and 4–9% to mean time at the three passing nodes. At 320 and 3.50 dB it changed no output here. Combining these 32 frames with the 128 disjoint [earlier retry trials](../052_blind_noise/stability.md) gives 5.38% → 2.94% missed and 10 → 4 frames losing at least half the reports.

At 320 and 3.50 dB, seed 5150058 caused **214 of 303 misses**. Its raw count was 320.38 and its initial variance estimate was within 0.14% of the truth. The search returned just 121 messages, including 15 false ones. This is a useful case for 053 to revisit. Its contribution to the mean is large enough that another 32-frame panel could look quite different.

### What did the earlier array add?

The separate known-variance release `2a6ceaeef7782a87` matches commit `fc77cb2`. Task 192 lacked the `base.budget` and `base.rescue` files for seed 5150128. We ran just those 14 calls locally from that snapshot, kept them under `local-fill/` apart from the returned files and rescored all 10,624 decisions. The [64-frame thresholds](../../results/dec51_stalls/cluster/2a6ceaeef7782a87521901889755a5aa2cb075e4df6c4d57126362d123eaf3ca/thresholds.txt) show no consistent 14-bit advantage. With the original powers, the one-rival 14 / 15-bit estimates were 2.294 / 2.207 dB at 250, 2.896 / 2.898 at 300 and 3.589 / 3.546 at 320.

For a direct comparison we used **only the 32 common seeds** at each high load. This excludes the local fill. The repeated 14-bit control returned identical messages at every shared energy. At 300 users and 3.00 dB, 049, 050 fixed, 051 14-bit and 052 blind with retry missed 43.36%, 8.52%, 2.26% and 0.92%. At 320 and 3.50 dB the same methods missed 70.89%, 24.39%, 4.92% and 2.96%. These are complete designs with different encoders and decoders.

## Running Job 051 on PBS

**The array is complete.** These commands document the [blind receiver](../052_blind_noise/stability.md) and its controls for reproduction. No separate 050 or 052 submission is needed.

After syncing the checkout, use the wrapper from the repository root. Only `submit` contacts PBS.

```bash
bash jobs/051_stalls/curves.sh plan
bash jobs/051_stalls/curves.sh smoke
bash jobs/051_stalls/curves.sh submit
```

The wrapper submits `ura051_blind` with 96 uncapped array indices and one dependent `ura051_post` analysis. Each requests one CPU, 8 GB and one hour. Each index runs ten receiver calls on one independent bank and frame seed. That gives 960 initial calls across the array, down from 9,728 plus 1,280. Each of the 480 blind calls can try one more path if the receiver detects a severe shortage. The same record supplies the original blind result and the result with that option enabled. At 20 seconds per call this would be 5.3 to 8 CPU-hours plus compilation and analysis. Wall requests sum to 97 core-hours. Runtime and queue delays depend on the cluster.

| Users | Paired frames per point | Mean Eb/N0 in dB | Control paired with the blind design |
|---|---:|---|---|
| 250 | 32 | 1.95, 2.07, 2.15, 2.25, 2.45 | Same waveform and primary receiver with variance supplied |
| 300 | 32 | 2.60, 2.80, 3.00, 3.15, 3.40 | 051 original 14 bits, one rival, supplied variance |
| 320 | 32 | 3.10, 3.35, 3.50, 3.75, 4.00 | Same as 300 |

Compare `shelf.complete.blind` against `shelf.complete.cal` at 250 to isolate the cost of estimating the noise variance. Compare `shelf.diverse.blind` against `shelf.complete.blind` to measure the conditional path at any load. The 300 and 320 supplied references use a different transmitter and receiver. Neither the extra placement bit nor the high-SNR pair post-pass is in this array.

- At 250 the array pairs with the 49th through 80th scheduled 048 frames at that load. Merge reads complete matching `dec24`, `joint`, `cascade` and `oz` sets from `results/dec48_interference/cluster/records`. The local Özates reconstruction uses true activity. All other receivers estimate it. Each reference retains its full original energy grid. A missing record excludes that entire archived arm with a message. Corruption or a missing new result stops the analysis.
- Run from the checkout or extract the archive created by `bash jobs/051_stalls/curves.sh bundle`. Keep sources fixed until merge. Workers verify the release, build private kernels and resume completed arms. Logs and records stay in `results/dec51_stalls/cluster/`. No scheduler logs go in the repository root.
- To analyse locally after completion, adjust the remote checkout path if necessary. Merge again when complete 048 records arrive. No re-submission is needed.

```bash
mkdir -p results/dec51_stalls/cluster
rsync -avz at5424@login.cx3.hpc.ic.ac.uk:/rds/general/user/at5424/home/odma-ura/results/dec51_stalls/cluster/ results/dec51_stalls/cluster/
bash jobs/051_stalls/curves.sh merge
```

The release directory contains `summary.txt`, `nodes.csv`, `curves.pdf` and `curves.png`. Summary intervals resample whole paired frames. Missing brackets remain open. Interpret cached runtimes cautiously across machines.

## Reproduction

Run from the repository root. The native Job 046 list kernel is required for the local measurements. Build it with `uv run python jobs/046_unknown_load/fast_scl.py` if absent. Workers build private libraries. Generated data, compiled libraries and PDFs stay under `results/`.

```bash
job=jobs/051_stalls
out=results/dec51_stalls
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
uv run python "$job/convolution.py"
uv run python "$job/check.py"
uv run python "$job/validate.py"
uv run python "$job/validate.py" --overlaps
uv run python "$job/gaps.py"
uv run python "$job/pools.py"
```

<details>
<summary>Generate or check the local measurements</summary>

The complete runs below are expensive. Omit `--workers 2` to audit existing panel files. Measurements create their files exclusively. Each row retains the action, failed calls, public bank, setup, time and score. The lists in [evidence51.py](evidence51.py) and grids in [panel.py](panel.py) specify the development, selection and evaluation sets.

```bash
for panel in curve range; do
    uv run python "$job/panel.py" "$panel" control --workers 2
    uv run python "$job/panel.py" "$panel" systems unaware.rescue unaware.budget --workers 2
done
for panel in curve range crowded sparse; do
    uv run python "$job/panel.py" "$panel" budget14 base.budget --workers 2
done
uv run python "$job/panel.py" sparse old base.rescue --workers 2
uv run python "$job/panel.py" range cross base.rescue unaware.dec24 --workers 2
uv run python "$job/panel.py" range order unaware.ordered --workers 2
uv run python "$job/panel.py" repeat systems unaware.matched+cascade unaware.rescue --workers 2
uv run python "$job/panel.py" crowded systems base.matched unaware.matched+cascade unaware.budget unaware.rescue --workers 2
for panel in crowded curve; do
    uv run python "$job/panel.py" "$panel" old base.rescue --workers 2
done
uv run python "$job/panel.py" sparse all base.dec24 base.matched new.matched+cascade unaware.matched+cascade unaware.rescue unaware.budget --workers 2
uv run python "$job/panel.py" fresh checks new.matched+cascade new.patch unaware.matched+cascade unaware.patch --workers 2
uv run python "$job/panel.py" dev convolution unaware.one unaware.all --workers 2
uv run python "$job/panel.py" dev reliability unaware.learn unaware.force --workers 2
uv run python "$job/panel.py" dev layout adjacent.one opposite.one --workers 2
uv run python "$job/panel.py" dev rank paired.one individual.one --workers 2
uv run python "$job/panel.py" dev detector unaware.fast unaware.single --workers 2
uv run python "$job/panel.py" dev pools isolated.condition mixed.condition --workers 2
uv run python "$job/panel.py" dev timing unaware.one unaware.compiled unaware.fast --workers 2
uv run python "$job/panel.py" dev select unaware.condition unaware.stronger --workers 2
uv run python "$job/panel.py" rank confirm paired.one adjacent.one unaware.one --workers 2
uv run python "$job/panel.py" prefix matched original.budget --workers 2
for panel in dev timing rank curve original range repeat crowded sparse fresh standalone prefix; do
    uv run python "$job/evidence51.py" "$panel"
done
```

For the local diagnostics, `replay.py` and `inspect_saved.py` need the archived 050 outputs. The historical check uses archived 049 actions. For existing records, drop `--measure` and omit the worker count on `light.py`. The launch, retention, replay and inspection scripts only create new records.

```bash
uv run python "$job/launch.py" 2
uv run python "$job/retention.py"
uv run python "$job/tagged.py" --measure
uv run python "$job/light.py" 2
uv run python "$job/light.py" --certify
uv run python "$job/light.py" --certify --light
uv run python "$job/replay.py" 2
uv run python "$job/calibrate.py"
uv run python "$job/inspect_saved.py"
uv run python "$job/inspect_saved.py" --repair
uv run python "$job/recheck.py" --measure
uv run python "$job/recheck.py" --measure --history
```

</details>

Build the illustrated report and standalone research map from the same source after auditing the local curves.

```bash
uv run python "$job/figures.py"
mkdir -p "$out/build"
pdflatex -halt-on-error -output-directory="$out/build" "$job/report.tex"
pdflatex -halt-on-error -output-directory="$out/build" -jobname=research-map '\def\MapOnly{1}\input{jobs/051_stalls/report.tex}'
cp "$out/build/report.pdf" "$out/build/research-map.pdf" "$out/"
```

<details>
<summary>Experiment ledger, in UTC</summary>

**19:10. Why does cancellation stop?** On the 12 saved 050 fixed-bank trials of the fixed allocation at 320 and 3.50 dB, the three final severe failures recovered only 14, 40 and 41 correct messages in the first search with 0, 3 and 4 extras. The later stages ended with 15, 15 and 21 extras. Replay the initial and extended list decisions on these 12, plus the 12 corresponding 300-user records. Inspect competitors on the *same placement*, including paths failing the CRC. Compare a word's evidence against silence and against a structured active alternative. No labels go to the decoder. These observations, all previous local records, and all conditional replays are development data.

**19:14. Fresh controls.** Hold out seeds 5101001–5101020 with [250,250,249,250,250,250,251,250,250,250] repeated twice, and 5102001–5102040 cycling 225,250,275,300,320. Reserve these for evaluation only. Reuse the local 050 centidB brackets at 250 for DEC-38 +24, 048, 049 and the 050 fixed transmitter. Use 2.20 on the neighboring counts. The transfer panel uses 1.90, 2.20, 2.50, 3.00 and 3.50 dB in that order. Every decoder observes the same real noise and message bits within each seed, while the code and placement can differ between transmitters. Do not read the scores for selection. Further checks will include repeated banks, a budget ablation, silence and sparse loads. The user added cleanup of stale files and consolidation of active documentation, and asked to check assumptions against the actual paper and strengthen underexplored rows of the research map.

**19:17. Residual tests.** The first 24 traces reproduced every final output and all calls. Among 149 wrong signed proposals clearing the blank score, 145 were on a transmitted placement. A likelihood against blank is weak protection against these errors. Test a post-selection score on saved final actions. At a correct word the residual after complete correct cancellation is physical noise. A wrong word can leave structured opposite signs at the same sites. Measure one-sided evidence, and how it degrades if a few other accepted and missed words contaminate the residual. Evaluate the 050 fixed powers on the information, fresh, fixed and local curve panels, with unseen labels attached after scoring. Explore a correction on the same placement first. Separately address failures to start.

**19:19. Exact signed convolution.** The 048 receiver marginalizes one signed rival explicitly on each channel use. Other rivals enter through two moments. Preserve its complete search, order and shortlists, but convolve *every* signed shortlisted rival on each site with a common Gaussian background for the rest. Each power group needs only an integer signed sum. This keeps each per-site likelihood exact under the local independence and Gaussian-background assumptions. Estimate the change in first-pass successes before changing the launch procedure. Compare on 24 common fresh development frames (5100101–5100124, cycling 250/2.20, 300/3.00, 320/3.50).

**19:21. Full receiver comparison.** On 24 first passes the all-signed convolution yielded 48.5 vs 47.125 correct at 250, 24.875 vs 21.875 at 300 and 14.25 vs 13.625 at 320. Evaluate both full receivers on these same 24 draws. The low-activity route stays unchanged. No win follows from first-pass counts.

**19:24. Polar construction and retained lists.** The 15-bit transmitter keeps the same first 22 information bits in a length-128 constituent as Job 048. Use the actual rank-22 decomposition to enumerate the exact best L left paths under independent incoming LLRs with a free right half, optionally conditioned on the physical first sign. Compare the mass missed by standard SCL and seed its ordinary right traversal from the exact left list. This tests a source of irreversible pruning. Check against exhaustive physical enumeration and ordinary kernel replay. Distinguish optimal left retention under an auxiliary prior from any complete-decoder gain. First screen on the prior 24 development observations and use the same guarded signed demapper.

**19:29. Testing false proposals.** Use the 24 traced frames as the only supervised training data. Logistic regression with a weak ridge term estimates the probability of error given candidate evidence against the auxiliary active placement, log list mass and rank, the blank score and search width. Train on candidates clearing the existing blank check. Report grouped validation by frame. A 1:4 tradeoff on the two classification mistakes would withhold proposals at 20% estimated error. Freeze that rule on the 24 fresh development seeds, replacing just the signed acceptance step of all-rival demapping, and test the known first sign separately. A risk score observed under one policy may change its own distribution once deployed.

**19:31. Structured interleaving.** The earlier comparison shuffled sites at random. Keep the 15-bit supports, powers, chip magnitudes and CRC16 exactly fixed. Under independent zero-mean Gaussian rival channels let r denote the squared reliability of each site's posterior sign mean, averaged over observations. Rank sites by the public mean squared activity on them. The auxiliary score for observing a pair product is the product of the reliabilities. The known sign has reliability one. Put the fixed sign on the worst site and pair the remaining sites in descending adjacent pairs with this one. This maximizes the sum of pair reliabilities. Reverse the objective for the second control. These are offline layouts. Compare against sorted placement with full one-rival review at the same three development loads. No claim that maximizing pair reliabilities optimizes the polar code.

**19:36. Bounded detection.** Test the expensive leave-one-placement refinement on all 32,768 placements. For each common amplitude precompute a quadratic in the relative precision increment r caused by self removal. For r at most 0.002 the sum of positive score overestimates is at most 255 × (4.5/e³) × 0.002³, below 4.6e−7, uniformly in received field. Evaluate the fixed chip and larger ratios directly. Refine the whole ambiguity set at the shortlist boundary, then fit the power intercept with all masks. Compare with exact numerical scores, the calibrated odds, ordered shortlists, operational actions, exact compiled evaluation and costs. This bounds one refinement, not the later feedback trajectory.

**19:38. Checks before complete timing.** For B100 at 250, 300 and 320 the ordered queue of 271, 317 and 325 placements agrees completely, with 89.79–92.51% of terms taking the quadratic route before boundary replay. Maximum observed score error 2.33e−8. Worst absolute change in fitted probability 3.63e−9. Recomputed individual channel marginals by enumerating states using all 32,768 physical masks, including after cancellation. Check full actions against the 24-frame one-rival control. Also separate conditioning the first sign and jointly summing signed rivals.

**19:40. A correction rule.** For each reported packet test the sum of positive parts above one on the 255 variable sites, scaled by the larger of the thermal and sample residual standard deviation. The Markov cutoff with the exact Gaussian moment generating function and 320 tags is 46.617 for family risk 0.001 under a fully correct action. On 288 saved 050 outputs 141 of the 148 flags were wrong, none among the most severe failures (at least 80 misses). Seek a rigorous extension under contamination. First test width-128 same-prefix replacement when a flag fires and the total squared residual strictly decreases. Keep the output length unchanged.

**19:44. Sign of the interference channel.** For a binary target of amplitude a, fair independent rival signs, optional independent thinning and a Gaussian background, does one zero threshold always make the Bayes decision? Conjecture and proof approach: exactly when the distinct possible amplitudes divide a and form a chain under integer divisibility. Sort increments largest first. A walk ending above a hits a exactly, so reflect the suffix. If a/b is noninteger, use ceil(a/b) copies. If b>c both divide a but c does not divide b, use a/b−1 copies of b and ceil(b/c) of c. A largest-endpoint mixture peak then lacks its reflection. Test independently on rational alphabets, characterize finite noise for the actual designs and compare complete observations with the likelihood constrained to preserve polarity. The symmetric channel and the posterior with biased sign messages differ.

**19:45. Stronger likelihood theorem.** For arbitrary independent priors on finite interferer alphabets with repetitions and target shift Δ, uniform monotone likelihood ratio holds exactly when all positive within-alphabet gaps divide Δ and form a divisibility chain. For a discrete two-by-two minor, sort a *pair* of configurations by absolute coordinate differences with fixed tie order. The signed difference path from 0 to beyond Δ must hit Δ. Swap coordinates up to the first hit, an injection preserving product weight. Gaussian convolution preserves the minors. Necessity uses fair two-point subalphabets at the failed gaps as in the preceding witness, centered if necessary. With ternary rivals at amplitudes b the gaps are b and 2b, so adjacent distinct amplitudes must have even integer ratios. This is stronger than a claim about symmetric sign decisions. Check by a separate exact polynomial expansion of the minors, explicitly quantify the finite-noise witness and test a receiver restriction in which only disagreements with ordered evidence are changed.

**19:45. Frozen evaluation, before opening any controls.** Primary `unaware.rescue` uses the radius 0.002 detector, full signed short-list convolution, known first sign for signed lists, unchanged CRC and blank guard, then one same-prefix correction pass. If final excess energy exceeds 80 packet units, run the original unconditioned one-rival rule with the same bounded detector from scratch and keep the lower residual norm. This is motivated by disjoint failures on the initial 320 development records. `unaware.budget` gives the one-rival receiver the same detector, sign constraint, correction, retry opportunity and selection rule. Both include total elapsed time and every call. Store the first action and all substitutions implicitly, so both additions can be ablated without independent noise or search. Compare both on curve and range, the primary on the repeated dictionary against 050, and both with the four references through the sparse panel. No adjustment after opening. Local dB intervals use whole-frame resampling. Reserve the cluster for precision.

**19:46. Exact finite-noise comparison.** For one ternary rival of amplitude b at most 2a the log likelihood ratio about its bias-shifted center is odd. Its derivative has the sign of a quadratic in cosh of the shifted field, increasing on [1,∞). Thus a negative central derivative is necessary and sufficient. Pool the reversed region to the central value for a minimax uniform monotone approximation. `unaware.ordered` will differ from `unaware.budget` only on these signed one-rival chips. Preserve the original blank test for the candidate and count opportunities for a changed list. This is an ablation of the one-rival control. The primary all-rival method and budget remain frozen.

**19:49. Transmitter interaction.** On the same eight seeds per load at 225–320 add `base.rescue` and `unaware.dec24` so the original 14-bit and fixed 15-bit transmitters each face both blind DEC-38 and the primary receiver. Add one-rival monotone ablation `unaware.ordered` on that same range panel. The 049/050 controls use their own fixed powers as originally declared.

**19:50. Physical construction and price.** The exact checks expanded 92,484 two-by-two minors on 461 lists of alphabets. Independently enumerated missing subset sums for 1,104 shift and gap sets, with 1,035 failures. Direct mixture likelihoods and a numerical minimax calculation agreed on 384 one-rival channels. Every variable site of a packet must avoid larger-amplitude data rivals for uniform monotonicity. Minimize the maximum expected inverse ratio from thermal noise and *variable* rivals on variable chips. Balance integer degrees per disjoint class pool and choose sizes by exact minimax allocation at design K=250, 2.20 dB, kept public for every load. Place the known sign at an unused coordinate of its class pool in each packet. Test this permitted layout side-by-side with a similarly balanced mixed design. Charge the fixed chip and all overhead in operational tests.

**19:53. PBS and documentation checks.** Job 051's uncapped 464-index array compares the four historical controls with the two frozen receivers on 34,272 decisions. A local fake scheduler exercised both shell calls and the dependency, and the extracted bundle ran the worker twice, verified all six cached records, merged the small test and exercised plotting. Both new paths also ran from the bundle at 100 users. No submission. Job 050's plan still returns its prior release. Checked the links from the five documentation entry points and conserved older results. Removed stale bytecode, Finder metadata and empty historical stderr only. The empty Python package marker is intentional.

**20:00. Timing and ablations.** The compressed detector preserved all actions and list calls on the 24 development trials. Separate concurrent runs cost 28.53 s mean with compression and 25.62 s without. Local CPU load differed. Time `one`, `compiled` and `fast` together in randomized order within each development frame. The signed interleaving comparison is complete. The original, adjacent and opposite layouts missed 2.35, 3.60 and 3.35% at 250 and 32.42, 40.78 and 24.61% at 320. The receiver stays on the original sorted layout.

**20:03. Frozen residual test on independent controls.** Of 148 flags in the 288 saved development actions, 130 led to a swap. Every swap replaced an incorrect copy by a transmitted one. Misses 5037 to 4907, false copies 470 to 340. Apply the identical rule to every completed fresh control frame from the range and curve experiments, reusing the actual preceding action and charging its full setup, time and calls. No restart in this separate ablation. Re-score at 250, preserve correlated seeds and inspect changes across loads. The operational comparison of the frozen systems already includes the check and retains their pre-check decisions.

**20:05. Explain the isolated design.** On development frames 5100101–5100124 compare the fixed, balanced mixed and balanced class-isolated banks with an oracle restricted to the tagged packet's 256 sites. Reveal the true active placements and every other packet whose variable projection on those sites is rank deficient. Test the rank directly over GF(2). Measure the resulting exact product-channel information density, an information-spectrum bound and CRC-list success before cancellation. Average over actual tags by class, acknowledging dependent tags. A decoder using outside samples can do better. This diagnostic cannot be used as the blind receiver's performance.

**20:18. Extension of the end check.** Frozen 051 reached 2.1201 dB and blind 049 reached 2.1207 on the paired bracket. The simple end check on 528 held-out control decisions made 110 swaps in 30 of the 60 independent seeds, all beneficial. False copies across this deliberately heterogeneous set went from 912 to 802, with 76 swaps on 049. It costs 0.085 seconds on average. Test whether the missed opportunities can be recovered by issuing at most twelve further calls on the most suspicious words, with a simultaneous one-sided Gaussian projection guard over every possible competing payload on a true placement. Allocate a further 0.001 to this check. Freeze it before replaying 049's historical primary, repeat, lower and range actions for the original 15-bit bridge configuration. Those records predate 051. Use their true frame seeds and full parent costs. Perform no optimization on those actions. The cluster will include one of the inexpensive checks on 049.

**20:27. Keep the 12-call extension on 049.** Checks on 964 historical actions from 148 seeds corrected 151 errors with the first rule and 172 with the extended rule, with zero observed detrimental swaps. False copies 952 to 780, averaging 0.120 seconds extra. The 64-frame primary K250 crossing changed by 0.0042 dB. Reuse each full E049 parent and charge its cost. Include this as a seventh system on the cluster. For a fresh test freeze 24 entirely new 250-user seeds 5106001–5106024 at 2.10 and 2.15 dB for 049 and the extended post-check. Apply the same post-check to the 050 fixed system and its parent there. Keep this separate from the original dB comparisons.

**20:30. Thin traffic.** On ten sparse trials at 2.20 dB the inherited scan missed 2/20 and 3/40 at K=2 and K=4. In an independent test keep the observation-only light/heavy route, and use the 050 transmitter. Compare the original scan to a matched Gaussian test that protects every legal message simultaneously, applied to the best mask or to up to four on a failed attempt. The heavy route in all three arms is exactly 050. At 2.20 dB use eight public banks with twelve new trials per load and bank at 0, 1, 2, 4 and 8 users. Use a further four banks times eight trials at 1.60 and 2.80 dB on 1, 2 and 4. All stages charge creation of the dictionary and failed lists. This extension is separate from frozen crossings.

**20:34. Increase high-load precision.** On one fixed bank, 050 to 051 moved 10.0 to 0.92% at 300 and 10.62 to 0.43% at 320. A single failure dominated each difference. Add 24 fresh dictionaries per load at 300/3.00 and 320/3.50 dB, then eight draws per load on two more fixed dictionaries. Use seeds 5110001–5110080, fixed banks 5110991 and 5110992. Compare 048, 050, one-rival budget and all-rival 051. Preserve the first eight trials and one-bank results. Give the fresh replication separately and combine into 32 independent frames per load for paired uncertainty. Show every reused bank separately. No parameter changes.

**20:35. Check the original transmitter.** At 250/2.20 on the 8 new frames, DEC-38 +24 to 051 reduced misses from 40.50 to 9.60% with the original 14-bit profile, versus 34.95 to 3.10% on the fixed 15-bit profile. At 300 and 320 the 14-bit version of 051 looked especially competitive. Evaluate that same receiver on the 14-bit bank for the 80 new crowded frames and the original K250 paired curve (through 2.50 plus higher nodes if needed). This is a secondary analysis after the initial arms were seen. Keep the primary inference unchanged.

**20:47. Finite overlap criterion.** For a fixed list of alphabets, select zero or one positive gap per coordinate. Conjecture the exact universal rule is that any selection summing above the target shift D contains a subcollection summing to D. Equivalent to every descending positive sublist reaching D without overshooting it. Induct over signs to justify the same walk for a pair of configurations. After a negative first step of magnitude d, the tail must reach D+d. For every long enough positive tail sublist it first hits D−d and D. Delete the intervening block of weight d and apply the D rule to the remainder. An exact finite test should allow nondividing amplitudes at low overlap. Check against separately expanded minors and signed paths, then quantify at the observed packet powers.

**20:50. Finite noise matters.** Among 1,827,789 initial all-rival chip queries with only variable rivals, all 14,036 negative numerical slopes had a stronger rival. Zero among 529,364 whose first possible obstruction requires two. For a fixed noise variance and any number of rivals one can reduce a negative derivative to two symbols per rival by preserving the likelihood ratio in a linear program. For two rivals no stronger than the target, centering and comparing the derivative numerator at reciprocal odds shows it is minimized in sign by fair binary subalphabets at zero. Compute the tight operating boundary and verify against numerical Gaussian sums on the 050 table.

**20:52. Confirmed finite-noise boundary and operational check.** The first reversal allowed by the two-rival test for no stronger rival is just above 5.2774 dB on the strongest target. It is 7.6429 on the middle target. All 186,230 two-rival queries in the second category were protected. Checked 17,150 binary schedules, 4,940 finite alphabet lists/shifts and numerical Gaussian witnesses, 128,835 independent polynomial minors on the admissible lists and 36,864 arbitrary prior/sample combinations just below the two thresholds. For the full receiver, fresh checks on 24 new paired 250-user seeds at both 2.10 and 2.15 corrected 17/75 false copies with 049 and 9/78 with 050. No harmful replacements. The standalone run agreed with the shared-parent route on one nontrivial action for each design, including calls. In rotated timing with the one-rival receiver, bounded detection reduced mean cost from 25.50 to 22.27 seconds without changing any of the 24 decisions or list counts.

**20:53. Select stronger rivals.** All 14,036 negative initial slopes have at least one stronger rival. For each signed query keep only strictly stronger rivals discrete and put the remaining shortlisted messages into the Gaussian background with their own fitted means and variances. This is an approximation even when the true likelihood is increasing. Test full outputs before the post-check on the same 24 development frames with the known first sign and bounded detection. Include full signed convolution with the same setup, rotate the evaluation order and keep the frozen curves unchanged. Independently check against brute-force marginalization after cancellation.

**20:57. Address the remaining interleaver question directly.** Earlier random and energy-based shuffles did not target the actual parity rank. Keep the adjacent reliability pairs, including which site holds the fixed sign, and sort whole pairs using the physical generator. For any threshold exposing the h best variable sites, put an independent basis of 22 pair products first and simultaneously 63 independent right signs modulo that basis. This would attain min(85,h,22+floor(h/2)) payload dimensions at every h among these paired layouts. A second layout can optimize individual payload rank at all h with no pairing restriction. Verify all 256 ranks against the actual polar and CRC generator and compare complete one-rival receivers on the same 24 development frames. A hard erasure proxy need not improve noisy decoding.

**20:58. Keep one same-transmitter arm on the cluster.** Include 051 on the original 14-bit waveform. This directly isolates the receiver against DEC-38 +24 and 048 across loads. On 24 extra fresh dictionaries it had 3.82% misses at 300 and 5.05% at 320, with one severe failure each. Eight arms total including the existing references, both 051 variants on 15 bits and 049 with the final check. The rest of the screens stay local.

**21:02. PBS verification.** Release bc0086fd2ca92ae8f7e3d8734181fe621a7f4de2ee09a68891eb5857fa0a29ec. A portable source extraction, mock qsub, two invocations of array index 355, full eight-arm readback and merge, synthetic plot and two heavy 100-user records passed. The array covers 45,696 actions from 464 seeds. No real submission. The same module and uv environment must be available on the cluster.

**21:02. Secondary 14-bit control.** The original 14-bit waveform remained competitive on the 24 new crowded frames. Before interpreting it as a receiver gain evaluate the same 051 search, final check and retry with a single signed rival there. Use the existing 250-user curve, five-load transfer and expanded crowded seeds. Run the 14-bit all-rival system on the same idle and sparse seeds as well. These are secondary analyses. Keep the original winner comparison and Job 051 cluster set fixed.

**21:05. Assumption sensitivity on paper.** The physical experiments retain known thermal variance. As a diagnostic only, calculate what the existing idle-probability proof certifies when the supplied variance is slightly low. In both scans the heavy-route probability and the union bounds can be evaluated exactly as functions of the ratio of actual to supplied variance. Quantify the shift in noise-subtracted energy relative to the load estimator. This assesses the next assumption without changing any scored receiver.

**21:05. An observation-only warning and a weaker assumption for idle protection.** Use the angle between the received vector and the waveform sum of the returned action. Under silence the direction is uniform on the sphere at every positive Gaussian noise variance. Pay for every unordered multiset of the returned length L and mix lengths with mass 1/(L(L+1)). Allocate 0.0002 total for parity with the existing scan. Check this fixed rule on all completed primary 051 outputs for the curve, sparse, transfer and repeated-bank panels, with severe misses and false among flagged outputs. It is a diagnostic and separate abstention experiment. Decoding still uses the supplied variance. Preserve the main actions.

**21:11. Silence is distinguishable from completion.** At nominal 2.20 dB the 15-bit idle upper bound reaches 1% if actual noise variance is 1.0272 times the supplied value. The new multiset-angle test requires no noise input and retains every action on 262 decisions, including nine severe nonempty misses. One further severe action was already empty. It protects against nonempty answers under spherical Gaussian noise alone at any scale, without establishing success on active frames. Extra cost 0.044 seconds on average. Also check it on the larger thin-traffic bank sample. The complete 051 receiver still uses calibrated variance. In the full all-signed comparison keeping only stronger rivals discrete moved misses from 2.45 to 2.05% at 250 but 22.73 to 53.20% at 320. Reject that shortcut.

**21:19. Independent rank check.** At 43, 85 and 126 visible variable sites, ordering pairs by joint bases attained payload ranks 43/64/85 versus natural adjacent order 37/61/73. At 320 users misses fell from 40.78 to 11.21% in the eight development frames. At 300 they rose from 7.46 to 20.00%. Use 16 new seeds per load at 250, 300 and 320, 5112001–5112048. Compare paired.one, adjacent.one and unaware.one under the unchanged single-rival receiver. Keep separate from all previous results. Test the pairing hypothesis, not a new headline crossing.

**21:28. Same-transmitter energy.** On the original 14-bit transmitter, the seven-point K250 grid gave 2.2383 dB for 051 and 2.2480 for the matched one-rival control. The gain against blind DEC-38 +24 was 0.3777 [0.15, 0.50] dB and against 048 it was 0.1668 [0, 0.30]. The extra transmitter change accounts for 0.1183 [0, 0.30] of the 0.496 overall dB difference against DEC-38. The latter combines prefix and power. On the first 8 plus 24 extra independent crowded frames, 14-bit 051 missed 3.11% and 3.89% against 10.20% and 10.88% on the 15-bit fixed version. Interpreting the one-rival control and repeated dictionaries separately.

**21:29. Final array release.** Adding the independent local rank schedule to panel.py changed the source hash only. Re-ran the isolated bundle, mock PBS checks, two sparse invocations, merge, plotting and heavy decoding checks with release f12420c4a53f9940ef5f0b6226bb47767ddbfbef0309eb67f147c01503659719. The 050 manifest remains d3260f6751d73820fca01afea46333e29534f744f5fe80aa7eb01772188c6b9d. No submission.

**21:34. One additional control justified by the 14-bit results.** The 14-bit one-rival control tied the all-rival version at 300 on 32 frames and missed 1.66% versus 3.89% at 320, with 0 vs 1 severe failure. The overall difference at 320 has a paired interval touching zero. Keep both controls on each transmitter to distinguish the extra search from the interference likelihood. This supersedes the provisional eight-arm array. The nine-arm comparison uses 51,408 decisions, the same number as 050. Also measure the one-rival control on the 66 sparse trials.

**21:36. Nine-arm release verified.** Release 872e4deaa27ef62549e93d921b51a60ce6723b2134e986e37150b522ee4f70ee passed the isolated extraction, mock qsub, resumed sparse worker, merged readback, synthetic plotting and all four heavy 051 routes. The local 14-bit sparse comparisons returned nothing on ten idle trials. With one explicit rival they missed 2.50, 2.50, 4.17 and 4.00% at 50/100/150/200 in the four-frame screens. The denser 14-bit gains need the paired cluster curves.

**21:41. Interleaver confirmation.** Sixteen fresh frames per load. Sorting pairs by joint rank took ordinary adjacent misses from 4.75/6.92/25.88% to 2.60/22.33/13.44% at 250/300/320. Original sorted placement gave 2.75/1.48/32.36%. Worsening at 300 rules out broad adoption. The sharp rank statement on the actual polar/CRC generator holds at every erasure cutoff. The hard-erasure model cannot predict noisy performance by itself.

**21:44. Mathematical stopping condition met.** The finite and repeated alphabet criteria characterize likelihood order with explicit counterexamples. The two-rival test gives sharp limits at the measured noise levels. Independent coefficient expansions and numerical Gaussian witnesses check the proofs. Complete B100 runs show the operational cost of enforcing order by placement. The erasure-optimal interleaver, the silence test and the same-placement correction each have a narrower scope. The report identifies related work and leaves priority open. The 0.30 dB goal over the strongest blind comparator remains unmet. Take the 14-bit controls and the 049 correction to the nine-arm paired comparison. Stopped within the four-hour budget after completing the planned panels, report, research map and local PBS checks. No real submission.

</details>
