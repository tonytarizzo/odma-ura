# Job 052 · What can a single frame tell us about noise?

Run window 14 December 2026 23:40 to 15 December 03:40 London. Single synchronous real AWGN observation, constant unknown variance per frame, coherent unit gains, no prior frame, no count, no per-frame tuning at any terminal. Public maximum 320. IID uniform 100-bit messages, 30,000 samples. Normalize the **design mean energy per active packet** to one. The noise scale, message draws, design-independent random seeds and active count belong to the evaluator. Report missed copies, false fraction among returns, probability of nonempty output at zero, severe stalls and costs including setup. Measure peak packet energy, peak chip energy and concentration at the receiver separately.

Calibrated 049 on its 15-bit transmitter is the primary comparator around K=250. Also check the original 14-bit profile at crowded loads. Primary early success criterion is a loss at the 5% misses and 2% false reference of at most 0.10 dB, paired grid-aware upper endpoint at most 0.20 dB, with fresh matched evidence, sparse to crowded transfer, no material false-output regression, roughly <=2x mean and p95 with a reason for extra work. Thresholds are guides. A scoped mathematical result with independent checks and full receiver evidence can also justify an early stop.

[Eighth study and fixed-design checks](stability.md) · [Cluster commands](../051_stalls/README.md#running-job-051-on-pbs)

## What changed

**Use one fixed sign to measure two unknowns.** The first polar sign is always positive. Place it at one of nine sites reserved within the frame. Each packet still occupies 256 samples. The seven energies in increasing prefix order are 0.69000, 0.76082, 0.88690, 1.03391, 1.20529, 1.40508 and 1.63799. The weakest third is split across three measurement sites. Each higher energy has one. A terminal knows its report and the public configuration only.

For each measurement let $U_j$ be its received value and $a_j$ the chip magnitude for that site. Write $Y$ for the other 29,991 samples. The raw estimates are

$$
\widehat K = \sum_j U_j/a_j,\qquad
\widehat v = (\lVert Y\rVert^2 - 255\sum_j a_j U_j)/29991.
$$

This subtracts the actual data-chip energy in expectation for every prefix tuple, including repeated placements. It leaves random collision cross terms. The receiver floors small values at one Gaussian energy standard deviation of the received data, logs the constraint and uses the estimated variance for all search steps. One fixed public bank can serve every load. Independent experimental banks measure variability across designs.

**What the mathematics adds.** On two 32,768-row banks the placement constraints rule out *any* quadratic estimator of either unknown that is unbiased at every variance and placement tuple on ordinary 049. With nine sites the displayed raw estimates minimize the covariance of the pair in that class, under both 049 powers and the seven levels. The [proofs](meter.tex) include exact finite rank checks, a separate one-site optimum even for nonlinear pilot readouts, the coherent energy tradeoff, an ideal cancellation bound and a scale-free check before spending a second search. These results do not establish global optimality of the code or decoder. [Counting shared preambles](https://kclpure.kcl.ac.uk/ws/portalfiles/portal/51707957/Binder1.pdf#page=7), [analog sums](https://arxiv.org/abs/1210.2967), [quadratic unbiased estimation](https://www.sciencedirect.com/science/article/pii/0047259X71900194) and [unknown-activity URA](https://arxiv.org/abs/2202.06365) have prior literature. No priority claim.

## Results at 250 users

**Cost of estimating the variance alone.** On 32 fresh paired frames per node the required mean Eb/N0 was **2.199 dB** versus **2.201 dB** with the variance supplied. The estimated cost was −0.00145 dB, paired grid-aware 95% interval **[−0.08, +0.13]**. Both first passed the 5% miss and 2% false references at 2.25 dB. There, blind missed 1.66% with 0.32% false, calibrated 2.05% with 0.48% false. Blind mean/p95 times including setup were 13.13/30.88 seconds versus 12.81/28.89 on this laptop. Across all 224 decisions the corresponding times were 21.88/52.04 versus 21.49/49.62. The opening variance had 3.21% mean absolute relative error.

**Cost of changing the entire system.** The first 48 paired 048 seeds give the following separate comparison. All receivers estimate activity. Positive savings favor 052. The saved 048 controls use calibrated variance. Do not compare laptop seconds against cluster seconds.

| System | Required dB | Saving with 052 and paired 95% interval | Miss / false at 2.20 dB |
|---|---:|---:|---:|
| DEC-38 +24 | 2.653 | 0.481 [0.32, 0.61] | 45.20% / 1.64% |
| 048 | 2.399 | 0.227 [0.08, 0.39] | 17.77% / 0.84% |
| 049 | 2.114 | −0.059 [−0.20, 0.19] | 3.18% / 0.66% |
| 052, both unknown | 2.172 | — | 4.09% / 0.66% |

The reduction against DEC-38 includes more placement bits, a different transmitter, higher maximum energy and a more expensive search. At 2.20 dB the 052 sum of list calls weighted by list width is about 1.43 times 049. This proxy excludes scoring and setup. The [published Gaussian point](https://repository.bilkent.edu.tr/server/api/core/bitstreams/8f945603-60c8-4ac2-bbf3-ce194fce9025/content#page=4) near 2.70 dB and the 3.236 dB membership crossing of the local known-count reconstruction are separate references. The [authors' code audit and first-round check](reference.md) found a different multi-antenna experiment in the supplied archive.

**Count and output length.** On the fresh panel, 76 of 224 decisions spent a second search after a one-sided Student check. It changed 35 outputs, lowering misses on 34 and tying on one. Total misses fell from 6,273 to 5,598 and false copies from 638 to 520. The largest benefit was at 2.07 dB, 15.43% to 11.40% misses. The miss-only crossing moved 2.209 to 2.199 dB. This is a secondary replay on 32 independent frames. The test bounds the joint event of a correct initial action and an unnecessary retry by 0.001. Returning the nearest measured count would be a different decision.

**Recognizing a failed frame.** A separate 99.9% count interval uses the original data norm. Its coverage applies even to a partly wrong answer. If the lower endpoint exceeds the list length, the difference lower-bounds missed copies on the coverage event. The upper endpoint gives the analogous bound on false copies. This identified 108 of 188 individual decisions above either error reference, with no alerts on the other 708. At 225–320 users it identified all 42 severe failures, including all five at 320. It missed the three severe cases with just one or two senders. This is a retrospective diagnostic on 896 correlated decisions. The per-frame guarantee comes from the [Student bound](meter.tex). It gives no upper bound on errors in an unflagged list.

## Transfer and energy constraints

The [research map](../../results/dec52_blind_noise/research-map.pdf) and [full report](../../results/dec52_blind_noise/report.pdf) are generated locally. All entries below are mean miss / false percentages. Each comparison uses 24 independent frames at one fixed energy. Do not combine the best entries into one operating curve. Devices cannot see the current load.

| Users and dB | 051 original, supplied | 052 capped, blind | 052 seven levels, blind | Same, supplied |
|---|---:|---:|---:|---:|
| 225 at 1.90 | 12.76 / 1.05 | 5.91 / 0.57 | 6.54 / 0.90 | 6.24 / 0.67 |
| 275 at 2.50 | 5.74 / 0.78 | 1.58 / 0.43 | 3.30 / 0.99 | 4.98 / 1.10 |
| 300 at 3.00 | 4.11 / 0.71 | 20.47 / 6.01 | 6.68 / 1.52 | 8.99 / 2.10 |
| 320 at 3.50 | 3.28 / 0.59 | 45.99 / 14.06 | 16.35 / 4.95 | 13.87 / 4.00 |

The two 15-bit blind transmitters keep the mean at one. The seven-level peak is 1.63799 per packet or 0.006398 per occupied chip. That is +0.56 dB in peak relative to 045 and +0.74 dB relative to 049. Re-solving the upper stages under 1.44003 gives six distinct powers, with the top two groups sharing an energy. The 250-user result reverses the crowded ranking. On the same 32 fresh frames the capped version reached **2.098 dB** versus **2.199 dB** with the higher peak, a 0.101 dB advantage [0.00, 0.23] in a secondary comparison. Neither the capped nor the seven-level results isolate the effect of clipping an existing waveform.

At 320 users the seven-level blind receiver missed 1,256 reports. Five severe frames accounted for 1,224 of them, four also severe with supplied variance. Estimating variance cost 2.49 percentage points of misses [−0.63, 8.16] on this load. The opening count's raw mean absolute error was 2.02 before clipping at 320. The output length error averaged 47.63. Mean/p95 time was 35.48/92.86 seconds versus 31.33/83.54 for the matched calibrated receiver and 14.77/24.61 for 051. High-load transfer and long tails still fail the broad goal.

At 2.20 dB both main receivers returned nothing on 32 idle trials. Each missed 1/32 singletons and 2/64 reports at two users. At 4, 10, 50, 100, 150 and 200 users, blind misses were 0/128, 2/320, 0/400, 3/800, 10/1,200 and 18/1,600. These checks reuse eight public banks. The 0.02% bound under Gaussian silence comes from the 051 angle test, independently of the small idle sample.

### Returning to the original three powers

Keep the original 14-bit prefix and packet energies, move one sign to one of nine sites, and run the 052 count estimate, projected search and review. This follow-up used the same frames after seeing the 051 and capped controls. At 250 it required 2.332 dB. Seven levels saved 0.133 dB [0.00, 0.33] with 73 of 10,000 resamples censored. At 320 the direction reversed. Seven levels missed 10.05 points more [0.47, 21.82]. The blind 14-bit receiver took 18.45/50.80 seconds mean/p95 there, still just over twice the 051 p95.

| Users and dB | 14-bit 052 supplied, miss / false % | Same, estimated | Change in misses from estimating variance, points |
|---|---:|---:|---:|
| 225 at 1.90 | 12.33 / 0.75 | 13.52 / 0.80 | +1.19 [−0.83, 2.91] |
| 275 at 2.50 | 5.02 / 0.60 | 4.03 / 0.56 | −0.98 [−3.68, 0.58] |
| 300 at 3.00 | 3.49 / 0.48 | 6.14 / 0.90 | +2.65 [−0.26, 8.04] |
| 320 at 3.50 | 6.84 / 2.03 | 6.30 / 1.51 | −0.53 [−7.04, 5.47] |

These intervals are wide. The relative performance of the three fixed designs changes with load. Neither prefix length nor peak alone explains these differences.

### Receiver peak

The transmit limit does not determine the receiver's amplitude range. Consider a 0.1% chance of any sample exceeding range in a frame, from zero to 320 users and for mean Eb/N0 of at least 0 dB. On bank 5201900, ±1.615 suffices for ordinary 049. Seven levels with the nine measurement sites need between ±4.345 and ±4.347, more than 2.69 times as much range. Using the older peak with six levels still needs about ±4.17. A fixed 0.37 gain on just those nine samples after channel noise brings the seven-level upper bound to ±1.609. These are [probability bounds](meter.tex) for a synchronized ideal channel. An independent convolution of the exact multinomial pilot law gives ±4.34590 for the nine samples alone at 320 users and 0 dB. No hardware, switching transient or quantizer was simulated.

## A separate high-SNR correction

On a perfect count action the inherited Gaussian approximation models unused search slots as remaining signal. In the centered approximation with six free slots, the expected score favors duplicating a weak packet above 19.72 dB. At the true support and with supplied variance, the implemented objective favored some duplicate on 0/32 frames at 10 dB and 32/32 at 20 dB. This is an oracle mechanism test. [The derivation](meter.tex) also explains why the same move cannot occur from a correct 320-user action.

The optional [trim.run](trim.py) wrapper tests one copy at a time using a scale-free angle and strict energy improvement. On 32 independent 250-user frames at 20 dB, it removed all 38 extras with estimated variance and all 32 extras with supplied variance, without losing reports. Across 896 primary blind decisions (fresh, paired, range and sparse) it removed just one false copy and no true copy. The main curves omit this pass. It cannot fix the crowded failures. The returned `residual_variance` is diagnostic. At 20 dB and 250 users it had 0.61% mean absolute relative error versus 84.56% at opening. On six stalled 1.70 dB stress frames, the corresponding errors were 123% and 3.34%.

## Reproducing the measurements

Run from the checkout root. Every trial regenerates words and noise with the 046 seed domains. The decoder entry point is `blind.run(Frame(model, y), method="safe")`. The primary transmitter is `blind.geometry(bank, "slope", "balanced")`. Weighted sums act on the first nine samples, each device occupying one. The projected data and chip amplitudes are rescaled together after removing that first sign. The supplied-variance reference uses the same initial count and the same subsequent receiver. The approximate placement likelihood explicitly models one rival, with a Gaussian background. Adaptive search, CRC checks, residual fits, optional retry and the angle veto all contribute to the final multiset. A single process evaluates one receiver at a time because it temporarily specializes earlier modules.

```bash
j=jobs/052_blind_noise
o=results/dec52_blind_noise
b=slope.balanced.safe.blind
v=slope.balanced.safe.cal
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
uv run python "$j/check.py"
uv run python "$j/precision.py"
uv run python "$j/precision.py" --rank 5201900 5220001
uv run python "$j/precision.py" --draws 1000
uv run python "$j/precision.py" --headroom
uv run python "$j/peaks.py"
uv run python "$j/ordering.py"
```

The checks include repeated supports and dependent signs in a tiny exact Gaussian quadrature, an independent elimination routine, the count-test threshold, estimated and calibrated input separation, the projected likelihood before and after deletions, and complete matched actions. The rank check uses packed binary elimination on 32,768 rows for each layout. [Proofs](meter.tex) specify the ideal mathematical energy levels.

Each command below creates a new file under `results/dec52_blind_noise/`. Omit `--workers` and its value to verify existing decisions. The files are exclusive to prevent mixing versions. One worker uses a single CPU. The local experiment used three for the dense panels and one for the supporting panels.

```bash
uv run python "$j/experiment.py" fresh locked "$b" "$v" --workers 3
uv run python "$j/experiment.py" paired locked "$b" --workers 3
uv run python "$j/experiment.py" range locked "$b" "$v" --workers 3
uv run python "$j/experiment.py" sparse locked "$b" "$v" --workers 1
uv run python "$j/experiment.py" offgrid locked "$b" --workers 1
uv run python "$j/experiment.py" range familiar base.plain.budget.cal --workers 1
uv run python "$j/experiment.py" range ceiling capped.balanced.safe.blind --workers 1
uv run python "$j/experiment.py" range legacy base.balanced.safe.blind base.balanced.safe.cal --workers 1
uv run python "$j/experiment.py" fresh ceiling capped.balanced.safe.blind --workers 3
uv run python "$j/experiment.py" fresh legacy base.balanced.safe.blind --workers 3

uv run python "$j/evidence.py" fresh locked "$b" --reference "$v"
uv run python "$j/evidence.py" fresh locked "$b" --controls ceiling legacy
uv run python "$j/evidence.py" paired locked "$b"
uv run python "$j/evidence.py" range locked "$b" --controls familiar ceiling legacy
uv run python "$j/evidence.py" range legacy base.balanced.safe.blind
uv run python "$j/evidence.py" sparse locked "$b"
uv run python "$j/evidence.py" offgrid locked "$b"
uv run python "$j/evidence.py" fresh locked "$b" --reference "$v" --review
uv run python "$j/trim.py" sparse offgrid fresh paired range
uv run python "$j/trim.py" bright --measure-bright
uv run python "$j/trim.py" supplied --measure-bright
uv run python "$j/trim.py" margin
```

`paired` analysis and the comparison figure need the original 048 files under [its results directory](../../results/dec48_interference/cluster/). Each stored action is independently scored. The three `by_class` fields in the inherited records are historical prefix thirds. They do not represent the seven new powers. Use whole frames as resampling units. The threshold is the last interpolated crossing after which both frame-average errors pass on all remaining nodes. The paired 95% intervals use 10,000 bootstrap draws, retain open ends and widen to the grid brackets. A per-node rate or relative noise error cannot be read as a dB gain.

<details>
<summary>Development controls</summary>

```bash
uv run python "$j/experiment.py" screen compare new.classes.one.blind new.meter.one.blind new.plain.one.cal new.plain.track.blind new.spread.one.blind --workers 1
uv run python "$j/experiment.py" peaks flat {new,original,paper300,slope,split2,split4}.plain.one.cal --workers 1
uv run python "$j/experiment.py" peaks capped capped.plain.one.cal --workers 1
uv run python "$j/experiment.py" guide classes base.balanced.budget.blind base.plain.budget.cal slope.balanced.{budget,table,tilt,update}.blind slope.plain.one.cal --workers 1
uv run python "$j/experiment.py" quiet controls new.plain.one.cal new.plain.one.iq new.quiet.one.blind new.quiet.one.cal --workers 1
```

The ledger below distinguishes the initial pilot implementation from later runs. That first six-frame pilot comparison is historical. The screen supersedes it. Rerunning with current sources need not reproduce early development decisions or their timings. Omit `--measure-bright` to reuse the independent high-SNR records.

</details>

### Reports

```bash
mkdir -p "$o/build"
uv run python "$j/figures.py"
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir="$o/build" "$j/report.tex"
pdflatex -interaction=nonstopmode -halt-on-error -output-directory="$o/build" -jobname=research-map '\def\MapOnly{1}\input{jobs/052_blind_noise/report.tex}'
cp "$o/build/report.pdf" "$o/build/research-map.pdf" "$o/"
```

### PBS

The follow-up and its controls share [one pending Job 051 array](../051_stalls/README.md#running-job-051-on-pbs).
The standalone Job 052 plan is retired. Historical measurements below used the methods above.

## Experiment ledger

* 23:43. Development panel `pilot` rotates 225/1.90, 250/2.10, 300/3.00, 320/3.50 across six independent banks per load, seeds 5200101–124 in [experiment.py](experiment.py). Compare 049, a raw projection and fourth-moment estimate on unchanged 049, and the first-sign energy measurement. No terminal observes the load, the test point or other packets. Save final actions, verify against regenerated words, charge all calls. No development frame qualifies as confirmation.

* 23:48. Next screen uses seeds 5200301–316, eight frames at 250/2.10, four each at 225/1.90 and 275/2.50. Compare 049, blind per-round moment updates on 049, the one-slot energy measurement, three flat class positions and twelve (four per class). Use the opening count from the measurement directly when present. In the opening pilot run the one-slot budget instead used the already available energy inverse, different by roughly one noise sample in total energy. Floor blind variance at one Gaussian total-energy standard deviation of the received signal if needed, flag every use.

* 23:52. Pilot panel completed. On six fresh development frames at 250, misses 2.67% calibrated, 12.13% from raw moments and 3.47% with the energy measurement. At 320 the unmodified calibrated waveform itself missed 63.70%. Test power and cancellation separately. The next packet-peak screen refines only the strongest third into two or four stages (peaks 1.533, 1.618), or the strongest two thirds into six (1.638), with the lower entries unchanged. The nominal normalized noise .28 lies inside the earlier 050 interval. Compare to 1.38 and 1.44003 with the same fixed receiver over 20 independent development frames, also test the paper's 300-user levels on our own 15-bit transmitter. All these comparisons are development only.

* 00:05. Screen complete. At 250, tracking moments on unchanged 049 missed 26.65% on eight draws against 8.80% calibrated (one severe failure). Single/three/twelve positions missed 9.30/10.30/9.60%. Test nine approximately equal groups with a 051 review, the original 049 receiver, and direct soft class conditioning with and without recalculating the variance. Compare original 14-bit 051 and the new seven-level profile, selected from partial development results. The guide panel uses seeds 5200901–915. Use the same data positions except for overlap with the reserved sites, retaining 256 nonzero chips per device. No result from this panel qualifies as a final interval.

* 00:07. Compare 049 with and without a 512-sample zero region in the same 30,000 real samples on seeds 5201201–216 at 2.10 and 2.20 dB. Run calibrated and estimated variance on that new bank. Separately give a 049 receiver the imaginary noise-only quadrature available in the published complex channel. This comparator has 30,000 extra real samples and cannot qualify as blind real-only evidence. K is hidden in all arms.

* 00:10. For the matched cap ablation, keep the seven groups and 0.69 entries, saturate the largest groups at the old peak, and solve the remaining ideal ratios again. The top two then share the same energy, leaving six distinct levels. Use the complete 20-frame peaks panel. The 049 first-round experiment also checks an exact equalization in the ideal stage model. Actual recovery is empirical.

* 00:17. Freeze slope.balanced.safe.blind as the primary design. One fixed table, 15 placement bits, nine reserved slots (one per report), count-guided retry and full-physical-residual choice. Selection used the 20-frame peak and early guide results plus the 5200904 replay (107 to 16 misses). The retry is triggered at the upper 0.001 Student quantile. The 051 same-placement check now floors its normalization at residual norm divided by sqrt(d−1). Confidence controls extra search, not output cardinality. No further changes to this system during confirmation. The matched calibrated version differs only in the variance passed to the search.

* 00:17. Evidence plan before decoding any primary case. First 48 archived 048 K250 seeds for the eight-node paired comparison, fresh 5220001–032 for seven-node paired calibration loss, 5221001–096 for 24 fresh frames each at 225/1.90, 275/2.50, 300/3.00 and 320/3.50. Use the same nine-slot design at light loads including idle with eight repeated public dictionaries. Include a stress check down to 1.70 and up to 20 dB to expose the scale limitation. Use separate trials for timing, never ratio laptop and cluster clocks.

* 00:39. Before the transfer panel, add two paired controls on its exact 96 frames. Use 051 one explicit rival with the original 14 bits, calibrated variance and unknown count. Also re-solve the seven-stage table under 1.44003 and run the same blind 052 decoder. The top two powers coincide, so their pilot assignments are rebalanced across those two sites. This compares feasible designs under different ceilings. The 052 blind and calibrated arms, threshold grids and stopping criteria are unchanged.

* 00:43. Use the cold-start decisions on all 32 fresh K250 frames at all seven nodes for a secondary ablation of the count-triggered search. For changed actions replay with just the second search disabled and require the same test statistic and number of swaps. By construction all other final outputs coincide. Report benefit and harm on the complete panel. New proof checks covered the 5201900 calibration bank and first independent 5220001 evaluation bank.

* 00:45. Secondary post-processing only. The first two 20 dB trials recovered all reports but returned two and one extras. Test greedy deletion of a copy only if it strictly lowers the full physical residual and its negative correlation with that residual exceeds the spherical Student threshold at 0.001/320. Recheck the idle certificate if anything changed. Apply to every saved blind output, label offgrid as exploratory and do not use these results to replace the primary system. The fresh outputs already in hand contribute to this secondary analysis. Paired and range outputs have not yet been generated.

* 00:50. The deletion rule removed all seven extras at 20 dB on the six stress frames used for exploration, none elsewhere. Freeze this secondary rule. Confirm on fresh seeds 5224001–064 alternating 250 and 320 users, 10 and 20 dB each. Measure the noise from the final full physical residual as a diagnostic only. Compare its absolute relative error and incremental cost with the opening estimate. All energy curves continue to show the locked receiver.

* 00:55. Secondary energy control. Include a blind 1.44003 ceiling arm on the same 32 fresh K250 frames and seven nodes if the primary chain finishes by 02:47 UTC. This connects the transfer comparison to a paired dB estimate. The first 13 completed primary frames have been inspected, so this is an additional comparison. Do not select a transmitter from the operating load or merge this into the primary calibration test.

* 01:59. The six distinct powers under the historical ceiling missed 46.0% at 320 while the calibrated 14-bit 051 control missed 3.28%. Add a diagnostic on these same 96 seeds with the original 14 bits and three powers, moving the fixed sign to nine sites and using the 052 confidence checks with and without supplied variance. Selection used the control results. This gives a second within-transmitter noise comparison, with the historical ceiling. It cannot confirm a winner.

* 02:25. With 250 users at 20 dB the frozen receiver returned extras on 32/32 independent frames. Two supplied-variance traces also added reports in the inherited count fit. Test that control on the same 32 frames and compare the one-step count objective at the true support against its algebraic increment. This is a retrospective mechanism check, with oracle support only in the objective diagnostic. Keep the fixed rule and comparison panels unchanged.

* 02:33. If the ceiling curve and stress controls finish by 03:01 UTC, also compare the blind 14-bit original-power version at all seven nodes of the 32-frame K250 panel. This is an exploratory cross-load comparison using one fixed design in each row. No load-based switching.

* 03:14. Separate receive-range calculation. For the fixed 5201900 bank, bound the threshold that keeps the probability of any sample exceeding it below 0.1% per frame, uniformly for up to 320 senders and mean Eb/N0 of at least 0 dB. Use exact marginal pilot counts, pairwise bounds and a bound for all data sites. This is a sensitivity analysis of the physical model. No estimator or receiver changes.

* 03:17. Secondary confidence diagnostic, with no change to an action. Use a two-sided 99.9% Student interval based on the full data norm before any subtraction. Test whether the fitted output must have more than 5% misses or 2% false copies, and bound the number of missed copies on each frame. Evaluate on all locked blind panels, separately from the retry check. Results already seen, so diagnostic only.

* 03:31. Closed local measurement. The final 14-bit check reached 2.332 dB at 250 and 6.30% misses at 320. All 896 main blind decisions were rechecked, including the separate lower confidence bounds. A fresh rerun of 5220001 at 2.25 dB reproduced both dense receiver records exactly except for timings. The full compile, numerical checks and 052 PBS smoke test passed. The two-bank rank result and matched 250-user calibration comparison justify stopping. The broader high-load performance and cost goal remains open. No PBS submission.

