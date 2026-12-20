# 054 · Reading ODMA–polar packets through unknown gains

**Start with [the independent results and comparisons](closure.md).** On independent Rayleigh arrays the receiver estimates activity and noise from a cold start, subtracts tentative interference, refits channels after verified decodes and makes one wider attempt when cancellation stalls. [PBS reproduction](#running-job-054-on-pbs) · [Nine design questions](array.md#research-map) · [Design from service requirements](design.md) · [Original paper reconstruction](transition.md).

## Earlier single-installation study

A packet occupies 256 positions. Across the receive antennas its unknown channel is the same vector on all 256. After undoing public rotations, the transmitted bits send that vector forward or backward. Estimate the **line** through these noisy points, try both signs in one polar list, then fit the channel precisely from the accepted waveform. No device needs a channel estimate, traffic forecast, pilot or feedback. The receiver estimates noise and activity from one frame, and never forces the answer to match the energy estimate.

**Original 20-pass design.** Use 15 placement bits, 85 suffix bits, 18 public checks inside the length-256 polar code, list 32 and at most 20 rounds of cancellation. The first study used equal energy for the 30,000-use reference. The [new comparison](transition.md) carries the intermediate four levels and an equal-energy control through every load and length. No device knows the load or selects a table on the fly.

[First study, before reconstruction](../../output/pdf/odma-fading.pdf) · [LaTeX](report.tex) · [Identifiability, converse and proofs](theory.md) · [Measurements of load and noise](moments.md) · [Pilot control](pilot.md) · [Published work and MATLAB](literature.md)

## One installed design

**Original short-frame experiment.** Use the intermediate power levels, a fixed public bank (5436000), eight antennas and −3 dB. Every row uses the same receiver and the same 24 new frame seeds. The mean energy per packet ranged from 0.997 to 1.000 in these draws, exactly one in the design ensemble. Gains are independent Rayleigh except in the separate stress tests below.

| Active | Mean missed [95%] | Mean false | Worst missed count | Raw count MAE | Length MAE | Mean / p95 seconds |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | — | 0% | 0 | 2.45 | 0 | 0.64 / 0.69 |
| 5 | 0% | 0% | 0 | 2.57 | 0 | 0.86 / 0.99 |
| 100 | 1.00% [0.67, 1.33] | 0.083% | 3 | 4.39 | 0.92 | 1.30 / 1.51 |
| 200 | 1.35% [1.06, 1.65] | 0.042% | 6 | 4.49 | 2.63 | 1.87 / 2.09 |
| 250 | 1.50% [1.18, 1.83] | 0.017% | 8 | 5.29 | 3.71 | 2.37 / 2.68 |
| 300 | 1.26% [1.04, 1.49] | 0.056% | 7 | 6.41 | 3.63 | 3.52 / 4.24 |
| 320 | 2.24% [1.48, 3.16] | 0.092% | 28 | 6.92 | 6.88 | 4.97 / 5.76 |

No severe frames at any of these loads. The 320-user row has 172 missed copies out of 7,680 and seven false returns. Noise MAE was 3.88% and matched-channel NMSE 2.38%. Zero severe events among 24 frames at a particular load still permits an 11.7% one-sided 95% upper limit. One installed bank cannot settle reliability across deployments.

**Correlation is the main warning.** At K250, correlation $0.7^{|i-j|}$ raised misses to 62.42% on this bank, with 19 severe frames, despite a raw count MAE of 6.71. A common shadow multiplier of 25% amplitude CV per device raised misses to 8.35%. For proper Gaussian branches with covariance $R$, the relative variance of received power is $\mathrm{tr}(R^2)/\mathrm{tr}(R)^2$. The eight correlated branches have the same relative energy variance as 3.26 independent ones. This identity only concerns power. The spatial interference also changes.

On 16 new banks at K250, the same intermediate design gave the following misses. The 5/2 crossing lies between −3 and −2 dB in both tests. Avoid attaching precision to a line through the sharp change in correlated failures.

| Stress | −3 dB | −2 dB | −1 dB | 0 dB | +1 dB |
|---|---:|---:|---:|---:|---:|
| Correlation 0.7 | 46.35% | 2.70% | 1.25% | 0.73% | 0.53% |
| Shadowing | 8.55% | 3.95% | 2.08% | 1.28% | 0.75% |

There were eight severe correlated frames at −3 and none at the other points. At −2 dB false fractions were 0.103% and 0.052%. In a different fixed installation, 30,000 uses, one antenna and 250 users, the intermediate design missed 0.60% with random phase at 2.5 dB, 2.88% with 10% amplitude CV at 2.5 dB, 4.15% with 25% CV at 4.5 dB and 4.68% with Rayleigh fading at 13.5 dB. The equal-power control gave 0.60%, 1.45%, 3.28% and 4.58%. All false fractions were below 0.06% on 16 paired frames.

## Energy and antennas

At 250 users in 30,000 complex uses, 24 fresh paired Rayleigh frames per energy, mean missed copies ≤5% and mean false among returns ≤2%. Values are last-crossing linear interpolations. Brackets include whole-frame bootstrap and grid uncertainty. The pilot uses 4,000 symbols, 15% of the energy, three soft channel updates and the same 18-bit check. The lower bound supplies the other signals and uses the output cap only. All dB are per transmit bit. Adding $10\log_{10}M$ removes the effect of collecting more energy on average.

| Antennas | No pilot, dB [95%] | Paid pilot, dB | Pilot minus no pilot [95%] | No pilot + array energy | Necessary dB |
|---:|---:|---:|---:|---:|---:|
| 1 | 13.536 [12, 14.5] | 14.299 | +0.763 [−0.75, open] | 13.54 | 10.93 |
| 2 | 4.906 [4, 5.5] | 5.485 | +0.579 [0, 1.5] | 7.92 | 2.78 |
| 4 | −0.887 [−1.5, −0.75] | −0.365 | +0.523 [0, 1.25] | 5.13 | −2.70 |
| 8 | −5.218 [−5.75, −5] | −4.750 | +0.468 [0, 1.25] | 3.81 | −6.84 |

Even at fixed **mean collected energy** the eight-branch estimate improves by 9.72 dB over one branch. Array gain alone cannot explain this. On a single fixed public bank over 16 other frames, four antennas at 0 dB gave 2.68% missed with independent fading, 7.03% with correlation $0.7^{|i-j|}$, 24.98% with identical fades, and 7.38% with independent fading multiplied by a common device amplitude of 25% coefficient of variation (CV). One antenna at +6.021 dB gave 21.70%. Correlation and shadowing both matter.

### What the receiver actually estimates

Numbers below use nearby measured nodes of the same 24-frame grid. Errors in the energy-based count are before clipping. Channel NMSE is the mean of per-frame energy ratios **only for correctly returned, unique packets**. The weakest tenth is by realized channel power. Times include public bank construction again on every decision, about 0.43 s. Each row’s noise MAE is constant across energies since standardized noise is shared.

| Antennas, dB | Miss / false | Extra misses with pilot, points [paired 95%] | Weakest tenth's share of misses | Count MAE | Noise MAE | Channel NMSE | No pilot / pilot mean seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1, 13.25 | 5.27 / 0.035% | 0.77 [0.52, 1.00] | 293/316 | 12.00 | 3.23% | 0.051% | 1.05 / 0.92 |
| 2, 5 | 4.83 / 0.018% | 1.22 [0.82, 1.60] | 260/290 | 8.41 | 2.47% | 0.321% | 0.89 / 0.91 |
| 4, −0.75 | 4.53 / 0% | 1.95 [1.47, 2.42] | 236/272 | 7.65 | 1.43% | 1.206% | 0.89 / 0.91 |
| 8, −5 | 4.08 / 0.053% | 2.18 [1.65, 2.72] | 206/245 | 7.78 | 0.83% | 3.178% | 1.48 / 0.90 |

Excluding bank construction, decoding alone at M8 took 1.045 s for the no-pilot arm and 0.467 s for the hybrid. This is a 2.24× cost at that node. The paired differences at these nodes are clearer than differences in inferred dB. No severe loss or exhausted budget occurred in the 672 pilot-free decisions of `energy`, including the separate 300-user panel. These decisions share 24 frame seeds. The earlier 24-bit design on 24 *other* seeds crossed at 13.24, 4.73, −0.86 and −5.10 dB vs 13.69, 5.44, −0.24 and −4.48 for its paid control. Comparisons between the two grids are unpaired.

The receiver reserves 1,024 quiet uses (109 at 3,200) and estimates $N_0$ by the average complex noise energy there. The energy left after subtracting the estimated noise floor estimates the sum of received gains squared. Even under perfect noise estimation the Rayleigh count meter has standard deviation at least $\sqrt{K/M}$. It is a diagnostic. The returned length is separately inferred by acceptance. The thermal estimate contributes to the one-antenna interference weights. The array demapper whitens the observed residual directly. [A no-reservation alternative](moments.md) had 75.92% relative noise error when a Rayleigh fit met random unit phases, vs 2.76% with quiet uses.

## Gain uncertainty and implementation controls

* **Direct 052 replay.** At 250 users and 3 dB on eight paired frames per law, the unchanged four-level real `diverse` receiver missed 0.95%, 2.65% and 29.55% at amplitude CV 0%, 10% and 25%. False fractions were 0.051%, 0% and 2.646%. The equal-energy 18-bit system missed 0.85%, 1.10% and 15.50%, with 0.050%, 0.051% and 0.059% false. Same messages, gains and real thermal draws. The new transmitter uses both quadratures, new masks and checks. Mean local elapsed seconds including setup were 5.11 / 5.66 / 16.42 for 052 against 0.92 / 0.97 / 1.14 for the 18-bit receiver. Trials ran separately with different local contention. This is a system comparison. The established 052 unit-gain threshold of [2.135 dB](../051_stalls/README.md) remains a separate real-channel reference.
* **Transfer on 16 fresh frames.** At 2.5 dB and 250 users, unit, random unit phase and 10% amplitude CV gave 1.00%, 1.00% and 1.83% missed. At 25% CV and 4.5 dB, 3.90% missed and 0.078% false. At 320 users and 3.5 dB with unit gains, 1.23% missed. These are measured points, with no threshold interpolation.
* **One-antenna mechanism, 12 frames with 24-bit checks.** At unit gain and 2.5 dB, signs alone missed 100%, quarter-turns with a single global variance missed 94.4%, and projecting rival interference onto each target chip reduced that to 0.40%. For random unit phase the last two gave 94.4% and 0.33%. At 25% CV and 4.5 dB fitting the accepted gains reduced misses from 6.17% with unit subtraction to 4.53%, a paired 1.63 [1.00, 2.27] point reduction. Supplied gains gave 4.40%. Supplying true noise at unit gain left the measured 0.40% unchanged.
* **Eight antennas, 250 users at −5 dB, same 24-bit controls.** Expanding the energy shortlist from 1,024 to 4,096 cut misses from 5.73% to 3.97%. Supplying the sum of true channels on shortlisted active masks gave 2.77%. Paid pilots alone gave 15.03%, improved to 7.50% with three soft updates. Supplied gains and noise are diagnostic oracles. They can change later cancellation trajectories and supply no upper bound.
* **Shared placement.** Two signs on the same mask give two possible noiseless outer products. Trying both users jointly on up to four residual masks improved the stricter 24-bit arm from 10.323% to 10.146% missed at 300 users and 10 dB over 32 new frames, 0.177 [0.042, 0.344] points. The M8 improvement at 250/−5 was 0.075 [0, 0.15] points. This extra search shares the 80,000-check allowance. It is excluded from the 18-bit design, which emits at most one report per placement.

## Which errors should the check protect against?

A polar list tries many candidate payloads while cancellation continually changes the next query. An outer check can control the chance of **any false return** or the mean **fraction false among all returns**. For the latter, charge each path $1/(\ell+1)$ when $\ell$ messages have already passed. A mistake made early is expensive. The [proof](theory.md#paying-for-an-adaptive-search) accounts for previously failed checks, collisions and adaptive searches. With independent ideal public tables it gives <1.965% expected false fraction for 18 bits or <0.956% chance of any false return for 24 bits. Neither protects an individual installed table. A separate scale-free veto bounds the probability of any output in silence by 0.1% for **each** fixed bank under iid Gaussian noise.

* In 3,200 uses, eight antennas, 300 users and −3 dB, the 24-bit design missed 73.50% on 16 new frames, with 16 severe frames. Extending it from 12 to 20 passes gave 39.58% missed with seven severe frames and seven budget exhaustions. The 18-bit rule at 20 passes gave 1.125% missed with 0.021% false and no severe frames. CRC16 at 20 passes gave 0.688% missed and 0.334% false. The 18-bit comparison changes code rate, stopping budget and collision policy together.
* In 64 further frames with **five** users at +3 dB both shorter checks recovered every report. CRC16 returned 17 extra copies in 15 frames, giving 4.278% mean false. The 18-bit rule returned one in one frame, giving 0.260%. The paired difference is 4.02 [2.01, 6.14] points. A sparse-load qualification matters even when dense cases look excellent.

## When cancellation will not start

At 3,200 uses and eight antennas almost every chip overlaps other signals. The mean occupancy at 320 is 26.5 devices per data site. With equal energy the channel norms become more similar as the antenna count rises. Sometimes very few packets can start cancellation. The 18-bit rule on a reused bank missed 7.00% at 300/−3 including one frame losing 270 reports, and 23.89% at 320/−3 with three severe frames out of 16. This changed the direction of the study.

Use the four **packet energies** from 052, $(0.695,0.775112,0.955,1.44)$ assigned to 10,924, 5,461, 5,461 and 10,922 prefixes. Code computes the second entry exactly to make the population mean one. The intermediate profile replaces each $e$ by $(1+e)/2$, giving $(0.8475,0.887556,0.9775,1.22)$. There is no per-frame power rescaling. A device always sends its assigned energy. The power comparison changes only that mapping.

| Short, eight antennas, 24 fresh paired frames | Equal miss / false | Full spread miss / false | Severe frames equal → full | Change in miss points [95%] |
|---|---:|---:|---:|---:|
| 200, −4.6 dB | 4.31 / 0.064% | 10.38 / 0.071% | 0 → 0 | +6.06 [5.10, 7.10] |
| 250, −4 dB | 2.82 / 0.051% | 6.07 / 0.018% | 0 → 0 | +3.25 [2.58, 3.90] |
| 300, −3.5 dB | 2.46 / 0.142% | 4.71 / 0.029% | 0 → 0 | +2.25 [1.43, 2.94] |
| 320, −3 dB | 29.30 / 0.240% | 2.92 / 0.134% | 8 → 0 | −26.38 [−40.76, −13.22] |
| 250, −3 dB, correlation 0.7 | 54.60 / 0.148% | 22.22 / 0.231% | 14 → 3 | −32.38 [−44.37, −19.72] |

At 320, full spread increased raw load MAE from 6.43 to 8.49 but reduced returned-length MAE from 93.5 to 8.92. At 200 the weakest group missed 20.67% against 1.25% for the strongest. The realized mean energy was 1.005–1.010 over these full-spread samples. In 30,000 uses with 250 users the full spread also hurt. Misses at M8/−5 rose from 4.13% to 7.63%, M4/−0.75 from 4.55% to 6.70% and M1/13.5 from 4.65% to 4.73% on another 16 paired frames.

**Intermediate spread, independent comparison.** Each row has 16 new frames. All fractions below are percentages. The first three rows are short. The last two hold 250 users and 30,000 uses.

| Users, antennas, dB | Equal miss | Intermediate miss / false | Full miss | Severe frames equal / intermediate / full |
|---|---:|---:|---:|---:|
| 200, 8, −4.6 | 4.28 | 5.88 / 0.067 | 10.25 | 0 / 0 / 0 |
| 250, 8, −4 | 2.28 | 3.05 / 0.104 | 6.53 | 0 / 0 / 0 |
| 320, 8, −3 | 30.80 | **1.62 / 0.060** | 2.99 | 5 / 0 / 0 |
| 250, 4, −0.75 | 4.25 | 4.95 / 0 | 7.13 | 0 / 0 / 0 |
| 250, 8, −5 | 4.10 | 5.25 / 0 | 9.08 | 0 / 0 / 0 |

At 320 the intermediate spread saved 29.18 [12.50, 46.31] points relative to equal. Its mean / p95 elapsed time was 5.28 / 6.01 s versus 5.02 / 6.42 s for equal. At 200 it cost 1.59 [0.91, 2.31] points. This motivates comparing **entire energy curves** for three fixed encoders before choosing one operating point. None of these differences is a measured dB saving.

### Other approaches

* In four deliberately revisited 24-bit short stalls at K300/−3, supplying true aggregate gains on shortlisted masks left 16 misses in 1,200. List 128 exhausted the 80,000-check allowance in all four. Doubling the shortlist, estimating a local spatial covariance, and independent-sign EM all left large losses. These four development cases cannot establish a ranking.
* On the reused short bank, place each prefix in one of $J$ windows according to $\lfloor Jp/P\rfloor$, drawing 256 sorted sites uniformly without replacement in sections $j,j+1$ of $J+1$ equal sections. At $J=8,16$ this lost all but at most three reports on six stress frames. Standardizing each section's residual energy before the screen recovered at most 13. These windows concentrate overlaps and break this global detector. The test used public seed 5430000, observation seeds ending 1, 9, 5, 11, 2, 3 in `load` at −3 dB, K320 except K300 on 9. No general statement about spatial coupling follows.
* At 50 antennas the trace becomes a poor ranking statistic. On eight fresh frames at K200/−12.4 in 3,200 uses, a [centered outer-product score](theory.md#read-the-direction-before-the-bits) with 1,024 candidates cut misses from 15.06% with 4,096 energy candidates to 6.06%, saving 9.00 [6.00, 11.88] points. Zero false or severe frames. Mean / p95 seconds fell from 25.43 / 31.98 to 16.42 / 19.71. Both used a separately developed eigenvalue floor of 1.78. This changes the score and shortlist size together and remains a specialist experiment.

## Published anchors

[Published methods, figure links, related theory and MATLAB audit](literature.md). All author points are approximate visual readings. Across papers the number of uses, error objective and receiver side information differ. This table predates the [local Algorithm 1 reconstruction](transition.md).

| Experiment | Published target and approximate dB | This study |
|---|---|---|
| Single Rayleigh, 30,000 uses, 300 users | 10% membership miss near 9.9 dB | 10.14 dB [9.5, 11.0] with 24 new frames per energy, 10.26% at 10 dB |
| Eight antennas, 3,200 uses, 200 / 250 / 300 | 10% membership miss plus false fraction at −4.6 / −4 / −3 dB | Equal 18-bit combined 4.47 / 2.43 / 1.15% on 16 frames per plotted point, `dense`. The separate K300 fixed-bank failure above warrants a larger test |
| Fifty antennas, 3,200 uses, 200 users | 5% sum near −12.4 dB | Covariance variant 6.06% there, still above target |

The supplied MATLAB uses pilots, true activity and noise inputs, and suffix truth during cancellation. Its data setting of −12 dB gives −10.589 dB once actual pilot energy is counted. It informed the comparison and was left unchanged. Do not attribute its truth checks to the published algorithms.

## Running Job 054 on PBS

**Completed and verified on 19 December 2026.** All 212 tasks and the merge are present for release `34f49d22d020`. [Results and ablations](closure.md#independent-job-054-confirmation). No resubmission is needed. The commands below document reproduction.

[The array](final54.py) uses the final receiver. The old grid in `pbs.py` exists only to recover the historical local comparison. No dependency on Job 053. The primary curves use 100 bits, 3,200 complex uses, unit mean packet energy including pilot power, independent Rayleigh fading and mean membership miss plus mean false fraction among returned reports. The blind receiver has no load, noise or gain inputs. The local pilot control is supplied load and noise. Its splits are fixed at 25% for eight antennas and 30% for 50. Published figure markers are separate.

| Antennas | Active | What the comparison decides |
|---:|---|---|
| 8 | 0, 10, 50, 100, 150, 200, 250, 300, 320 | Silence check at zero, then the 10% energy curve. Compare the pilot control at 100–300, equal packet energy at 100 and 320, the previous receiver at 250 and 320 and the uncorrected baseline at 320. |
| 4 | 320 | Compare two refitted/raw lists against one equally wide raw list at the weak-array stress point. |
| 16 | 320 | Isolate the effect of more paths from channel refinement near the 10% crossing. |
| 50 | 200, 300 | Compare the blind and pilot receivers at the 5% target. |

Each task shares the messages, channels, standardised noise and relevant public books across the energy sweep and all arms for its load. Observation seeds start at 5970001. Independent installations starting at 5980001 are reused across loads, one per draw within each load. Intervals resample paired draws within a load. The 212 tasks contain 2,564 decisions plus one dependent merge. Recorded setup and receiver time totalled about 10.1 worker-hours, counting each shared setup once. This excludes compilation, scheduling and merge time. PBS walltime requests are 30 minutes per single-core task with 4 GB.

From the local checkout root, assuming the existing cluster checkout already has the 046 kernel source, framework, baselines and locked environment used by 053, copy this folder alone.

```bash
rsync -av --exclude '__pycache__/' jobs/054_fading/ at5424@login.cx3.hpc.ic.ac.uk:/rds/general/user/at5424/home/odma-ura/jobs/054_fading/
```

From that HPC checkout root run

```bash
module load miniforge/3
bash jobs/054_fading/curves.sh plan
bash jobs/054_fading/curves.sh smoke
bash jobs/054_fading/curves.sh submit
```

Only `submit` contacts PBS. The wrapper uses the existing locked environment. The smoke test checks a private compiled SCL kernel, both receivers, scoring, restart and merge on a separate tiny example. False returns remain in the score. A worker verifies the source hash, builds a 1,024-leaf copy of the 046 kernel in temporary storage and skips validated completed draws. Keep the sources unchanged through merge. The plan command prints the authoritative load and energy grid.

Analysis is automatic after success. To inspect, use `qstat -u "$USER"`, then look in `results/dec54_fading/cluster/<source hash>/` for `manifest.json`, per-task decisions and actions, `nodes.csv`, `paired.csv`, `thresholds.csv` and `energy.png`. For a manual repeat from the matching checkout, run `bash jobs/054_fading/curves.sh merge`. Use `sum10` for 4/8/16 antennas and `sum5` for 50. `joint` tests 5% misses and 2% false separately. A positive `paper-final` difference favours the final receiver. `nan` with an open endpoint indicates an unbracketed crossing. There is no automatic extrapolation or per-load retuning.

Retrieve the run from the local checkout root with

```bash
rsync -av --exclude 'logs/' at5424@login.cx3.hpc.ic.ac.uk:/rds/general/user/at5424/home/odma-ura/results/dec54_fading/cluster/ results/dec54_fading/cluster/
```

## Reproduce the earlier local results

The completed local audit re-scored 5,148 stored decisions over 22 panels (412 distinct observation seeds), plus 24 decisions from 052. Replaying 16 decisions from five panels reproduced their outputs and search counts. The validator rejected changes to miss, false, length, bank, energy, budget and seed. Eleven numerical tests passed. The original smoke test used all three powers and CRC16. The revised array uses the reference receiver instead. A full-size timing test used a separate seed outside the planned PBS array. These are local checks only.

For the original study below the receiver interface was `fading.run(Frame(bank, y), passes=20) -> (Counter, meta)`. The public bank is fixed outside the receiver, for example

```python
bank = fading.geometry(public_seed, profile="half", spread="rotate", tagged=True, r=18, n=3200, quiet=109)
frame = fading.Frame(bank, y)  # shape (3200, 2*M) interleaved I,Q
counts, meta = fading.run(frame, passes=20)
```

For the 30,000-use reference select `profile="equal", n=30000, quiet=1024`. `study.worker` simulates and scores. Actual decoder inputs never include the load, dB, channel draws, transmit labels or noise variance. The `csi` and `noise` controls explicitly override this rule. Positive lognormal amplitude uses $s^2=\log(1+\mathrm{CV}^2)$ and $h=\exp(sZ-s^2)$, so $\mathbb E h^2=1$. Phase-only gains have uniform phase. With Rayleigh fading each complex channel has unit second moment. Shadowing multiplies independent branches by the same device's lognormal amplitude. All chips in the packet experience the same channel. No timing error, mobility within the block, retransmissions or channel feedback.

The real-valued 052 baseline uses one quadrature. The new system has 100 source bits per device, iid uniform labels, 32,768 possible placements, 256 BPSK chips with public signs and quarter-turns, one bit per occupied **complex** channel use before coding. The peak chip energy is $e_{\max}/256$ for the pilot-free designs, so even equal powers have a peak-to-frame-average ratio of 117.19 at 30,000 and 12.5 at 3,200. High peak power, placement storage and channel coherence are implementation constraints. Store or generate one mask and one tag table per prefix at the transmitter. The full receiver bank includes 8.39 million positions. Each pass screens all placements by energy, solves $2M$-dimensional eigenproblems on 1,024 placements below M8 or 4,096 from M8, and refits up to 320 gains per antenna. Challenge eigenvalue excess above $0.46+0.034(M-1)$, accepting tag matches only for paths above 55 nats relative to independent signs. Stop at no additions, budget exhaustion, pass limit or 320 accepted. The 50-antenna test uses its declared override. Scores are approximations.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
uv run python jobs/046_unknown_load/fast_scl.py  # once if absent or stale, local only
uv run python jobs/054_fading/test_fading.py
uv run python jobs/054_fading/moments.py --summary
panels="curves transfer fixed controls legacy bridge pairs short dense check array energy installation load light power longpower contrast spread confirm amplitude stress"
uv run python jobs/054_fading/study.py $panels --workers 3
uv run python jobs/054_fading/summary.py $panels
uv run python jobs/054_fading/legacy.py > results/dec54_fading/legacy.jsonl
uv run python jobs/054_fading/legacy.py --check
```

Run the block with **bash** for word splitting. A shorter run can name any one panel. Local `study.py` skips existing files. Use a clean output directory for a changed study. [Local tables](../../results/dec54_fading/local/) and full decisions stay outside git. The tag, pilot and measurement studies share no saved decoder state. `smoke` uses a private build and never writes to the shared 046 output.

| Panels | What is compared |
|---|---|
| `curves transfer fixed controls` | 24-bit `axis`, 12 passes. `pilot` uses paid Fourier detection plus channel updates. `pilotOnly` omits updates. `flat` drops projected weighting, `signed` drops quarter-turns, `narrow` limits M8 to 1,024 masks, `nominal` subtracts unit gains and `shelf` changes power |
| `legacy bridge` and `legacy.py` | Matched 24-bit variants, 18-bit equal and original 052. Repeat the same eight seeds for all |
| `pairs short dense check` | Two-line review, short transfer, check and pass ablations. `long` is 24 bits with 20 passes. `crc` and `crc20` are conventional CRC16 at 12 and 20 passes |
| `array energy installation load light` | 18-bit `rate` with 20 passes, 50-antenna `scatter`, 18-bit hybrid `paid`, fixed installations and sparse CRC16 test |
| `power longpower contrast spread` | Independent comparisons of `rate`, `shelf18` and `half`. Same 18-bit rule, only powers differ |
| `confirm amplitude` | Final half-spread load check on a fixed short bank, equal vs half on a fixed long bank. `stress` checks correlation and shadowing across energy |

**Scoring.** Write $A$ for the returned multiset and $T$ for the sent multiset. Use frame means of $|T\setminus A|/\max(1,K)$ and $|A\setminus T|/\max(1,|A|)$, with multiplicity subtraction. A severe frame misses at least half at positive load. The published sum uses membership misses per sent device plus the false fraction. `summary.py` regenerates labels and re-scores every stored action, checks grid coverage, energy and budgets, and resamples 10,000 sets of **whole frame seeds** for paired differences. Per-power miss columns instead pool sent copies within each group. Within a panel identical seeds couple arms and energies. Loads also reuse random streams in most local panels. Count independent frames within a cell, never by pooling the grid. Except for explicitly reused banks, each seed gives a new public bank. A zero observed rate has a degenerate percentile bootstrap and provides no rare-event certificate. For example zero severe events in 16 independent frames still allows a 17.1% one-sided 95% binomial upper limit.

For `thresholds.csv`, `joint` is the last transition into satisfying both limits at all higher tested nodes. `membership10`, `sum10` and `sum5` use the other targets. The `db` column linearly interpolates, `left/right` bracket the estimate, `lo95/hi95` include the grid uncertainty, and `linear_lo/linear_hi` rely on interpolation where available. For an open endpoint the point estimate is blank or NaN and unbounded limits stay infinite. No curve smoothing or favourable endpoint substitution.

## Experiment ledger

<details>
<summary>Development sequence, abandoned variants and preselected panels</summary>


16 December 2026. Keep 053 intact. Work locally first. No submission.

* Before development, hold B=100, 30,000 synchronous complex uses, 15-bit prefix and 85+16 to 256 polar bits, IID uniform source, public maximum 320, no feedback, one block, receiver given only the public design and the received array. Unit expected transmit energy. Use N0/2 per real noise dimension and mean squared channel one **per antenna**. Compare transmit dB and also add 10 log10 M to remove the mean array energy gain. Couple messages, standardized noise and channel draws across methods and energies. Anchor the single-antenna comparison at 300/10 dB, the established unit-channel comparison at 250/2.15 dB.
* Prediction 1. With fixed gain error, fitted subtraction should outperform subtracting a nominal unit waveform. Compare against actual 052 and supplied-channel diagnostics. Under zero-mean channels the meter fails. Compare reserved quiet uses with a no-reservation estimate. Count error and emitted length are separate.
* Prediction 2. On an occupied mask, unsigned BPSK chip vectors have a preferred real axis. Estimate it before decoding, accept both CRC orientations with one polar list and refit all selected channels. Compare to paid pattern pilots and oracle direction. Stop tuning SCL if weak received energy dominates. Test equal vs shelf allocation since fading already induces power diversity, and consider public chip rotations for coherent devices.
* Prediction 3. More antennas should reduce weak fades even after normalizing out array gain, unless channel estimation or mask search becomes the limiting step. Inspect discovery and decoding separately. Keep 5% mean missed copies and 2% mean excess among returns as the joint target, half-missing as severe, and membership separate. No success declared from a local mechanism or from the first seed. Separate development, confirmation and PBS.

* First seed, 250 devices. Equal energies, 1,024 quiet samples, list 32, log evidence 58, eigenvalue excess floor 0.46. Random Rayleigh directions at M=1/2/4/8 and 13/5/0/−5 dB gave 11/11/6/18 misses. Coherent unit devices at 3 dB lost all 250. Next try per-prefix public quarter-turns plus random signs. The latter let us bound **any acceptance on an empty placement** over all sweeps in the design ensemble. For a conditional comparison use the same waveform with relaxed acceptance. Inspect the energy cost and false returns separately.
* Seeds 5400001–4, rotated equal-energy BPSK at 3 dB, unit gains, missed 13/1000 at 58 nats but 934/1000 with the 1% unused-placement bound. Test a different guarantee. Replace CRC16 with a public random affine 22-bit check per prefix and spend at most 10,240 raw polar paths per frame, both orientations. Two or fewer distinct suffixes at a prefix leave every wrong check uniform. The chance of three reports agreeing on a prefix is at most 0.005039 through load 320. If the path budget, list rate or SIC stalls are costly, keep relaxed CRC16 as the practical control. Try a smaller high-power fraction to start coherent SIC. Compare all of these on development before confirmation.
* 5400101–4, 22-bit tag, list 32, 55 nats. The allowance of 10,240 paths ran out at 250 coherent users and 2.5 dB even with four powers. Try 24 bits and 40,960 paths and a separate weighting from the estimated directions on overlapping masks. In the whitened real IQ plane estimate the remaining interference per projected chip, subtracting the candidate's own contribution. Prediction is better coherent startup. Rayleigh and M>1 may need none of this.
* 5400201–4. The projection weights helped at K250 and 320, but one 320-user unit frame exhausted 40,960 checks. Add sixteen binary products to the input of the affine check. This reduces the bad-triple term by (5/8)^16, making 80,000 paths possible at the same 24 bits. Test stronger pilot control with three EM updates, coverage of weak packets and cost of calibrated screening. More than one weak-mask failure at M8 would motivate a wider screen.

* Freeze before 5420 / 5421 / 5422. Seeds 5400301–4 suggested little gain from list 64. A 4,096-mask screen at M8 cut misses from 47 to 35/1000 at −5 dB, with only one recovery at M4/0. Use 1,024 masks below M8 and 4,096 at M8. Keep equal powers, rotations, 1,024 quiet positions, 24 lifted bits, list 32, 55 nats, the projected variance rule for M1 only, 12 passes, 80,000 eligible paths, and the final fixed-bank silence veto for both receivers. Compare the 15% pilot with three soft updates. Use 24 paired seeds 5420001–24 for four M grids at K250 and 300/10 M1. Transfer, repeated-bank and mechanism checks in study.py are separate. No aggregate controller can see the scheduled point. No change to closed 053.
* Secondary tests only, after seeing the 5420 curves. Five M1 decisions spent the entire tag budget. On 5420014 at 13.5 dB, five of 26 misses shared a prefix. With two packets, the chip outer products take just two noiseless values, even for collinear gains. Try clustering those values, estimating the two signed lines and decoding both packets at the most conspicuous residual masks. Charge against the same 80,000-path budget. Separately examine a 3,200-use stress test near the multi-antenna paper point with all guard positions charged.
* The two-line fit on 5420014 at 13.5 dB cut losses from 26 to 11 with three direct pair accepts. Before fresh follow-up, lock 32 seeds 5423001–32 for both versions at K250 13.5 and 20 dB, K300 10 dB (M1), plus K250 M8 −5 dB. Use up to four unsettled mask fits per round above eigenvalue excess 1.7, two queries each. No further change on these frames.
* Short-frame transfer. One seed 5400551 at K250 gave 9/250 misses at −4 dB. Without changing the receiver, set n=3200 and scale the quiet reservation to round(3200·1024/30000)=109. Check all three upper points of Fig. 5 on 16 fresh seeds 5424001–16 per point. One 3,200-use design, noise and overlapping channel streams reused across loads. Score membership miss plus false fraction as well as the 5/2 criterion. Treat the figure values as approximate external reference points only.
* Short M8, K300, −3 dB. Fourteen severe failures in 16 frames. On the first four, true summed gains for challenged masks largely rescue the answer. Doubling the shortlist, list 128 and per-chip spatial covariance fitting do not suffice. Test independent-sign EM to improve axes, CRC16 as a coding control and public power classes before considering a different encoder. All use the original sources and thermal draws. For 50 antennas check the same receiver in bounded memory batches at the paper's K200 point.
* New objective matched to the project's false-fraction metric. At K300/−3 with 3,200 uses, 24 bits caused stalls even after channel EM. CRC16 instead missed 11/1200 with three false on four reused trials. Test 16–18 lifted tag bits. Limit to one output per prefix and pay 1/(accepted+1) for each path consulted until first match. Spend at most 640·2^(r−16) with 12 passes and 32 paths. This protects the expected false fraction, with no claim on the chance of any error. Keep 24 bits as the stronger system. Compare with an unrestricted 16-bit control.
* Development K300/−3 first six 5424 seeds. The 16-bit allowance ran out on the sixth frame with 207 misses. At 17 and 18 bits worst misses were 31 and 11. Freeze r=18, allow 20 passes and 2,560 weighted units. Use K=200/250/300 at −4.6/−4/−3 on 16 fresh 5425001–16 seeds, including the original 24-bit arm and a matched 20-pass CRC16 control. Separately check extra passes alone on 24 bits at K300. Use the same 18-bit design for the 30k transfer and pilot control on 16 new 5426001–16 seeds. All dB estimates for this arm require a new grid. No use of 054 results to change any other job.
* M50/200 users, −12.4 dB, 5400701. The trace screen covered 133/200 at 4096, missed 74 after decoding or 42 with eigenvalue floor 1.78. A diagnostic using centered pair covariance plus energy covered 185/200. Try covariance plus a quarter of the trace excess, a smaller shortlist, and a floor capped at 1.78. This is motivated by null variance under independent Gaussian rows. Assess full receiver performance and runtime before adopting.
* On the development M50 seed the 18-bit score with 1,024 covariance candidates and eigenvalue floor 1.78 missed 10/200. Compare on eight fresh seeds 5427001–08 against the same 18-bit receiver with 4,096 energy candidates and the same floor. For independent 30k energy curves use 24 fresh 5428001–24 seeds plus fixed pilot control, concentrating the grids near the earlier 24-bit results. Include an adjacent check for the WCL 10% point. No per-load tuning.
* Fixed installations. Freeze the 18-bit rule and use a single public bank per length on 16 new seeds. At 30,000 uses test 250 users at 0 dB with four independent, correlated (AR coefficient .7), identical or commonly shadowed branches and compare to one branch at equal mean collected energy. At 3,200 uses, hold eight branches and −3 dB as K varies from silence to 320, plus correlation and shadowing at 250. The receiver never sees these choices. Use separate seeds to select a short-frame PBS grid (5401301–04).
* A second question at high occupancy. The 18-bit rule missed 7% at K300/−3 on a reused short bank, with one stall, and 23.89% at K320. Correlation .7 was especially damaging. On four failed K300/320 frames and two correlated frames, try a geometric power ramp. Equal projected strength at each ideal cancellation step implies an exponential profile. Fading already contributes variation. Try partial (log range 1.2), fuller (1.65), and the existing shelf. Compare on untouched seeds if promising and assess losses at lower loads and larger blocklengths. Record the additional peak and count uncertainty. Keep 052/053 unchanged.
* The local PBS smoke fixture at K5 and 3 dB returned an extra report with CRC16. This is a legitimate decision. Keep the frame and print all errors. Check sparse operation separately on 64 independent new frames 5431001–64 using both 20-pass rules. No proof is inferred from a zero count.
* On the four selected severe independent fades the public 052 shelf with 18 bits lost 9/6/11/7 against 17/8/16/10 at log range 1.2 and 32/17/25/25 at 1.65. Freeze just the standard shelf against equal for fresh short frames (5432001–24) and long frames (5433001–16), both with 18 bits. Short K=200/250/300/320 at −4.6/−4/−3.5/−3 and correlated K250 at −3. Long K250 at M1/4/8 and 13.5/−.75/−5. Record missed copies by assigned energy group.
* A targeted compromise. On the first 15 power frames the shelf restored cancellation at 320 but lost energy elsewhere. Before another comparison, consider the single profile halfway from equal to the shelf, with exact mean one, a peak of 1.22 and minimum .8475. Use only the four earlier failed frames to check whether the change can start decoding. If promising, test it on wholly new frames against equal and the shelf. Keep a single public rule at all loads.
* Half-spread power missed 5, 5, 9 and 4 reports on the four selected failures. Final independent comparison at short 200/−4.6, 250/−4, 320/−3 (5434001–16) and long M4/−.75, M8/−5 (5435001–16), with equal, half spread and full shelf in every frame. No further profile changes.
* Last transfer with no changes after seeing these data. The 16-frame contrast check at 320/−3 gave 1.62% missed on half spread, 30.80% on equal and 2.99% on the full shelf. Freeze half spread at −3 on one new 3,200-use bank 5436000, with 24 untouched frames per load, plus two channel stresses. One new 30,000-use installation 5437000 compares equal vs half under positive gain uncertainty, random phase and Rayleigh over 16 frames per law. The independent Rayleigh energy comparison goes to PBS.
* The fixed installation showed 62.42% missed for AR(0.7) and 8.35% for shadowing at K250. To put an energy scale on these failures, keep the half-spread design frozen and run −3 to +1 dB in 1 dB steps on 16 new independent banks (5438001–16). No algorithm changes. This qualification is separate from the independent Rayleigh PBS curves.

</details>
