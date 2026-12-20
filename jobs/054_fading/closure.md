# Independent Rayleigh arrays · final candidate and evidence

**19 December 2026.** [Research map](array.md#research-map) · [Service design](design.md) · [PBS reproduction](README.md#running-job-054-on-pbs) · [Prior art](literature.md)

## Independent Job 054 confirmation

**Keep the four-level design for eight antennas when traffic can reach 320 devices.** At 300 devices it needed **−4.84 dB**, within 0.01 dB of the earlier −4.83 dB. That saves **41%** of transmit energy against the fixed-split pilot reconstruction and roughly **35%** against the published curve. The clearest gains are at high loads.

[Energy plot](../../results/dec54_fading/cluster/34f49d22d02057d4b67b1c5bd98784a75b2d5986c68ff6276c71d931be756631/energy.png) · [Paired frame outcomes](../../results/dec54_fading/outcomes.png) · [Thresholds](../../results/dec54_fading/cluster/34f49d22d02057d4b67b1c5bd98784a75b2d5986c68ff6276c71d931be756631/thresholds.csv) · [Measured points](../../results/dec54_fading/cluster/34f49d22d02057d4b67b1c5bd98784a75b2d5986c68ff6276c71d931be756631/nodes.csv)

100 bits, 3,200 complex uses, eight independent Rayleigh antennas. Values are required transmit $E_b/N_0$ in dB at 10% mean combined error, lower is better. Add the fraction of messages missed and the fraction of returned messages that are false, then average across frames. The false fraction is zero for an empty list. Interpolate the last crossing. Savings use unrounded values. The ranges include both paired resampling and energy grid spacing.

| Devices | Frames per point | [Published Fig. 5](https://arxiv.org/pdf/2406.06284#page=5) ≈ | Pilot reconstruction | Fixed design | Saving vs reconstruction, dB |
|---:|---:|---:|---:|---:|---:|
| 10 | 12 | — | — | −6.10 | — |
| 50 | 12 | — | — | −5.59 | — |
| 100 | 16 | −5.3 | −5.37 | −5.65 | 0.28 [−0.30, 0.90] |
| 150 | 16 | −5.0 | −5.07 | −5.44 | 0.37 [−0.25, 1.05] |
| 200 | 16 | −4.6 | −4.66 | −5.33 | **0.68** [0.15, 1.40] |
| 250 | 20 | −4.0 | −4.10 | −5.11 | **1.00** [0.60, 1.70] |
| 300 | 24 | −3.0 | −2.55 | −4.84 | **2.29** [1.90, 2.60] |
| 320 | 32 | — | — | −4.67 | — |

The published points are approximate readings. The [reconstruction](transition.md) knows load and noise, fixes 25% of energy in pilots and uses a different waveform, code and cancellation rule. The paper searches power splits. Our receiver estimates load, noise and channel vectors from the frame, with 109 quiet uses inside the same 3,200. This comparison measures whole systems. At 300 devices the gap grew from 2.08 to 2.29 dB mainly because the reconstruction moved from −2.75 to −2.55 dB. Across the five common loads the new fixed-design thresholds are within 0.14 dB of the earlier ones.

**Energy accounting.** Mean packet energy over the public table is exactly one. Across the five comparison loads the realised sample means were within 0.03 dB of that budget. At 300 devices the realised mean was 0.996. The pilot control spends one unit per packet including pilots.

**At the same nominal energy.** At 300 devices and −3 dB, combined error averaged 31.37% for the reconstruction and 0.79% for our system. The reconstruction missed at least half the messages in 7 of 24 frames, compared with none of ours. Its pilot search missed only 0.625 of 300 devices per frame on average. The main loss came after pilot detection. Our first pass recovered 48.8 correct packets on average versus 24.3, giving cancellation a stronger start. This describes the reconstruction only.

### Which changes mattered?

At 320 devices, keep the public four-level transmitter and the observations fixed. A severe frame misses at least half the messages. The review runs last, so removing just its appended reports cleanly isolates tentative subtraction. The small increments below are estimates on this particular grid.

| Eight-antenna receiver | 10% crossing | Mean error at −4.4 dB | Severe frames |
|---|---:|---:|---:|
| Baseline with verified cancellation | −4.068 dB | 32.29% | 11/32 |
| Add tentative interference subtraction | −4.605 dB | 7.12% | 0/32 |
| Also review shared placements | −4.616 dB | 6.77% | 0/32 |
| Also retry once on a stalled pass | −4.671 dB | 5.72% | 0/32 |

* **Subtraction** accounts for about 0.54 of the 0.60 dB difference in this order. Partially subtracting other tentative packets before checking each candidate increased correct first-pass reads from 26.1 to 33.0 at −4.4 dB.
* **Retry** reduced combined error on 375 of 400 paired comparisons and tied on 25. These reuse 68 draws across energies. False reports rose from 133 to 151 in total. The estimated savings were 0.126 dB at 8 antennas / 250 users, 0.055 at 8 / 320 and 0.112 at 16 / 320. Decoder time rose 15–24%. The grid-aware ranges all include zero. At 8 / 320 and −4.9 dB severe frames fell from 13 to 7, still well above the target in mean error.
* **Refitting versus widening the list.** With 320 devices and 16 antennas, the previous receiver, a single wider list and the two-list retry required −8.606, −8.693 and −8.718 dB. At four antennas both retries needed about +2.92 dB. A specific energy benefit from the refitted direction remains unresolved. The eight-antenna array did not include the width-only control.

**Power trades ordinary misses for protection against stalls.** With the final receiver at 320 devices and −4.4 dB, equal energy won on 29 of 32 draws, averaging 3.02% against 5.75% on those 29. On the other three it averaged 78.41% against 5.43%. Across all 32 the means were **10.09% vs 5.72%**. One of the three exhausted its check budget. Removing that pair still gives 7.66% vs 5.78%. The equal-energy grid starts at −4.4 dB and 5,173 of 10,000 resampled crossings are unbracketed, so avoid quoting a precise energy saving. At −4.0 dB equal energy won on average (1.89% vs 3.59%). At 100 devices it needed about 0.41 dB less energy. A deployment with a lighter load ceiling could reasonably choose equal energy.

**Other targets and costs.** At 50 antennas the 5% combined target gives −12.66 vs −12.40 dB at 200 devices and −12.40 vs −12.20 at 300, fixed design first. Both ranges for the difference include a tie. At 300 and −12.1 dB mean decoding took 40.3 s vs 8.1 s, excluding setup. At eight antennas and 300 devices the ordering reversed at −3 dB (6.0 s vs 40.9 s). Under the separate 5% missed and 2% false limits the eight-antenna fixed design required −4.38 dB at 300 and −4.30 at 320. These are different targets from the paper comparison.

**Integrity.** The release and full manifest matched. Re-scoring the saved actions reproduced all 137 measured points, 150 paired comparisons and 168 threshold rows. The 212 tasks contain 2,564 receiver decisions and use 32 new public installations reused across loads. All 12 silent frames returned nothing. At 320 and −4.6 dB, the unclipped activity estimate was off by 7.1 devices on average and the mean absolute relative noise error was 2.84%. No final run exhausted its check budget. The 10-device estimate uses only 120 transmitted messages per energy. Run `uv run --no-sync python jobs/054_fading/outcomes.py` from the repo root for the [paired plot and review decomposition](outcomes.py).

## Earlier local comparison · 17 December 2026

**Keep the existing public four-level transmitter at eight antennas. Add one bounded polar retry to the joint receiver.** At 300 users the complete system needs about 38% less mean transmit energy than our fixed-split implementation of the pilot design. The advantage shrinks at lighter load. The latest retry alone contributes a small part of the difference.

[Required energy and the 300-user transition](../../results/dec54_fading/array/paired/energy.png) · [Per-node results](../../results/dec54_fading/array/paired/nodes.csv) · [Paired thresholds](../../results/dec54_fading/array/paired/thresholds.csv)

At eight antennas, 100 bits and 3,200 complex uses, the target is 10% mean membership miss plus false fraction among returns. Entries are transmit $E_b/N_0$ in dB, lower is better. The last column is the local pilot control minus final, with conservative paired intervals including grid uncertainty. [Published Fig. 5](https://arxiv.org/pdf/2406.06284#page=5) is read approximately from the plot.

| Users | Frames | Published | Local pilot | Our baseline | Final | Saving vs local pilot |
|---:|---:|---:|---:|---:|---:|---:|
| 100 | 16 | −5.3 | −5.39 | −5.39 | **−5.63** | 0.24 [−0.05, 0.65] |
| 150 | 16 | −5.0 | −5.06 | −5.37 | **−5.51** | 0.45 [0, 1.10] |
| 200 | 16 | −4.6 | −4.68 | −5.01 | **−5.20** | 0.52 [0.15, 1.00] |
| 250 | 24 | −4.0 | −4.07 | −4.82 | **−5.02** | 0.95 [0.60, 1.40] |
| 300 | 32 | −3.0 | −2.75 | −4.54 | **−4.83** | 2.08 [1.70, 2.45] |

* The local pilot control has the true count and noise, 25% of nominal packet energy in pilots, QPSK and list 128. The published experiment searched power splits. The [reconstruction](transition.md) fixes its choices and charges total pilot plus data energy. Different encoding dimensions and side information make this a **system** comparison.
* Our baseline has the same transmitter, covariance shortlist, gate and 32 ordinary passes as the final receiver. It omits tentative interference subtraction, shared-placement review and the new retry. At 300 users the three changes together account for about 0.29 dB of the 2.08 dB gap. At 100 users the gap is small enough that grid uncertainty includes a tie.
* The 104 historical draws pair the source words, iid gains, noise samples and public seeds at each load. Each design uses its own waveform. We verified the original pilot and baseline actions before replaying the final design and paired entire draws in 10,000 bootstrap replicates. These observations informed earlier research. The [independent confirmation](#independent-job-054-confirmation) uses fresh observations and installations. No published comparison is extrapolated to 320 users.
* At **50 antennas** use a different 5% target. On three range-finding draws at 300 users we measured 10.56%, 2.11% and 0.56% at −12.7, −12.1 and −11.5 dB. At 200 users the result at −12.4 dB was 2.17%. These locate the new energy grids only. See [comparison limits](literature.md#what-is-worth-claiming-for-the-final-receiver).

## Frozen eight-antenna reference

**19 December 2026.** Use the `anchor` service with the `final` receiver from commit `35b1d84a2095d1076da2fccf73bf057fa791a828` as the reference for subsequent comparisons. The completed Job 054 release is `34f49d22d02057d4b67b1c5bd98784a75b2d5986c68ff6276c71d931be756631`. The [regression test](test_design.py) fixes the parameters and the energy assigned to every prefix. The design is fixed across loads. Each installation draws a public table once, and the reported results cover multiple installations.

For 100 uniform bits and 3,200 complex uses at eight independent antennas, install one public 15-bit placement map, 18 check bits inside a length-256 polar code, scrambled and quarter-turned BPSK, 109 quiet positions and four energy levels (0.771, 0.831, 0.966, 1.330, rounded). The placement fixes the level. Mean packet energy is one. Each terminal knows only its message and this public installation. The receiver starts cold with no user count, noise level or channel coefficients. Each device has one independent unit-variance complex Gaussian gain per antenna throughout a frame. No transmit inversion, path loss, correlation or synchronisation errors.

Use `final54.design("anchor","final")` and `service54.run(frame, combine="adaptive", review=True, resume=True)`. After ranking placements by covariance, the receiver keeps the original channel axis while subtracting half the estimated interference from other tentative packets. It only does this in a crowded frame and skips an update if its predicted energy exceeds the observation energy. Fit all accepted channels together after every productive pass. [Previous receiver and load switch](array.md#what-changed).

**New step.** When an ordinary pass first adds nothing, try one wider search on at most 128 still-open placements above the same spectral gate. Require the crowded-frame switch, at least 16 existing reports, room under 320 and remaining check budget. For each placement try the original axis and an axis refined using the polar code. A successful retry restarts cancellation within the original 32-pass limit. Finally review accepted placements for a distinct second suffix if at least 64 reports passed the frame veto. Output length remains free. At 50 antennas the existing scatter design keeps 20 passes.

## What the array is telling us

On a given placement, undo the public rotations and signs. The rows $y_i$ of the whitened observation point roughly along a common unknown line, with a plus or minus sign for each coded bit. Estimate that line by the first principal component. The frozen polar inputs constrain which strings of signs make sense. They can thus improve the line estimate before the packet passes a check.

| First pass only, 320 users | True placements above gate | Raw | Previous | Frozen-bit update | True channel, raw observations |
|---|---:|---:|---:|---:|---:|
| 4 antennas, +2 dB | 73.2 | 22.2 | 28.3 | 29.0 | 27.2 |
| 8 antennas, −4.6 dB | 99.2 | 24.0 | 29.8 | 31.2 | 43.3 |
| 16 antennas, −8.5 dB | 135.2 | 48.5 | 57.3 | 62.2 | 104.8 |

Means on six development frames per row, one reference suffix per occupied placement. Each column tries the same gated true placements. The last column supplies the true direction and amplitude but leaves the interference in place, so it need not dominate interference cancellation. No oracle enters the full decoder. At 16 antennas varying the subtraction strength according to the ratio of individual to aggregate prediction energy reached 58.0. A small rotation reached 61.0. The approximate iterative channel/sign corrections reached at most 43.8. A separate all-true-placement diagnostic put a known quadrature component into every transmitted chip at **fixed total energy**. At 16 antennas the raw 54.2 first-pass reads became 55.2 at 3% reference energy and 45.8 at 8%. This tests one embedded reference construction.

Updating directions throughout cancellation reduced final error at 16 antennas from 7.66% to 7.03% on six further draws, but raised it from 29.62% to 38.59% at four. Hence we restrict refitting to the stall. At 16 antennas, replaying ten earlier residuals gave 312 missed messages. Of these, 309 had unclaimed placements and only 191 distinct true placements survived the actual final shortlist and gate. Given all 309 placements the ordinary line read 26 and the true channel read 254. **There is still estimation and discovery headroom.** These conditional diagnostics cannot be converted to dB.

### Why the retry might work

Use the [spectral strength estimate](array54.py) and the in-sample scale correction in [refine54.py](refine54.py) to initialise the half log-odds $x_i$. Four polar sum-product sweeps give extrinsic log-odds $b_i$ from the frozen bits. For three updates compute

$$
\mu_i=\tanh(x_i+b_i/2),\qquad h=\sum_i\mu_i y_i,\qquad
x'_i=\frac{\sqrt{s}\,(y_i^\top h-\mu_i\|y_i\|^2)}{\max(1,\|h\|)},\qquad
x_i\leftarrow(x_i+x'_i)/2.
$$

Here $s$ is the leading covariance eigenvalue above one. Removing the chip's own term prevents a direct vote for its current sign. Its influence through the fitted axis and other messages remains. Both signs are covered by the last polar input. These updates are approximate.

Decode two lists of 128. A candidate sign string $z$ of length $C$ gives vector $u=Y^\top z/\sqrt C$ of dimension $d=2M$. Under a white Gaussian approximation compare unit variance to unknown variance $v\ge1$. Maximising $-d\log v/2+(1-1/v)\|u\|^2/2$ gives $\hat v=\max(1,\|u\|^2/d)$ and score $d(\hat v-1-\log\hat v)/2$. Rank candidates above $B\log2-\log320$ before looking up any tags. The cutoff is a heuristic. Whitening and data-dependent selection preclude interpreting this score as a calibrated test. The tag argument below controls false returns.

| Eight paired development frames | Previous | One list of 256 | Two lists of 128 |
|---|---:|---:|---:|
| 8 antennas, 250 users, −5.0 dB | 11.91% | 10.26% | 9.91% |
| 8 antennas, 320 users, −4.6 dB | 7.94% | 6.18% | 6.22% |
| 16 antennas, 320 users, −8.65 dB | 11.64% | 10.12% | 9.18% |
| 4 antennas, 320 users, +3 dB | 13.67% | 7.70% | 13.13% |

Both retry variants have the same path cap and ranking rule. One severe frame accounts for much of the four-antenna difference. At eight antennas a wider list explains much of the gain. The separate direction estimate is most promising at 16. Equal path caps do not imply equal computation.


### Fresh energy curves

[Paired retry curves](../../results/dec54_fading/array/retry.png)

Mean membership miss plus mean false fraction among returns, with an empty list contributing zero false fraction. Match public bank, messages, fading and standardised noise across the two arms and four energies. Twelve independent draws per service and load, each reused at every energy. Interpolate the **last** transition into compliance, with lower transmit $E_b/N_0$ better.

| Antennas / users | Previous, 10% | Retry, 10% | Saving | Fewer / same / more missed | Mean decoder seconds |
|---|---:|---:|---:|---:|---:|
| 8 / 250 | −4.925 | −5.018 | 0.094 dB | 47 / 1 / 0 | 6.03 → 7.35 |
| 8 / 320 | −4.601 | −4.621 | 0.020 dB | 41 / 7 / 0 | 10.41 → 11.91 |
| 16 / 320 | −8.549 | −8.671 | 0.122 dB | 48 / 0 / 0 | 15.30 → 18.61 |

Across the 144 paired decisions, false copies rose from 57 to 62. Timings exclude shared setup and reflect concurrent local workers. At eight antennas and 320 users, error fell from 29.88% to 24.68% at −4.85 dB but was already 9.92% before retry at −4.6. Correcting individual packets can move the crossing very little when a few stalled frames set the slope. Four thousand paired resamples give interpolated savings of 0.072–0.131, 0.011–0.102 and 0.094–0.156 dB respectively. **All three intervals include zero once grid uncertainty is included** (−0.25 to +0.50, +0.50 and +0.45 respectively). The 5% missed / 2% false crossings are incompletely bracketed. The [earlier 0.315 dB improvement](array.md#what-sets-the-energy-threshold) used different seeds. Do not add the gains.

**Fixed installations.** Four new public banks, each reused for six new draws at both energies, gave 8.61% → 7.40% at −4.60 dB and 5.70% → 4.77% at −4.35 dB (8 antennas, 320 users). Averaging the two nodes within each bank the improvements were 1.12, 0.94, 1.23 and 0.99 percentage points. Neither receiver lost half the messages on any draw. These observations do not estimate a rare failure rate.

## When will cancellation stop?

[Finite model](stall54.py) · [Power optimisation](allocation54.py) · [Original calibration](design.md)

Fitting the first packets also fits some of the remaining signal. In $D=n-q$ active sites, a rank-$r$ least-squares subtraction leaves a projector of trace $D-r$. An independent, isotropic unit packet retains expected squared norm $(D-r)/D$ by the trace identity. Actual selections are dependent. Use the trace result as an approximate loss of matched signal-to-noise ratio.

Let $a_i=e_i\|h_i\|^2/M$ and $t_i=2Ma_i/(C\theta_i)$, where $\theta_i$ is an isolated polar decoding threshold draw. Fit a single interference multiplier $\eta$ to the *number read on the opening pass*, taking the upper fraction read from the samples $(t_i-N_0)D/\sum_{j\ne i}a_j$. Six development draws at 320 users give 0.876, 0.933 and 0.978 at four, eight and 16 antennas. These are offline model parameters. Neither transmitter nor decoder sees a fitted frame statistic from the simulator.

Sort $v_i=t_i+\eta a_i/D$ in ascending order, and take $A_j=(\eta/D)\sum_{i\le j}a_i$ in that order. Self-interference is excluded by the added term. Approximate the margin at rank $j$ by

$$
m_j=\underbrace{(1-(K-j)/D)}_{\text{fraction left at its serial turn}}v_j-A_j .
$$

This is a deliberately simple model. It charges a packet for the shrinkage at its own turn even when several packets can decode together, and scales the small self correction too. Write $w_j=m_j+A_j$ which stays sorted. If $q_t$ survive, update $q_{t+1}=\#\{j:w_j<N_0+A_{q_t}\}$ from $q_0=K$ and stop at zero or the pass cap. With unlimited passes, losing at least half is **equivalent within this model** to

$$
N_0 > \min_{j\ge\lceil K/2\rceil}m_j .
$$

If a rank violates the margin, every larger surviving prefix retains at least that rank. Otherwise the count must decrease until fewer than half survive. For a finite pass cap the update is monotone in noise, so bisect each draw's last safe noise. Its lower 5th percentile gives a conservative empirical tail checkpoint. This 5% is a design sensitivity, separate from the error objective. It is no guarantee about actual failures. We budget the old one-answer collision fraction when screening mean error, conservatively pricing collisions before the review.

| Frozen previous receiver, 12 fresh conditions | Mean absolute error predicting misses | Predicting severe-frame frequency |
|---|---:|---:|
| Isolated thresholds | 10.65 points | 11.15 points |
| Fit opening yield only | 8.86 | 4.88 |
| Also charge channel fitting | 3.84 | 6.88 |

At 250 users and −5.1 dB the last model predicted 11.85% missed versus 12.8% measured. At 320 users and −4.6 dB it predicted 18.9% severe frames versus 0/12. Across these tests it improved the mean forecast but worsened the tail forecast relative to fitting only the opening yield. At four antennas and +3 dB it predicted 3.47% missed versus 11.66% on ten earlier draws. The model describes the ordinary search before retry and ignores list selection, adaptive refits and correlated errors. Six calibration frames at one load cannot establish transport to a different polar length.

### What this changes at the transmitter

The continuum calculation has a useful simplification. In the original normalised coordinates let $F(x)$ be the fraction with tolerance below $x$ and $H(x)$ their partial received energy. If $\beta=(K-1)/D$ and $\lambda$ is the normalised load in [the earlier calculation](allocation54.py), the projected noise margin becomes

$$
G(x)=x[1-\beta+\beta F(x)]-\eta\lambda H(x).
$$

Both $F$ and $H$ are linear in the mass assigned to each energy. For any fixed tolerance grid and candidate quantile interval, bounds on required noise therefore remain **linear constraints** on the masses. On a mesh cell a lower bound uses the left endpoint for the first product and the right endpoint for $H$. The upper bound tests reached grid points. Preserve mean energy one, maximise the minimum retained noise fraction relative to each load's best four-level table, and round masses to placement counts only afterwards. These numerical brackets concern the unrounded continuum programme on a discrete energy alphabet.

At eight antennas it retained 96.0–97.3% in that programme. The rounded solution puts 25,801 of 32,768 placements near unit power. In finite draws the 320-user joint mean/tail design estimate was only −4.00 dB, against −4.41 for the installed table. Finite fluctuations can reverse a continuum recommendation.

The finite search compares polar lengths 128/256/512 and nine spreads on the original menu over 10, 100, 200, 250, 300 and 320 users. Restrict the menu as in [the service rule](design.md), then minimise worst dB regret plus a quarter of mean regret. With 512 draws, combining the mean and tail criteria selected length 256 and spread 0.5 at eight antennas, and equal power with length 256 at 16. Moving $\eta$ by just ±3% changed the preferred spread from 0.375 to 0.625 on a finer eight-antenna menu. Check in the full receiver before changing an installation.

| 8 antennas, ten new paired frames | Spread 0.50 | 0.625 | Installed 0.75 |
|---|---:|---:|---:|
| 100 users, −5.70 dB | 8.10% | 9.40% | 10.61% |
| 250 users, −5.10 dB | 7.98% | 9.50% | 11.65% |
| 320 users, −4.55 dB | 37.76% | 22.98% | 14.26% |
| Severe frames at 320 | 4/10 | 2/10 | 1/10 |

The heavier upper level helps start a cancellation sequence. The first pass read 26.0, 28.4 and 31.9 packets respectively in the last test. Keep 0.75 when the service must include 320 users. All three missed the target at this particular stress point.


### Sensitivity to residual interference

The fit above charges the lost dimensions against the whole observation. As a sensitivity check suppose a fraction $\gamma$ of interference also shrinks like the desired packet. Replace $A_j$ by $[1-\gamma(K-j)/D]A_j$. Both sequences are still sorted so the finite calculation and barrier proof survive. The continuum linear programme uses $\gamma=0$ only. For positive $\gamma$, multiplying the remaining interference by its shrinkage introduces products of distribution moments.

After inspecting the 12 conditions, trying $\gamma=1/2$ gave 1.55 points of error on mean misses and 2.55 on severe frequency. At $\gamma=1$ the figures were 2.14 and 1.89. Treat this as sensitivity **on reused data**. In five earlier transfer conditions the error on mean misses actually rose from 2.52 to about 2.8 points. On the two fixed-installation energy nodes the three variants gave 7.71, 3.38 and 1.15 points of mean absolute miss-prediction error. These approximations suggest where to sample, and cannot replace the receiver curves.

### Can we cheaply reject a risky design?

Changing length from 256 to 512, adjusting its gate and reducing spread from 2 to 1.5 was the finite model's preferred four-antenna alternative. At 100 users and −0.5 dB, combined error fell from 17.75% to 10.00%. At 320 users and +3 dB it rose from 16.76% to 88.87%. All eight longer-code frames stalled severely against two with the original. This comparison changes both length and spread. Keep the existing 256-chip transmitter.

After seeing this failure we drew 16 **separate** synthetic frames at 320 users per design. Run just the first pass with its own geometry, use its mean correct count to calibrate $\eta$, then forecast at a different energy with $\gamma=1/2$. Full-receiver errors below are missed copies alone. The model describes the pre-retry process, so agreement need only be approximate.

| Service and variant | First reads | Fitted multiplier | Forecast miss | Measured miss |
|---|---:|---:|---:|---:|
| 4 antennas, 256 signs | 23.2 | 0.969 | 17.1% | 16.4% |
| 4 antennas, 512 signs | 13.4 | 1.059 | 89.4% | 88.9% |
| 8 antennas, spread 0.50 | 24.9 | 0.958 | 43.4% | 37.7% |
| 8 antennas, spread 0.625 | 26.4 | 0.965 | 36.6% | 22.3% |
| 8 antennas, spread 0.75 | 28.9 | 0.966 | 26.9% | 14.1% |
| 16 antennas, equal | 55.6 | 0.974 | 10.6% | 9.4% |
| 3,000 uses, 8 antennas, spread 1 | 35.7 | 0.956 | 6.3% | 5.6% |
| 3,000 uses, 8 antennas, spread 0.75 | 28.1 | 0.972 | 12.8% | 3.5% |

Calibration → test dB at four, eight, 16 antennas and 3,000 uses were +2 → +3, −4.6 → −4.55, −8.5 → −8.65 and −3.5 → −4.0. Only the last test used 310 users. Its two variants gave 5.69% and 3.63% combined errors on eight draws. **Recalibrate after changing geometry.** The first-pass check caught the disastrous length change and correctly ranked the 3,200-use spreads, yet reversed the ranking at 3,000. A full heavy-load comparison remains essential before installing the transmitter. No new 3,000-use design is selected from a single energy point.

## What is mathematically constrained?

[Calculations](limits54.py) · [Earlier single-answer bounds](design.md#how-many-possible-answers-must-a-polar-list-cover) · [Two-answer accounting](array.md)

**1. The check budget still works.** A placement can contribute at most $L=32\cdot32+2\cdot128+32=1312$ paths including review. The retry replaces no ordinary rounds in this upper bound. With $P=2^{15}$ placements, checked alphabet $D_c=2^{17}$ and weighted work $W=2560$, let $r=W/(D_c-L)$ and $b_k=\binom{k}{2} L/[P(D_c-L)]$. The earlier exceptional probability is $\delta_k$. The [same failure-path argument](array.md) gives

$$
\mathbb{E}\frac{V}{R\vee1}\le\delta_k+r+b_k/65.
$$

Here $R,V$ are output and false counts. At 320 users the bound is **1.9986%**. The cap of 128 positions considered in a retry affects work but does not multiply the paths on one placement. All lists and their ordering are blind to unqueried tag values. Use the same check budget through the retry. No guarantee for a particular reused table follows.

**2. The number of false reports can be bounded more tightly at low load.** Count false acceptances $V_*$ even if the final frame veto suppresses them. Before any query there are at most $k+V_*$ earlier accepts. Since each query costs at least $1/(k+1+V_*)$, their number is at most $W(k+1+V_*)$. Applying the same conditional success bound to each ordinary query, adding one possible second wrong success per multiply occupied placement and charging the exceptional event at 320 gives

$$
\mathbb E V\le\mathbb E V_* \le
\frac{320\delta_k+r(k+1)+b_k}{1-r}.
$$

Take the smaller of this and 320 times the false-fraction bound. At 99 users this permits 2.014 excess reports on average, against 6.4 from the original 2% bound alone.

**3. Energy at adjacent loads.** Give the detector the other $K-1$ signals. Test whether it returned an extra copy of an independent, uniform trial message. If absent, the probability is at most the preceding count bound for $K-1$ divided by $2^B$. If present, the test agrees with membership except for a repeat with probability at most $(K-1)2^{-B}$. This comparison needs the same decoder and power table at both loads.

After removing those signals, the energy along the known trial waveform in units of $N_0$ is Gamma with shape $M$ and scale 1 under absence, $1+\rho e$ under presence, where $\rho=BE_b/N_0$ and $e$ is the packet level. A common likelihood-ratio threshold across levels gives the most favourable detection probability at that false allowance. Invert its miss rate to obtain the adjacent-load bound. The 10% combined target implies at most 10% missed, so this is a necessary condition even with perfect knowledge of the other users.

**4. The previous polar-list bound needs a correction.** For a singleton placement force all tag tests there to fail. Before the first match there are at most $L_0=L-32$ raw paths. Use the [antipodal cap calculation](design.md#how-many-possible-answers-must-a-polar-list-cover) at $B-J+r_{\rm tag}-1-\log_2 L_0$ bits. If the true lifted index never appears, a later review can only rescue it after an earlier false match there. Conditional on the true tag and this forced-failure trajectory, the remaining table gives such a match with probability at most $L_0/D_c$ by a union bound. Multiply the singleton cap loss by $1-L_0/D_c$. The capacity loss per placement is now $\mathbb E[(Z-2)_+]$ with $Z\sim{\rm Binomial}(K,1/P)$, giving $P\mathbb E[(Z-2)_+]/K$ overall. Add this disjoint loss and allow the same repeated-message correction as before.

| Antennas / users | Target | Frame entropy | List cap only | Adjacent load | Updated polar list | Strongest necessary dB |
|---|---:|---:|---:|---:|---:|---:|
| 8 / 100 | 10% | −9.52 | −7.12 | −6.84 | −7.13 | −6.84 |
| 8 / 250 | 10% | −8.30 | −7.12 | −6.89 | −7.13 | −6.89 |
| 8 / 300 | 10% | −7.87 | −7.12 | −6.90 | −7.13 | −6.90 |
| 8 / 320 | 10% | −7.69 | −7.12 | −6.90 | −7.14 | −6.90 |
| 4 / 320 | 10% | −2.92 | −1.27 | −1.03 | −0.86 | −0.86 |
| 16 / 320 | 10% | −11.22 | −10.71 | −10.51 | −11.28 | −10.51 |
| 50 / 300 | 5% | −15.55 | −14.69 | −14.51 | −16.40 | −14.51 |

The maximum is a floor under the specified assumptions, never an achievable curve. At 8 / 320 the distance to that floor from the fresh retry estimate is 2.28 dB. At 16 / 320 it is 1.83 dB. These are ceilings on possible further savings for the specified receiver constraints, including the mean false guarantee. The cap-only column can be used without that guarantee. Changing the encoder or revealing tags to the search changes which bounds apply.


## Reproduction

From `jobs/054_fading` in the locked environment, with one BLAS thread per worker. The diagnostic residual replay uses the archived `transfer` and `energy` panels from [the previous study](array.md#reproduce). The paired paper comparison requires the [original confirmation and paper_match results](design.md). New cluster measurements need neither archive. Numerical tables and charts stay under `results/dec54_fading` outside git.

```bash
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
uv run --no-sync python -m unittest test_design test_fading test_transition
uv run --no-sync python opening54.py
uv run --no-sync python opening54.py adaptive amp refit turbo code decoder
uv run --no-sync python opening54.py pilot
uv run --no-sync python opening54.py late
uv run --no-sync python trial54.py directions retry width confirm powers robust range sites --workers 4
uv run --no-sync python trial54.py paired --workers 4
uv run --no-sync python stall54.py
uv run --no-sync python stall54.py check confirm transfer sites
uv run --no-sync python stall54.py anchor four sixteen dense
uv run --no-sync python stall54.py calibrate
uv run --no-sync python limits54.py --final
```

Add `--read` to the trial commands and `calibrate` to reuse complete draws. The first-pass diagnostic seeds start at 5900001 and 5900101. Direction changes use 5901001–06. Retry development and its width control share 5902001–08. The new energy sweep uses 5910001–12. Power, geometry, 50-antenna range and fixed installations start at 5920001, 5921001, 5922001 and 5923001. New first-pass calibration uses 5930001–16. Per-panel grids are in [trial54.py](trial54.py). All 734 main decisions in these eight complete-receiver panels passed saved-action checks and none exhausted the weighted budget. Rows reuse draws across arms and energies. The separate five-load comparison adds 448 decisions on the historical 104 frames.

The [active 054 plan](README.md#running-job-054-on-pbs) uses 597-series observations and 598-series public installations. The 596-series synthetic fixtures only validate local execution. They are excluded from the reported curves. [Related results and scope of contributions](literature.md#what-is-worth-claiming-for-the-final-receiver).

