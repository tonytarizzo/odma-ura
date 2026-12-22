# 056 · What helps packets decode together?

[Receiver](feedback.py) · [Power design](allocation.md) · [PBS instructions](#running-job-056) · [Local curves](../../results/dec56_feedback/curves.png)

The control is the [frozen Job 054 receiver](../054_fading/closure.md). Our array experiments use independent block Rayleigh fading, one cold frame, unknown load, noise and channels, mean packet energy one and no pilots. The transmitter knows its own message and a public table. The reference has 100 bits, 3,200 complex sites including 109 quiet ones, 256 polar signs, 15 placement bits and an 18-bit tag. One antipodal bit is ambiguous. Pilot comparisons and the real-channel diagnostic keep their separate assumptions.

## What changed

* **The receiver.** Fit the channels of tentative packets together using soft polar decisions. On larger arrays test the leading eigenvalue directly, so a weaker ranking cannot discard useful packets first. Give unclaimed placements a final chance after cancellation.
* **The transmitter.** A [linear program](allocation.md) chooses an eight-antenna table without observing actual traffic. The new three-level table helps at light and moderate loads. Keep the wider four levels when a full frame at 10% error is the priority. A 2% target favours narrower powers, with a different allowance for verifying tentative packets.
* **The large array.** A regularized fit makes a small additional improvement. Sharing physical sites across four scrambling alternatives makes the receiver faster at similar accuracy. This changes the codebook and requires a joint treatment of the alternatives.

## Confirmed results

All 120 tasks and 1,896 decisions matched the submitted release. Recomputing membership misses and false returns from the saved lists reproduced every score. No vetoes or exhausted verification budgets occurred. Measured receiver CPU time totalled 13.02 hours. Both eight-antenna panels reused the same 12 public codebooks with four separate frame draws per codebook per target. The large array used eight codebooks with three frames each.

Required transmit $E_b/N_0$ in dB at the indicated mean combined error. Positive savings favour 056. The last two columns show sensitivity to omitting each installation in turn and a more conservative 95% resampling range allowing any crossing inside the measured brackets.

| Antennas / users | Target | 056 choice | 054 | 056 | Saved | Omit one | With grid uncertainty |
|---|---:|---|---:|---:|---:|---:|---:|
| 8 / 320 | 10% | Same four powers, new receiver | −4.62 | −4.71 | **0.09** | 0.08 to 0.13 | −0.12 to 0.36 |
| 8 / 320 | 10% | Three levels | −4.62 | −4.63 | 0.01 | 0.00 to 0.03 | −0.24 to 0.24 |
| 8 / 320 | 10% | Half spread, 19-bit policy | −4.62 | −4.49 | −0.13 | −0.14 to −0.08 | −0.36 to 0.12 |
| 8 / 320 | 2% | Half spread, 19-bit policy | −3.61 | −3.97 | **0.36** | 0.34 to 0.38 | 0.00 to 0.80 |
| 50 / 300 | 5% | Regularized fit | −12.37 | −13.00 | **0.63** | 0.61 to 0.65 | 0.30 to 0.85 |
| 50 / 300 | 5% | Fit with shared placements | −12.37 | −12.96 | **0.58** | 0.56 to 0.60 | 0.30 to 0.85 |

* **Starting cancellation.** At −4.74 dB with the original four levels, first-pass acceptances rose from 30.7 to 38.4. Frames missing at least half fell from 5/48 to 1/48 and combined error from 17.92% to 10.75%. All 12 installations improved. CPU time rose from 19.8 to 26.8 seconds. The same 056 receiver with three levels lost nine frames severely. The energy grid is wider than the estimated saving for the four-level design.
* **Finishing weak packets.** At −3.90 dB the narrower 19-bit policy started more slowly (33.0 vs 37.4) yet cut weakest-class misses from 5.48% to 2.83%. Total misses fell from 433 to 278 and false reports from 15 to two. Combined error fell from 2.92% to 1.82% across 48 frames, improving on all 12 installations. CPU time rose from 12.0 to 18.1 seconds. This compares complete policies, including check budgets. Only 054 and this policy ran on the 2% panel.
* **Spatial screening.** At −12.9 dB the first pass accepted 110, 175 and 171 reports on average for 054, regularized and shared respectively. Error was 15.63%, 3.71% and 4.17% at 81.2, 48.7 and 24.2 CPU seconds. Both alternatives improved on all eight installations. Sharing is a different transmitter. The 0.05 dB spread between variants is smaller than the grid step. Removing just the final append-only pass costs 0.09 and 0.08 dB respectively, compared with 0.01 at eight antennas and 10%.

**Choice before deployment.** Use the original four-level transmitter with the 056 receiver at eight antennas for the broad 10% service. Consider the narrower 19-bit configuration for a dedicated 2% service. Keep 054 as the historical reference. At 50 antennas prefer the shared option for a new deployment and the ungrouped fit for installed transmitters. The confirmation array has no pilot arm.

Run `uv run --no-sync python jobs/056_feedback/analyse56.py` after merge for the [curves](../../results/dec56_feedback/cluster/f0603bac4ed700491ea1f52c8a64f7c9560379077db54493acd2cb7dfc88b534/comparison.png) and [diagnostics](../../results/dec56_feedback/cluster/f0603bac4ed700491ea1f52c8a64f7c9560379077db54493acd2cb7dfc88b534/diagnostics.csv).

## Local evidence

### Same transmitter, fresh frames

Required transmit $E_b/N_0$ in dB, lower is better. Mean combined error is the fraction of sent words missing by membership plus the fraction of returned words that are false, zero for an empty return in the latter term. Interpolate the last crossing without extrapolating. Within a comparison the messages, public seed, channel and standard noise draws are paired across all energies. Except where specified each frame uses a new installation. These are local estimates on finite grids.

| Antennas | Devices | Bits / complex uses | Target | Frames per point | 054 | 056 `new` | Saving |
|---:|---:|---|---:|---:|---:|---:|---:|
| 4 | 320 | 100 / 3,200 | 10% | 16 | 2.62 | 2.30 | 0.32 |
| 4, repeat | 320 | 100 / 3,200 | 10% | 24 | 2.47 | 2.13 | 0.34 |
| 8 | 100 | 100 / 3,200 | 10% | 16 | −5.45 | −5.49 | 0.04 |
| 8 | 250 | 100 / 3,200 | 10% | 16 | −5.02 | −5.05 | 0.03 |
| 8 | 320 | 100 / 3,200 | 10% | 32 | −4.57 | −4.69 | 0.12 |
| 16 | 320 | 100 / 3,200 | 10% | 16 | −8.58 | −8.69 | 0.11 |
| 50 | 300 | 100 / 3,200 | 5% | 16 | −12.38 | −12.93 | 0.55 |
| 6 | 300 | 100 / 3,840 | 10% | 12 | −3.47 | −3.55 | 0.08 |
| 12 | 300 | 100 / 2,880 | 10% | 12 | −6.69 | −6.81 | 0.12 |
| 8 | 300 | 64 / 3,072 | 10% | 12 | −4.79 | −4.86 | 0.07 |
| 8 | 300 | 128 / 4,096 | 10% | 12 | −5.08 | −5.14 | 0.07 |

The last four rows transfer the same receiver choice with the quiet fraction held near 109/3,200. Use 128 or 512 signs on the short or long payload. The 054 column there is its receiver run locally on that same new waveform. Gains are computed before rounding. The smaller gains lie within the sampled grid uncertainty. At four antennas the earlier 12-frame panel gave just 0.04 dB. At eight antennas and −4.75 dB, severe failures (at least half missed) fell from 7/32 to 2/32. Without the append-only final review the eight-antenna 320 crossing was −4.68 dB, and at 50 antennas it was −12.82 dB.

[Thresholds and paired grid ranges](../../results/dec56_feedback/thresholds.csv) · [Energy nodes](../../results/dec56_feedback/points.csv) · [Replayed installations](../../results/dec56_feedback/matched54/energy.png)

### Replaying the earlier benchmark

The following 10% crossings reuse the eight-antenna observations of 054. The new transmitter uses the same messages, fading and standard noise. The pilot consumes 25% of transmitted energy and has the activity and noise inputs. The 320-user pilot comes from 055. This is a retrospective comparison. The panels above use separate draws.

| Devices | 10 | 50 | 100 | 150 | 200 | 250 | 300 | 320 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Frames per energy | 12 | 12 | 16 | 16 | 16 | 20 | 24 | 32 |
| Local pilot | — | — | −5.37 | −5.07 | −4.66 | −4.10 | −2.55 | −1.67 |
| 054 | −6.10 | −5.59 | −5.65 | −5.44 | −5.33 | −5.11 | −4.84 | −4.67 |
| 056 original powers | −6.10 | −5.60 | −5.69 | −5.46 | −5.40 | −5.16 | −4.92 | −4.74 |
| 056 three levels | −6.43 | −5.91 | −5.92 | −5.73 | −5.58 | −5.41 | −4.92 | −4.62 |

On the paired replays 056 with original powers saved 2.36 and 3.07 dB against the pilot at 300 and 320 users. At 50 antennas and 5% error, sharing saved 0.76 dB against the pilot at both 200 and 300 users. Add `--pilots` to `analyse56.py` to verify these comparisons against the archived 054 and 055 decisions.

All three pilot-free versions returned empty lists on the 12 silence frames. The 10-device step is especially coarse. Nearly half of the three-level resamples lack an endpoint, and the observed energy per message differs from the public mean by 0.10 dB. At 300 devices the two 056 designs are effectively tied. At 320 the original powers win on both sets of draws. Each pilot-free row is fixed from silence through full load.

### Power and reliability

At eight antennas the four-level design uses placement shares 10,924 / 5,461 / 5,461 / 10,922 out of 32,768. A label selects its energy during encoding. Halving deviations from one reduces the peak from 1.33 to 1.165. The optimized three-level table uses 8,356 / 12,097 / 12,315 labels near 0.85 / 0.90 / 1.20. Every table has exactly unit mean. An additional two-level control assigns one eighth of the labels to the strongest class, matching the original mean and variance.

| Fixed choice at installation | 100 devices | 250 | 320 |
|---|---:|---:|---:|
| 10% · 054 | −5.45 | −5.02 | −4.57 |
| 10% · 056 original powers | −5.49 | −5.05 | **−4.69** |
| 10% · two matched moments | −5.67 | −5.22 | −4.62 |
| 10% · three optimized levels | −5.72 | −5.33 | −4.61 |
| 10% · three optimized levels, 19-bit tag | −5.71 | −5.28 | −4.57 |
| 10% · half spread, 19-bit tag | **−5.79** | **−5.36** | −4.47 |
| 10% · half spread, 20-bit tag | −5.77 | −5.29 | −4.16 |
| 2% · 054 | −4.16 | −3.84 | −3.49 |
| 2% · 056 original powers | −4.16 | −3.91 | −3.57 |
| 2% · equal power, 20-bit tag | −4.41 | **−4.32** | −3.84 |
| 2% · half spread, 20-bit tag | −4.26 | −4.18 | −3.93 |
| 2% · three optimized levels, 19-bit tag | −4.30 | −4.17 | −3.92 |
| 2% · half spread, 19-bit tag | −4.39 | −4.27 | **−4.04** |
| 2% · half spread, 18-bit tag with stricter checks | **−4.52** | **−4.32** | −3.96 |

The 10% panels use the same 16, 16 and 32 frames as the first table. The 2% panels use 16, 16 and 24 different frames. Realized mean transmitted energy stayed within 0.05 dB of one in all six comparisons. Bold entries show the lowest estimate to two decimals.

**One installation across both targets.** Give each of the six load and error combinations equal weight. Relative to the lowest measured value in each cell, the half-spread 19-bit choice lost 0.07 dB on average and 0.22 at worst. Three levels with 19 bits lost 0.13 on average and 0.22 at worst. The frozen reference lost 0.37 and 0.54 respectively. This comparison uses the same observations to select and evaluate the best cell. At 320 devices the narrower 19-bit design saves 0.54 dB at 2% but costs 0.10 dB at 10% against 054. This trade-off motivates testing both targets on the same installations in the array.

**Reused installations.** At 320 devices, eight new public codebooks with four draws each gave −3.57 dB for 054 and −4.02 dB for the half-spread 19-bit policy at 2%. The 0.45 dB saving has a paired 95% resampling interval of 0.37 to 0.54 dB, or 0.20 to 0.80 allowing any crossing in the measured brackets. Resample whole installations. The 20-bit and three-level 19-bit alternatives both reached −3.92 dB. [Curves](../../results/dec56_feedback/choices/powers.png) · [Tables](../../results/dec56_feedback/choices/thresholds.csv)

**Eight-antenna cost.** On 12 further frames at 320 users and −4.6 dB, mean CPU times were 9.46 s for 054, 11.74 s for 056 with the original transmitter and 15.20 s with the narrower 19-bit design. At −4.0 dB the same methods took 5.59, 7.70 and 9.14 s. These timings exclude setup and compilation. The narrow policy again lost at −4.6 dB (16.72% combined vs 9.00% for 054) and won at −4 dB (1.77% vs 3.23%).

At 320 devices and −4 dB, keeping all 18 tag bits and the original allowance, halving the spread reduced combined error from 3.17% to 2.14%. With 20 bits and ordered verification the corresponding change was 3.37% to 2.14%. This attributes most of the observed improvement here to power. Shortlisting early is easier with more variation. At higher energy stalled frames become rarer and the weak packets matter more. The two-level control stalled in 9 of 32 frames at −4.75 dB, versus two for the installed four levels. Matching two moments misses that effect.

For the 2% screen reserve 0.5% for false returns. With 18, 19 or 20 tag bits the respective weighted check limits are 615, 1,268 and 2,560. The 19-bit version ranks lists by cost, caches failed checks and filters weak matches by the retry likelihood before checking. Its separate 18-bit control with those changes reached −3.96 dB at 320. The full 20-bit configuration uses a different budget and ordering from the original. This is a choice among complete policies. There is no evidence that a specific tag length is globally optimal. The error allowance covers false reports averaged over the random code construction. It cannot guarantee 2% combined error on a given installation.

**When does spread help?** A [calculation and controlled test](allocation.md#when-does-an-extra-power-level-help) separate stalled cancellation from the cost of the last weak packets. With a fixed 18-bit check and 320 devices, splitting unit energy into 0.85 and 1.15 reduced combined error from 30.61% to 7.46% at −4.6 dB, then raised it from 1.82% to 2.49% at −4 dB on the same draws.

**Predictive limits.** Twelve separate first passes per configuration calibrated one interference multiplier. For four, eight, sixteen and fifty antennas the model predicted 0.76, 0.35, 0.03 and 0.06 dB savings at 10% misses alone. Observed savings were 0.31, 0.12, 0.11 and 0.51. The initial packet count alone cannot predict the whole cancellation process.

### Larger arrays and the cost of discovery

At 50 antennas the old screen lost useful packets before decoding. On one 300-device opening it admitted 198 true placements. The new test admitted 253 and ran in 3.63 s vs 4.20 s. Across one complete bank of 32,768 placements at each of 8, 16 and 50 antennas the new first-pass shortlist matched an exhaustive float64 eigensolve. At four antennas forcing this change increased mean error at +2 dB from 16.85% to 19.50%. At eight antennas the change reduced error from 11.77% to 10.42% at −4.75 dB. Keep the original split pending stronger evidence.

At 50 antennas there are two additional options. With verified waveforms $X$, use $(X^*X+\nu I)^{-1}X^*Y$ for the accepted channels. Estimate the complex residual variance $\nu$ from the orthogonal complement of $X$, with the measured noise variance as a lower limit. This is the Gaussian conditional mean for independent unit-variance channels and white residual noise at a known variance. Here the noise floor and nuisance level are estimated. This differs from the earlier uncertain-symbol fit.

The faster option evaluates the expensive spatial test once per group of four sign patterns. Use their approximate polar likelihoods as weights for one tentative waveform per group, then check all unclaimed alternatives individually. This saves spatial work at the cost of extra polar lists. The approximation allows one dominant unresolved channel per group in the fit. Collisions remain in the simulation. At 16 antennas sharing four ways worsened the 10% crossing by about 0.06 dB. Keep this speed option specific to the large array.

| 50 antennas | 200, archived | 300, archived | 300, fresh | Error at −12.9 dB | CPU seconds |
|---|---:|---:|---:|---:|---:|
| Local pilot reconstruction | −12.40 | −12.20 | −12.21 | — | — |
| 054 | −12.66 | −12.40 | −12.38 | 15.29% | 50.7 |
| 056, unchanged encoder | −13.17 | −12.92 | −12.93 | 4.38% | 25.7 |
| 056, regularized cancellation | −13.18 | −12.97 | −12.97 | 3.69% | 24.9 |
| 056, regularized and grouped | −13.16 | −12.96 | −12.94 | 4.27% | 13.0 |

The first three numeric columns are 5% combined crossings from 12, 12 and 16 paired frames per node. The remaining columns use a further 16 paired frames at 300 devices, randomized order and one CPU thread, excluding public geometry and compilation. The grouped version calls about 2,045 final polar lists per frame versus 614 for regularization alone. The 0.01–0.03 dB differences are too small to rank reliably. The pilot control has the load and noise variance and spends 30% of packet energy on pilots. At a common −12.9 dB on the fresh energy grid it still ran faster than our receiver. Comparisons to that control are whole-system comparisons.

### How sensitive is the Li comparison?

[shortlist.py](shortlist.py) changes the placement score in the [local reconstruction](../055_comparisons/README.md#li), keeping pilot recovery, interleaving, soft refinement and CRC-list output fixed. In real IQ coordinates, let $h_i$ be the fitted channel of pilot $i$, $\rho$ the data-site occupancy probability and $V_i=N_0 I/2+\rho\sum_{j\ne i} h_j h_j^T$. Marginalizing one common BPSK sign under a Gaussian background gives a placement score $\sum_{t\in S}\log\cosh(h_i^TV_i^{-1}y_t)$ up to constants. Equal mask lengths remove the channel penalty. Use a rank-one downdate of the common inverse. This deliberately strengthens the local control. The published signed score and exact output policy remain unresolved.

| 100 devices, 10% combined | Li reconstruction | Modified shortlist | 054 | 056 original powers | 056 three levels |
|---|---:|---:|---:|---:|---:|
| 8 antennas, 16 frames | −3.35 | −3.58 | −5.65 | −5.69 | −5.92 |
| 16 antennas, 18 frames | −7.46 | −7.60 | −9.26 | −9.40 | — |

These rows reuse the earlier paired reconstruction panels. The Li adaptation knows noise and has 200 pilot uses within the 3,200. At 200 users with 400 pilot uses and −5.3 dB it retained 93 correct pairs vs 84, yet error remained near 90% on four frames. Improvements to a shortlist do not guarantee better completed decoding.

**Separate real-channel diagnostic.** Scalar filters score the same ten placements for every pilot. Undo the pilot-specific interleaver and compare polar evidence instead. On 16 fresh frames per load at 3 dB, unit gain and 30,000 real uses, the ten-placement version recovered 159/160 messages at load 10 vs 15/160. At load 20 it recovered 148/320 vs 13/320. Expanding to the number of detected pilots raised this to 293/320. None of these variants returned a false report on those draws. Pilot discovery itself found zero true pilots at 100 and 300 on the earlier six frames each. This experiment changes the association algorithm and lies outside the paper’s native setting.

## How much can a tentative packet tell us?

A candidate placement contains a noisy line in the real representation of the receive array. Its signs are unknown. Job 054 subtracts half the contributions predicted by independent signs on fitted axes, then searches for valid full messages. Here the polar constraints can improve the prediction before any check passes. All tentative paths ignore the public check tables. Only the final tag-blind lists go to verification.

* **Soft list.** Reuse the [local Li reconstruction](../055_comparisons/soft.py) to estimate a sign mean. Average polar paths in likelihood order and give the estimated discarded mass the uncoded sign prediction. Use the spike correction from 054 to scale the input. This approximates the code posterior on projected observations.
* **Average fitted waveforms.** For a white real array observation $Y=xh^T+Z$ with a fixed sign path $x$ of length $L$ and $h$ Gaussian with covariance $aI/d$, completing the square gives $E[xh^T|Y,x]=xx^TY/(L+d/a)$. Average those matrices over the list. Within the list the marginalized channel likelihood is proportional to $\exp(\|x^TY\|^2/[2(L+d/a)])$. Substituting a spike estimate for $a$ and retaining a separate off-list prediction are approximations.
* **Joint fit.** Put each tentative packet's soft signs, restored to their physical rotations and sites, into a column of $X$. Write $\mu_i$ for this column. For independent packet proposals the expected squared residual equals $\|Y-XH\|_F^2+\sum_i(L-\|\mu_i\|^2)\|H_i\|^2$. Indeed the cross terms factor across packets and every actual packet has squared sign norm $L$. Adding the channel prior gives
  $$
  \widehat H=(X^*X+\operatorname{diag}(L-\|\mu_i\|^2+d/a_i))^{-1}X^*Y .
  $$
  An uncertain packet therefore has less freedom to fit noise. This identity does not require independent signs **within** a packet. Proposals obtained from the same data are dependent in reality. The calculation optimizes a surrogate at fixed proposals.
* **Exclude the target.** Subtract other fitted packets only. For the stricter version, let $B$ be the inverse above and $R=Y-X\widehat H$. The residual after refitting every packet except $i$ is $R+(XB)_{:i}\widehat H_i/B_{ii}$ by the block inverse identity. This removes the target from the linear fit, while all initial proposals still share the original samples.

## Why a scrambling label is identifiable

In the [grouped experiment](scramble.py), the last zero to three placement bits choose signs on shared sites with common quarter turns. The payload, total energy and tag dimension stay fixed. For an unbiased independent prior the factors $\cosh(s_j t_j)$ are unchanged by every sign choice $s_j$. The covariance screen also ties. A code-aware receiver instead compares $\sum_{x\in C}\exp(\sum_j s_j t_j x_j)$, approximated by retained polar likelihood mass. The omitted normalization is common. Any two sign options differing by a codeword still tie for a linear code. Test all members of each selected group and separately record what picking the best member would recover. This is an array adaptation of the scrambling idea, separate from the scalar Yan reproduction.

## A finite-pass design calculation

Use [054's ordered surrogate](../054_fading/closure.md#when-will-cancellation-stop) with projected strengths $v_1\le\dots\le v_K$ and cumulative interference $A_m$ including the half-coherence adjustment. With $m$ survivors, the next wave leaves at most $j<K$ if $N_0\le v_{j+1}-A_m$. Define $B_j^r$ as the largest noise leaving at most $j$ after $r$ passes. Start with $B_K^r=+\infty$, $B_{j<K}^0=-\infty$ and $A_0=0$. Then
$$
 B_j^{r+1}=\max\left(B_j^r,\ \max_{m>j}\min(B_m^r,v_{j+1}-A_m)\right).
$$
Reaching at most $m$ and then at most $j$ suffices by monotonicity. Conversely, take the actual intermediate count as $m$. The first constraint increases with $m$, the second decreases. Only the two neighbors where $B_m^r+A_m$ crosses $v_{j+1}$ need testing. This computes the complete error curve without bisecting each target. For positive noise the mean surviving fraction is the fraction of all entries $B_j^r<N_0$ for $j<K$. A severe failure corresponds to $N_0>B_{\lceil K/2\rceil-1}^r$. The thresholds are exact for the surrogate. Real decoding can stall, restart and make false decisions.

For each target reserve up to one quarter for false reports, capped at the old allowance. Apply the [two-report bound](../054_fading/closure.md#what-is-mathematically-constrained) with $P=2^{15}$ placements, $L_c=32(32+1)+256=1312$ paths per placement, $D=2^{17}-L_c$. The largest integer weighted work $W$ satisfying
$$
 \delta_{320}+\frac{W+\binom{320}{2}L_c/(65P)}{D}\le 0.005
$$
is 615. This is an ensemble false-fraction guarantee only. Keep the original silence veto. Sorting by leading path cost and deferring the rest of a list after an informative pass use no untested check entries. They do not increase $L_c$. In the design model we additionally reserve the one-answer collision loss as a precaution, even though a review can recover a second suffix. We compare both mean and severe thresholds over six design loads. The severe target is half the combined target, a design preference. Use the larger dB requirement and minimize worst regret plus one quarter mean regret across loads.

## How the array searches

The old receiver sorted a covariance statistic, kept 1,024 placements, and required a leading eigenvalue above $t$. This misses some packets that would pass the eigenvalue test. On larger arrays test the gate **first**. For the whitened, aligned samples $Y_p$ of every placement,
$$
 \lambda_{\max}(Y_p^T Y_p/L) < t
 \quad\Longleftrightarrow\quad tI-Y_p^T Y_p/L\ \text{is positive definite}.
$$
A failed Cholesky factorization flags a candidate. This equivalence is exact in real arithmetic. [screen.py](screen.py) relaxes the float32 prefilter by $10^{-4}$, checks survivors in float64 and retains the top 1,024 by eigenvalue if needed. The numerical margin is a precaution, with no universal rounding guarantee.

The [candidate](feedback.py) is fixed before the confirmation draws. Below 12 antennas retain the original scatter shortlist and do three leave-one-placement-out soft fits. From 12 antennas use the direct screen and one joint fit. The split comes from the development data at 8 and 16 antennas. Both keep the original activity switch, cancellation of accepted messages, retry, shared-placement review and noise measurement. On an unvetoed output of at least 16 and fewer than 320 messages, consider one last list of 32 paths on up to 512 unclaimed placements. Use a lower spectral threshold, two soft direction updates and the existing likelihood gate from the retry. Keep the same weighted check budget throughout.

**Accounting audit.** The original secondary review only queries placements already claimed. The last list excludes every claimed placement. Their union therefore uses at most one 32-path list per placement. This preserves the check bound above. The older singleton *first-match* energy bound used 1,280 paths before the first success at that placement. For this receiver one must allow 1,312 in that argument. The adjacent-load test uses the expected number of false copies at $K-1$. Under absence, the probability of one extra copy of an independent uniform word is at most that count divided by $2^B$. Under presence, membership can differ from the extra-copy test by at most $(K-1)/2^B$. This needs one unchanged public law and receiver across adjacent loads. Changing the design with the actual load invalidates the comparison.

## Local evidence

The local audit verified 9,820 decisions from 89 panels plus 2,152 new decisions replaying 054. These include development tests, repeated frames at different energies and multiple versions of the receiver. The number of independent frames is much smaller. Regenerating 21 decisions in eight panels reproduced the returned messages, pass counts, estimates and scores exactly. Round sizes count newly accepted messages. A severe frame misses at least half the transmissions.

| Question | Experiment | Result |
|---|---|---|
| Does more feedback explain the opening? | 12 first passes per configuration, 320 devices at 8 antennas and −4.6 dB | 32.83 correct with independent signs, 35.08 using the soft list and 35.58 with direction correction. |
| Does this transfer through cancellation? | 16 completed frames at 8 antennas and −4.7 dB | 15.18% combined for 054, 16.37% for soft lists alone, 15.03% with an uncoded joint fit and 11.07% with three soft joint fits. Only two severe frames in the control. |
| Can a receiver choose a scrambling label? | 12 openings with eight alternatives, eight antennas | Code evidence picked about 46 of 94 true labels present, against one in eight by chance for a singleton. Trying all labels read 30.0 packets vs 29.75 without grouping. At 16 antennas reads fell from 47.58 to 40.08. |
| Was retry better than width? | 24 frames at eight antennas and 320 devices | −4.7 dB gave 22.13% with the refit versus 22.22% with width alone. At −4.5 dB the means were 7.65% and 7.87%. Little specific evidence for refitting here. |
| Are power-related stalls reproducible? | 96 frames per point at eight antennas and 320 devices | At −4.6 dB equal, half spread and installed powers had 48, 24 and 2 severe frames. At −4.4 dB they had 17, 6 and 1. The middle case uses half the installed spread. |
| Can early progress predict stalls? | Cut learned on 054 and tested on the 576 paired power decisions | Second-pass additions divided by the raw load estimate gave pooled AUC 0.86. The chosen cut caught all 98 severe outcomes but also flagged 252 of 478 others. At equal power and −4.4 dB the AUC was 0.66. These are correlated decisions. |
| Does ordering suffice at a tighter target? | 16 paired frames at eight antennas and 320 devices | Cutting weighted work to 615 at −4.6 dB increased error from 13.39% to 48.21%. Checking cheapest lists first still gave 45.08%. At −3.5 dB all gave 1.82%. |
| What does the spectral gate discard? | Replay 10 frozen residuals at 50 antennas, 300 devices and −12.4 dB | Of 147 misses on unclaimed placements, only 21 were still admitted. Supplying their placements to the raw list recovered 108. That number is oracle headroom. |
| Is recovery practical? | Eight new 50-antenna frames at −12.9 dB, 300 devices | Error fell from 14.79% to 5.63% with direct screening and 5.54% with one joint fit. Mean times were 56, 32 and 28 seconds. |
| Does the predicted stall margin transfer? | Fit [a margin](stalls.py) from the first two passes and the public power distribution | It caught 81 of 98 severe outcomes with 149 false alarms. On the 160 decisions of the new eight-antenna receiver it caught only 2 of 11. Leave intervention off. |

## Running Job 056

Use the repository root and the usual synced HPC environment. Jobs 054 to 056 are complete. Only the third command below submits work.

```bash
bash jobs/056_feedback/curves.sh plan
bash jobs/056_feedback/curves.sh smoke
bash jobs/056_feedback/curves.sh submit
```

The array has **120 single-core tasks plus a dependent validation job**, 1,896 receiver decisions, approximately 12.4 CPU hours in total. Each task requests 4 GB and 45 minutes. There is no concurrency cap. A public seed chooses one reusable installation, a separate seed draws one frame. Each task pairs all methods and energies on that frame. The three panels use fresh seeds and the following fixed choices.

| Antennas | Devices | Target | Installations × draws | Methods |
|---:|---:|---:|---:|---|
| 8 | 320 | 10% | 12 × 4 | Frozen 054, 056 with original powers, three levels or the same 19-bit policy as at 2% |
| 8 | 320 | 2% | 12 × 4 | Frozen 054, narrower powers with the 19-bit check |
| 50 | 300 | 5% | 8 × 3 | Frozen 054, regularized cancellation with and without shared placements |

After retrieval, run `bash jobs/056_feedback/curves.sh merge` against the same sources. It checks the full manifest and every saved decision before writing `points.csv` and `thresholds.csv` beside the JSON files under `results/dec56_feedback/cluster/<release>/`. Use `check` for validation alone. The directory also holds scheduler output under `cluster/logs/`. Incomplete energy brackets stay open. Intervals resample whole installations with all their frames.

## Reproduce locally

Use one numerical thread per worker. In `jobs/056_feedback`, prefix each Python command below with `uv run --no-sync python`. All generated data live under `results/dec56_feedback/`. Local experiments resume by file name. Use a fresh output directory after changing a receiver. The PBS driver separately checks its source digest.

| Purpose | Entry points |
|---|---|
| Verify implementation | `-m unittest -v test_feedback` |
| Run a panel or the full local campaign | `trials.py confirm8 --workers 2` or `trials.py all`. The second runs every development and confirmation panel and takes many hours. |
| Verify all local decisions and rebuild tables | `measure.py`, then `results56.py` and `results56.py --choices`. For a single comparison use `measure.py banks bankcontrol --target .02`. |
| Reuse 054 | Run `replay.py`, `replay.py --arm lp`, `replay.py --arm fast`, then `results56.py --replay`. Requires the archived 054 decisions. |
| Measure mechanisms | `opening.py --frames 12`, `screen.py`, `scramble.py`, `residual.py`, `terminal.py`, `stalls.py`. The last three use 054. |
| Power and thresholds | `allocation.py --spacing .0001`, `finite.py`, `sensitivity.py`, `sensitivity.py --compare`, `power.py anchor`, `calibrate.py`, `calibrate.py --read`, `shape.py`. The last uses the saved first-pass fit. |
| Pilot controls | `shortlist.py --compare` requires the 055 local panels, `pilot16` and the 054 replay. `shortlist.py real` reuses the 055 scalar pilots. `shortlist.py holdout` draws its own frames. |
