# ODMA–polar URA with unknown load

**Discussion draft · 12 December 2026. Scope revised 15 December after the first 048 return and the cold-frame studies.**

The [current results by research direction](../../../jobs/052_blind_noise/stability.md#coverage-by-research-direction) cover joint count and variance estimation, stalled frames, arbitrary output length, shared placements and peak constraints. The [pending Job 051](../../../jobs/051_stalls/README.md#running-job-051-on-pbs) keeps the initial blind curve even when it tries another path. The diagnostic examples below retain their original assumptions.

Can one receiver recover 100-bit reports from a single noisy sum, without the active count, at materially lower energy than a strong conventional receiver on the same resources? The first place to look is what happens to weak packets as interference cancellation proceeds. The first control is to measure how much the receiver loses when it has to estimate the load.

## What is actually transmitted

One gateway listens to $n=30{,}000$ synchronized channel uses. Each of $K$ terminals independently draws a uniform 100-bit message $w$. Terminals have no dedicated grants or identities in the code. Repeated messages and shared placements are legal. Success means recovering reports up to permutation, including their multiplicities.

For the [Job 045 transmitter](../../../jobs/045_polar_power/README.md), 14 bits select a public pattern $p$ of 256 positions among 30,000 and its energy $e_p$. The other 86 bits $v$ determine 16 CRC bits. A polar transform gives 256 signs. The transmitter puts them on the chosen positions and sends zero elsewhere. In the real signal coordinate,

$$
x(p,v)=S_p\sqrt{e_p/256}\,(-1)^{Gv},\qquad
y=\sum_{i=1}^{K}x(p_i,v_i)+z,\qquad
z\sim\mathcal N(0,\sigma^2 I),\quad \sigma^2=\frac{1}{2\cdot100\cdot10^{d/10}}.
$$

Here $G$ includes the CRC, $S_p$ places the chips and $d$ is average $E_b/N_0$ in dB. The physical benchmark has unit coherent gains and circular noise. The imaginary coordinate carries noise only. The three packet energies are proportional to $0.64,0.92,1.44$ with dictionary mean one. The normalization is fixed before the frame. Renormalizing over the active devices would require knowledge of who transmits. These classes depend on bits, so changing the field distribution in an application can change the actual energy and reliability seen by a device.

The [DEC-38 transfer](../../../jobs/044_polar_matched/transfer.py) scores possible patterns, computes soft evidence for their signs, and uses CRC-aided successive cancellation list decoding (SCL). It subtracts accepted waveforms, revisits weak decisions, fits integer counts and issues some wider searches. The [front end](../../../framework/polar_conditional_serial.py) already estimates interference on individual chips in its high-load mode. True $K$ controls the estimated remaining activity, pattern scores, shortlist, stopping and [output budget](../../../framework/polar_count_feedback.py). Removing the output cap alone leaves a receiver with privileged information.

## What the evidence changes

- At [12 and 14 bits](../../../jobs/033_matched_d2/README.md), changing the decoder on the same polar codebook closed much of the gap, and [learned chip energies](../../../jobs/034_polar_mapping/README.md) brought polar close to dense D2. D2 could score the entire alphabet. At 100 bits, finding promising complete reports is itself a major part of decoding. A small exact test can check algebra and expose a failure.
- On [flat 100-bit frames](../../CURRENT_STATE.md#dec-38-at-the-5-target-25-november-2026), DEC-38 saved about 0.27 dB against local native SIC at both 50 and 100 users. High-load results depend strongly on the transmitter. The earlier 13-bit, 512-chip balanced system and the 14-bit, 256-chip system differ in several ways. Changing only the packet energy policy in [Job 045](../../../results/dec45_power/analysis.md) moved the 250-user DEC-38 crossing from 4.07 to 2.69 dB, saving 1.38 dB with a paired grid-aware 95% interval of 1.20–1.55 dB.
- The latter crossing is close to the [Özates, Kazemi and Duman Figure 3 point](https://repository.bilkent.edu.tr/server/api/core/bitstreams/8f945603-60c8-4ac2-bbf3-ce194fce9025/content#page=4) near 2.70 dB. The local shortlist reconstruction crossed at 3.24 dB on the extended grid. The [replication gap](../../../jobs/044_polar_matched/reference.md) limits the claim to a gain over that implementation. The paper point has no paired uncertainty here.

The [full three-power panel](../../../results/dec45_power/analysis.json) has 64,000 reports at each energy across 256 frames. Membership and missed-copy totals agree at these points. Severe means at least half the frame was missed.

| Average dB | Weak misses | Middle | Strong | Total missed | False copies | Severe frames |
|---:|---:|---:|---:|---:|---:|---:|
| 2.40 | 12,265 | 2,112 | 190 | 22.76% | 1,109 | 16 |
| 2.50 | 8,699 | 1,044 | 160 | 15.47% | 994 | 5 |
| 2.70 | 2,585 | 327 | 88 | 4.69% | 721 | 0 |

At 2.40 dB the 5% budget is 3,200 misses. Holding the middle and strong results fixed leaves 898 weak misses, requiring recovery of **92.7%** of the current weak misses. A more modest 2.50 dB goal still requires 77.1%. These arithmetic checks can rule out a narrowly targeted repair whose maximum reach is too small. A change that alters the subsequent cancellation sequence needs its own full test.

### What happens on the reports DEC-38 actually missed?

I replayed the 144 overlapping [Job 044 local frames](../../../results/dec44_matched/confirm/) at two energies. For each missed report, give SCL128 its true placement and ask whether its first CRC-valid output is the correct full message. First use the final residual after subtracting the saved count action. Then give the target its original thermal noise and remove every other transmission and any erroneous subtraction. Both calls use thermal-noise log likelihood scaling, which is mismatched for the first. Each query is independent of previous decisions in the replay.

| dB | Missed reports tested | Correct on final residual | Correct in isolation |
|---:|---:|---:|---:|
| 2.50 | 5,681 | 117 (2.1%) | 5,176 (91.1%) |
| 2.70 | 1,625 | 67 (4.1%) | 1,436 (88.4%) |

These are **oracle diagnostics on selected misses**. They give no achievable recovery rate, no upper bound and no independent confirmation. They motivate separating residual multiuser interference, wrong cancellations and soft-input mismatch. A late retry on the same residual with this demapper looks weak even with perfect addressing.

## What to fix and what to open

| Scope | Proposed treatment |
|---|---|
| Service and channel | Hold the IID source, 100 useful bits, 30,000 uses per frame, one real receive antenna, synchronization, unit gains and no feedback fixed. Each terminal knows its message and public configuration. |
| Noise variance | Start cold on each frame. One unknown variance holds throughout the frame. Give the receiver neither the active count nor the operating point. Keep a matched reference with the variance supplied. |
| Receiver comparison | Start with the exact Job 045 transmitter and a public profile that stays fixed across loads. Allow any computable detector, inference, coding algorithm, learned approximation or stopping rule. Keep SCL available as a component. |
| Joint design | Permit changes to placement, prefix length, code, CRC and interleaving. Keep ODMA–polar as the primary family. |
| Power and energy | Fix the mean energy per active packet at one under the public source distribution. Open the number, occupancy and spacing of power classes, packet and chip ceilings, occupied chips and pulse energy profile. Retain a matched row with the historical peak limits. Report actual mean, peaks, peak-to-mean ratios and all overhead. Charge every pilot within the frame. |
| Separate extensions | Fading, power-control error, timing offsets, multiple antennas, retransmissions, traffic history, nonuniform sources and identifiers require separate comparisons. A device or gateway cannot select the current frame's profile from the hidden load. |

Compare a changed transmitter with both the incumbent receiver adapted to it and the new receiver. Also test the new receiver on the old transmitter where meaningful. This distinguishes an encoder gain, a receiver gain and an interaction.

**Energy accounting.** For the public distribution write $\bar E=\mathbb E_w\|x(w)\|^2$. Our normalization $\bar E=1$ gives mean energy per transmitted bit $1/100$ and per frame position $1/30000$ for one active device. A common scaling of every signal and the noise standard deviation leaves the normalized experiment unchanged. When varying the actual mean, use $10\log_{10}(\bar E/(2B\sigma^2))$ for the real channel, with all overhead in $\bar E$. Changing the mean at fixed noise changes the operating point. It does not by itself improve the energy required for a given error rate.

**Variance history is deferred.** [Job 052](../../../jobs/052_blind_noise/README.md) starts from one real frame. Future tracking could use earlier observations from a common variance interval with no activity labels or guaranteed silent frames. Charge warm-up and latency separately. The common random numbers across SNR points in a curve are counterfactual versions of a single observation and cannot supply a noise history.

**Count confidence.** Treat unknown activity and variable-length count readout as one problem. If $M$ and $F$ count missing and false copies, $K-L=M-F$. Equality can hide substitutions. The [049 diagnostic](../../../jobs/049_joint_design/README.md#can-count-uncertainty-guide-further-search) needs supplied variance. The [052 check](../../../jobs/052_blind_noise/meter.tex) uses a Student statistic on a measured count and the fitted data residual to decide whether to retry. Its error bound protects a fully correct starting answer. A separate interval using the original data energy gives lower confidence bounds on errors for any returned list.

## Two low-cost controls for unknown activity

**Unchanged waveform.** Let $\mu=\mathbb E[x]$ for the public dictionary and $q=\|\mu\|^2$. Independence and mean packet energy one give the exact first moment

$$
\mathbb E[\|y\|^2-n\sigma^2\mid K]=K+K(K-1)q.
$$

Use the nonnegative inverse, clipped to the public range and rounded, as a first estimate for DEC-38. Handle zero explicitly. On the 144 frames at 2.70 dB the continuous inverse had RMSE **5.76 users**. This is just an estimator check at one load. Even the sum of individual packet energies has standard deviation $\sqrt{250\,\mathrm{Var}(e_p)}=5.24$ from varying class composition. Energy-based estimation followed by a known-load decoder has [prior art in Ngo et al.](https://arxiv.org/pdf/2202.06365). Compare it with a version allowing a calibrated margin on the search budget and independent acceptance of the last reports.

**Changed waveform.** The actual $256\times86$ binary generator has one zero row at chip zero and 255 distinct nonzero rows. The first sign is always positive. Today its location conveys pattern information. Instead, reserve one position per power class and place its first chip there for every member of that class. Choose the remaining 255 positions from the other 29,997 uses. No packet energy or chip magnitude changes. With $K_c$ users in class $c$, this gives three independent noise samples conditional on the counts,

$$
y_c=K_c\sqrt{e_c/256}+z_c.
$$

At 2.70 dB the three unrounded estimates have standard deviations 1.04, 0.86 and 0.69 users, and their sum has standard deviation **1.52**. This is a benchmark for how cheaply the receiver could learn class composition. It costs pattern information, requires coherent addition, and creates large received peaks. It is a pilot embedded in a changed encoder. Only complete decoding can assess its value.

**A sharp restricted bound.** Suppose a unit vector $h$ must give the same noiseless contribution $h^\top x(p,v)=b$ for every report, keeping this generator, one distinct position per chip within each pattern and positive amplitudes depending only on the pattern and chip. For fixed $p$, the 255 varying signs are distinct nonconstant Walsh characters of $v$. Taking inner products with each character forces $h$ to vanish at every varying-chip location. Hence only the first chip can contribute and $b^2\leq g$, where $g$ is the peak chip energy. In dictionary 1144100, resource 18 is the first chip of pattern 0 and the second of pattern 148, forcing $b=0$ for the original map.

To attain equality for total load, reserve one common first position at $g=\max_p e_p/256$ and allocate $(e_p-g)/255$ to every remaining chip of that pattern, excluding the reserved position. The global peak and every packet energy are preserved. Weak data chips lose 0.021 dB each. Then $y_0/\sqrt g$ has error standard deviation 0.691 users, with 53.1% exact and 97.0% within one after rounding at 2.70 dB before boundary clipping. This bound concerns a single message-independent linear projection only. Nonlinear estimators and different generators are outside it. Neither construction has a measured PUPE gain or an established novelty claim.

## What should count as progress?

The following numbers are proposed decision thresholds, open for discussion.

1. **Evaluate unknown load honestly.** The simulation alone sees $K$. Pass the receiver the observation, public model and a declared load range or prior. Only calibrated controls receive the noise variance. Keep the existing `run(scenario, **params) -> (counts, meta)` interface. Put a separately estimated total in metadata. Test interleaved integer loads including neighbors of 250, a lower-load control, sparse and idle frames. Use the same energy range near the primary comparison irrespective of $K$. Hide seeds and scheduling details. Hold out dictionaries, sources and noise. A test on a disclosed single load can always be solved by hard-coding it.
2. **Score both directions.** With true counts $A$, emitted counts $a$, list length $L=\sum a_w$ and matches $H=\sum_w\min(A_w,a_w)$, use $(K-H)/K$ on active frames and $(L-H)/\max(1,L)$ for false copies among outputs. Average frame ratios separately by load. Record $\Pr(L>0\mid K=0)$, total-count bias, MAE and exact recovery, weak-class risk, severe-frame probability and published membership PUPE. Estimating 250 active users and confidently returning only 240 messages can be coherent.
3. **Define required energy** as the first persistent crossing meeting 5% missed copies and 2% false copies among outputs, with at most 1% nonempty outputs on idle frames. Recompute all controls at these joint constraints. Report the conventional membership-only comparison separately. Set the idle sample size for the required confidence. Preserve measured brackets, failures and open crossings. Require fresh paired frames with 95% uncertainty resampling whole frames across receivers and energies, including grid uncertainty. Keep confirmation independent of tuning.
4. **Choose a meaningful win.** Seek at least 0.30 dB (6.7% less energy) at 250 users versus the strongest matched unknown-load control, with a positive lower paired confidence bound, confirmation of direction at a second high load and no material increase in false alarms. Report the gap to known-$K$ DEC-38 separately. Roughly 2.40 dB is an ambitious reference against its old 2.69 dB point. A result claiming superiority to published systems needs a separate comparison to competitive alternatives on matching assumptions.
5. **Cost matters.** Compare at the same operating points and at each receiver's target. Start with a ceiling of 2× baseline mean and p95 runtime, include setup, retries, load inference, all list widths and memory, and require a comparison against spending the extra compute on the incumbent. Record training and preprocessing separately. Reject any hidden alphabet-scale computation. Job 045 used 32.6 s mean and 51.0 s p95 per three-power DEC-38 frame at 2.70 dB. Real-time feasibility needs a specified frame duration and hardware budget.

### A mathematical target for deciding when to stop

The [fixed-load count decision](../../reports/07_polar_decoding_from_posterior.tex) has a useful extension. Assume a declared prior on $K$ and a finite output limit. For a diagnostic loss, add the missed fraction (zero when idle) to $\lambda$ times the false fraction, with $\lambda>0$. For any proposed length $L>0$, score the $j$th copy of message $w$ by

$$
s_{wj}(L)=\mathbb E\left[\frac{\mathbf 1\{A_w\ge j\}}{\max(1,K)}\mid y\right]
             +\frac{\lambda}{L}\Pr(A_w\ge j\mid y).
$$

Select the $L$ largest scores, breaking ties in favor of earlier copies of a given word. The improvement in conditional risk over returning nothing is their sum minus $\lambda$. Maximize that improvement over lengths, including zero with improvement zero. This follows by expanding $H$ as a sum of indicators for successive copies. Each word's scores decrease weakly with $j$, so the selected copies form valid counts. The preferred length need not equal the best estimate of $K$.

This gives an exact test for tiny alphabets and a target for approximate confidence scores. It assumes access to posterior tails. At 100 bits it solves neither candidate discovery nor posterior estimation. The experimental constraints on misses, false copies and idle frames still need independent checks.

## First research decision and stopping rule

Start by testing whether knowledge of **remaining users by power class** changes decisions. DEC-38 already weights candidate placements. Compare its current remaining-count model with the same search using class totals, first supplied as an oracle diagnostic and then inferred. Measure the true and false accepts per round and whether the change lets further weak reports decode. A true initial class total minus accepted counts need not be the actual unresolved population when cancellations are wrong. Separate a perfect-cancellation diagnostic from any implementable update.

If oracle counts barely help, stop optimizing that estimate for energy gain. Investigate the residual itself, such as the effect of false cancellations versus uncancelled overlaps. If they help, the two cheap controls above measure how much of that opportunity is accessible. A power-design result should distinguish itself from [analytical power division for SIC](https://arxiv.org/abs/2505.01988) and [joint pattern and data estimation](https://discovery.ucl.ac.uk/id/eprint/10229820/).

A shareable algorithm needs a mechanism with a falsifiable prediction, a relevant prior-art comparison, an ablation and a complete fresh result. A theorem with a nontrivial operating consequence or a tight obstruction for a clearly specified class can stand on its own. Keep the empirical energy goal open if only a theorem succeeds.

For a future loop, let the model choose the method. Before each idea, record the prediction, simplest rival, cost and reason to stop. Use small exact checks, then cheap 100-bit tests, then a frozen full comparison. Pause on a confirmed win, a theorem worth independent review, or a review budget such as three distinct failed mechanisms or a pre-agreed compute limit, whichever comes first. Keep one concise ledger, a single active experiment directory, ignored outputs and only the minimal code needed for reproducibility. Preserve existing work, including untracked research. No loop is active.

### Reproduction

Run from the repo root. The first command uses the saved Job 045 summary. The second also checks the regenerated inputs against the local Job 044 receipts, then runs 14,612 SCL128 queries on 7,306 missed reports across the two energies. It does not rerun DEC-38.

```sh
uv run python docs/explorations/unknown_load/check.py
uv run python docs/explorations/unknown_load/check.py --replay
```
