# Using the other packets before they decode

**Previous joint receiver.** [The final study](closure.md) updates the direction, search, stall and power decisions below.

**17 December 2026 · Independent Rayleigh arrays.** [Design before deployment](design.md) · [Array calculations](array54.py) · [Receiver](service54.py) · [Paired trials](trial54.py)

## What changed

In a crowded frame many packets have a plausible channel direction before any of their bits are reliable. They can already help each other. Make a soft prediction of each packet at each occupied position. Subtract **half** the sum of the other predictions before reading the signs along the original direction. Discard these predictions after this pass. Only tag-checked packets enter the joint channel fit and permanent subtraction. When the combined prediction exceeds the whitened observation in energy, use the original signs for that pass.

The encoder, signal energy, number of uses and known quantities stay the same. The main comparison uses 100 uniform bits, 3,200 complex uses, eight independent receive antennas, block fading, 109 quiet uses and one public four-level design for 0–320 users. Each receiver starts with no activity, gain or noise information. Transmit energy averages one per packet with a peak of 1.330. At most 32 passes, one weighted budget, no forced list length. The [earlier paper comparison](design.md#comparison-with-the-published-array-experiment) used the baseline. There is no matched paper point at 320.

## Research map

| Question | Evidence | Decision for this model |
|---|---|---|
| Which placements reach the polar decoder? | [Covariance screening](design.md#what-transferred) improved 16 of 16 earlier crossings. At eight antennas and 320 users, giving the original demapper every true placement adds only 1.5 first-pass reads. | Keep covariance and 1,024 candidates here. Widening the search has little immediate return. |
| How should antennas be combined? | The channel stays on one line after undoing the rotations. Partial rival subtraction helps at high load. At 16 antennas a true-channel diagnostic still reads 161 against 51 corrected first-pass packets. | Keep the fitted line during correction. Improving its estimation at larger arrays remains worthwhile. Antenna correlation is outside scope. |
| Can every position carry data? | A two-region measurement with one coded chip per packet in the lighter region works even if decoding fails. It gives 5.38% RMS noise error against 3.35% with silence at eight antennas and 320 users. | Keep the 109 quiet positions for precision. The lighter region is a viable alternative with no silent positions. |
| Should competing packets be decoded together? | Subtracting soft predictions before validating packets saved about 0.30 dB. Running two lists on failures cost extra false reports. | Share soft signs. Refit accepted channels together after every productive pass. Keep one list and the energy safeguard. |
| Can one placement carry several reports? | Review recovered 88 additional reports over 80 decisions and retained a bound below 2% expected false fraction. | Permit one more distinct suffix after cancellation. Identical duplicates and third reports remain unresolved. |
| How much packet power variation is useful? | [Reducing the peak](#does-the-transmitter-still-need-four-levels) from 1.33 to 1.22 helps at lower loads but two of 12 crowded frames stalled at −4.5 dB. | Keep the wider four levels for a deployment that includes heavy traffic. A narrower table is useful where traffic is lighter. |
| Which length and modulation? | The design chose 128, 256 and 512 signs for 64, 100 and 128 bits at eight antennas. [Packing tests](transition.md#what-does-changing-the-polar-length-or-modulation-cost) show that overlap changes the result. | Preserve rotated BPSK for the line estimator and native QPSK for the pilot control. A pilot-free QPSK receiver would require a different channel estimate. |
| How many placement and check bits? | The old one-answer collision floor at 320 is 0.49% with 15 bits. An amended 18-bit check argument covers a second suffix. | Keep 15/18. The old floor no longer applies to reviewed outputs. |
| Can service inputs choose a design? | The [selection model](design.md#locked-selection-rule) predicted 25 of 27 earlier crossings within 0.8 dB but missed by 7.15 dB in one four-antenna case. | Use it to select a baseline. Its calibration precedes the new interference step. Measure the final energy at high load. |

## What sets the energy threshold?

[Measured curves and severe failures](../../results/dec54_fading/array/energy.png)

The endpoint is mean missed membership fraction plus mean false fraction among returns. All full-frame confirmation messages were distinct. A severe failure loses at least half the transmissions. Sixteen fresh installations, one draw per installation, same messages, noise samples and channels across both receivers and all energies. Rows report mean error and severe frames.

| Transmit dB | Baseline | Soft subtraction | With placement review | Severe, baseline → both |
|---:|---:|---:|---:|---:|
| −4.80 | 67.30% | 24.61% | 24.41% | 13 → 3 |
| −4.50 | 38.75% | 13.25% | 12.93% | 7 → 1 |
| −4.25 | 19.81% | 6.02% | 5.63% | 3 → 0 |
| −4.00 | 4.97% | 4.38% | 3.99% | 0 → 0 |
| −3.70 | 3.50% | 3.32% | 2.89% | 0 → 0 |
| **10% crossing** | **−4.085** | **−4.388** | **−4.400** | |

The estimated **0.315 dB** saving corresponds to 7.0% less transmit energy. The interpolation uses the last transition into compliance. Resampling 4,000 sets of whole paired draws gives 0.23–0.47 dB under interpolation and 0–0.80 dB allowing for the grid intervals. The sample still leaves uncertainty about the size of the effect. Only compare columns within this panel. The earlier baseline estimate of −3.95 dB came from a different sample.

At separate targets of **5% missed copies and 2% false among returns**, the crossing moved from −4.004 to −4.170 dB. The estimated saving is 0.166 dB. Both crossings lie in the same grid interval. The tighter target samples a region where the original receiver stalls less often.

Mean polar calls fell from 2,448 to 1,923 and mean wall time from 9.54 to 8.73 s per frame across this sweep, excluding shared public setup. No run exhausted its checks. At −4.8 dB the new method took longer, 11.78 versus 7.85 s. Continuing to recover packets after the baseline has stalled costs work. Timings reflect concurrent local workers.

### A separate check on three installations

For each of three new public codebooks we kept the installation fixed across eight fresh draws at −4.25 dB. The final guarded correction with placement review gave the following results. Each receiver used the same observations as its control.

| Bank | Baseline error | Corrected error | Severe frames |
|---|---:|---:|---:|
| 5830000 | 20.08% | 6.23% | 1 → 0 |
| 5830001 | 22.91% | 6.61% | 2 → 0 |
| 5830002 | 32.03% | 5.71% | 3 → 0 |
| **All 24 draws** | **25.01%** | **6.18%** | **6 → 0** |

Mean misses fell from 24.64% to 6.03% and false fractions from 0.37% to 0.15%. Three installations give a replication at one point. They cannot establish a rare failure rate or an independent dB crossing.

## Why target other packets?

On eight development draws per condition, count correctly readable packets on the **first pass only**. For diagnostics, try the ordinary list on every true mask without a gate or budget, then repeat with the exact channel. No truth is available to the actual receiver.

| Antennas / devices / dB | True reports shortlisted | Above gate | Baseline reads | All true masks | All with true channel | Half correction, fixed direction |
|---|---:|---:|---:|---:|---:|---:|
| 4 / 320 / +4.0 | 105.8 | 70.8 | 21.9 | 22.0 | 28.8 | 29.0 |
| 8 / 320 / −4.2 | 143.6 | 99.9 | 26.4 | 27.9 | 55.1 | 32.0 |
| 8 / 100 / −5.5 | 85.6 | 79.5 | 51.0 | 51.4 | 66.5 | 59.3 |
| 16 / 320 / −8.5 | 166.8 | 124.1 | 42.0 | 49.5 | 160.8 | 51.1 |

The shortlist loses many **users** but very few packets that this demapper could already **read** at four and eight antennas. The true-channel column uses the original interference model. It is a diagnostic, not an upper bound on improved demappers. At sixteen antennas the channel estimation gap deserves further study.

### A soft prediction in physical coordinates

Let $z_t$ denote the whitened real IQ vector. Rotate it into candidate $p$'s coordinates to get $y_{pt}=R_{pt}^{T}z_t$. Use the leading unit eigenvector $u_p$ of its sample covariance, and write $s_p$ for the largest eigenvalue minus one. For $c=2M/C$ and $C$ chips use the [rectangular spike approximation](design.md#receiver-follow-ups)

$$
a=\tfrac12(s_p-c+\sqrt{(s_p-c)^2-4c}),\qquad
g_p^2=(a^2-c)/(a+c).
$$

This estimates the power retained along the fitted direction above the spectral edge. For a known line and equally likely signs in white Gaussian noise, the conditional sign mean is exactly $\tanh(g_p u_p^T y_{pt})$. Absorb the known sign scrambling into that sign. Estimate the physical contribution by

$$
b_{pt}=R_{pt}u_p g_p\tanh(g_p u_p^T y_{pt}),\quad
b_t=\sum_{p:t\in p}b_{pt},\quad
z_{t\to p}=z_t-\tfrac12(b_t-b_{pt}).
$$

The receiver reads $z_{t\to p}$ along the original axis with the original likelihood scale and public sign. Computing the sum once and adding back the target costs linear work in the number of candidate chips times the antenna count. Axis polarity cancels in $b_{pt}$. The signs share observations and the directions were estimated on those observations, so the sum is approximate.

**Why partial subtraction?** At eight antennas and 320 users, re-estimating the axis after quarter, half and full corrections gave 30.9, 32.6 and 19.3 first-pass reads. Pure radial weighting gave 26.3. On six different development frames at −4.3 dB, refitting after a half correction produced 16.15% final error versus 6.20% keeping the axis fixed. We kept the original axes and half step. These are empirical choices. Trying the raw list as well on each failure increased error from 6.57% to 7.57% at eight antennas and from 47.09% to 47.80% at four on eight further paired draws. This extra search used a slightly smaller weighted allowance for the same false target.

**Why a safeguard?** Several candidates can describe the same strong observation. When $\sum_t\|b_t\|^2>\sum_t\|z_t\|^2$, skip the correction on this pass. This is a diagnostic for excessive subtraction, not a physical bound on the signal in every noise realization. A failed eight-device regression test motivated the check. On eight new ten-user frames at +8 dB the unguarded variant lost at least half the users in every frame. The guard recovered all 80 reports with one false addition. The baseline returned all 80 with none. At eight users and +3 dB the guard reduced 12.72% error to zero. At 320 users, −4.5 dB, both corrected variants gave 8.13% versus 48.60% for the baseline on that separate panel.

### When to leave a sparse frame alone

The energy safeguard alone missed one of six single-user messages at +8 dB. The measured activity gives a second test. Under uniform placement the expected occupancy of a data site is $KC/(n-q)$. If the raw estimate gives fewer than one transmission per site, use the original demapper for the whole frame. Otherwise apply the per-pass safeguard above. One is a physical scale for the test, not a proven optimal cutoff. The transmitter is unchanged.

On 16 fresh frames per load at 0, 1, 8, 10, 16 and 32 users between +2 and +8 dB, this rule returned exactly the same reports as the baseline. Both recovered all 1,072 transmissions with six false additions and stayed silent on idle frames. Each spent its entire check allowance in 18 of 96 decisions, even though the reports had been recovered. In the main energy sweep and the three-bank check the measured counts all exceeded 300, far above the switch at 12.07. Replaying the energy sweep with the per-pass safeguard changed zero of 80 actions. The sparse switch therefore preserves those results by construction. It does depend on the independent quiet measurement.

## Two different messages at one placement

After the original silence veto, a receiver with 64–319 reports can revisit each accepted placement once in the **joint least-squares residual**. Require the same eigenvalue threshold, decode at most one more list, reject duplicates, append at most one distinct report per placement and stop at the original output or check cap. There is no second cancellation loop. The post-fit measurement with zero quiet positions uses the primary fit. Review recovered 88 additional true reports and added zero false reports across the 80 corrected sweep decisions. There were 120 excess transmitted copies over distinct placements, counting the repeated energy nodes. This step cannot resolve identical messages by detecting two copies.

**What changes mathematically?** With $P$ placements let $Z$ be the occupancy of one, distributed as $\operatorname{Binomial}(K,1/P)$. Even a perfect decoder limited to two answers can return at most $\min(Z,2)$ correct reports there. The expected missed fraction is therefore at least

$$
1-\frac{P}{K}\left[\Pr(Z\ge1)+\Pr(Z\ge2)\right].
$$

At 320 users the floor from the output cap alone falls from 0.485% to 0.00157%. Real losses are higher. If a collision prevents the first packet decoding, the review never sees that placement. The measured energy contribution was only 0.012 dB.

### Why the false-fraction guarantee survives

Use the [original random public tables and exceptional event](theory.md#why-include-products). Let $V$ be false copies and $R$ total returns. For 15 placement and 18 tag bits, let $P=2^{15}$, $D=2^{17}$ since either orientation is accepted, $L$ the maximum paths tested on one placement and $W$ the weighted allowance. One pass of review gives $L=32(32+1)=1056$ and $W=2560$. For the secondary dual-list experiment use $L=32(64+1)=2080$ and $W=2520$.

1. Fix the messages, true tags, observations and all other tables. Outside the original exceptional event, a wrong suffix at this placement has uniform checked bits before failures at this placement are revealed. Along its failure trajectory each previous miss excludes at most $1/D$ of the table distribution. Thus each attempt before the first wrong success has conditional success probability at most $1/(D-L)$.
2. If there is at most one distinct true suffix here, reveal the full tag of a first wrong success. Any *different* wrong suffix remains uniform before reapplying the exclusions. The constant and linear feature coordinates make any three different suffix features linearly independent. The same bound applies until a second distinct wrong success. An already accepted suffix cannot add another report.
3. At multiply occupied placements, conservatively charge a second wrong success whenever the first one occurs. This costs at most $1/65$ of the final output. There are at most $\binom K2/P$ such placements in expectation, each with first-wrong probability bounded by $L/(D-L)$ outside the exception.
4. All ordinary checks cost $1/(1+\ell)$ with $\ell$ accepted so far. Outputs only grow or are vetoed altogether. Summing those costs and the special charge gives

$$
\mathbb E\frac{V}{\max(1,R)} \le
\delta+\frac{W+\binom{320}{2}L/(65P)}{D-L}.
$$

With $\delta\le1.492\times10^{-5}$ this gives **1.990%** for one list and **1.994%** for two. These are ensemble bounds. A particular reused installation can perform differently. The reasoning needs independence across placement tables, blind list construction, distinct extra suffixes, and the common budget. Deleting individual earlier answers or consulting tags inside the soft interference fit would require a new argument.

## Can every position carry data?

**Yes, if we accept some loss of precision.** Move one uniformly chosen coded chip per placement to a uniformly chosen position among the last $q$ sites. All sites are available for data. Each packet puts a fraction $r=1/C$ of its energy in this lightly used region. With $r=0$ the same calculation recovers the original quiet-region rule. Let $T=\|Y\|_F^2/M$ be total energy per antenna and $U$ its part in the last $q$ positions. Under the mean-one energy convention,

$$
\mathbb E[T]=K+nN_0,\qquad \mathbb E[U]=rK+qN_0,\qquad
\widehat N_0=\frac{U-rT}{q-nr},\qquad \widehat K=T-n\widehat N_0 .
$$

The raw measurements are unbiased before rounding or clipping. They require a known exposure difference, $q\ne nr$. At equal exposure these two means alone cannot separate traffic and noise. The raw noise estimate may be negative. Neither estimate controls the array search. A light region still uses resources because it deliberately limits how much data can overlap there.

### Precision before any cancellation

For diagonal $A$ with weight $a$ on ordinary sites and $b$ on the last $q$, write $m=(1-r)a+rb$, $m_2=(1-r)a^2+rb^2$, $\mu_2=\mathbb E[e^2]$ for packet energy $e$, and $\omega_A=\mathbb E|x_i^H A x_j|^2$ for independent messages. Conditioned on transmitted waveforms $X$, each antenna sees covariance $\Sigma=XX^H+N_0 I$. The variance of its complex Gaussian quadratic form is $\operatorname{tr}(A\Sigma A\Sigma)$. Average over antennas and add the variance of the conditional mean to get

$$
\operatorname{Var}\left(\frac{\operatorname{tr}(Y^H A Y)}M\right)=
K(\mu_2-1)m^2+
\frac{K\mu_2m^2+K(K-1)\omega_A+2KN_0m_2+N_0^2[(n-q)a^2+qb^2]}M .
$$

For the noise estimate $m=0$, so individual packet energies and fading powers cancel from the self terms. Overlapping packets still contribute cross terms. For the count $m=1$, so unequal energies still cost precision. [The calculation](limits54.py) averages the overlap over public signs, placements and tags. Different placements contribute $(1-\mu_2/P)[(1-r)^2a^2/(n-q)+r^2 b^2/q]$. For a shared placement let $H$ denote the ordinary squared overlap of two normalized words in expectation. Moving one random chip gives contribution $(\mu_2/P)[(a^2+2a t)H+t^2]$ with $t=r(b-a)$, by expanding the squared inner product and averaging the chosen index.

RMS error over eight independent banks with 32 draws each, 100 bits, 3,200 uses and $q=109$. Entries show predicted / measured values. Noise errors are relative to true complex noise power.

| Antennas / users / dB | Quiet count | One chip count | Quiet noise | One chip noise |
|---|---:|---:|---:|---:|
| 4 / 320 / +3.0 | 16.02 / 16.80 | 16.31 / 17.02 | 4.79 / 4.57% | 17.89 / 17.33% |
| 8 / 250 / −4.9 | 7.94 / 8.32 | 8.72 / 9.13 | 3.39 / 3.35% | 4.92 / 4.71% |
| 8 / 320 / −4.4 | 8.72 / 9.10 | 9.53 / 9.83 | 3.39 / 3.35% | 5.41 / 5.38% |
| 16 / 320 / −8.5 | 7.30 / 6.96 | 8.65 / 8.05 | 2.39 / 2.37% | 3.13 / 3.03% |

### What happens to the complete receiver?

Eight paired draws at each point with the fixed-direction correction and placement review. The last measurement uses all positions uniformly and estimates noise from the least-squares residual after decoding, dividing by the remaining complex degrees of freedom. Each alternative changes the transmitted placements.

| Measurement | Combined error at 250 / −4.9 | 320 / −4.4 | 320 / −5.0 | Raw count MAE at 320 / −5.0 | Noise MAE there |
|---|---:|---:|---:|---:|---:|
| 109 quiet | 8.35% | 6.61% | 34.14% | 8.94 | 3.33% |
| 32 quiet | 8.41% | 5.86% | 34.20% | 10.04 | 5.13% |
| One chip in 109 light sites | 9.08% | 7.09% | 35.86% | 7.91 | 3.28% |
| Uniform, post-fit estimate | 9.11% | 5.62% | 27.60% | 53.40 | 54.34% |

All four lost at least half the reports twice at −5 dB. A failed fit leaves undecoded signal in the noise estimate. There is no consistent recovery advantage large enough here to give up the independent measurement. At fixed observations changing the readout alone has no effect on this array decoder.

## How well does the receiver transfer?

Ten additional paired draws at each point. These compare the original design against partial subtraction with fixed axes and placement review, before adding the safeguard for sparse high-energy observations. Each row uses a single transmitter selected for that service. These are error rates at one energy each, not measured dB gains.

| Uses | Antennas | Devices | Transmit dB | Original error | Corrected error | Severe frames |
|---:|---:|---:|---:|---:|---:|---:|
| 3,200 | 8 | 100 | −5.40 | 10.52% | 10.70% | 0 → 0 |
| 3,200 | 8 | 250 | −4.90 | 11.61% | 9.93% | 0 → 0 |
| 3,000 | 8 | 310 | −3.50 | 4.17% | 3.81% | 0 → 0 |
| 3,200 | 4 | 320 | +3.00 | 57.07% | 11.79% | 7 → 1 |
| 3,200 | 16 | 320 | −8.50 | 10.54% | 9.82% | 0 → 0 |

At 100 users, first-pass reads improved from 50.6 to 59.4 but the final error barely changed. Faster opening matters most when cancellation might stall. At −4 dB with eight antennas, 16 silent frames stayed silent and 16 single-user frames were decoded correctly by both. The ten-user test returned one extra false report for the original receiver and none for the correction.

## Does the transmitter still need four levels?

We compared equal energy with two fixed four-level tables after changing the receiver. Both weight about a third, a sixth, a sixth and a third of messages from weakest to strongest. The original table has energies 0.771, 0.831, 0.966, 1.330. The narrower alternative uses 0.848, 0.888, 0.978, 1.220. Only the prefix selects the level. Both tables have mean one before rounding.

On eight initial paired draws per point the combined errors for equal, narrower and original powers were 6.25%, 8.75% and 10.75% at 100 users and −5.4 dB. At 320 and −4.3 dB these became 11.88%, 4.78% and 6.61%. That motivated a direct comparison on the three existing installations and a further 12 independent paired draws per point.

| Devices / dB | Frames | Original | Narrower | Severe, original → narrower |
|---|---:|---:|---:|---:|
| 100 / −5.40 | 12 fresh | 10.42% | 7.92% | 0 → 0 |
| 250 / −4.90 | 12 fresh | 9.50% | 7.67% | 0 → 0 |
| 320 / −4.25 | 24 reused | 6.18% | 4.20% | 0 → 0 |
| 320 / −4.50 | 12 fresh | 8.26% | 18.24% | 0 → 2 |

At −4.50 dB the narrower table found 26.2 reports on the first pass versus 31.8. Its two severe frames missed 251 and 230 messages. In the other ten frames its mean error was 6.60%. The headline mean includes all failures. The smaller spread protects the weakest packets but leaves fewer strong packets to start cancellation. These tests do not establish that four is the optimal number of levels.

**Returning to the original 16-draw energy sweep**, the 10% crossing was −4.400 dB with the original table and −4.381 dB with the narrower one. The 0.019 dB difference is smaller than the grid can resolve. At the separate 5% missed and 2% false limits the order reverses, with −4.170 and −4.279 dB respectively. At −4.8 dB the original and narrower designs suffered three and five severe failures, at −4.5 dB one and two, and above that neither suffered any. Keep the original spread when avoiding stalls under heavy traffic takes priority. For a stricter error target above the stall region, the lower peak deserves consideration. Choose once before deployment.

## Reproduce

From the repository root, use the Job 054 dependencies and a C++17 compiler. The scripts build the private polar kernel in temporary storage. Output stays under `results/dec54_fading/array/`. The existing PBS plan is unchanged and does not run this study.

```bash
(cd jobs/054_fading && uv run --no-sync python -m unittest test_design test_fading test_transition)
uv run --no-sync python jobs/054_fading/probe54.py
uv run --no-sync python jobs/054_fading/trial54.py pilot energy transfer quiet dual sparse guard installed replay power headroom cold
uv run --no-sync python jobs/054_fading/trial54.py narrow_bank spread narrow_curve
```

For the main energy result alone use `trial54.py energy replay`. Add `--read` to re-score saved actions without rerunning the receiver. The `pilot` panel is the six-draw development test of soft subtraction, with placement review in all arms. It used no pilot symbols. Only aggregate outcomes survive from that original development panel. All subsequent trials save the reports and recompute their scores on read. `replay` reuses `energy` draws to check the safeguard. The simulations reuse each frame across arms, energies and sometimes loads. Count distinct frame draws within a comparison.

The 15 full-receiver panels contain 1,280 decisions on 138 distinct observation seeds. This includes development, repeated comparisons and the guard replay. The first-pass and measurement diagnostics are separate. The power comparisons using the same draws are exploratory and were selected after seeing earlier results.

To use the receiver, start with the [installed service plan](design.md#what-i-would-install) and run `service54.run(frame,combine="adaptive",review=True)`. The original `service54.run(frame)` is unchanged as a control. The extended check proof applies to 15 placement bits, 18 checks, width 32, at most 32 passes and the stated allowances. Do not transfer the second-suffix rule to other dimensions without checking its bound.

