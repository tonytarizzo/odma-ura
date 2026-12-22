# 057 · Deployment design, transfer and receiver ablations

[PBS instructions and ablations](campaign.md) · [Finite-pass calculator](finite57.py) · [Earlier power study](choose.py) · [Rayleigh receiver tests](study57.py) · [Repeated placements](repeat57.py) · [Results](#results)

**[057 results and deployment choices](findings.md).** All 765 tasks passed. Keep 056 wide at eight antennas for the 10% peak-load target and narrow at 2%. Specifying the service capacity resolves the main transfer losses. See the [campaign](campaign.md) for reproduction. The studies below preceded submission.

**Local decision.** [Job 056](../056_feedback/README.md#confirmed-results) supports the eight-antenna reference powers at 10% and narrower powers at 2%. For four antennas at 100 bits and 3,200 uses, splitting placement labels equally between energies 0.45 and 1.55 saved 0.47 dB at 10% combined error and 0.43 dB at 2% on fresh peak-load draws. For one Rayleigh antenna at 300 users, joint recovery and one cleanup pass saved 2.65 dB at 2%. [Array curves](../../results/dec57_design/power.png) · [Scalar comparison](../../results/dec57_design/repeats.png)

## What the deployment specifies

Choose the message size, complex frame length, number of independent Rayleigh antennas and largest load the installation must serve. The default is 320. Keep the same public transmitter for all traffic and test both 10% and 2% combined error. The receiver gets one cold observation with unknown noise, activity and channel gains. A 200-device design is a different service commitment. Devices cannot select it upon observing a light frame.

Keep [054's choice of geometry](../054_fading/design.md) at the 10% design point. Refine the energies with a [finite-load calculation](risk.py) for both targets. Use 15 placement bits, an 18-bit check, a list of 32, a weighted check budget of 2,560, and the same quiet positions and receiver as [055](../055_comparisons/transfer.md). The comparison labelled **056** uses the local 18-bit `new` receiver. The 056 confirmation includes additional policies.

## What sets the power spread?

An unusually strong packet helps cancellation start. The energy it takes from other packets can make them harder to finish. Following [056](../056_feedback/allocation.md), let $p$ be the public packet energy, $G$ the average gain power across $M$ antennas and $Q$ the isolated decoder threshold. A packet stays unresolved at disturbance $z$ when $MG\le x=zLQ/(2p)$ for $L$ coded signs. With $MG$ unit-rate Gamma of shape $M$, write $F_j$ for the unit-rate Gamma CDF of shape $j$. The unresolved fraction and the first two moments of unresolved energy are

$$
 C=E[F_M(x)],\quad U=E[pF_{M+1}(x)],\quad
 V=(1+1/M)E[p^2F_{M+2}(x)].
$$

Multiplying the Gamma density by $G$ or $G^2$ shifts its shape by one or two. The coefficients follow from $\Gamma(M+2)/[M^2\Gamma(M)]=1+1/M$. Average over the installed energy fractions and the 128 calibrated threshold quantiles. At a fixed $z$, the sum of $K-1$ independent contributions has variance $(K-1)(V-U^2)$. This is the part missed by tracking only the mean.

For $D$ nonquiet sites put $a=(K-1)/D$ and $l=a(1-C)$. We approximate the thermal noise the decoder can tolerate at each point by

$$
 H(z)=z(1-l)-\eta aU(1-l/2)
 -\mathbf1_{C\ge 1/2}\,\Phi^{-1}(1-\epsilon/2)\,\eta\sqrt{(K-1)(V-U^2)}/D .
$$

The last term stresses the part of cancellation where at least half the packets remain. The normal quantile, projection corrections $1-l$ and $1-l/2$, and interference multipliers $\eta\in\{0.90,0.94,0.97\}$ are modelling choices. This is a ranking heuristic. It does not give a probability guarantee or predict false reports.

Take the minimum along the path down to $C=\epsilon-$ the expected one-answer-per-placement collision loss. Convert positive noise to $-10\log_{10}(B\min H)$ dB. A terminal minimum penalizes energy taken from the weakest packets. An earlier minimum penalizes designs likely to stall. Compare changes relative to the installed choice at every load, target and multiplier. Reject predicted regressions and minimize the worst dB change plus a quarter of the mean, retaining the original for changes below 0.01 in that score. The load grid is 10, 100, 200, 250, 300, 320 truncated at the deployment limit, including that limit.

Search scaled versions of the original four powers and two groups. If a fraction $f$ of placements uses $u$, the rest uses $(1-fu)/(1-f)$ to maintain mean one. Cap the peak at 2.5 and peak chip energy at three times $1/256$. [An additional search](exchange.py) linearizes the dB gains and moves placement mass over a finer energy grid. Each step preserves mean energy and is rescored in the nonlinear model. At four antennas the 87-point search grouped around 0.45–0.475 and 1.55–1.575. The worst forecast gain rose from 0.257 to 0.325 dB. This is a local search and offers little reason to add levels.

## Two messages on the same placement

First revisit previously claimed placements after refitting all accepted waveforms. A different verified suffix can recover the weaker packet. This extends the existing array review to a single Rayleigh antenna.

When **neither** packet was decoded, undo the public rotation and signs of a strong unclaimed placement. Ideally each aligned chip is $y=au+bv+n$ for binary signs $u,v$ and circular noise. With balanced independent signs and independent zero-mean circular Gaussian noise,

$$
 E[y^2]=a^2+b^2,\qquad E[(y^2-E[y^2])^2]=4a^2 b^2.
$$

Circular noise drops out of these complex moments without conjugation. The two square roots of the first moment plus or minus the square root of the second give $a+b$ and $a-b$ up to signs. The decoder already allows sign ambiguity. Sum the four sign likelihoods over the other sign to obtain each bit metric. Real coded signs need not be independent, so this is an estimator.

The [receiver](repeat57.py) tries up to four unexplained high-energy placements when 64–318 reports are already available. It requires two distinct verified words, refits their channels and allows one ordinary cleanup pass. The trigger uses a Gamma noise reference at 0.01 divided by the number of placements, with scale estimated from the residual. Arrays first project onto the leading two-dimensional real signal subspace. The extensions share the original weighted check budget. No extension of the original false-return proof is claimed.

## Results

Use combined error averaged over frames, with missed reports divided by active devices plus false reports divided by returned list size (zero when empty). Use the last linear crossing between measured points as in 055. All energies are transmitted $E_b/N_0$ in dB. Lower is better. Pair messages, fading and standardized noise within each installation. Resample installations together with all their frames, energies and receivers. The [crossings](../../results/dec57_design/crossings.csv) and [paired differences](../../results/dec57_design/paired.csv) report the fraction of resamples bracketed and conditional 95% ranges. These describe sampling variation on this grid, excluding interpolation and model error.

### Four antennas, 100 bits and 3,200 uses

The 320-device proposal splits placements equally between **0.45 and 1.55**. The original calculator used four energies spanning 0.39–1.88. Keep the 256-sign code and receiver fixed throughout. The table gives **10% / 2%** crossings with 12 matched frames per point, or 16 at 320, two draws per public installation.

| Active | Fixed 054 powers | Original calculator | New split for 320 | Designed for at most 200 |
|---:|---:|---:|---:|---:|
| 100 | −1.70 / 0.07 | 0.54 / 2.30 | 0.30 / 2.23 | −1.97 / 0.10 |
| 200 | −0.96 / 1.14 | 0.98 / 3.65 | 0.75 / 3.13 | −1.18 / 0.84 |
| 250 | 2.06 / 3.21 | 1.25 / 3.23 | 0.96 / 2.95 | Outside service |
| 320 | Both missed at 8 dB¹ | 2.83 / 3.83 | 2.24 / 3.57 | Outside service |

¹ On six earlier development frames the fixed powers still gave 92.61% combined error at 8 dB. The new split improved all eight point estimates against the calculator. The small difference at 100 users and 2% is unresolved. A design serving the peak still pays around 2 dB at light load compared with the fixed table.

[Power and cancellation plot](../../results/dec57_design/power.png). At 320 users and 2 dB the new allocation accepted 22 reports on the first pass against 27.3 previously. It overtook the old one around pass nine. Seven of 16 frames lost at least half the messages with the old table, one with the new table. The seven failures stopped with 106–158 returns, before exhausting their checks. Equal shares leave more moderately strong messages available for the middle passes.

**Separating the changes.** On the same draws the local 056 receiver with the original powers needed 2.55 / 3.53 dB. Changing only the table lowered this to 1.99 / 3.26 dB. Suppressing the finite-load term picks 0.475 / 1.525, which reached 2.41 / 3.26 with 054 and 2.08 / 3.02 with 056. A development attempt to let this model also change length gave 64.69% error at 2.5 dB with 512 signs against 7.48% for the original design. Keep the original length selection.

**Independent check at 320.** On 12 new installations with three draws each, the original calculator needed 3.03 / 4.13 dB, the proposed 0.45 / 1.55 split needed **2.56 / 3.70** and the unstressed 0.475 / 1.525 split needed 3.36 / 4.75. The proposed split saved **0.47 / 0.43 dB** against the original. At 2.6 dB error fell from 16.19% to 8.72%, severe losses from six frames to two, and mean CPU time changed from 8.11 to 8.26 seconds.

At 4.2 dB the unstressed split missed 157 and 265 reports in two draws on one public installation. The proposed split missed eight and four. With the unstressed split on four replacement installations, the same draws missed at most 56. On the original installation, 12 fresh draws missed at most seven. These selected cases suggest an interaction. They do not identify a defective installation. The unstressed crossing uses two extra endpoints at 5 and 6.5 dB.

**What a capacity limit buys.** Restricting the old 054 objective to 10, 100 and 200 users already picks the fixed four-antenna powers. At 200 users this explains 1.94 of the 2.16 dB improvement at 10%. The remaining 0.22 dB comes from the 057 allocation, with 3/16 of placements at 0.675 and the rest at 1.075. At 2%, the corresponding gains are 2.51 and 0.31 dB. At 100 users the two restricted choices are effectively tied at 2%. With 128 bits and eight antennas both restricted calculations choose 512 signs at equal power. This gives −6.19 / −4.89 at 100 and −5.53 / −4.33 at 200, saving about 1 dB over the full-range calculator. No change in decoder knowledge is involved.

### Which changes transfer?

The initial search forecast small gains on other services. After the first tests we added a practical margin. [The recommendation](choose.py) retains the original unless predicted savings reach **0.10 dB** at every integer load through capacity, for every target and multiplier. This is an engineering decision. The unfiltered proposals remain in the measurements. The default changes only the four-antenna case of the nine 055 array services at full capacity, keeping the eight-antenna reference intact.

| Full-load service | Trial energies | Worst predicted saving | 10% / 2% measured saving with 054 |
|---|---|---:|---:|
| 100 bits, 3,200 uses, four antennas | 0.45 / 1.55 | 0.257 | 0.59 / 0.27 |
| 128 bits, 3,200 uses, eight antennas | 0.65 / 1.35 | 0.067 | 0.12 / 0.01 |
| 100 bits, 3,200 uses, six antennas | 0.65 / 1.35 | 0.039 | 0.06 / −0.15 |
| 100 bits, 3,000 uses, eight antennas | 0.70 / 1.233, 7/16 weak | 0.019 | 0.20 / −0.03 |
| 100 bits, 3,600 uses, four antennas | 0.525 / 1.475 | 0.185 | −0.05 / 0.38 |
| 100 bits, 3,072 uses, six antennas | 0.60 / 1.40 | 0.145 | 0.07 / 0.32 |

The last two rows are new tests chosen by model score after setting the margin. They use 12 frames on six installations each. Negative savings mean the trial required more energy. The minimum forecast is not a lower bound. At 3,200 uses the apparent six-antenna loss at 2% did not replicate. The change saved 0.03 dB on 36 fresh frames, consistent with a tie. At 3,600 uses a further 24 draws saved 0.30 dB at 10%. The two studies use different grids and both are retained.

**128 bits on eight antennas.** In a six-frame development check at −1.5 dB, the fixed and calculated powers gave 27.24% and 0.52% combined error with 256 signs, then 30.40% and 0.47% with 512. Power spread was crucial near peak load at either length. On 24 new frames with 054 the two-level alternative saved 0.16 / 0.36 dB. The 2% difference hinged on one stall at −2.3 dB. The local 056 receiver **lost** 0.14 / 0.21 dB on 16 draws with the proposed split. Keep the original four powers pending a receiver-specific comparison.

### Repeated placements on one Rayleigh antenna

Use 100 bits, 30,000 complex uses, a 512-sign equal-energy transmitter and the scalar detector from 055. All recovery steps are receiver-only. The parity-checked Yan transfer has the true activity and noise variance. It resolves a scrambling ambiguity using the [055 interpretation](../055_comparisons/README.md). These are local combined-error comparisons, separate from the published misses-only criterion.

On the original 24 frames at 300 users, the original lists matched 055 at all 96 replay points. The joint pair step helped just **one** frame at 18 dB. On 48 new frames, it brought back 12 reports from shared placements and 35 other reports after interference subtraction. That motivated checking whether allowing one ordinary cleanup pass after either form of recovery would capture both effects.

The table isolates each decision at 300 users. Each 2% column gives required dB. The 48-frame study used 16 public installations and informed the last combination. The separate 96-frame test used 32 new installations. Each installation was reused for three draws. Counts and receiver CPU time refer to the 96-frame test at 18 dB.

| Receiver | 48 frames | 96 frames | Misses | False returns | CPU s/frame |
|---|---:|---:|---:|---:|---:|
| Original 055 calculated | 19.58 | 19.56 | 663 | 26 | 2.21 |
| Revisit claimed placements | 17.81 | 18.05 | 553 | 26 | 2.24 |
| Revisit, always allow an ordinary extra pass | 17.29 | 17.48 | 493 | 26 | 2.59 |
| Revisit, resolve pairs, extra pass only on a new pair | 16.88 | 17.45 | 496 | 26 | 2.34 |
| Revisit, resolve pairs, extra pass after either recovery | 16.46 | 16.91 | 440 | 26 | 2.45 |
| Parity-checked Yan adaptation | 17.00 | 17.34 | 490 | 6 | 2.00 |

[Matched results](../../results/dec57_design/repeats.png). At 18 dB, 247 of 28,800 reports shared our placement with another. The combined rule reduced misses among these from 133 to 10 and misses on single placements from 530 to 430. A single additional ordinary pass after review accounted for much of the latter gain. The combined rule saved 2.65 dB against the original, including 0.57 dB against review plus ordinary cleanup. The advantage over the Yan adaptation was 0.43 dB, with a paired resampling range of −0.22 to 1.07 dB. That comparison is unresolved. Across all five matched energies of the 96-frame test the combined rule added one false report to the original 108. At 18 dB it needed about 11% more CPU time.

On the 48-frame study at 10%, the original, combined and Yan crossings were 9.57, 9.28 and 9.98 dB. At 9.5 dB the independent 96-frame test gave 10.26%, 9.65% and 11.49%, respectively. Only this one point near 10% was repeated. At 100 and 200 users the revisit plus pair-triggered pass saved 0.63 and 1.24 dB at 2% on 24 and 36 frames. Those two panels predate the combined trigger.

**Low activity.** The extra steps never run on a list shorter than 64. [Direct checks](../../results/dec57_design/boundary.csv) at 0, 1, 64 and 75 devices covered 32 draws per load at 9.5 and 18 dB. The receiver was silent on all empty frames. Recovery added 12 correct reports at 75 users and no false reports at any of these loads. The original search did produce false reports with one active device. On 256 more draws at 18 dB it missed two and added ten false reports, giving 2.73% combined error. The single-user case remains open.

**On arrays** the existing receiver already revisits claimed placements. The hidden-pair extension added 69 correct reports and no incorrect ones over 240 archived 056 local decisions, including repeated draws across arms and energies. For the new receiver at eight antennas and −4.6 dB it moved combined error from 7.04% to 6.91% on 32 frames. This is a small replay effect. Leave it outside the array reference.

## Reproduction

Run from the checkout root with the existing uv environment. Outputs stay under ignored `results/dec57_design`. These are local experiments. No PBS submission or changes to the 054–056 releases are required. The calculator uses the 054 isolated calibration cache and can generate missing entries. The audit covered 8,036 receiver decisions across 50 panels plus 912 Yan decisions. The same frames are used repeatedly across energies, arms and postprocessing.

```bash
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
d=jobs/057_design
uv run --no-sync python "$d/choose.py" 100 3200 4 --capacity 320
uv run --no-sync python "$d/choose.py" --verify
uv run --no-sync python "$d/exchange.py" four long six short anchor
uv run --no-sync python "$d/stability.py" four long six short
uv run --no-sync python -m unittest discover -s "$d"
```

Use `--minimum 0` for the raw candidate. [Calibration sensitivity](stability.py) resamples success counts at each isolated signal strength, conditional on the fitted model. Over 200 draws the predicted savings stayed nonnegative in 96.5% of four-antenna draws and 100% at 128 bits. The 128-bit transfer result shows how this check can miss receiver error.

The following reproduces the main measurements. The scalar postprocessing reuses exactly the public design, observation and observed list from the first stage. Three direct calls to `repeat57.run(frame,pairs=True,resume=True)` on the independent panel reproduced saved lists and check spending. The 23 dB endpoints extend only the original scalar receiver to bracket resamples. The extra 128-bit endpoints extend both arms after a stall. Preserve unsuccessful frames.

```bash
uv run --no-sync python "$d/study57.py" four100 four200 four250 four320 nostress long100 long200 long320 six320 short320
uv run --no-sync python "$d/study57.py" fourcheck evencheck stressedge sixcheck longcheck longedge extra4 extra6 extra4check
uv run --no-sync python "$d/study57.py" samebank swap1 swap2 swap3 swap4
uv run --no-sync python "$d/study57.py" scalar100 edge100 scalar200 edge200 scalar300 edge300 repeatcheck edgecheck
uv run --no-sync python "$d/study57.py" boundary0 boundary1 boundary64 boundary75 onecheck
uv run --no-sync python "$d/replay57.py" scalar100 edge100 scalar200 edge200 scalar300 repeatcheck yan300 yancheck
uv run --no-sync python "$d/replay57.py" --control scalar300 repeatcheck
uv run --no-sync python "$d/replay57.py" --resume scalar300 repeatcheck
uv run --no-sync python "$d/analyse57.py"
uv run --no-sync python "$d/graphs57.py"
```

Optional exploratory panels are `four long fourpeak longpeak fourweak longweak foursplit longsplit fourlight longlight fourfeedback longfeedback repeat` in [study57.py](study57.py). Replay `repeat` separately for the original scalar comparison. `replay57.py arrays` needs the local 056 archives.
