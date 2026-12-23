# Can a blind receiver restart cancellation?

[Job 058 confirmation and updated choices](findings.md) · The results below are the separate development study.

**Local evidence, 22 December 2026.** Keep the public waveform fixed. At the base station, fit the interference again as the list changes, try a second interpretation when progress slows, and check weak decisions against what remains. The proposed receivers start cold on each frame, without the messages, realized load, noise variance or fading coefficients. [Comparison figure](../../results/dec58_capacity/adaptive/summary.png) · [Reproduction](README.md#local-reproduction)

## One antenna with unit gain

100 bits in 30,000 real uses. Required transmit $E_b/N_0$ in dB at 5% membership misses. The same crossings also met the separate 2% false fraction test. Lower is better.

| Active | Local Özates | Earlier compact | Sign feedback and review | With restart | Saving vs local Özates |
|---:|---:|---:|---:|---:|---:|
| 50 | 0.26 | 0.19 | **0.13** | — | +0.13 |
| 100 | 0.47 | 0.33 | **0.23** | — | +0.24 |
| 150 | 1.04 | 1.24 | 0.76 | **0.64** | +0.40 |
| 200 | **1.81** | Unreached through 2.15 | 1.98 | 1.89 | −0.09 |

Differences use unrounded estimates and the last measured compact receiver in each row. At 50 and 100 the sweep uses 16 paired development frames each. At 150 and 200 it uses 12 new public books, messages and noise draws each. The [paper translation](../057_design/gmac57.py) has its own load-specific waveform and knows the true load and noise variance. Both implementations use the same messages and real noise draws. Comparisons within the three compact columns isolate the receiver.

Against earlier compact, sign feedback with review saved 0.07, 0.10 and 0.48 dB at 50, 100 and 150. Paired 95% resampling ranges were 0.00–0.17, 0.05–0.15 and 0.41–0.50 dB. At 150 the restart saved another 0.12 dB, bringing the total to 0.61 dB (0.50–0.68). These ranges describe variation on the measured grids. A single collapsed frame can move a crossing.

### Why the sign pairs help

All three blind receivers use the [same compact transmitter](gm58.py). The prefix picks one of 8,192 placements. The remaining 87 bits and CRC16 enter a length-512 polar transform. All packets have energy one. The first sign is constant, allowing the shared first sample and total received energy to measure activity and noise.

The polar split gives $(s_{1:256},s_{257:512})=(d\odot b,b)$ in sign notation. Multiplying aligned halves reveals $d$. Only 11 free payload inputs enter the left transform, all in its last 64 positions. Its 64-sign word repeats four times. Marginalizing over the **2,048 possible masks** is cheap enough to do before obtaining a valid packet. This uses the same polar-product principle as [049](../049_joint_design/code_design.py) with a different split.

Let $x_i$ be the current half log-likelihood ratio for a sign. Relax the right signs to independent fair signs, keeping the first transmitted sign fixed. With $t_i=\tanh x_i$ and $t_1=1$, integrate each pair by summing over its shared right sign. The weight of mask $d$ is

$$
w(d)\propto\prod_{i=1}^{256}(1+d_i t_i t_{i+256}).
$$

To predict $s_i$ for another placement's interference estimate, omit the factor for its own pair. Multiply that mask mean by the mate's $t$. With $u=t_i t_{i+256}$ and full mask mean $m$, the omitted-factor mean is $(m-u)/(1-mu)$. This identity follows by multiplying the two possible mask probabilities by $1/(1\pm u)$ and renormalizing.

The [receiver](pair58.py) combines these sign estimates with soft placement probabilities fitted to remaining activity. It subtracts the predicted means of **other** packets and includes their uncertainty in the next variance. The mask sum is exact within the relaxed sign model. Shortlisting, the Gaussian interference model and feedback iterations are approximations.

A pass without a new message can trigger a list of 512 on up to 96 placements. After substantial progress the receiver revisits weak decisions. For unit packets $x$ and $x'$ on a common placement, with the old packet added back into residual $r$, the change in Gaussian log likelihood is $(x'-x)^T r/\hat v$. A positive value favours the swap. Insertions and removals also use a list-size penalty. The final silence test remains in force.

### What made the difference?

Mean combined error on the same twelve 150-device frames before the optional restart. The three middle rows each change one part of the full receiver. Combined error is the mean missed fraction plus the mean false fraction of the returned list.

| Receiver | 0.75 dB | 0.98 dB |
|---|---:|---:|
| Earlier blind compact | 89.19% | 63.62% |
| Replace pair feedback with independent signs | 52.89% | 0.61% |
| Skip the wider retry | 23.38% | 0.50% |
| Skip residual review | 9.74% | 2.67% |
| **Full** | **6.34%** | **0.50%** |

The receiver can usually get started at 0.98 dB with just the updated interference variances and short batches. At 0.75 dB the sign constraints and extra search become important. Six frames missed at least half the messages without the sign constraints, three without the wider retry and one with both. At 0.98 dB final review cut false returns from 19 to zero and misses from 29 to nine across 1,800 transmissions. The gains interact.

At 200 devices, 1.77 dB still left six of twelve frames stalled. At 2.15 dB the full receiver missed one of 2,400 reports and returned one false message. Wider initial searches, refreshing the placement ranking after a soft subtraction and varying the list by predicted information helped some frames. At 250 and 2.70 dB even the refreshed searches missed over 96%. Keep the [053 dense-load control](../057_design/findings.md#one-antenna-unit-gain). Capacity can be specified before deployment. The transmitting device cannot switch based on the current traffic.

The extra passes cost time. At 0.25 dB, earlier compact and sign feedback averaged 0.18 and 0.65 seconds at 50 devices, 0.60 and 1.51 at 100. At 150 and 0.75 dB the earlier receiver often gave up after a second, while sign feedback took 5.58 seconds. These timings come from separate local runs. Compare the CPU cost at equal reliability on 058 before adopting the full search at light loads.

### When the estimated count says to start again

The optional `resumed` arm first runs the full receiver. If the measured count is at least 40 but the receiver returns fewer than $0.7(\hat K-3)$ messages, try **one** alternate pass from the original frame. After two soft updates search all placements again on the partially cleaned observations and admit newly plausible ones. Use a list of 256 during slow progress at high estimated load and require evidence for the placement as well as the payload. Replace the first output only if the second resolves the shortfall. Both attempts count toward runtime. These trigger choices are engineering rules.

| Fresh stress check, 16 frames each | Restarts | Replacements | Combined error | Seconds per frame |
|---|---:|---:|---:|---:|
| 150 at 0.65 dB | 1 | 1 | 8.41% → 2.72% | 4.65 → 5.42 |
| 200 at 1.85 dB | 7 | 5 | 49.53% → 15.56% | 6.06 → 10.63 |

These are new banks and seeds. Two severe collapses remained in the second case.

**Does the receiver know when to switch?** Both searches were separately available on 48 difficult cases, 12 per point at 150 devices (0.65, 0.75 dB) and 200 devices (1.77, 1.95 dB). The first search missed at least half the messages on 12 cases, the alternate alone on seven. The conditional rule retried 12 and replaced six, leaving six collapses. **Both searches failed on those same six.** Even choosing the better list using the true messages would have lowered combined error only from 12.68% to 12.04%. The first search alone gave 24.40% and the alternate alone 14.81%. Thresholds of 60%, 70%, 80% and 90% gave identical triggers and outputs here. A better proposal for the remaining failures has more scope than tuning this threshold on these frames.

At **200 devices** the criterion changes the ranking. These dB crossings come from a different set of twelve paired frames with a full energy sweep. The Job 058 runner reproduced the saved first-pass decisions at both overlapping energies.

| Target | Local Özates | Sign feedback | With conditional restart |
|---|---:|---:|---:|
| 5% misses | **1.81** | 1.98 | 1.89 |
| 10% combined | **1.76** | 1.96 | 1.88 |
| 2% combined | 2.19 | 2.01 | **1.91** |

In this sweep the local paper receiver reached moderate reliability earlier. Once our cascade worked, very few false or missed reports remained. At 1.92 dB the restarted receiver had 0.13% combined error. The grids differ and the drop is steep. At 5% misses the paired saving over the local paper estimate is −0.09 dB with a range from −0.15 to +0.21. At 2% combined it is +0.27 dB, range +0.16 to +0.41. The larger check below weakens this apparent advantage. The incumbent 053 achieved 1.77 dB at 5% misses on the separate 057 panel.

### How well did the crossings repeat?

At 150 devices, pool the 12 original frames with 28 additional codebooks. At 200, use the 28 additional codebooks alone. Each row pairs identical payloads and noise draws. Compare combined error across the three receiver columns. The last two columns separate misses and severe failures for the restarted receiver. A severe failure loses at least half the transmitted messages.

| Active | dB | Local Özates | Sign feedback | With restart | Missed | Severe |
|---:|---:|---:|---:|---:|---:|---:|
| 150 | 0.65 | — | 14.99% | 6.45% | 5.52% | 2/40 |
| 150 | 0.70 | — | 5.13% | 1.42% | 1.33% | 0/40 |
| 150 | 0.75 | 60.26% | 2.77% | 1.22% | 1.13% | 0/40 |
| 200 | 1.95 | 7.86% | 28.58% | 7.76% | 5.89% | 2/28 |
| 200 | 2.05 | 6.68% | 11.81% | 4.82% | 3.45% | 1/28 |

**Use 0.70 dB as the tested 150-device reference.** The 0.64 dB estimate from twelve frames was optimistic. At 1.05 dB the local paper receiver still missed 6.17% on the 40 frames. At 200 the restart rescued six of eight severe failures at 1.95 dB and two of three at 2.05 dB. Neither point achieved 2% combined. At 1.95 dB it averaged 10.44 seconds including retries, against 7.80 without them and 2.24 for the informed paper receiver. Keep 053 for the higher-capacity service pending 058. [Frame averages](../../results/dec58_capacity/adaptive/confirmation.csv)

## Independent block-Rayleigh antennas

100 bits in 3,200 complex uses. Each candidate placement defines a noisy line in the receive array. The old direction uses a correction with the current chip excluded. The [second fit](adaptive58.py) estimates the line again after soft interference removal. Given cleaned rows $r_i$ and current direction $u$, update it along $\sum_i r_i\tanh(\sqrt{\rho}\,r_i^T u)$ using measured strength $\rho$. This is a soft sign estimate followed by a direction fit.

When the estimated backlog exceeds 40 and the receiver is opening or just recovered fewer than 12% of that backlog, search 64 paths on each direction for up to 128 placements. For a proposed sign vector $s$ and original whitened, aligned observations $Z$, minimizing $\|Z-sh^T\|_F^2$ over $h$ leaves $\|Z\|_F^2-\|s^TZ\|^2/L$. Rank by this explained energy. Only the best 32 distinct paths can reach the existing checks. The trigger thresholds are empirical. The [056 verification account](../056_feedback/reliability.py), retry, final review and silence veto stay in place.

### Where the first messages come from

Mean true opening opportunities on six separate public books at 320 devices. These are independent placement probes before the shared check budget. The middle three columns rank on the received signal and retain at most 32 candidates. The last column uses true placements and channels with a single matched filter and list 32. It has no iterative interference fit, so it is a diagnostic and can lose to a blind multi-pass fit.

| Antennas, powers, dB | Original 32 | Two × 16 | Original 128 | Two × 64 | Informed 32 |
|---|---:|---:|---:|---:|---:|
| 4, original, 3.00 | 9.8 | 9.8 | 11.5 | 11.8 | 13.2 |
| 4, split, 3.00 | 32.7 | 32.2 | 31.7 | 33.5 | 25.7 |
| 8, equal, −4.75 | 19.8 | 22.2 | 22.7 | 24.8 | 39.8 |
| 8, wide, −4.75 | 37.0 | 39.8 | 37.3 | 41.3 | 49.7 |

On the old four-antenna powers only 0.7 informed hits per frame were outside the screened placements. The receiver had few reliable messages to start with. At eight antennas and equal power 6.7 were outside, and the alternative direction helped even at equal total list width.

### Complete receivers

Required $E_b/N_0$ at **10% combined error**, 320 devices and eight antennas. Each energy uses the same 24 frames across eight public codebooks from 057 `steps8`. Savings use paired resampling of whole books. The separate 057 deployment sweep uses other frames.

| Transmitter | Previous receiver | Adaptive | Saving, dB (95% range) | Collapses at one common energy |
|---|---:|---:|---:|---|
| Equal | −4.36 | −4.66 | 0.30 (0.19–0.43) | 17 → 3 at −4.75 dB |
| Wide, four levels | −4.60 | **−4.82** | 0.22 (0.12–0.38) | 5 → 1 at −4.90 dB |

At those common energies combined error fell from 58.15% to 15.04% and from 23.99% to 12.25%. With the same adaptive receiver, spreading power still saved 0.16 dB at this load. Neither adaptive sweep reached 2% on this grid. Keep the separate strict-service choice pending 058.

Independent frame checks at 320 devices, eight paired frames and four new installations per row. A collapse misses at least half the messages. A small number of these events dominates the averages.

| Antennas, powers, dB | Earlier combined | Adaptive combined | Collapses, earlier → adaptive |
|---|---:|---:|---:|
| 4, split, 2.00 | 44.83% | 27.04% | 4 → 2 |
| 8, equal, −4.75 | 50.58% | 12.94% | 5 → 1 |
| 8, equal, −4.60 | 32.38% | 13.60% | 3 → 1 |
| 8, wide, −4.90 | 24.59% | 9.82% | 1 → 0 |
| 8, narrow 19-bit, −4.10 | 2.15% | 2.15% | 0 → 0 |

Each row uses its own seeds. Read across rows only as a stress test. A wider terminal review recovered 17 more messages in total on these 40 frames, about 0.13 percentage points. Keep the existing review. Across six light and intermediate checks at 10, 100 and 200 devices, equally weighted combined error changed from 8.61% to 8.50% over 36 frames. Separate silence and singleton checks returned the correct lists on all 24 frames of each kind.

**Adaptation versus search size.** On 18 development frames across three eight-antenna operating points, holding the likelihood screen and verification policy fixed, the original list reached 22.67% combined error, selective widening 5.38% and always widening 5.23%. Selective widening saved 35% of additional list slots. Mean times were 17.6, 20.2 and 20.4 seconds. Waiting for slow progress before widening gave similar results on 15 shared cases. The extra directions and width have stronger evidence than any particular trigger. Timings are local, with other runs in progress.
