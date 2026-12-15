# Can a single blind receiver avoid catastrophic stalls?

[PDF report with derivations](../../results/dec52_blind_noise/stability/stability.pdf) · [Research map](#coverage-by-research-direction) · [Run locally](#reproduce-the-measurements) · [Pending Job 051](../051_stalls/README.md#running-job-051-on-pbs)

**Use the four-level 15-bit design with the conditional retry and strict pair check as the working AWGN reference. Keep testing the tail at 275 and 320.** Eight reserved samples and the remaining data energy let the receiver estimate activity and noise. The receiver still needs a public maximum of 320, synchronized unit gains and a fixed public encoder. Neither devices nor gateway tune to the actual load. Use one expected unit of packet energy under the uniform source. Across trials the public placement bank usually changes, with a single-bank control reported separately. No frame-level power normalization, side channel, learned history, imaginary noise samples or fading model.

## Results to compare

### What does a second path buy?

The blind primary receiver `shelf.complete.blind` was frozen before the two 32-frame confirmation sets per load. After observing its behavior we froze a second rule, `shelf.diverse.blind`, and measured **both** from scratch on 256 different frames. Every row below uses each frame's measured original action and the final action with the optional path enabled. Miss is missed copies divided by actual count. False is excess copies divided by returned count, zero for an empty output. Average these fractions across frames. Severe means at least half the true copies were lost. Runtime includes setup, unsuccessful attempts and retries.

| Users, dB | Frames | Original miss / false | With second path | Severe before → after | Times tried | Final seconds, mean / p95 |
|---|---:|---:|---:|---:|---:|---:|
| 250, 2.25 | 32 | 3.59% / 0.56% | 3.59% / 0.56% | 0 → 0 | 1 | 14.3 / 21.9 |
| 275, 2.50 | 32 | 6.36% / 0.91% | 6.19% / 1.22% | 2 → 2 | 3 | 21.0 / 66.5 |
| 300, 3.00 | 32 | 1.42% / 0.11% | 1.42% / 0.11% | 0 → 0 | 0 | 17.9 / 43.5 |
| **320, 3.50** | **128** | **5.99% / 1.23%** | **2.94% / 0.45%** | **9 → 3** | **9** | **25.2 / 70.0** |
| 320, 3.75 | 32 | 0.78% / 0.04% | 0.78% / 0.04% | 0 → 0 | 0 | 13.3 / 16.4 |

The second search saved **1,249 missed copies** at 320 and 3.50 dB. It helped eight of nine triggered frames and left the other unchanged. The paired miss reduction was **3.05 percentage points [0.99, 5.61]**, the false reduction 0.77 [0.28, 1.40]. Severe failures fell by 4.69 points [1.56, 8.59]. The three remaining failures caused 730 of 1,204 misses. A frame bootstrap gives [1.18%, 5.23%] for the resulting mean miss rate. The one-sided 95% binomial upper bound on severe-frame probability is 5.95%. The sample supports the rescue, with substantial uncertainty about the residual risk.

The last column charges the combined receiver, including a timed strict collision check which left every one of these 256 answers unchanged. At 320 and 3.50 dB the original mean / p95 was 21.9 / 50.2 s. With the extra path alone it was 25.1 / 70.0 s. The longest of those calls took 120.8 s. Across the five rows the largest mean and p95 ratios for the combined design versus its timed entry action were 1.20 and 1.90, both at 275. The 275-user trade was poor. Two changes saved 15 reports and added 15 false copies.

For a check on 275 users, raising the energy from 2.50 to 2.75 dB on those same 32 frames gave **4.23% missed and 0.87% false**. The two severe frames stayed severe. They had 74 and 73 strong packets against an expectation of 91.7. At 2.75 dB they lost 142 and 173 copies, including 87 and 108 in the weakest class. They alone account for 315 of 372 misses. The extra energy was chosen after seeing difficulties at 2.50 dB. At 320 the two energy points were planned in advance on different frames.

### How much did unknown variance cost?

The same transmitter and workload, paired by message, noise and placement bank. The calibrated control gets the true thermal variance and still estimates activity. These 64 frames per load are the original confirmation for the primary receiver. All percentages use every frame. The confidence intervals are paired 95% intervals for the **difference in mean miss percentage points**, blind minus supplied.

| Users, dB | Blind miss / false | Supplied miss / false | Difference [95%] | Severe blind / supplied | Raw count MAE | Variance relative MAE |
|---|---:|---:|---:|---:|---:|---:|
| 250, 2.25 | 1.81% / 0.175% | 2.21% / 0.20% | −0.41 [−1.78, 0.46] | 0 / 0 | 2.05 | 3.40% |
| 300, 3.00 | 1.65% / 0.27% | 2.55% / 0.58% | −0.90 [−2.96, 0.67] | 0 / 0 | 1.99 | 4.45% |
| 320, 3.50 | 9.92% / 2.50% | 9.51% / 2.14% | +0.41 [−4.19, 5.08] | 8 / 7 | 1.95 | 4.85% |

The first and second 32-frame blind miss rates were 1.41% / 2.20%, 2.49% / 0.81% and 12.34% / 7.50%, respectively. At 320 the median was 1.25%, but eight severe failures caused 1,838 of the 2,032 misses. Five also failed with the true variance. Zero severe events in 64 trials at the other two loads still allows a one-sided 95% upper bound of 4.57% per load. A post-fit estimate is a useful diagnostic when recovery succeeds. Its mean error reached 35.54% at 320.

On a separate seven-point grid at 250 users, the same four-level receiver required **2.203 dB blind and 2.193 dB with variance supplied**. The cost of losing the variance input is +0.010 dB, paired 95% interval [−0.23, +0.15] including the grid, or [−0.058, +0.067] with linear interpolation. Both crossed between 2.17 and 2.25 dB. The 32 frames per point are independent of the 64 above. These are the same 32 source and noise draws used by the earlier seven-level study, so the eight-site comparison reuses those seeds. This supports a small penalty near 250 without establishing equivalence everywhere.

### Against familiar baselines

The first 48 common 048 banks at 250 use each method's native energy grid. This is a **whole-system** comparison. Positive savings mean less energy required than that reference. The archived DEC-38 +24, 048 and 049 controls know the noise variance. Only the local paper reconstruction also uses the true activity. Both 052 designs estimate both unknowns.

| Design | Required mean dB at 5% miss and 2% false | Saving with four levels [95%] | Miss / false at 2.20 dB |
|---|---:|---:|---:|
| DEC-38 +24 | 2.653 | +0.427 [0.26, 0.56] | 45.20% / 1.64% |
| 048 | 2.399 | +0.173 [0.06, 0.35] | 17.77% / 0.84% |
| 049 | 2.114 | −0.113 [−0.25, 0.14] | 3.18% / 0.66% |
| Earlier blind seven levels | 2.172 | −0.054 [−0.20, 0.10] | 4.09% / 0.66% |
| **Blind four levels** | **2.226** | — | **5.80% / 1.07%** |
| Local paper reconstruction, true count | 3.334 | +1.108 [0.90, 1.30] | Outside grid |

The four-level threshold here is for the primary receiver. There is clear evidence for savings over DEC-38 +24 and 048 on this sample. An advantage over 049 remains unestablished. With only the paper’s membership metric, these 48 frames give 2.226 dB for the four-level receiver and 3.273 dB for the reconstruction. The [published Figure 3](https://repository.bilkent.edu.tr/server/api/core/bitstreams/8f945603-60c8-4ac2-bbf3-ce194fce9025/content#page=4) reads about 2.70 dB. The discrepancy remains unexplained. The [received implementation](reference.md) addresses multi-antenna fading. We still cannot claim a paired gain over the authors' published Gaussian implementation.

**Exploratory replay with the second path.** At 250 users on the same 48 frames, only 65 of 384 primary answers were short enough for a retry to be possible even at the raw count. We regenerated those observations. The actual lower limit triggered 60 searches and 31 answers changed. The crossing moved to **2.193 dB**, a saving of 0.033 [−0.10, 0.20] relative to the primary receiver. At 2.20 dB a single changed frame took misses from 5.80% to 4.72% and false from 1.07% to 0.83%. The replay saves 0.460 [0.32, 0.58] dB against DEC-38 +24 and 0.206 [0.08, 0.35] against 048. It costs 0.079 [−0.19, 0.25] versus 049. This was added after seeing the primary curves. The similar 2.193 dB supplied-variance result above uses different frames and a different receiver configuration. This replay excludes the final pair check and cannot establish total runtime.

A separate 16-frame interleaved timing comparison at 250 and 2.20 dB on one laptop gave mean / p95 seconds of 13.84 / 18.35 for DEC-38 +24, 12.41 / 16.08 for 049 and 11.81 / 17.95 for the primary blind system. The extra 320-user search is the expensive part. Earlier PBS timings and local timings are not comparable. Use the [single 051 wrapper](../051_stalls/README.md#running-job-051-on-pbs) for further evidence. It needs no other new job.

### Other operating points

- In 24 fresh trials per point, 225/2.00, 249/2.25, 251/2.25 and 275/2.50 gave 3.19/0.50%, 1.39/0.05%, 4.07/0.43% and 3.83/0.79% missed / false for the primary design. There was one severe frame at 251 and one at 275.
- In the older 24-frame development comparisons at 225/1.90, 275/2.50, 300/3 and 320/3.50, this design missed 7.91/8.48/6.65/9.35%, the seven-level blind design 6.54/3.30/6.68/16.35%, and the 051 supplied-variance 14-bit design 12.76/5.74/4.11/3.28%. These do not establish universal improvement. The two sets of trials at 275 in particular disagree.
- At 2.20 dB on eight repeated banks, there were zero reports on 32 idle frames. At 1, 2, 4 and 10 users, 32 frames per load gave 3.13/0%, 3.13/1.56%, 0/0% and 0.94/0% missed / false. Across 50, 100, 150 and 200, no mean exceeded 1.25/0.17%, with only eight frames per load.
- With the same packet energy for every report, the 16-bit primary receiver missed 1.89%, 3.35% and 2.41% at the three anchors with false fractions of 0.29%, 0.68%, 0.40%. Severe counts were 1, 3 and 2 on the original 64 frames per load. At 320 its first and second halves gave 0.39% and 4.42% misses. Observed mean and p95 times grew by factors of 1.50–1.70 and 1.66–2.02. The jobs ran separately under different contention. These are exploratory comparisons selected after observing the 15-bit results.
- When **both** receivers can retry, 16 versus 15 bits gave 2.14% versus 6.19% at 275 and 2.50 dB, a difference of −4.06 points [−8.69, −0.61]. On the paired 32-frame subset at 320 and 3.50 dB it gave 5.81% versus 2.81%, a difference of +3.00 points [−4.33, 11.06]. The same strong-class counts and packet energies therefore do not determine which prefix wins. These two comparisons used 32 other frames per point, selected by scheduled position after observing difficulties on the 15-bit arm. Neither uses the final pair step.

## What the receiver actually does

**Encoding.** The first 15 bits select one of 32,768 masks. The other 85 bits enter a length-256 polar encoder including CRC16. Set packet energies to 0.695, 0.7751117011536346, 0.955 and 1.44 on 10,924, 5,461, 5,461 and 10,922 masks. The second energy solves the mean constraint. The packet peak is 1.44 times its mean, the chip peak is 1.44/256 and per-device peak power divided by average power over 30,000 samples is 168.75 at the design mean. All chips of a packet have the same magnitude. Put its fixed positive sign at one of eight reserved positions, three for the first class, then one, one and three. No extra sample or energy. This choice came from experiments. The analytical range result below concerns a different assignment.

**Opening.** With observations $U_j$ and amplitudes $a_j$ at the eight sites and data $Y$ elsewhere, use the raw formulas

$$
\widehat K=\sum_j U_j/a_j,\qquad
\widehat v=(\|Y\|^2-255\sum_j a_jU_j)/29992.
$$

The search clips and rounds the count. It floors variance at a positive resolution derived from the data energy, removes the measurement sign and rescales data and variance together. The nominal interference energy is estimated from the residual minus thermal energy, with the inherited 30,000-sample approximation after setting eight sites to zero. Search room still changes shortlist and rival truncation. It does not allocate extra energy to a complete physical score.

**Search.** Keep one discrete signed rival at each chip and a Gaussian remainder. The payload search uses CRC-aided SCL128. Leave six spare positions and rank five more masks, subject to the public cap. When progress falls to at most a tenth of the estimated remaining reports, probe up to 100 unresolved placements with a most-reliable information basis on the entire CRC-polar generator. Limit this to 640 probes per pass and 100,000 weighted error patterns per query. The placement evidence compares a candidate to silence and to an alternative word on that same placement. Probes are hypothetical until accepted. On the seven selected stalled residuals, dropping the second comparison took the weighted proposals from 50 correct and six wrong at zero margin to 83 correct and 740 wrong. This illustrates why CRC-valid alone is insufficient.

**Review.** Score a complete multiset with a uniform working count prior, its multinomial probability and a Gaussian likelihood profiled over variance. Integrating with a scale prior gives the same odds. Comparing duplicates to a complete true action gives a noise-independent probability bound of $1.411\times10^{-27}$ for any erroneous single duplication. The bound does not extend to a partially wrong action. On 96 older decisions unconditional profile pruning removed 112 false but also 23 true copies. Use pruning as a restart when the count lower limit indicates a shortage. Re-decode surviving words after cancelling all others, try SCL512 on a short residual and allow a final wide restart when the raw estimated deficit times 255 reaches the number of data samples. Retain that restart only if longer and better in complete score.

**Second path.** Subtract a Student radius based on the original data norm from the linear count estimate to get a 99.95% lower limit. If the primary final length is below three quarters of this limit, run the complete search once with a working variance one plug-in standard deviation higher. Select only a longer answer with higher complete score. For every miss threshold up to 25%, the probability of exceeding it can rise by at most 0.0005 under this rule. This follows because the first answer is already above that threshold whenever the count limit covers and the trigger fires. This is an unconditional statement on a threshold event. It does not bound the mean or guarantee improvement.

**High SNR.** A separate receiver, `method="certified"`, checks candidate pairs after the primary search. It uses residual energy on each placement, decodes the XOR of the payloads from magnitudes and uses signed observations at the equal coordinates to resolve the pair up to exchange. A Student interval test demands enough reliable sites for both generator ranks. In the isolated fixed-prefix experiment the probability of returning a wrong pair is at most 1%. That statement excludes overlapping residual interference, incorrect cancellation and selection across the whole bank. See [the derivations](stability.tex).

On 16 new frames per load at both 10 and 20 dB (32 frames, 64 decisions), 210 of the 212 original misses shared a prefix. The pair step with the noiseless rank check alone recovered 210. At the main loads it also added 141 false copies across 192 decisions. The stricter rank rule recovered 208 with zero false additions on the bright panel and made zero changes on the 192 decisions. It cost about 0.21 s per bright decision on the direct rerun. Five rival likelihoods on a single seed needed log-domain evaluation to avoid an intermediate overflow. All 64 pre-pair actions were reproduced with warnings treated as errors. The combined receiver `method="robust"` runs the second-path rule followed by the strict pair check. Its measured outputs use the same saved actions and a timed replay of the extra step on regenerated physical frames. On all 64 high-SNR decisions the count trigger was impossible, so the direct strict test gives the combined action. Four direct full runs matched the assembled actions for silence, a triggered retry and high SNR with and without a recovered pair.

**Peak range.** At 0.1% risk of any sample exceeding ±4.30 through 320 senders and mean Eb/N0 at least 0 dB, the unique feasible class counts on eight sites for linear noiseless count recovery from the measurement sites are 2/1/2/3 on the tested bank. This uses binomial marginal bounds plus a data tail bound. Count standard deviation at 250 and 2.25 dB changes from 2.58 to 2.52 and relative noise standard deviation from 4.158% to 4.188%. No decoder performance is assigned to this separate option.

## Coverage by research direction

Earlier figures in this table come from the [seven-level study and its map](README.md), [051](../051_stalls/README.md) and [049](../049_joint_design/README.md). These rows combine different experiments to track open questions. Each individual comparison uses its own controls. The mathematical statements have limited assumptions. No priority or global optimality claim follows.

| Direction | Observations or remaining gap | Contribution and decision |
|---|---|---|
| Activity | Raw count MAE 2.05, 1.99, 1.95 at the three anchors. At 320 the public ceiling alone helps the clipped value. | One exposure to the fixed sign estimates the count linearly. Devices and the receiver can both lack the true count. |
| Noise | Opening relative MAE 3.40%, 4.45%, 4.85%. At 20 dB the estimate can err by nearly its own target. | The raw quadratic estimate is unbiased conditional on placements. The previous minimum-variance result within that class transfers to eight sites on banks with the verified rank. Floors and later residual fitting are outside this result. |
| Output size and multiplicity | At 320, raw count MAE 1.95 but output length MAE 29.05. Returning the estimated count would conceal failures. | Treat variable length and unknown activity together. Count confidence guides retries. A scale-profiled multiset score accounts for repeated reports. |
| High SNR and collisions | At 10 and 20 dB the stricter check recovered 208 of the 212 missing copies with no new false ones. It left all 192 primary anchor outputs unchanged. | Extend the earlier [pair-sum analysis](../../docs/reports/09_polar_bayesian_approximations.tex) with a confidence set and rank test after cancellation. Separate ideal local guarantees from actual receiver errors. |
| Silence and sparse traffic | 0/32 idle outputs. At 2.20 dB the 1, 2 and 10 user miss rates were 3.13%, 3.13% and 0.94%. | Keep the sparse receiver and the scale-free angular veto. The model bounds the probability of any output in Gaussian silence by 0.02%. |
| Placement detection | The projected 255-chip refinement agreed with direct scoring on the tested shortlist. Earlier screening increased misses from 14.62% to 19.62%. | Use all placements. Check the effect of the bounded approximation against explicit data-only likelihoods. |
| Interference | On the original waveform, misses at 2.50 dB went from 15.13% with DEC-38 through 6.24% with 047 to 3.80% with 048. | Keep one discrete rival and a fitted Gaussian remainder. The nominal interference energy follows the residual. The search budget controls the shortlist and its potential rivals. |
| Placement geometry | Earlier separation by class moved misses from 9.0% to 99.8% at 2.20 dB. | Mix classes on data sites. Only the measurement slots need class separation for the linear count response. |
| Pilots | One of 256 signs moved, eight reserved samples, all energy included. Incidence rank 29,999 for the tested fixed bank 5312999 and the lower-peak variant on 5201900. | An odd binary minor transfers the quadratic estimator proof to these banks. It does not certify every random draw. |
| Prefix and payload rate | Going from 15 to 16 bits reduced misses at 320 by 7.51 points [1.42, 14.40] but raised them at 300 by 1.70 [−1.49, 5.60]. The mixed prefix cases missed 11.28% and 11.41% on 12 crowded development frames each. | Vary the prefix independently of each word's energy. Halve split leaf masses and use the corresponding 84- or 85-bit payload code. |
| Polar code | The earlier auxiliary rank screen at 2.20 dB ranged from 3.75% to 12.23% misses. | Keep the 256-chip construction. Full CRC generator columns now support both independent-basis search and collision tests. |
| CRC and ordering | CRC16/12/8 gave 0.20%/11.20%/60.84% false at 2.40 dB in the earlier test. | Retain CRC16, a fixed positive sign and distinct variable characters. The authors' separate multi-antenna implementation does not settle the Gaussian comparison. |
| Interleaving | The earlier rank ordering helped at 250 but changed misses from 6.92% to 22.33% at 300. | Keep the original mapping. A rank optimum under erasures does not settle noisy cancellation. |
| Chip energy | Earlier concentration on seven chips raised misses from 4.70% to 8.25%. The largest chip now costs 0.005625. | Keep each packet flat, count energy at each terminal and separately test receiver headroom. |
| Packet energy | Expected packet energy stays one. On archived transfer frames, four levels reduced 320-user misses from 16.35% to 9.35%, with simultaneous receiver changes. Performance at 275 worsened. | The four levels are an empirical compromise. Earlier stage-ratio bounds explain the value of staging but do not optimize finite-list decoding. |
| Peak limits | Peak packet energy falls from 1.638 to 1.440. Reassigning the eight slots can lower the required received range from about ±4.596 to ±4.275. | At risk 0.1% and limit ±4.30, only the site counts 2/1/2/3 work among class-separated assignments on the tested geometry. The main receiver used 3/1/1/3 throughout. |
| List search | Among 840 queries on seven selected stalled frames the weighted basis gave 50 true / 6 false at zero margin, against 29/2 for SCL512 and 55/6 for SCL1024. | The greedy basis optimizes coverage in an independent-error model. At full receiver level the SCL512 alternative was competitive. |
| Learning | An earlier gate caught 93 errors but blocked 105 correct proposals, increasing misses from 2.80% to 4.60%. | Retain the model-based search. A fitted local objective can fail through the subsequent cancellation decisions. |
| Cancellation and review | At 320, review and restarts reduced severe frames from 23 to 8 of 64. On another 128 frames the extra path took nine to three and saved 1,249 reports. | Count confidence protects already good answers in the secondary test. The guarantee concerns crossing an error threshold, not the mean. |
| Energy at 250 | Four levels save 0.427 dB [0.26, 0.56] against DEC-38 +24 and cost 0.113 [−0.14, 0.25] relative to 049. Losing the variance input alone costs 0.010 [−0.23, 0.15]. | Distinguish whole-design savings from the cost of removing the variance input. The published reference uses a different metric. |
| Cost | Matched laptop mean seconds at 2.20 dB were 11.81 new, 12.41 for 049 and 13.84 for DEC-38 +24. | Setup and all search paths count. These 16-frame measurements do not settle crowded-load cost or throughput on other hardware. |
| Transfer | The single-bank check gave 1.15%, 1.02%, 6.72% misses with 16 frames per anchor. Across 64 random banks the means were 1.81%, 1.65%, 9.92%. | Average performance and outage need separate assessment. The measurement suggested a shortage of strong users in 4 of 8 severe frames at 320 and in 16 other frames. It is insufficient for selecting a decoder. |

## What carries over to fading?

One obstacle appears before any polar decoding. For a real packet gain $h_i$ constant over the frame, let $a_i$ be that packet's chip amplitude. Given the gains and placements, averaging over the independent uniform suffixes and noise gives

$$
\mathbb E[\widehat K]=\sum_i h_i,\qquad
\mathbb E[\widehat v]=v+\frac{255}{29992}\sum_i a_i^2(h_i^2-h_i).
$$

The measurement adds amplitudes, while the data energy adds their squares. Take gains independent of the reports, with $\mathbb E h^2=1$ so average received energy stays matched. With gain standard deviation 10% of a positive mean, $\mathbb E h=1/\sqrt{1.01}$. At 320 users and 3.50 dB the old **raw** estimates then have biases of −1.59 users and +2.36% of the noise variance, averaging over gains and messages. At 20 dB the variance bias is +105.49% of the much smaller true variance. These are expectation calculations. They predict neither missed reports nor receiver performance.

If the gain mean $\mu\ne0$ and second moment $m_2$ are public, divide the raw count by $\mu$ and multiply the subtracted pilot term in the variance estimate by $m_2/\mu$. This restores unbiasedness **averaged over the gains** for each placement tuple. Independent gains still add $K\operatorname{Var}(h)/\mu^2$ to the count variance in addition to the scaled measurement noise. This correction does not restore the count confidence proof, identify individual gains for cancellation, or handle zero-mean signed gains.

The next controlled step would keep the fixed table, one frame, unknown count and unknown thermal variance. Start with real positive gain error at fixed mean received energy. Separate unknown gains from a supplied-gain control on the same observations before tackling phase or timing. No fading data went into this study.

## Reproduce the measurements

From the checkout root, build the three native helpers once. Each worker runs one receiver at a time. The Python evaluator constructs the physical frame using the original 046 random streams, hides the labels, noise and load, then regenerates the labels to audit every returned multiset. `stable.geometry(bank,"shelf")` builds the selected transmitter. Call `stable.run(blind.Frame(model,y))` for the main receiver and pass `method="diverse"` for the secondary rule or `method="robust"` for both the secondary rule and the strict pair check. Only `stable.recover(...,supplied=v)` is allowed an external scale, for the matched control. The frame contains neither a seed nor simulator information.

```bash
j=jobs/052_blind_noise
s=results/dec52_blind_noise/stability
b=shelf.complete.blind
v=shelf.complete.cal
export PYTHONPATH="$j:jobs/051_stalls"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
uv run python jobs/046_unknown_load/fast_scl.py
uv run python jobs/051_stalls/convolution.py
uv run python "$j/basis.py"
uv run python "$j/test_stability.py"
uv run python -c 'import precision as p; p.certify(5312999,"shelf"); p.certify(5201900,"range8"); p.placement_tradeoff()'
uv run python -c 'from sweep import stalled; stalled()'
```

Each panel is an independent command. With `--workers 1` it **creates** the named file once under `results/dec52_blind_noise/stability`. The same command without `--workers` reads and audits it. The optional cluster plan is [Job 051](../051_stalls/README.md#running-job-051-on-pbs). It does not run this development list.

```bash
uv run python "$j/sweep.py" repeat final "$b" "$v" --workers 1 --audit
uv run python "$j/sweep.py" confirm hold "$b" "$v" --workers 1 --audit
uv run python "$j/sweep.py" transfer middle "$b" --workers 1 --audit
uv run python "$j/sweep.py" fixed common "$b" --workers 1 --audit
uv run python "$j/sweep.py" sparse thin "$b" --workers 1 --audit
uv run python "$j/sweep.py" high bright "$b" --workers 1 --audit
uv run python "$j/sweep.py" follow extra shelf.diverse.blind --workers 1 --audit
uv run python "$j/sweep.py" margin step shelf.robust.blind --workers 1 --audit
uv run python "$j/sweep.py" pairs witness shelf.pairs.blind --workers 1 --audit
uv run python -W error::RuntimeWarning "$j/sweep.py" pairs strict shelf.certified.blind --workers 1 --audit
uv run python "$j/sweep.py" repeat wider shelf16.complete.blind --workers 1
uv run python "$j/sweep.py" confirm wider shelf16.complete.blind --workers 1
uv run python "$j/sweep.py" fresh newgrid "$b" "$v" --workers 2 --audit
uv run python "$j/sweep.py" range match "$b" --workers 1 --audit
uv run python "$j/sweep.py" paired baseline "$b" --workers 1 --audit
uv run python -c 'from sweep import timing; timing(measure=True)'
uv run python -c 'from sweep import retry_curve; retry_curve(4)'
```

For the last command, call `retry_curve()` without a worker count to read the saved replay. The earlier `range`, `fresh`, `bright` and `paired` panels come from the [preceding study](README.md#reproducing-the-measurements). Reusing the 048 controls needs the matching files in `results/dec48_interference/cluster/records`. Each study computes its own thresholds. Retain the full energy grid when resampling a frame. Curves use a persistent crossing, linear interpolation inside the last failing interval, and 10,000 paired resamples. The outer 95% bounds include grid uncertainty. They describe sampling variation on these panels and do not adjust for trying designs.

```bash
uv run python -c 'from sweep import combined,composition,timing; combined(); composition(); timing()'
uv run python -c 'from sweep import collision_checks,retry_check; collision_checks(); retry_check()'
uv run python -c 'import sweep as s; rows=s.revisit(s.saved("follow","extra",[s.DIVERSE]),combined=True); s.summarize(rows); s.pair_report(rows)'
uv run python "$j/physical_score.py" bright range fresh
uv run python "$j/figures.py" --stability
mkdir -p "$s/build"
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir="$s/build" "$j/stability.tex"
cp "$s/build/stability.pdf" "$s/"
```

The `revisit` command applies the strict pair rule to the final outputs of the 256-frame secondary study. To run both stages directly, use `uv run python "$j/sweep.py" follow integrated shelf.robust.blind --workers 1 --audit` with an unused tag. To compare prefix sizes, pool the paired `repeat` and `confirm` studies as follows.

```bash
uv run python - <<'PY'
import sweep as s
w = "shelf16.complete.blind"
rows = []
for panel, tag in [("repeat", "final"), ("confirm", "hold")]:
    rows.extend(s.saved(panel, "wider", [w]))
    rows.extend(r for r in s.saved(panel, tag, [s.BLIND, s.CAL]) if r["arm"] == s.BLIND)
s.summarize(rows)
s.compare(rows, w)
PY
```

For the exploratory comparison after both receivers can retry, keep the 275-user trial and the first 320-user trial at 3.50 dB of each group of eight. Omit the `measure` line to read existing results.

```bash
uv run python -c 'import sweep as s
w = "shelf16.diverse.blind"
jobs = {i:j for i,j in s.plan("follow", [w]).items() if (i-5340001)%8 in (1,4)}
path = s.DATA/"follow-width.jsonl"
s.measure(path,jobs,2)
rows = s.read(path,jobs)
a = [r for r in s.saved("follow","extra",[s.DIVERSE]) if r["seed"] in jobs]
s.summarize(rows+a)
s.compare(rows+a,w)'
```

The development comparison used `anchor choose shelf.finish.blind shelf16.finish.blind`, `anchor marker shelf.list.blind` and `guard mixed third.finish.blind twothirds.finish.blind` with the same sweep driver. These comparisons exclude the last restart. Use `sweep.compare` on the matching saved panels to reconstruct differences. The mixed prefixes use a separate 84-bit polar payload for split leaves, keep each child's energy and pilot, and halve its prior mass. A joint placement or transmitted report can change the subsequent cancellation order.

## Experiment ledger

<details>
<summary>Development decisions, locked settings and checks</summary>

Eighth bounded loop, 15 December 2026, 08:43–12:43 UTC. [Cold-frame contract](README.md). One fixed public B100 bank, uniform messages, unit mean packet energy, all 256 chips including the shared measurement within 30,000 real samples, synchronous unit-gain AWGN. No receiver access to true activity or noise, no history and no device access to load. Public maximum 320. Include all failed attempts, retries and setup. The approximate guides are 5% missed copies, 2% false among outputs, 1% nonempty at silence and around twice the reference time. Inspect raw counts, variation across frames and failures losing at least half. Avoid claiming cross-load robustness on the basis of a single success or combining the best rows.

* 08:45. Use previous 052 trials only for development and reference. First inspect the projected 15-bit seven-level search before its fixed-budget count fit. Keep the scalar count measurement to guide breadth and derive physical interference from the samples. Diagnose both severe and ordinary frames. All new tests for the cluster belong in the pending Job 051 array.

* 08:47. Screen on 24 new development frames spread evenly over 250/2.15, 300/3.00 and 320/3.50. Compare 15-bit original powers against increasing the top third and adjusting the middle at fixed mean, and splitting the strongest third. Test a simpler receiver without the old count fit. Keep the first sign fixed, 9 sites, CRC16 and distinct variable signs. Use a fixed measurement bank per trial and shared source and noise within each comparison.

* 08:51. On 7 previously severe 052 frames (all >=300 users) inspect the first stalled native shortlist, ranking top 120 with no intervening subtractions. Compare different list widths, polar axis order and LLR scaling against recomputed original LLRs on those same residuals. These are diagnostic opportunities only. No true words enter a search.

* 08:55. Compare two restart probes on the same seven selected severe frames, three other crowded frames and two selected 250-user failures. When progress is slow, use a wider list on leading placements or exchange the last two polar axes at the decoder. Any extra proposal must pass a same-placement likelihood check. Then check a mixed power profile between 049 and the split upper third. Use separate data for confirmation.

* 08:56. The observed true words were in the 128-wide lists on none of the 840 top placement queries from these seven stalled residuals. Try an independent route to CRC-valid candidates using a most reliable information basis for the full linear code. Measure the best weighted Hamming cost through order three and require a comparison with the placement's sign mixture. Keep the ordinary list and its wider comparator. Ordered statistics decoding of CRC-polar codes is established ([Li et al.](https://arxiv.org/abs/2309.11836)).

* 08:57. Seven severe stalled residuals, 840 calls. Order two returned 22 true and one false after both tests at zero conditional log margin. Order three returned 40 and six. With margin two the latter became 25 and one. This motivates combining a cheap order-two attempt with wider order three on a slowdown and a separate pure order-three test. The assessment will include false cancellations and run to completion. Hold K and noise hidden throughout.

* 09:03. The two alternate list probes and the first three ordered statistics rules all left severe failures. At conditional margin zero, sorting basis error patterns by total absolute LLR with a 100,000-test ceiling instead of order three found 50 true and six false on the same 840 queries. Try it on leading stalled placements alongside the original SCL guard. The conditional margin two found 28 true and one false. These are in-sample opportunities. Separately compare intermediate fixed tables after front and lift reversed their ordering at low vs high loads.

* 09:05. Test the edge and rail profiles on a further 16 frames at each development node. Both have strong power 1.46. Edge uses equal thirds to rounding and 0.67 for the weak third. Rail increases the population of the 0.675 class and pays for it from the middle. Compare straight cancellation with the burst extension on one transmitter. These runs guide selection only.

* 09:05. For a proposed complete multiset use the full real observation including the count sites. Profile the common variance, or integrate it with dv/v. Both give exactly the same relative likelihood. Combine with the multiplicity law for uniform activity 0–320 and uniform messages. Test local score improvements for deleting or duplicating an existing word on archived 052 outputs. Watch for the distinction between a complete hypothesis and an incomplete working list.

* 09:09. K250/2.15 is sensitive to the transition from the first third to the middle. Compare at 2.25 on five difficult and three ordinary development frames. Look at splitting the middle energies, changing populations or splitting the top. Test improved transitions on all three loads before holding anything fixed.

* 09:10. On 128 archived bright decisions the full profile score removed all 38 extras and kept all true reports. On 96 range decisions it removed 112 false copies and 23 true copies. All 23 losses came on the seven crowded severe failures. Restricting moves to residual descent made no changes on the range panel. An incomplete list is a poor complete hypothesis. Use the count discrepancy before trusting a score comparison. Test an alternative partial list after removing low-posterior reports and attempt recovery on the corrected data.

* 09:11. Try a combined receiver on a further 12 development frames per main load. Add ordered statistics to slow rounds with a hard cap on the number of queries and a same-placement test. Use the simultaneous count interval to trigger a second search only on a certified shortage, starting from the retained subset. On a shortage allow final profiled moves only when they also reduce residual energy. Record the first output to check the whole extension.

* 09:14. Use the four-level steps table with the retry path on the original 052 transfer frames. This directly measures how many of the previously studied severe frames change. The older cases include frames used to design the methods, so they provide development evidence only. For a new estimate reserve different seeds and retain a supplied-variance control.

* 09:16. Freeze the leading system steps.retry for a first independent comparison, 32 frames per anchor (5310001–096) at 250/2.25, 300/3 and 320/3.5. Compare directly against the identical system with true thermal variance supplied. Use the public balanced rule unchanged. Its integer rounding actually reserves eight measurement sites, with group copies 3,1,1,3. Examine grade, population and peak separately if the adverse tail persists. Any later decision must get new confirmation.

* 09:22. The guarded steps method on 12 development frames per node gave 3.23/1.89/1.09% misses, no severe frames at the three anchors. At 225/1.90 early transfer rows show substantial incomplete weak groups. Investigate a matched conditional search around the last action. Re-decode each current placement with all other reported words removed and keep profile-improving substitutions. Expand a short residual list with SCL512. Measure the net effects on the saved actions including extra time.

* 09:30. Re-open 16 placement bits now that the count fit and lengthy rollback are gone. Match the four powers to each message by doubling every class size. Try a slightly higher weakest group with the same plan. Apply the 051 bounded placement refinement with the measurement term removed. Compare 15- and 16-bit tables at the guard anchors, including setup and retries. Earlier 049 work found the larger dictionary too slow.

* 09:39. In replays of nearly complete outputs, rechecking every surviving placement after the other cancellations and then issuing SCL512 on the residual helps at low loads. On the 12 guard frames at 250 the two steps cut 97 misses to 90 then 63, and 15 false copies to eight. Compare the combined receiver with 15 and 16 bits on the first anchor seeds, retaining the initial actions for ablation. Keep shelf powers identical for each transmitted message. This is a selection comparison, not a final test.

* 09:41. The 15-bit steps blind vs supplied anchor panel gave 6.29 vs 5.09, 4.78 vs 4.43 and 4.34 vs 4.74% misses on 32 fresh frames per node. The post-cancellation check plus SCL512 replay reduced misses on all 24 prior 225-user outputs, by 276 copies in total. Run shelf16.finish on all 96 archived 052 transfer seeds. Include a control replacing the secondary basis queries by SCL512 on the same schedule. No fading and no use of old frames by the decoder.

* 09:47. Revisit the prefix tradeoff when list capacity matters at 250 but collisions, ranking and early stalls matter at 320. Split the weakest third or two thirds of the 15-bit leaves. The first child retains its parent's sites and the second gets independent sites. Use a true 84-bit payload polar code on split leaves, halve each child prior, keep identical power and pilot mapping per report. Check with the full receiver. This is a fixed prefix code, independent of load.

* 09:53. Mixed prefixes helped at 250 without eliminating high-load stalls. Check whether to extend the wider polar search when the opening raw estimate exceeds the output by over 100. On available development actions with this discrepancy, test SCL512 directly and after a profile-score rollback. Measure rescued reports, wrong additions and full incremental cost. Exclude supplied controls.

* 10:02. Freeze shelf.complete before opening confirmation data. Selection uses the 12 guard frames per node, the available early 5310 and range replays (anchor choice and marker runs still in progress), and the scale and cost comparisons. Pick 15 uniformly, with 10,924 / 5,461 / 5,461 / 10,922 leaves. Weakest .695, third .955, strongest 1.44 and solve for the second level. Split prefixes failed the crowded screen. On retained 15-bit failures the wide pass can sometimes help after pruning. Keep the entire finish rule. Allow one last SCL512 restart only if the estimated deficit times 255 exceeds or equals the number of data sites. Start from the score-pruned subset, polish, and accept only if longer and better in complete profile score. Record pre-restart action for ablation. No change to these decisions after opening 5320 or 5330.

* 10:02. Use two independent sets of 32 fresh banks per anchor, 5320001–096 and 5330001–096, blind and matched supplied variance. Report each and the combined 64. Also check 24 frames per point at 225/2.00, 249 and 251 at 2.25, 275 at 2.50, 16 repetitions per anchor on one bank, sparse legacy and fresh 10/20 dB. Secondary benchmarks use the 052 range, fresh or 048 paired grids where time permits. The earlier screens show support for the chosen mechanisms but are excluded from independent confirmation. Keep PBS 051 to 1,152 main searches only.

* 10:03. The eight-site balanced-rounding implementation actually has copies (3,1,1,3). It raises the 0.1% frame-risk amplitude to about ±4.596 at K up to 320 despite reducing the packet peak. Separately optimize the integer assignment of those same eight pilot sites, without moving any data chip or altering any transmitted power. Keep the main confirmation unchanged. Use an exact multinomial pilot check as a lower bound and the existing all-sample bound as an upper bound.

* 10:19. The eight-site calculation gives a unique feasible vector of class slot counts at a ±4.30 limit and 0.1% overflow risk. For the confirmed decoder keep 3/1/1/3, rather than changing its pilot realization. Compare against all available 048 controls on the 48 previously used matched banks at 250. Include the local true-count reconstruction, DEC-38 +24, 048 and 049. Report the 5/2 crossing and the separate membership metric. Resample whole frames with the full energy grid.

* 10:27. After seeing failures involving a shortage of strong messages, test a descriptive warning on confirmation. Form a one-sided 99% upper bound on actual strong count minus its public expected fraction of the total. Flag a negative upper bound. The event concerns the composition of the frame, not its decoding outcome. The receiver does not use this diagnostic. Count how many failed frames are flagged and retain all other cases.

* 10:34. Secondary study, excluded from the locked comparison and all crossing estimates. The variance control and blind search sometimes fail on different frames. If the 99.95% lower count bound exceeds 4/3 of the final length, try one complete additional cold search at the estimated variance plus one plug-in standard deviation. Accept only a longer answer with a higher physical profile score. The length gate alone protects frames missing at most a quarter, up to the one-sided count tail. Evaluate on archived actions for development. For independent follow-up freeze this rule before using new 5340 seeds. Report added runtime and the original output even if it fails.

* 10:34. Use 5340001–256 in the stated order of sweep.plan("follow"). 32 new frames at each of 250/2.25, 275/2.50, 300/3, 320/3.75, and 128 at 320/3.50. The extra path recomputes the theoretical opening standard deviation from the original clipped variance and a rounded, clipped count. No receiving decision uses true labels or simulator parameters. Primary blind-only path available as entry on every frame.

* 10:39. For a timing check on this laptop, interleave new blind, calibrated DEC-38 +24 and calibrated 049 at 2.20 dB on the first 16 common 048 seeds at 250. Compare speed within that block and keep the 48-frame energy study separate. Charge setup even when the caller can cache a public bank. Do not compare local wall time directly with PBS wall time.

* 10:41. Independent regeneration from the original observations confirmed 837 of 840 leading stalled queries were occupied. At the same zero margin over the nominal payload log prior, surviving true / false counts were 0/0, 29/2 and 55/6 at list widths 128, 512 and 1024, 40/6 for order three and 50/6 for the weighted budget. Without this same-placement guard the weighted method would return 83/740. The elementary local test is essential to that method. There is no established end-to-end advantage over a wider list.

* 10:47. On the first 32 confirmation frames at 320, the 15-bit receiver still lost at least half of five frames. Test one additional transmitter on the identical 5320 and 5330 panels, keeping all four class powers, the energy of every message and the complete receiver. Use 16 prefix bits and 84 polar data bits throughout. Prior development evidence is mixed. This costs a second bank locally. No extra cluster arm or selection by current load. A paired comparison made after seeing 15-bit results is exploratory.

* 10:49. The first seven 20 dB cases showed all eight missing copies in unresolved two-user placements. Revisit the earlier Reports 7 and 9 pair-sum rank criterion on this CRC16 code. Use residual energy to select at most eight placements, decode the XOR from magnitudes, then decode one orientation from the equal-sign sites. Require uniqueness up to exchange, an advantage over a single word and a five-nat complete score increase for a pair. Review full high-SNR outputs as development only. Confirm separately on fresh 5350 seeds without placement or count information. The primary receiver stays unchanged.

* 11:03. On the 64 high-SNR development decisions the pair step rescued 158 of 160 missed reports with no added false copies. Applying it unconditionally on the 192 ordinary confirmation cases added 141 false copies. Keep the 5350 test of this original step, and before seeing its results add a second, stricter readout on the same entry actions. Require full rank on positions that exclude the opposite XOR bit and rank up to exchange on those excluding the other common sign. Keep only positions compatible with the proposal. Require a rejection of every singleton and silence. Use two-sided Student radii with total error 0.01 over 255 data coordinates and scale from the remaining data sites. The guarantee concerns an isolated fixed prefix, with a deterministic signal outside. Test the same rule at the nominal anchors. No change to the main comparisons.

* 11:11. The initial fresh high-SNR test exposed an overflow inside the weighted log likelihood of a signed rival. It divides by the mixture weight of the largest unweighted density. Keep the ordinary calculation on finite cases, handle actual division overflow by moving the nonnegative weights inside the logarithm, add a subnormal test, and run all 64 bright decisions again with warnings treated as errors. Separately replay the one-standard-deviation receiver extension on all potentially eligible anchor, middle, old transfer and repeated-bank cases. These were observed earlier and are excluded from the new 256-frame estimate.

* 11:18. Refine the unrun 051 budget to include the second path without a separate array or a second run of the primary. Preserve the original blind action and its actual costs, and compare it directly with the calibrated control. Use five energies per load, 960 initial receiver calls. Each of 480 blind decisions can add at most one conditional search when the count certificate fires. Do not request the exploratory prefix, pair or peak variants. The high-SNR rank test is irrelevant to this near-threshold grid.

* 11:40. Integrate the shortage retry followed by the strict collision check as one fixed optional receiver. Charge the extra step on the 256 follow-up outputs by exact replay. Verify equivalent execution on the high-SNR rows, replay sparse and repeated-bank controls and test assembled full actions. This is a secondary system check. Keep primary dB and variance comparisons and the Job 051 controls separate.

* 11:47. The 275-user secondary sample has two severe cases among the first 19 at 2.50 dB. Keep all of them. For a diagnostic of practical margin, repeat exactly those 32 scheduled 275-user frames at 2.75 dB with the assembled receiver. Record the 2.50 point and separately label the later choice of energy. The two 320 energies were planned up front and have distinct samples.

* 11:53. Checked the submitted-code bundle in a temporary checkout with no local Python path. A full 320-user flagged trial reproduced the archived first output and measured both attempts from one execution. The isolated smoke, resume, merge and synthetic plot checks passed. The 32 reserved 250-user banks have all 5,216 expected cached 048 decisions locally. Strict high-SNR reproduction encountered five extreme rival mixtures in one seed. All pre-pair outputs matched. Direct runs of the combined rule matched the saved idle, stalled, collision and no-collision actions.

* 12:09. At 320/3.50, moving a bit from payload to placement reduced misses to 2.407% from 9.922% in the paired exploratory comparison. The 300 result moved the other way. The second-path test is also reducing 320 stalls. Check the incremental value on the two follow-up points with the most observed severe events. Compare both designs with the same retry, before collision review. Use every follow-up seed at 275/2.50 and the first scheduled 320/3.50 per octet. These use different seeds from the 64 per load but observations on 15 bits have already guided the choice of points. Restrict to 64 additional local receiver calls, no change to PBS.

* 12:11. The 32-frame grid with both unknowns versus variance supplied gave a difference of +0.01043 dB [−0.23, +0.15] including grid spacing. Both last crossings were between 2.17 and 2.25. Use the primary receiver on both sides, with no extra rescue path in the threshold estimate.

* 12:19. The 48 shared frames at 250 give 2.226 dB for four levels, 2.653 for DEC-38 +24 and 2.114 for 049. Keep the seven-level 2.172 point. These are whole-system results on the same 48 seeds as the earlier calibration study. On a different check the 275-user 2.75 dB mean improved, but the same two severe failures persisted. Check the strong and weak class counts in those frames to locate the missed copies.

* 12:24. The new follow-up at 320 and 3.50 dB reduced missed copies from 5.99% to 2.94%, with nine severe frames falling to three. It left the same two severe failures at 275 and 2.50 dB. Comparing 16 with 15 after both could retry gave 2.14 vs 6.19% at 275 but 5.81 vs 2.81% on the matched 32-frame subset at 320. Keep the 15-bit design. After all primary comparisons, add a separate retrospective calculation of the effect of the retry on the 48-frame energy grid. Recompute only possible trigger cases, preserve the primary table and leave Job 051 as independent confirmation. No time comparison on replayed actions. The per-seed audit now checks each planned grid directly, including the two separate 320-user follow-up groups. All 256 records and their pair checks passed.

* 12:31. The separate replay triggered 60 of 384 searches on 48 shared frames. The estimated 250-user saving over the primary receiver was 0.033 dB [−0.10, 0.20], with one changed trial at 2.20 dB. Leave these estimates separate from the supplied-variance comparison. Verified the 051 bundle on an isolated extraction, including repeat worker and merge, and kept the plan to 96 uncapped indices. No scheduler calls.

* 12:33. Re-ran the one changed 2.20 dB decision (4810022) from the original received frame. The full receiver and Job 051 extraction of the initial action reproduced both saved multisets. Misses fell from 136 to six and false copies from 15 to zero. The 256 follow-up seeds are disjoint from the primary, timing, transfer, fixed-bank and high-SNR comparisons. Keep the 15-bit transmitter and separate receiver variants. The 275-user weakness remains open.

</details>
