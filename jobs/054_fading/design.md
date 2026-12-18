# Job 054 · Choosing the design before traffic arrives

**17 December 2026.** [Design calculator](predict.py) · [Configurable receiver](service54.py) · [Matched trials](bench54.py) · [Derivations](#three-necessary-energy-levels) · [Previous baseline and paper comparison](transition.md)

## What I would install

For 100 bits, 3,200 complex uses, eight antennas and the 10% target, keep **one four-level transmitter** across all loads. Use 15 bits for placement, an 18-bit public tag, a 256-symbol polar word, 109 quiet positions and energies approximately **0.771, 0.831, 0.966, 1.330** in proportions close to one third, one sixth, one sixth, one third. These are energies. The chip amplitude is $\sqrt{e/256}$. The message prefix alone chooses its class. Estimate the line of an unknown channel from the received vectors after undoing the public rotations. Rank all placements by pair covariance, keep 1,024, apply the size-dependent leading-eigenvalue threshold, list 32, refit all accepted channels and cancel. Allow 32 passes with one shared weighted check budget, stopping when nothing new is recovered.

The [final plot](../../results/dec54_fading/design/deployed/comparison.png) and table use 24 fresh paired draws at each energy. Each column is a fixed design. Lower transmit $E_b/N_0$ in dB is better. Positive savings favor the recommendation. The optimized design replaces the four levels with the population-optimized fractions and otherwise uses the same receiver.

| Active | Previous 054 four levels | Optimized fractions | Recommendation | Saving vs previous |
|---:|---:|---:|---:|---:|
| 100 | −5.47 | −5.57 | −5.40 | −0.07 |
| 250 | −4.80 | −4.99 | −4.87 | 0.08 |
| 300 | −3.92 | −4.41 | −4.31 | 0.40 |
| 320 | −2.98 | −3.72 | −3.95 | 0.97 |

At 320, the 0.97 dB saving is about 20% transmit energy. The 95% paired resampling range allowing for grid spacing is 0.55–1.50 dB. At −3.85 dB the first pass recovered 29.0 correct reports on average versus 20.7 previously. Frames losing at least half fell from 20/24 to 0/24 and combined error from 67.77% to 4.55%. For separate 5% missed-copy and 2% false targets, the 320-user crossing moved from −2.76 to −3.86 dB. At 100 and 250 the primary differences are small and unresolved. The earlier design used the same 15/18/256 dimensions, half the original shelf spread, energy screening, 4,096 candidates, a 0.698 gate and 20 passes. Mean measured time rose from 4.68 to 6.12 seconds per frame excluding public setup. Different grids and seeds explain small shifts from the earlier transition study. These are internal comparisons.

## Comparison with the published array experiment

[Energy curve](../../results/dec54_fading/design/paper_match/reference.png) · [Matched crossings and uncertainty](../../results/dec54_fading/design/paper_match/energy.csv) · [Earlier implementation audit](transition.md)

This supplement runs the frozen design on the 104 **previously studied** local frames, using exactly the same messages, iid Rayleigh gains, standardized noise draws and bank seeds as the controls. The control outcomes were known during design work. Use the fresh comparison above for a check on generalization. All columns use 100 bits, 3,200 complex uses, eight antennas, unit average energy and 10% combined error. The external column uses approximate plot readings from [Özates, Kazemi and Duman, Fig. 5](https://arxiv.org/pdf/2406.06284#page=5). Gains in dB use unrounded crossings.

| Active | Frames | Published ≈ | Local pilot | Earlier equal | Earlier four | Recommended | Saving vs local pilot |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 16 | −5.3 | −5.39 | −5.71 | −5.50 | −5.39 | 0.01 |
| 150 | 16 | −5.0 | −5.06 | −5.61 | −5.46 | −5.36 | 0.30 |
| 200 | 16 | −4.6 | −4.68 | −5.18 | −5.03 | −5.01 | 0.33 |
| 250 | 24 | −4.0 | −4.07 | −5.01 | −4.91 | −4.82 | 0.74 |
| 300 | 32 | −3.0 | −2.75 | −3.65 | −3.80 | −4.54 | 1.79 |

The pilot reconstruction receives $K$ and $N_0$, allocates 25% of packet energy to pilots and uses QPSK, a 1,024-bit polar code, CRC16 and list 128. The authors [describe a joint pilot and data power search](https://arxiv.org/pdf/2406.06284#page=4). Our reconstruction keeps that fraction fixed. The other three receivers have no pilots, estimate activity and noise and choose an output size from the evidence. The comparison is of whole systems.

The 95% paired ranges including grid width for savings against the reconstruction are 0.40–1.10 dB at 250 and 1.50–2.30 dB at 300. The advantage at 300 is about **1.5 dB** relative to the external marker. That comparison lacks paired draws. Through 250 users the earlier equal-energy receiver leads locally. At 300 the new rule saves 0.74 dB over the earlier four levels here and 0.40 dB in the independent comparison. The latter is a better guide to how much confidence to place in the improvement. There is no 320-user paper marker.

## How the inputs change the recommendation

These are outputs from the calculator and representative **measured** crossings with those settings. It is the service dimensions at the left that set the code. The active counts on the right are test points, hidden on both ends. Per-load comparisons should keep all three dimensions and the target the same. The last two rows have stricter targets. Across rows, the public cap is 320 and the tag budget targets 2% mean false fraction.

| Bits | Complex uses | Antennas | Symbols | Packet energies, rounded | Target | Active | Frames per energy | Required dB |
|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 64 | 3,200 | 8 | 128 | Equal | 10% | 310 | 10 | −4.96 |
| 100 | 3,200 | 8 | 256 | 0.77, 0.83, 0.97, 1.33 | 10% | 320 | 24 | −3.95 |
| 128 | 3,200 | 8 | 512 | 0.62, 0.72, 0.94, 1.55 | 10% | 310 | 10 | −2.74 |
| 100 | 3,200 | 4 | 256 | 0.39, 0.55, 0.91, 1.88 | 10% | 320 | 24 | 4.99 |
| 100 | 3,200 | 16 | 256 | Equal | 10% | 320 | 10 | −8.50 |
| 100 | 3,000 | 8 | 256 | 0.70, 0.78, 0.96, 1.44 | 10% | 310 | 16 | −3.76 |
| 100 | 30,000 | 8 | 256 | Equal | 10% | 310 | 12 | −6.08 |
| 100 | 30,000 | 1 | 512 | Equal | 10% | 250 | 24 | 9.72 |
| 160 | 4,800 | 16 | 512 | Equal | 10% | 310 | 10 | −9.04 |
| 96 | 4,096 | 10 | 256 | Equal | 5% | 310 | 10 | −6.02 |
| 100 | 3,200 | 50 | 256 | Equal | 5% | 200 | 8 | −12.39 |

The rows use the covariance variant in `array` except for the finer `release` and `fine_four` panels, `unseen_length` at 30,000 uses, `fine` for one antenna and `large` for 50. Use the exact values from the calculator for encoding. Even the single-antenna row uses complex Rayleigh fading. The earlier real AWGN results use a different model.

## What transferred

**Changing the service.** After freezing the recommended policy, we tested two new combinations and a longer frame on 12 fresh paired draws per energy. The control extends the previous 054 settings to the new message suffix. Each design uses one setting at both ends for all loads. The energy trade-off persists.

| Bits / complex uses / antennas | Active | Previous equal | Previous four | Recommendation | Saving vs previous four |
|---|---:|---:|---:|---:|---:|
| 112 / 3,456 / 8 | 90 | −5.63 | −5.47 | −5.28 | −0.19 |
| 112 / 3,456 / 8 | 215 | −5.28 | −5.08 | −4.93 | −0.16 |
| 112 / 3,456 / 8 | 315 | −1.88 | −2.55 | −3.62 | 1.07 |
| 128 / 3,200 / 12 | 90 | −7.61 | −7.45 | −7.25 | −0.19 |
| 128 / 3,200 / 12 | 315 | −4.33 | −5.10 | −5.73 | 0.63 |
| 100 / 30,000 / 8 | 310 | −5.92 | −5.76 | −6.08 | 0.32 |

**Which decisions mattered?** Each comparison uses local paired frames. Some comparisons change more than one component. Do not add gains across rows. The first selection study used 20 passes, the original energy shortlist below 24 antennas, and covariance ranking above that switch. The [initial curves](../../results/dec54_fading/design/assessment/power.png) and [model plot](../../results/dec54_fading/design/assessment/mechanism.png) refer to that stage. The later receiver study then kept the selected transmitter fixed.

| Design question | Evidence | What the result supports |
|---|---|---|
| How much information should choose positions? | At 320 users, 14 / 15 / 16 bits give copy floors of 0.97 / 0.49 / 0.24%. Estimated energy-shortlist hit at the median challenge falls from 94% through 87% to 78% at the 100-bit anchor. | Choose 15 for a 0.5-point loss allowance. The shortlist cost limits the case for more bits. |
| What buys longer checks? | At 2% mean false tolerance, 16, 17, 18 and 19 bits cover 640, 1,280, 2,560 and 5,120 weighted checks at width 32 and 20 passes. At the anchor 250-user development point, widths 16 / 32 / 64 gave 14.81 / 11.42 / 9.81% error in six frames. | Invert the certificate, then account for how many unverified paths the list must carry. Width 32 is still a convention. |
| Which packet length? | At 310 users, the first rule saved 0.71 dB with 128 symbols for 64 bits, 3,200 uses, eight antennas, and 0.51 dB with 512 symbols for 160 bits, 4,800 uses, 16 antennas relative to equal power at 256 symbols. At 100 bits, 30,000 uses, eight antennas and 310 users, the initial 256-symbol design beat 512 by 0.44 dB. | Match length and discovery threshold together. At 128 bits, eight antennas, 310 users and −2 dB, crossing the earlier/wider powers with 256/512 symbols gave 96.1/92.1% and 43.4/13.6% error. Both knobs mattered. |
| Is there one best split? | At 3,000 uses on 18 additional draws, the worst gap to the best of four tested designs at each of 80, 240, 310 users was 1.74 dB for equal, 1.21 for earlier four, 0.84 for selected four and 0.41 for the optimized table. At 3,200 uses the last two gaps were 0.37 and 0.36 dB. | The linear program is a useful alternative. The comparison uses 32 passes for the new designs, 20 for the old. With four antennas the optimized fractions missed 10% even at 13 dB and 320 users. |
| How should antennas enter discovery? | With transmitter, gate and 32 passes fixed, covariance ranking lowered all 16 interpolated crossings in 11 services. Median saving 0.40 dB, range 0.11 to 3.59. Only one of the 16 clears the conservative paired uncertainty interval including grid width. At 50 antennas, including a revised threshold, the earlier 5% crossing moved from −10.96 to −12.39 dB. | Prefer covariance where the moment estimate favors it. The switch includes reducing 4,096 entries to 1,024 for 8–16 antennas. At 16 antennas and 310 users, −8 dB, error was 8.71% with 4,096 energy entries, 3.67% with 4,096 covariance entries and 3.63% with 1,024 covariance entries. |
| Which heavy-load failures can be prevented? | At four antennas, 320 users, 13 dB and the same weighted allowance, 32 instead of 20 passes cut mean error from 10.90% to 1.00% on 16 frames. A fresh, finer 24-frame comparison then held the 32 passes and 1,024 entries fixed. Energy ranking required 8.83 dB and covariance 4.99 dB. | The exact size is unstable. At 5 dB the latter still lost half or more of the reports on 3/24 frames. Absolute required energy remains high. |
| Can the remaining channel directions refine soft bits? | With covariance at 16 antennas, the extra update saved 0.02 / 0.04 dB on fresh tests at 100 / 320 users. With energy ranking it cost 0.12 / 0.13 dB at four antennas. | Keep the simpler line projection. |
| How many quiet positions? | At 250 users, −4 dB with the selected split, the raw count RMS error predicted/measured on 1,024 new fixed-bank frames was 7.68/7.79 for 109 quiet sites and 7.30/7.32 for a count-only oracle using 780. Equal energy at 109 gave 6.52/6.60. | Preserve data positions. Packet energy variation contributes directly to count variance even with many antennas. |
| How portable is the channel model? | On one fixed installation with 320 users, the receiver gave 1.58% at −2.8 dB under independent Rayleigh, then at −2.5 dB it gave 53.15% under equal channel norms, 8.17% under shadowing and 87.16% under 0.7 neighbor correlation. | Restrict the recommendation to independent Rayleigh. Stress tests and remedies below. |
| What does it cost? | Peak packet energy across the initial choices was at most 1.88 and peak chip energy at most twice the 256-symbol unit reference. Mean receiver time with covariance relative to energy ranking ranged from 0.80 to 2.42 within the array study. | Reasonable at tested sizes. Measured on a shared laptop. No claim of optimal compute. |

**What is frozen.** Start with the [first choice](#locked-selection-rule) of transmitter, then apply the [receiver comparison](#receiver-follow-ups). For designs initially using energy ranking and $M\ge4$, predict the chance of surviving each shortlist at the median isolated challenge. Use a Gamma null quantile for total energy and a Gaussian null quantile for the pair statistic, with upper-tail area equal to shortlist size divided by $2^J$. Estimate true hits with the mean and variance below and a Gaussian tail. The anchor gives 87.3% for 4,096 energy candidates and 96.9% for 1,024 covariance candidates. Choose covariance if higher. For those initially energy-ranked arrays allow 32 passes when the same tag and budget permit it. Keep the original 20 passes for $M<4$ and the initially covariance-ranked $M\ge24$ plans. These switch points are empirical. The model does not predict the exact shortlist distribution after whitening.

The proposed power table gives priority to preventing stalls at the top of the envelope. The optimized fractions have lower measured costs at 100, 250 and 300 users, but cost 0.23 dB at 320. Given the small differences I would keep the predeclared design. In the first allocation calculation at 3,200 uses the worst retained fraction of reference noise is between 0.9164 and 0.9287, at 3,000 between 0.8836 and 0.8965. The [load condition](#designing-the-power-table-by-linear-optimization) gives 200.6 and 188.1 users respectively. These numbers describe the population approximation with the original screen. They do not certify the measured receiver.

**Revisiting the design after changing discovery.** Holding the new screen and pass cap fixed, reducing spread from 1 to 0.75 at 3,000 uses saved 0.32 / 0.31 dB at 80 / 240 users but cost 0.23 dB at 310. At four antennas and 3,200 uses, 512 symbols beat 256 by 0.70 dB at 320 but cost 0.12 / 0.14 dB at 100 / 250. At 310 users the longer length saved 0.22 dB at 128 bits, 6,000 uses and 12 antennas. The saving was 0.11 dB at 100 bits, 6,400 uses and four antennas. No retuning on these 12-frame panels.

**Cold starts.** In fresh draws at −4 dB for three fixed installations (128 frames each), 0/384 silent frames gave an output. At one active device the receiver missed 11 messages and added five false ones. Mean false fraction was 0.65% overall and 0 to 1.17% by installation. At ten active devices the mean missed-copy and false fractions were 2.03% and 0.29%. These are measurements. The tag guarantee controls a mean over installations. At eight antennas, the measured noise enters the count readout. The search itself uses residual whitening and relative evidence, independent of the estimated count and quiet-region noise scale. The single-antenna branch also uses measured noise in the soft weights.

**Sensitivity.** The first predictor was within 0.8 dB on 25 of 27 crossing estimates, median absolute error 0.36 dB. The largest error was 7.15 dB at four antennas and 320 reports where predicted thermal tolerance was just 3% of initial mean interference. A constant extra residual $b$ at the limiting step reduces the tolerable noise $N_0$ by $b$ if the order stays fixed. Required energy rises by $-10\log_{10}(1-b/N_0)$ dB for $0<b<N_0$. Treat a small reserve as a warning, and measure a complete threshold.

**Outside the channel model.** At 320 users and −2.5 dB increasing spread from 0.75 to 1 reduced error from 53.15% to 0.70% when channel directions were random but norms fixed. Under independent lognormal amplitude variation on top of Rayleigh (coefficient of variation 0.25, unit average squared gain), error rose from 8.17% to 9.89%. With antenna correlation $0.7^{\lvert i-j\rvert}$ it fell from 87.16% to 76.85%. These 16 paired frames per law motivate estimating spatial structure before selecting candidate directions. A wider power spread alone is insufficient.

## Reproduce or use the rule

From the repository root, use one BLAS thread per worker. The command-line tools build the existing native polar search in a temporary directory. The first calculation of an isolated-mask table can take a little time. All saved measurements live under `results/dec54_fading/design/` and are ignored by git.

```bash
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
uv run --no-sync python jobs/054_fading/predict.py 100 3200 8
uv run --no-sync python jobs/054_fading/predict.py 100 3200 8 --target .10 --false .02 --initial --table
uv run --no-sync python jobs/054_fading/predict.py 100 3200 8 --optimize-power
uv run --no-sync python jobs/054_fading/limits54.py --tradeoffs --count
uv run --no-sync python jobs/054_fading/allocation54.py --step .005 anchor dense four long
uv run --no-sync python -m unittest discover -s jobs/054_fading -p 'test_*.py'
```

In a process with `jobs/054_fading` on the import path, use `compare.build_worker()` once before the first native call, then `plan = predict.design(predict.Service(100,3200,8))` and `bank = service54.geometry(plan,seed)`. Devices send `service54.waveform(plan,bank,labels)`. Decoding is `counts, meta = service54.run(service54.Frame(plan,bank,y))` for an $n$ by $2M$ real matrix with interleaved I,Q. The seed here is for the public installation only. Keep the plan and bank fixed across frames in service. Numerical input checks extend beyond the tested combinations. Predictions for new dimensions need a receiver sweep, especially when the predicted noise reserve is small or a load has no predicted crossing.

For a complete local comparison, `release` is the main panel. Existing complete draws are checked and reused. The following commands also show how to reproduce the much larger full study from scratch. These are local runs, independent of the earlier PBS array.

```bash
uv run --no-sync python jobs/054_fading/bench54.py release --workers 3
uv run --no-sync python jobs/054_fading/assess54.py release --out results/dec54_fading/design/release_only
uv run --no-sync python jobs/054_fading/bench54.py --all --workers 3
uv run --no-sync python jobs/054_fading/assess54.py --all --check
```

The full study consists of **77 panels, 1,272 distinct frame seeds and 23,102 complete decoder decisions**. Different energies and arms reuse seeds. The 23,102 decisions are dependent. The audit checks every expected combination, public design identifier and score, validates cancellation accounting and repeats the offline design and four allocation calculations. See `deployed/energy.csv` for brackets and paired differences (control minus rule), `deployed/nodes.csv` for every operating point and `assessment/predictions.csv` for initial model predictions. A missing crossing stays open. The separate 1,024-frame count checks use simulated IQ without decoding.

### Optional matched paper comparison

The separate `paper_match` supplement reuses the earlier local confirmation under its original source digest and 104 simulation seeds. It adds 624 frozen-design decisions across the five loads to 1,696 checked historical actions. The supplement is outside `--all` so the main study works without the earlier data. If the local confirmation is absent it can be regenerated with the more expensive `uv run --no-sync python jobs/054_fading/pbs.py local`. This is a local CPU run. The original `curves.sh` still targets the three earlier receivers on separate cluster seeds.

```bash
uv run --no-sync python jobs/054_fading/bench54.py paper_match --workers 3
uv run --no-sync python jobs/054_fading/assess54.py paper_match --check
```

## Experiment contract

Given $B$ uniform message bits, $n$ **complex** uses including $q$ quiet uses, $M$ receive antennas and a reliability target, choose **one** public transmitter and receiver before deployment. The same design serves silence through 320 active users. No transmitter knows this frame's load, fading, noise or SNR. Each channel is constant over a packet with independent unit-variance circular Gaussian coefficients. The receiver sees only the public bank, settings and real IQ samples. Activity and noise estimates start afresh. The estimated count never dictates output length.

Each message has mean packet energy one over the source, so $N_0=1/(B\,E_b/N_0)$ with the ratio in linear units and real noise variance $N_0/2$. No renormalization of a realized frame or channel. Report maximum packet energy and maximum chip energy relative to a unit packet of length 256. Keep search practical. A small speed saving cannot offset a reliability loss.

**Primary endpoint.** Required transmit $E_b/N_0$ at mean missed membership fraction plus mean false fraction among returns of 10% (5% for the large-array comparison). An empty list has zero false fraction. Interpolate only inside a measured bracket. Also audit copy misses, false returns, frames losing half the reports, exhaustion, noise and count errors, runtime and the separate 5% missed-copy and 2% false targets. Report silence separately. This measures serviceable load at a specified error rate, without assuming a hard capacity theorem.

**Design versus evaluation.** The design model uses public dimensions, independent single-mask simulations and simulated strength order statistics. Use the same design loads 10, 100, 200, 250, 300, 320 throughout. Inspect packet length, placement, tag, list and power sensitivity on development frames. Freeze the selection rule before measuring fresh services and seeds. Compare to the earlier 054 four-level and equal transmitters with their original receiver settings, extending the suffix mechanically to other message lengths. Pair messages, noise and channel realizations within service. Vary installations across frames unless marked fixed. Keep off-model channels separate. Measure large failures explicitly even when mean error looks good.

## What the dimensions imply

- With $P=2^J$ placements and at most one report per placement, expected missed copies are at least $1-P[1-(1-1/P)^K]/K$ as a fraction of transmissions. This follows by counting occupied placements. Budgeting 0.5 percentage points at 320 gives $J=15$. This is a design choice. Membership and copy loss can differ when a whole message repeats.
- With suffix length at least 32, the [random public tag argument](theory.md#paying-for-an-adaptive-search) gives an ensemble bound $\delta_J+W/(2^{r-1}-LT)$ on mean false fraction. $L$ is list size, $T$ the pass cap, $W$ the weighted query allowance and $\delta_J$ the bad triple/quadruple bound. Each tried path costs $1/(1+\text{already accepted})$. One bit absorbs unknown sign. Invert to get $r=1+\lceil\log_2(LT+W/(f-\delta_J))\rceil$ for tolerance $f$. This does not certify a particular installation, a conventional CRC, or probability of any false output. A separate silence veto uses the $10^{-3}2^{-B}$ Beta tail.
- For a mask of length $C$ with $d=2M$ real dimensions, normalize residual covariance and threshold its excess leading eigenvalue at $(1+\sqrt{d/C})^2-1+2.5(\sqrt C+\sqrt d)(1/\sqrt C+1/\sqrt d)^{1/3}/C$. The scale follows [Johnstone's white covariance calculation](https://web.mit.edu/18.996/www/johnstone00distribution.pdf#page=1), taking $C$ in place of $C-1$. The multiplier is heuristic. Whitening on the same frame, residual structure, finite dimensions and mask selection all matter.

## A cheap cancellation calculation

Calibrate an isolated mask through **the same** principal axis and polar list search. Measure inclusion of the true suffix before checking the tag, including the eigenvalue and likelihood cutoffs. By row-sign symmetry and linearity use the all-zero codeword, ignoring the final sign. Sample its fitted transition as a random required effective squared strength $\theta_i$. A normal approximation to the energy shortlist adds a screening hurdle. This is an offline calculation for each suffix, check length, code length, list size and antenna count.

For packet energy $e_i$, let $a_i=e_i\|h_i\|^2/M$ and $D=n-q$. Model remaining interferers as white. A packet can be removed when

$$N_0+\sum_{j\ne i,\ j\ \mathrm{remaining}}a_j/D\le 2M a_i/(C\theta_i).$$

Add $a_i/D$ to both sides. Sort ascending by the resulting right side $t_i$. The left side is now common, so if any packet can go, the largest $t$ can go. Removing it only helps every remaining packet. Thus in this model, to get down to fewer than $i$ reports left, tolerable noise is exactly

$$z_i=\min_{\ell\ge i}\left(t_\ell-\frac{1}{D}\sum_{j\le\ell}a_j\right).$$

The predicted mean missed fraction at a given noise is the fraction of these $z_i$ below it. Invert once by taking a low quantile across frames and ranks, allowing for placement loss. A bottleneck at large rank predicts a stalled start. A low-rank bottleneck predicts weak individual reports. This ordering is exact for the fixed-threshold surrogate with unrestricted passes. The actual decoder sees neither these strengths nor their order. The surrogate omits correlated challenges, structured interference, finite retries, false accepts and imperfect refits. Use it for choosing candidates, with every dB claim checked on complete frames.

## Locked selection rule

1. Keep the public 320-user envelope, 0.5 percentage point collision budget, list 32, 20 passes and 2,560 units of search. This gives 15 placement bits and 18 tag bits at 2% mean false tolerance. Set the polar evidence margin to $55(B-J)/85$ nats. Retain $q=\operatorname{round}(1024n/30000)$, with noise relative standard deviation $1/\sqrt{Mq}$. These budgets are conventions. They let the tag length respond to a stricter false target. They do not prove that the search effort or reservation is optimal.
2. Screen by total mask energy with the earlier shortlist, or by the existing pair-covariance score with 1,024 masks for large arrays ($M\ge24$). The switch separates the 16 and 50 antenna benchmarks. Its precise location has no empirical justification. For covariance ranking the model omits shortlist losses.
3. Compare feasible $C=128,256,512$ and powers $1+s(e_{\rm shelf}-1)$ for $s=0,0.25,\ldots,2$. The original shelf uses fractions $(10924,5461,5461,10922)/32768$ with energies about $(0.695,0.775,0.955,1.44)$. Preserve exact mean one. Skip peak chip ratios over three.
4. For each load subtract the lowest predicted required dB in this menu. Minimize the maximum of those gaps plus a quarter of the mean. Within 0.05 dB of the best loss pick the smaller spread then the length closest to 256. A load that no candidate covers remains explicitly unresolved. The predictor never uses measured frame thresholds. The published comparison, power controls and the existing large-array experiment informed the menu.

The first test fixes the entire rule above and the design rows in [bench54.py](bench54.py) before starting the 561-series frames. The anchor, short, four, sixteen, single, long and large services revisit studied dimensions on fresh draws. The dense, six, twelve, extended, room and strict services test new combinations. Always score both prior transmitters at the same message length and total frame, except at 50 antennas where the stronger prior equal-power receiver is the full-sweep control. Curves use the last failed energy and its next neighbor, with paired resampling of whole frames. A non-crossing is an open bound.

## Three necessary energy levels

Here $\rho=B E_b/N_0$, $D=n-q$, $e$ denotes nominal packet energy of mean one and $R=320$ is the hard list cap. If combined error is at most $\epsilon$, mean membership loss must be at most $\epsilon$. Take the **largest** applicable lower bound. These inequalities constrain different parts of the problem. None guarantees achievability. [Code](limits54.py) · [Shannon's cone construction](https://onlinelibrary.wiley.com/doi/abs/10.1002/j.1538-7305.1959.tb03905.x) · [MIMO URA converse background](https://arxiv.org/pdf/2404.09198#page=4).

For the recommended **32-pass** 100-bit design with eight antennas, the bound from the polar list is strongest of the three. Values in dB use the exact class weights. The last column is the distance from that bound, an upper limit on potential savings within this search model. The actual available improvement could be much smaller.

| Active | Frame entropy | Single-user detection | Polar list | Measured | Distance |
|---:|---:|---:|---:|---:|---:|
| 100 | −9.52 | −7.12 | −7.08 | −5.40 | 1.68 |
| 250 | −8.30 | −7.12 | −7.06 | −4.87 | 2.18 |
| 300 | −7.87 | −7.12 | −7.05 | −4.31 | 2.73 |
| 320 | −7.69 | −7.12 | −7.04 | −3.95 | 3.09 |

The frame and search comparisons average over ideal random installations. The empirical column estimates that average from 24 draws, with differences calculated before rounding. At this tag length and pass limit, the bound on the mean false fraction is 1.9700%, regardless of how accurately the noise is estimated.

### How many possible answers must a polar list cover?

Give a genie the other users' signals, the tested placement, the channel up to global sign and all public randomness except the tested placement's tag table. Condition on a singleton placement. Follow the actual receiver but **force every tag comparison at this placement to fail**. Raw lists there ignore unqueried tag values. Other placements can proceed normally. This counterfactual contains every raw path through the first match at the tested placement. No path after a successful match is needed, since a placement can only return once. Thus correct recovery requires inclusion of the true suffix **and** its first $r-1$ tag bits among at most $LT$ raw paths on this trajectory. Failed comparisons change no decisions except through their failure and cost. This argument would fail with tag-aware list generation.

Averaging over the independent public table makes the lifted index uniform on $2^{B-J+r-1}$ values. The omitted sign bit multiplies all chips by the same sign. Even when it is unknown the lifted input is identifiable from a noiseless polar word up to sign. The effective log list burden is

$$ b_* = B-J+r-1-\log_2(LT). $$

In particular, enforcing the earlier false-fraction certificate implies $b_*\ge B-J+\log_2(1+W/[(f-\delta_J)LT])$. At 100 bits the first 20-pass search must distinguish the equivalent of **92.68 bits** even on a known placement. With 32 passes this falls to **92 bits**. The ordinary one-answer argument with the table known gives $b_*=B-J=85$ instead. The improvement in the bound comes from the order in which this receiver uses the tag.

Project onto the known channel line and undo public quarter-turns. In standard real noise the informative $C$ coordinates have squared signal radius $2e\rho\|h\|^2$. Conditional on received radius, likelihood increases with absolute cosine to the word (the two signs give a cosh). Relative to uniform direction, choose the highest likelihood directions for every index. Their average area is bounded by the list fraction. The same likelihood threshold for each index gives two opposite caps of total area $2^{-b_*}$. This remains an upper bound even allowing overlapping caps to violate the pointwise list cap. The squared cosine cutoff $a$ has upper tail $2^{-b_*}$ under $\mathrm{Beta}(1/2,(C-1)/2)$.

In signal, the axial square is a noncentral chi-square with one degree of freedom. Its Poisson mixing mean is $e\rho\|h\|^2$. Integrating the Gamma$(M,1)$ channel power yields $N\sim\mathrm{NegBin}(M,1/(1+e\rho))$ counting failures before $M$ successes. The perpendicular energy is independent central chi-square with $C-1$ degrees. Hence the singleton miss probability is at least $p(e)=\mathbb E_N I_a(N+1/2,(C-1)/2)$ with $I$ the regularized incomplete beta function. Combining disjoint occupancy losses,

$$P_{\rm miss}\ge 1-\frac{P[1-(1-1/P)^K]}K+(1-1/P)^{K-1}\mathbb E_e p(e)-\frac{K-1}{2\,2^B}.$$

The final correction allows repeated whole messages under membership scoring. The lifted version is an ensemble statement for the specified random tags. The plain version also works for fixed codebooks with one answer per placement. The numerical sum discards only a nonnegative upper tail below $10^{-12}$.

**Pricing an additional check bit.** Fix 15 placement bits, 32 paths, 32 passes, 320 users and 2% mean false tolerance. Round down the allowance from the certificate. Every extra bit almost doubles how much weighted work can be certified. At the same time, the ideal polar list bound rises by about 0.06 dB per bit for this service. The relevant comparison is between bounds. The cost in a complete receiver can be larger or offset by better rejection.

| Tag bits | Largest certified integer allowance | Effective bits $b_*$ | Polar list bound, dB |
|---:|---:|---:|---:|
| 16 | 634 | 90 | −7.165 |
| 17 | 1,289 | 91 | −7.105 |
| 18 | 2,599 | 92 | −7.045 |
| 19 | 5,218 | 93 | −6.985 |
| 20 | 10,457 | 94 | −6.926 |

Our 2,560 units fit at 18 bits. Tightening the false tolerance to 1% at the same work would require 19, and 0.5% would require 20. At 13 placement bits, the larger chance of tag dependencies already requires 19 bits for 2%. Raising placement from 15 to 16 only lowers the stronger of the detection and list bounds by 0.075 dB here. That calculation gives away the placement in the list argument and ignores the doubled search space.

### What can power variation buy in isolation?

Compare adding one uniform report to pure noise after revealing the other users' signals. Under absence, an independent word is in the returned list with probability at most $\alpha=R/2^B$. Under presence its matched energy in noise units has distribution $(1+x)\,\Gamma(M,1)$ with $x=\rho e$. Under absence it is $\Gamma(M,1)$. The optimum binary test uses a **common log likelihood threshold** $\ell$ across the classes. Write $Q_M$ for the unit-scale Gamma upper tail and $a(x)=[\ell+M\log(1+x)]/x$. Choose $\ell$ so that $\mathbb E Q_M((1+x)a(x))=\alpha$, clipping negative thresholds at zero. Then $P_{\rm miss}\ge1-\mathbb E Q_M(a(x))$. This accounts for the possibility of allocating different false budgets to different powers.

There is a useful check on **all** mean-one power distributions. At the equal-power bound put $z=Q_M^{-1}(\alpha)$, $a=Q_M^{-1}(1-\epsilon)$, $r_0=z/a-1$ and $\ell=z-a-M\log(1+r_0)$. For this fixed $\ell>0$, let $G(x)=Q_M(a(x))-\exp(\ell)Q_M((1+x)a(x))$. It is optimal detection minus the price of false acceptance. Differentiating gives

$$G'(x)=\frac{a(x)^M e^{-a(x)}}{(1+x)\Gamma(M)}.$$

When $a(x)\le M$, $G$ is concave. For $a(x)>M$, its curvature has the sign of $(a(x)-M)[1+(1-M/a(x))/x]-1$, decreasing through zero. Thus if $a\le M$ and $G(r_0)\ge r_0G'(r_0)$, the tangent at $r_0$ dominates $G$ on the entire positive axis, including the limit at zero. Averaging this tangent and adding $\exp(\ell)\alpha$ proves no mean-one allocation can beat the equal-power **detection converse** at that target. The test passes for every service in the study. A split can still help a practical interference canceller start.

### How much can fit in the frame?

For an ideal random installation with independent uniform placements across prefixes, independent signs, and unit mean packet energy, write $X$ for the $D\times K$ matrix of transmitted packets. For ordered iid messages, conditioning on the returned list and each membership flag leaves at most $R$ possibilities on success and $2^B$ on failure. Entropy subadditivity therefore requires at least $K[(1-\epsilon)\log(2^B/R)-h_2(\epsilon)]$ nats, where $h_2$ uses natural logs.

The received entropy is bounded by a Gaussian with the same average energy. Conditional on all messages and the bank, integrating the channels contributes the additional entropy $M\mathbb E\log\det(I+\rho XX^H)$. Add columns in turn. For column $j+1$, the determinant lemma gives at least $\log(1+\rho e V)$ extra, where $V$ is the fraction of its energy orthogonal to earlier columns. Concavity lower bounds this by $V\log(1+\rho e)$. With probability $(1-1/P)^j$ its placement is new. Conditional on that event and its prefix, its normalized second moment is $I/D$ by the independent signs and sites. The earlier span has dimension at most $j$. This gives the necessary inequality

$$K[(1-\epsilon)\log(2^B/R)-h_2(\epsilon)]\le M\left[D\log(1+K\rho/D)-\mathbb E\log(1+\rho e)\sum_{j=0}^{K-1}(1-1/P)^j(1-j/D)\right].$$

This bank-averaged condition charges for learning unknown gains. It is often weaker than the single-user tests here.

## Designing the power table by linear optimization

[Implementation](allocation54.py). This is a second design method. It fixes the first rule's packet length and receiver, then solves for how many placements get each energy. The model assumes independent Rayleigh gains and independent effective decoding thresholds. The result below is **conditional on that model**.

Let $U=2M/(C\Theta)$ include the isolated list challenge and an approximate shortlist hurdle. Use $s_0=1/\mathbb E(1/U)$ to set units. For class energy $e$, let $G\sim\Gamma(M,1/M)$ denote normalized channel power and $X=eGU/s_0$ denote normalized noise tolerance. In the population calculation replace the *other* $K-1$ packets by their mean contribution. For $z=Mxs_0/(eU)$ and $P_m$ the unit-scale Gamma lower tail,

$$ F_e(x)=\Pr(X\le x)=\mathbb E_U P_M(z),\qquad H_e(x)=\mathbb E[eG\,1_{X\le x}]=e\,\mathbb E_U P_{M+1}(z). $$

Multiplication by $G$ raises the shape of its density by one. For fractions $w_e$, average both curves linearly. Put $\lambda=(K-1)/(Ds_0)$. The maximum normalized noise tolerating missed fraction $\epsilon'$ in this deterministic population model is

$$ A_\lambda(w)=\inf_{x\ge F_w^{-1}(\epsilon')} [x-\lambda H_w(x)]. $$

Use $\epsilon'=\epsilon-\text{collision floor at 320}$ so every load uses the same reliability allowance. This envelope follows by starting at the largest tolerances and checking that every intervening group can be removed. It omits random finite-frame stalls.

**Where does the problem change?** Differentiating $H_e$ gives $\mathbb E[(s_0/U) z^M e^{-z}/\Gamma(M)]$. The maximum of the factor depending on $z$ occurs at $M$. Consequently

$$ K\le 1+\frac{D s_0\Gamma(M)e^M}{M^M} $$

is sufficient for the weakest retained users to set the requirement, for **any** transmit energy distribution independent of fading. Beyond this, a bottleneck earlier in cancellation becomes possible. A crossing of this bound alone does not predict a failure. More antennas both increase the useful signal and concentrate the strength distribution. Both effects enter this expression.

**Choosing the fractions.** For each load let $b_k$ be a fixed positive reference tolerance, here the best upper mesh value from the original shelf family. Maximize $v=\min_k A_{\lambda_k}(w)/b_k$. At a proposed split point $t$ the constraints are

$$ \sum w_e=1,\quad \sum w_e e=1,\quad w_e\ge0,\quad F_w(t)\le\epsilon',\qquad
\lambda_k H_w(x)+v b_k\le x\quad(x\ge t,\ \text{all }k). $$

At the exact quantile these are necessary and sufficient. Each constraint is linear for fixed $t,x$. Enumerate the quantile interval on a mesh. If the quantile lies between $x_j$ and $x_{j+1}$, enforcing $F_w(x_j)\le\epsilon'$ and the margin constraints only at mesh points from $x_{j+1}$ onwards gives an upper relaxation. Solve by adding violated constraints. For each returned distribution evaluate the actual quantile bracket. Subtracting one mesh step from the smallest margin on the right endpoints gives a valid lower value by monotonicity of $H$. Markov's inequality bounds the quantile by $\mathbb E[X]/(1-\epsilon')$, independent of $w$. Since $H\le1$, extending the mesh by the largest $\lambda$ covers every possible minimum.

We use 0.1 energy steps from 0.4 to 2, subject to the peak check, and a 0.005 tolerance mesh. Numerical LP values refer to continuous fractions on this finite energy alphabet and the discretized threshold law, up to solver precision. Round cumulative fractions to 32,768 placements and restore exact unit mean before transmission. The rounded design and finite-frame decoder need their own checks.

## Receiver follow-ups

**Bounded parallel passes.** For the sorted tolerances above, let $q_0=K$ and $q_{r+1}=\#\{i:t_i<N_0+\sum_{j\le q_r}a_j/D\}$. This is an exact finite-pass recursion in the fixed-threshold model. Invert mean $q_T/K$ by bisection. It catches unfinished cancellation, though the real fitted directions and retries change between passes. In the real receiver $T\le\lfloor(2^{r-1}-W/(f-\delta_J))/L\rfloor=93$ preserves the bound at $r=18$. We tested 32 with the **same** 2,560 total allowance. Before the cap the trace is identical. Another pass requires at least one new report in the last round. The augmented output contains all earlier answers, including under the all-or-none silence veto. Copy losses cannot increase, while false returns can.

**Why use more than mask energy?** For a whitened row $y$ set $A=yy^\top-I_d$. Use the earlier [covariance screen](theory.md#read-the-direction-before-the-bits) with statistic

$$S=\frac{\sum_{i\ne j}\langle A_i,A_j\rangle}{C(C-1)}+\frac{\alpha}C\sum_i\operatorname{tr}A_i,\qquad\alpha=1/4.$$

For independent $y_i=\pm h+g_i$ with standard normal $g_i$, $\theta=\|h\|^2$, the trace alone has mean $\theta$ and variance $2(d+2\theta)/C$. The score has mean $\theta^2+\alpha\theta$. Under the null its variance is $4d(d+1)/[C(C-1)]+2\alpha^2d/C$. To see the difference, write $A_i=hh^\top+\Delta_i$. The centered linear term involves $B=2hh^\top+\alpha I$ and has variance $(2\operatorname{tr}B^2+4h^\top B^2h)/C$. The remaining pair term is uncorrelated with it. Only identical or reversed pairs survive averaging, contributing $2\operatorname{tr}(\Sigma^2)/[C(C-1)]$ where $\Sigma$ is the covariance operator of $\Delta$. Its eigenvalues are $2+4\theta$ along $hh^\top$, $2+2\theta$ in the $d-1$ mixed directions and 2 in the other $d(d-1)/2$ symmetric directions. This calculation describes independent rows before empirical whitening and selection. It does not determine an exact antenna cutoff.

**How to use the other antenna directions.** Let $Z$ have the de-rotated whitened rows on one candidate, $y=Zv$ its top projection, $1+s=\|y\|^2/C$ and $c=2M/C$. For a rectangular additive rank-one signal in white noise, the [asymptotic spike and alignment formulas, equations 9–11](https://arxiv.org/pdf/1103.2221#page=10) suggest

$$ a=\tfrac12(s-c+\sqrt{(s-c)^2-4c}),\qquad \eta^2=\frac{a^2-c}{a(a+1)}.$$

Here $\eta$ estimates the cosine between the left singular vector and the sign sequence. Approximate $y_i$ as a binary mean of magnitude $\sqrt{1+s}\,\eta$ plus Gaussian noise of variance $(1+s)(1-\eta^2)$. This gives the half log likelihood $l_i=a\sqrt{a^2-c}\,y_i/(a+c)^{3/2}$ in place of $\sqrt s\,y_i$. The approximation can change list order and the strength of the evidence check.

For a second update let $u_i$ be row $i$ projected perpendicular to $v$. Remove the part of the soft sign mean explained linearly by $y$, giving $b=\tanh(l)-y(y^\top\tanh(l))/\|y\|^2$. Put $\tau=[a-(a^2-c)/(a+c)]/(d-1)$, estimated remaining channel energy per dimension from the other singular-vector alignment. Ridge regression on those residual votes gives

$$l_i' = l_i + u_i^\top \frac{\sum_{j\ne i} b_j u_j}{1/\tau+\sum_{j\ne i} b_j^2}.$$

The implementation subtracts the diagonal contribution exactly. It still fits the initial axis on the same rows. This is a heuristic soft update, with no second polar search and no use of unqueried tags.

## How much does reserving quiet space help the count?

This calculation is exact for the **raw**, unclipped count under the independent Rayleigh model. Let $\widehat K=\|Y_{\rm data}\|_F^2/M-D\widehat N_0$, $\widehat N_0=\|Y_{\rm quiet}\|_F^2/(Mq)$, $\mu_2=\mathbb E e^2$. Conditional on the transmitted packet matrix $X$, columns of the data observation are independent complex Gaussians with covariance $XX^H+N_0I$. Diagonalize it. Each squared component has variance equal to its mean squared. The conditional mean of the raw count is $\sum e_i$ and the independent quiet measurement contributes $D^2N_0^2/(Mq)$ variance. Total variance gives

$$\mathbb E(\widehat K-K)^2=K(\mu_2-1)+\frac{K\mu_2+K(K-1)\omega+2KN_0+D n N_0^2/q}{M}.$$

Here $\omega=\mathbb E|x_i^Hx_j|^2$ for two independent messages from the **same** installation. For distinct prefixes, independent public signs and placements give the contribution $(1-\mu_2/P)/D$ after averaging over installations. For a shared prefix, add $\mu_2 U/P$. Compute $U$ by counting ordered pairs of columns of the polar generator on the unfrozen bits. Let $A$ count identical columns including the diagonal and $B_t$ count pairs with different tag subvectors. Then $U=(A+B_t2^{-(B-J)})/C^2$. In the squared inner product the two sign products agree deterministically for identical columns. They average to zero for a nonzero linear suffix difference with equal tag subvectors. For different tag subvectors the independent random table kills the expectation unless the two suffixes coincide. This gives the stated repeat probability.

Only two terms depend on $q$ after fixing the code. Up to constants and the factor $1/M$ they are $K(K-1)(1-\mu_2/P)/(n-q)+n^2N_0^2/q$. Differentiation gives the continuous **count-only oracle**

$$ q_*=\frac{n^2N_0}{nN_0+\sqrt{K(K-1)(1-\mu_2/P)}}.$$

Clip to $[1,n-C]$ and check both neighboring integers. Neither device nor receiver is given the hidden inputs. Trading data space for a small reduction in count error need not improve decoding. More importantly, $K(\mu_2-1)$ persists even with arbitrarily many antennas. Transmit diversity makes this energy-based activity readout noisier. This is a property of this statistic, not an impossibility result for other count estimators.
