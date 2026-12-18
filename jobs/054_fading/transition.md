# Job 054 · Transition from real AWGN to complex receive arrays

**16 December 2026.** This study checks the experiment before any further receiver or encoder optimization. Earlier observations and the previous power comparisons are in the [research record](README.md).

## Decision

Keep **eight antennas, 3,200 complex uses and 100-bit reports** as the primary experiment. Keep both a fixed four-level transmitter and a fixed unit-energy transmitter. Use exactly the same 054 receiver for both. The former protects against cancellation failures at high load. The latter is stronger at most lighter loads. Never select the better transmitter after learning a frame's load.

The clearest result is at **250 users**. On fresh draws the four-level receiver saves **0.84 dB** relative to the reconstruction, about **18%** of the transmitted energy, and roughly **0.9 dB** relative to the paper's plot. The unit-energy version saves **0.94 dB** relative to the reconstruction. The gain survives removing transmit power differences between users. It shrinks in longer frames, and the standard receiver fails at 50 antennas. These comparisons measure the whole system.

### How much transmit energy reaches 10% combined error?

[Confirmation chart](../../results/dec54_fading/comparison/confirmation/ec744dde54358868be8ad6bcfc19db2af5bf3df2c05bb1b392b751e21bc2ef1a/energy.png) · [Initial wider sweeps](../../results/dec54_fading/comparison/curves/energy.png) · [Published Fig. 5](https://arxiv.org/pdf/2406.06284#page=5)

The table gives required transmit $E_b/N_0$ in dB. Lower is better. Each row uses the same independent Rayleigh channels, messages and standardized noise for the three simulated designs. The published values are external. The last column gives savings of the four-level design relative to the local reconstruction in the first sweep and then the independent confirmation. Displayed differences use unrounded estimates.

| Active | Fresh frames | Published ≈ | Reconstruction | 054 equal | 054 four levels | Saving, first → fresh |
|---:|---:|---:|---:|---:|---:|---:|
| 100 | 16 | −5.3 | −5.39 | −5.71 | −5.50 | 0.06 → 0.11 |
| 150 | 16 | −5.0 | −5.06 | −5.61 | −5.46 | 0.35 → 0.39 |
| 200 | 16 | −4.6 | −4.68 | −5.18 | −5.03 | 0.43 → 0.36 |
| 250 | 24 | −4.0 | −4.07 | −5.01 | −4.91 | 0.80 → 0.84 |
| 300 | 32 | −3.0 | −2.75 | −3.65 | −3.80 | 1.15 → 1.04 |

* At 250, the four-level crossing lies between −5.1 and −4.9 dB and the reconstruction crosses between −4.15 and −4.0. The saving remains positive even including the energy grid and whole-frame sampling uncertainty (0.55 to 1.30 dB). At 100 the brackets nearly coincide and the small estimated difference is unresolved. At 150 and 200 both sweeps favor 054, with less separation than at 250.
* At 300, −3.9 dB, moving from equal to four levels cuts frames losing at least half their reports from 10/32 to 4/32. At −3.7 dB the combined error falls from 11.72% to 5.95%. The 300-user reconstruction itself moves appreciably between runs (−2.44 to −2.75 dB). Use the published comparison of roughly 0.8 dB here, with the discrepancy below made explicit.
* At the five published operating points, four levels yielded mean absolute count errors of 3.8–5.1 devices and mean absolute relative noise errors of 2.7–3.0%. The receiver sees neither quantity. It does not use the estimated count to fill the output. This is recovery under uncertainty, with an imperfect count estimate. At 250 and −4 dB, the reconstruction and 054 used about 1,798 and 846 polar calls per frame respectively, averaging 8.5 and 2.4 receiver seconds locally before public setup. They use different lengths and list sizes.

**For the next study**, require the same total frame, mean energy, observations and error definition. Carry both fixed controls through the load sweep. Report separate 5% miss and 2% false crossings whenever the grid covers them. At 250, these stricter crossings were −3.70, −4.38 and −4.62 dB for reconstruction, four levels and equal energy. Check large failures, peak symbol energy and runtime. Keep 4/16/50 antennas, correlated or shadowed gains, 320 users, quiet frames and the two longer lengths as transfer tests. The highest priority is understanding which candidate positions survive screening as the array, interference and symbol energy change.

### How closely did we reproduce the paper?

The [published markers](https://arxiv.org/pdf/2406.06284#page=5) are approximate readings of a plot. [Our reconstruction](paper.py) implements the decoding steps with supplied activity and thermal noise. The authors searched the pilot and data powers for each load. We held the pilot share fixed across loads after a small development sweep. Their [supplied MATLAB example](literature.md#özates-kazemi-and-duman) has another pilot layout and uses truth during decoding. Its support functions were incomplete in the archive. We checked its polar reliability order and used it to choose search limits. We did not run or copy its truth-based decisions. Exact agreement with the authors' runs remains unverified.

| Users | Fig. 5 dB | Combined error at that dB, reconstruction | 054 four levels | 054 equal | Severe frames, reconstruction |
|---:|---:|---:|---:|---:|---:|
| 100 | −5.3 | 11.63% | 8.13% | 7.69% | 0/16 |
| 150 | −5.0 | 9.39% | 6.58% | 5.88% | 0/16 |
| 200 | −4.6 | 10.24% | 6.41% | 4.19% | 0/16 |
| 250 | −4.0 | 8.53% | 3.55% | 3.08% | 0/16 |
| 300 | −3.0 | 35.23% | 1.58% | 1.33% | 6/16 |

This marker check uses a separate set of 16 frames. At 300 the reconstruction lost just 0.69 true reports on average at pilot detection. About 24 decoded correctly on the first pass. Subsequent cancellation often stalled. Revisit the same frames under direct cancellation (34.25% combined), MATLAB soft-bit scaling (34.34%), treating average interference as noise (23.98%), or pilot shares of 20% and 30% (41.82% and 31.73%). None fully explains the discrepancy. We cannot attribute it to an error in the paper.

With **one installed bank per scheme** held fixed across 16 further frames and loads, combined error for reconstruction / four levels was 9.14 / 5.53% at 200, 8.63 / 3.60% at 250 and 26.33 / 1.31% at 300. At the last point the reconstruction had four severe failures. This check rules out relying on a different codebook at every transmission in this example. It cannot guarantee every installation.

<details>
<summary>Protocol, development choices and seed separation</summary>

Use 100 iid uniform information bits, independent reports, a single synchronous transmission per report, and one frame of iid circular Gaussian noise. Total mean transmitted packet energy is one including every pilot. For a horizontal coordinate of $b$ dB, complex noise power is $N_0 = 10^{-b/10}/100$ at **each** antenna. Each real coordinate has half that variance. No channel-dependent transmission decisions or per-frame rescaling. Each user-antenna pair has an independent circular Gaussian coefficient of mean power one, fixed for the frame. Matched arms have identical messages, gains and standardized thermal draws at a given frame length. The frame size includes all quiet and pilot positions. Random public codebooks measure variability across installations. The fixed-bank panel instead holds one installation throughout.

* Use [Özates, Kazemi and Duman, Eqs. (1)–(13), Algorithm 1 and Figs. 4–5](https://arxiv.org/pdf/2406.06284) as the reference. The main comparison is 3,200 complex uses, M8, K=100/150/200/250/300. The M50 check is at K=200. Read plotted markers approximately. Score whole 100-bit reports, summing the frame's membership miss fraction and false fraction among returned reports, then averaging frames. Empty output means zero false fraction. Target 10% at M8, 5% at M50. Separately report missed copies and false copies among returns (5% and 2%), and frames losing at least half. Never drop a failed frame. A single operating point does not establish an energy gain.
* The paper reconstruction has supplied K and N0. Use 15 prefix bits, 800 active pilot symbols in 1,200 reserved uses (600 in 1,000 for M50), length-1,024 polar encoding, CRC16, QPSK, list 128. The same prefix selects both masks. Four gOMP iterations add distinct pilot indices. Batch size uses slack ceil(K/10), with at most 50 decoding rounds, following the supplied script for these unspecified settings. Single-user soft bits use the thermal variance. Refit the accepted group per round. No truth gating. The paper optimizes powers and considers two cancellation rules. We select a **fixed** pilot share of 25% at M8 from exploratory split trials on seeds 5447002–5. Validate separately. This is a reconstruction, not the authors' simulation.
* The fixed 054 reference is the 18-bit public tag, intermediate four levels, rotated signs, list 32, 20 passes, 109 quiet sites at 3,200 uses. No K, noise or channel information. Same search rule as the original 054 receiver at all antenna counts. One accepted report per prefix, at most 320 outputs. The previous M50 covariance screen is a separate diagnostic. K=320 is a stress check outside Fig. 5. K>320 is out of scope for this reference.
* Keep the pilot dictionary, check, receiver, split and 100 payload bits fixed while varying data modulation and polar length on the reconstructed receiver. Measure length at fixed modulation, packing at fixed bit count, and designs using the same number of occupied symbols. For frame transfer keep the paper pilot block unchanged. Include 15,000 complex uses (same real dimension count as the original 30,000-real problem), and 30,000 complex uses. Similar dimensions alone do not equate channel laws.
* The previous tag and direction observations are exploratory. Check changes in allowed tag searches separately from tag length, test quiet-site removal including activity and noise errors, and test 4/8/16 antennas at fixed **mean collected** energy. Unit norms are simulator diagnostics. Neither endpoint is told the applied fading realization.
* Reserve seeds 5450001 onwards for the new paper comparisons, 5490001 onwards for cluster confirmation. Evaluate matched differences by frame, preserving shared messages, channel draws and codebooks. Cap the local loop at four hours. Hand off only unresolved comparisons with a clear purpose to PBS.

### Additional controls declared before the curve runs

The M50 pilot fraction is 30% (development seeds 5447006–7), fixed across frames. The local K100–300 curves use 16 fresh draws per load at every energy in `compare.GRIDS`, with the same channel, messages, noise and book across energies within a draw. Report empirical last-crossing brackets before interpolating. At K300, inspect sensitivity to the two neighboring pilot shares, using the initial estimates for cancellation, treating interference as noise, and using the supplied script's MRC scale. These sensitivity checks deliberately revisit all 16 original marker seeds. Do not replace the main curve on the basis of them. The matched one-antenna check reuses the 32 archived K250 Job 051 seeds and noise coordinates. Test the 15,000-complex system on a wider, separate energy grid because it failed at the previous operating point.

**Supplementary controls added after seeing initial results.** Reuse every local curve draw with all packet energies fixed to one. Try 512 occupied symbols on the blind receiver, changing just its polar length and the corresponding supports, rotations and amplitudes. Keep the thresholds unchanged. Test the known unit channel in the one-antenna demapper on every potential mask with the original discovery rule. Never supply the occupied masks. Use these as paired diagnostics and reserve fresh seeds for confirmation.

**Confirmation design.** After the wide sweeps, freeze separate energy brackets around each family's transition, with overlap at each published marker. Use 16 / 16 / 16 / 24 / 32 further independent frames at the five loads, starting at seed 5470001. No change to the designs or primary score. The extra draws at the high end address occasional large failures. Both 054 profiles have identical grids. Keep this run separate from the original sweep.

</details>

## Which resource changes?

Each packet carries 100 new bits, with the first 15 choosing positions. A check of $r$ bits puts $85+r$ unfrozen inputs into the data polar transform. Increasing $r$ from 16 to 18 uses two more inputs within the same 256 binary outputs. Packet energy, number of transmitted symbols and number of messages stay fixed. The coding tradeoff and the number of candidate checks are separate.

| Nominal per-packet quantity | Previous 052 | Fixed 054 (`half`) | Reconstructed paper M8 | Reconstructed paper M50 |
|---|---:|---:|---:|---:|
| Uses available | 30,000 real | 3,200 complex | 3,200 complex | 3,200 complex |
| Active data positions | 256 | 256 | 512 | 512 |
| Pilot positions active / reserved | 0 | 0 | 800 / 1,200 | 600 / 1,000 |
| Quiet uses | 0 | 109 | 0 | 0 |
| Polar length, modulation | 256 BPSK | 256 rotated BPSK | 1,024 QPSK | 1,024 QPSK |
| Peak packet energy | 1.44 | 1.22 | 1 | 1 |
| Peak energy of one active symbol | 0.005625 | 0.004766 | 0.001465 | 0.001367 |
| Receiver inputs beyond the observations and public design | unit gain | antenna count | antenna count, K, noise | antenna count, K, noise |

All designs spend one unit of **mean transmitted packet energy**, including every pilot. A fractional pilot share $a$ costs $a/n_p$ per active pilot and $(1-a)/n_d$ per data symbol. At M8 the largest 054 data pulse has 3.25 times the paper reconstruction's peak symbol energy. This is a comparison under a mean constraint. Peak-limited hardware would require a separate comparison. For 054, `equal` sets all energies to one, `shelf` keeps the four 052 energies and `half` takes their midpoint with one, using the same 10,924 / 5,461 / 5,461 / 10,922 prefixes. No transmitter knows the load, SNR or fading.

### Does the gap persist when the frame gets longer?

At K250 and M8 increasing the available uses spreads the same energy over fewer competing reports per position. With 3,200 uses each active data position sees on average $249\times 512/2000=63.7$ other packets in the pilot design and $249\times256/3091=20.6$ in 054. Each contribution also has different energy and modulation. At 30,000 uses those means fall to 4.4 and 2.2. These counts describe crowding, not interference power.

| Complex uses | Combined at −5 dB, reconstruction / four levels | Combined at −4 dB, reconstruction / four levels | Correct in round one at −4 dB, reconstruction / four levels |
|---:|---:|---:|---:|
| 3,200 | 72.50 / 12.59% | 8.96 / 3.64% | 30.7 / 36.2 |
| 15,000 | 6.01 / 5.63% | 2.33 / 2.23% | 224.0 / 206.8 |
| 30,000 | 5.98 / 5.30% | 2.64 / 1.90% | 236.9 / 230.9 |

The same 12 message and channel draws were used at each length, with masks regenerated for the new frame. Extending the two longer grids down to −6.75 dB gave 10% crossings of −5.51 / −5.66 and −5.53 / −5.69 dB (reconstruction / four levels). The equal-energy control reached −5.83 and −5.87. Both four-level savings of roughly 0.15 dB are **inside the grid spacing**. The reconstruction and four levels crossed in the same [−5.75, −5.5] bracket each time. The large short-frame difference does not carry over. Neither longer frame represents a published multi-antenna point.

### Single-antenna bridge to the original real experiment

K250, unit channel, 2.15 dB. Across 32 original Job 051 draws, reshape the original 30,000 real noise coordinates into two columns of 15,000 each. This preserves per-coordinate variance, the number of real observations and every draw. It changes the transmitter, the mask restrictions, the receiver and the assumed channel knowledge. 30,000 **complex** uses double that observation budget. The old and new systems also differ in how they reserve positions. Even when two dimensions share a time index, a given rotated BPSK user occupies only one of them.

| System | Miss | False | Frames losing ≥ half |
|---|---:|---:|---:|
| 052 recovered from Job 051, 30,000 real | 3.41% | 0.43% | 1/32 |
| 054 original spread, 15,000 complex | 98.34% | 0% | 32/32 |
| 054 intermediate, 15,000 complex | 99.84% | 1.56% | 32/32 |
| 054 intermediate, same, known unit soft bits and subtraction | 99.81% | 1.56% | 32/32 |
| M8 pilot design transplanted to 15,000 complex and one antenna | 99.96% | 29.84% | 32/32 |
| 054 original spread, 30,000 complex | 8.78% | 0.05% | 0/32 |
| 054 intermediate, 30,000 complex | 1.11% | 0.04% | 0/32 |

At intermediate spread the 15,000-use first pass shortlists placements covering 165.2 of 250 reports, sends 48.0 to polar decoding and recovers 0.44 correctly before the silence veto. At 30,000 these counts are 231.2, 170.2 and 60.0. Supplying the unit gain after screening barely changes this. It leaves unknown which masks are occupied. In the pilot transplant, 123.2 of 250 reports were already missing from the pilot shortlist on average. The mean returned length was 0.94. False fraction is averaged over frames, including 21 empty answers. This transplant is a stress test outside the paper's operating conditions.

In 12 further 15,000-use frames at 3 dB, random unit phase also stalled (99.73% missed). At 13.5 dB under Rayleigh, 15,000 vs 30,000 uses missed 4.47% vs 4.50%. These are separate operating conditions.

On a fresh 16-frame grid at 15,000 uses, the original spread failed at 4 dB and passed at 5 dB (52.48% to 0.78% misses). The intermediate table failed at 8 dB and passed at 10 dB (12.60% to 0.75%). The threshold is abrupt and the grid coarse. Keep 052 as the real Gaussian reference. Its earlier DEC-38 gain cannot be carried into this experiment.

### What did the two extra check bits buy?

All rows below use the **same four-level intermediate table**. At 320 devices and −3 dB, paired over 16 independent books and frames, the search cap matters. A comparison after $j$ accepted reports costs $1/(j+1)$ units. A longer public tag allows more attempts under the same ensemble risk target [as derived here](theory.md#two-different-error-objectives). The 16-bit tag and CRC16 use different checks and policies.

| Outer rule | Standard allowance | Miss / false | Exhausted | Miss with allowance 640 | Exhausted |
|---|---:|---:|---:|---:|---:|
| Public 16 | 640 | 14.67% / 0.410% | 3 | 14.67% | 3 |
| Public 17 | 1,280 | 1.72% / 0.237% | 0 | 24.51% | 6 |
| Public 18 | 2,560 | 3.22% / 0.139% | 0 | 33.44% | 8 |
| CRC16 | no tag budget | 1.21% / 0.276% | — | — | — |

At K200 and −4.6 dB no public rule ran out. Misses increased from 5.19% through 5.63% to 6.44% with length. In a separate sparse K5 test every report was found, with mean false fractions of 2.08% for CRC16 and 1.04% for the 18-bit rule. The earlier 64-draw K5 comparison used equal energy. These checks support retaining 18 as a documented control. They do not establish it as optimum.

### Measuring noise versus reserving space

Each quiet complex coordinate contributes an exponential energy sample of mean $N_0$. With $q$ quiet positions the relative standard deviation is $1/\sqrt{Mq}$. The **count** readout also subtracts the noise floor across $n-q$ positions, so the quiet estimate alone contributes a standard deviation of $(n-q)N_0/\sqrt{Mq}$ reports. For 32 positions at M8 this is about 4 reports at 3,200 uses and −3 dB but 59 at 30,000 uses and −5 dB.

The M8 demapper uses measured residual covariance. Its polar decisions are independent of the reported activity and thermal estimates. With $q=0$ the receiver can decode first and report $\|Y-X\hat H\|_F^2/[M(n-|\hat S|)]$ afterward. This degrees-of-freedom correction is unbiased for externally fixed full-rank correct supports. Adaptive selection and missed packets violate those conditions. In particular a stall with an empty output makes the associated raw count zero by construction.

* Hold the 109-position design and the **entire observation** fixed on the earlier 24-frame installation at K250 and −3 dB. Using 109, 32 or 8 of those positions gives 3.88%, 5.29% or 11.89% mean absolute relative noise error. All reported messages stay identical. The post-fit estimate gives 2.83% under independent Rayleigh but 196.18% with 0.7 neighbor correlation, where cancellation often stalls.
* Actually change the reservation and regenerate the masks on 12 fresh paired frames. At K320 and −3 dB, 109 / 32 / 0 positions miss 1.95% / 1.77% / 2.03%. At K250 with correlation, raw count MAE is 8.06 / 6.45 / 47.94 reports. At 30,000 uses, K250 and −5 dB, changing 1,024 positions to 32 barely changes misses (4.97% for each) but raises count MAE from 9.30 to 48.33.
* Treat 109 as a reproducible starting choice. Dropping the reservation sacrifices an independent check when decoding fails. A change in packet recovery between different reservations can reflect different overlaps and masks. It cannot be attributed to better thermal measurement in this M8 receiver.

### What does changing the polar length or modulation cost?

Let $C$ be the number of coded bits and $E_d$ the data energy. BPSK occupies $C$ sites and QPSK occupies $C/2$. Both give each binary coordinate the same amplitude $\sqrt{E_d/C}$. With a known scalar gain of one, the real noise variance is $N_0/2$, so the log likelihood ratio on that coordinate is $4\sqrt{E_d/C}\,y/N_0$. For the matched-filter output, the squared channel norm multiplies both the signal and noise variance and cancels in the ratio. This exact single-user calculation is an approximation after channel estimation and in the presence of other users.

The coherent test in [test_transition.py](test_transition.py) gives identical soft bits for the same binary data and real noise under both packings. The multiuser experiment changes which positions overlap, how many symbols overlap and how concentrated the energy is. A preliminary BPSK adaptation had the wrong real-axis scale. It was excluded and rerun. Correcting it changed 50/60 BPSK outputs, with all 60 QPSK decisions and traces unchanged.

**On the pilot receiver**, the following are mean combined errors across ten paired draws per cell. Only the data format and required mapping change. Identical occupancy uses exactly the same data sites. The pilot block, list, CRC, search and total energy all stay fixed.

| Coded bits | Active BPSK / QPSK symbols | 100 at −5.3 dB, BPSK / QPSK | 250 at −4 dB, BPSK / QPSK |
|---:|---:|---:|---:|
| 256 | 256 / 128 | 21.81 / 19.04% | 97.48 / 98.13% |
| 512 | 512 / 256 | 10.36 / 11.46% | 35.78 / 21.55% |
| 1,024 | 1,024 / 512 | 8.83 / 8.24% | 11.23 / 9.65% |

At the same **512 occupied symbols**, changing 512 BPSK to 1,024 QPSK moved the high-load result from 35.78% to 9.65%. The 256-bit variants recovered about 14 correct packets in round one, compared with 31 for 1,024 QPSK. All ten short-code frames lost at least half the reports. The difference compounds during cancellation. Forcing the paper receiver to use our code length would seriously weaken it. Conversely, the 054 channel estimator uses the fact that all de-rotated symbols are on one line. Plugging QPSK into that estimator would change the statistical model. Keep the native formats for the primary comparison.

**On 054**, each mask should give a dominant eigenvalue above the background. For a scalar white residual approximation, each real coordinate has variance roughly $(N_0+K/(n-q))/2$. After whitening, a typical unit-energy packet contributes excess eigenvalue about

$$
\frac{2M}{C(N_0+K/(n-q))}.
$$

Doubling $C$ halves this quantity. At 250 and −4 dB the estimates are 0.59 and 0.30, compared with a cutoff of 0.698. Sample covariance noise, unequal packet energies, gain variation and ranking influence which packets clear the cutoff. On 16 matched frames the following are average **numbers of reports** at each stage.

| 054 at 250, −4 dB | True in shortlist | Above cutoff | Decodable if every true shortlisted position were checked | Correct in first round | Final miss |
|---|---:|---:|---:|---:|---:|
| 256, standard | 145.8 | 96.2 | 37.4 | 36.8 | 3.52% |
| 512, standard | 110.6 | 2.3 | 29.1 | 2.0 | 99.12% |
| 512, halved cutoff | same | — | same | 28.8 | 81.60% |

The third measurement uses the true positions **offline** to count successful ordinary list decodes before applying a cutoff or spending the tag budget. No decoder receives those positions. After seeing the failure we tried a single proportional change to the cutoff. The 512-symbol run then exhausted its tag budget in all 16 frames. This exposes a dependency between length, discovery and the cost of candidate validation. Keep 256 as the reference. The best attainable result with 512 remains unknown.

### Antennas change more than the received energy

For independent branches the per-user gain $G=\|h\|^2/M$ has mean one and variance $1/M$. A packet of energy $E$ arrives with relative power $EG$. For an independent, unit-mean energy table, $\mathrm{Var}(EG)=1/M+(1+1/M)\mathrm{Var}(E)$. A large array suppresses deep fades and also reduces the number of unusually strong packets available to start cancellation. This identity does not predict the best transmit distribution.

Hold $E_b/N_0+10\log_{10} M$ fixed, so **mean collected energy** is the same across the columns. Normalize each user's vector to length $\sqrt M$ in a second simulation while keeping exactly the same directions. The receiver receives no extra information. The numbers are **missed copies** over 12 matched draws per condition, with the intermediate four levels.

| Users, channel | M=4, +0.01 dB | M=8, −3 dB | M=16, −6.01 dB |
|---|---:|---:|---:|
| 250, Rayleigh | 93.97% | 1.73% | 1.10% |
| 250, fixed norm | 100% | 0.80% | 0.87% |
| 320, Rayleigh | 98.62% | 2.21% | 1.61% |
| 320, fixed norm | 100% | 98.20% | 0.86% |

At eight antennas removing the variation in user norms helps at 250 and prevents cancellation from starting reliably at 320. In that stress case the mean number of correct reports after the first round drops from 25.9 to 4.0. At sixteen antennas it stays above 81 under either law. Four antennas also use a smaller shortlist. Giving them the same 4,096 entries as the others still misses 92.20% and 98.49% under Rayleigh. The floor and dimension of the screen still depend on $M$. These measurements apply to this receiver and leave the limits of a four-antenna channel open.

[The earlier independent profile tests](README.md#when-cancellation-will-not-start) are an important stress control. At 320 users, M8 and −3 dB, equal energy missed 30.80%, intermediate spread 1.62%, and full spread 2.99%. At 200 users and −4.6 dB the ordering reversed (4.28%, 5.88%, 10.25%). This is why the reference must be fixed before the sweep and judged on several loads.

### Fifty antennas expose a failure of the standard receiver

The [Fig. 4](https://arxiv.org/pdf/2406.06284#page=5) anchor is 200 users, 3,200 uses and about −12.4 dB for a 5% combined target. These 12 matched draws use different masks for the two families as required by their encoders. Read down the blind rows to change one setting at a time. The cutoff is the excess top eigenvalue required for polar decoding.

| Receiver | Packet energy | Rank, shortlist | Cutoff | Combined | Receiver seconds |
|---|---|---|---:|---:|---:|
| Reconstruction | One | Pilot gOMP | — | 4.59% | 3.7 |
| Fixed 054 | Four levels | Energy, 4,096 | 2.126 | 48.21% | 37.5 |
| 054 | One | Energy, 4,096 | 2.126 | 42.25% | 46.0 |
| 054 | One | Energy, 4,096 | 1.78 | 15.33% | 30.1 |
| 054 | One | Energy, 1,024 | 1.78 | 47.29% | 9.8 |
| 054 | One | Covariance, 1,024 | 1.78 | 4.42% | 18.7 |
| 054 | Four levels | Covariance, 1,024 | 1.78 | 8.67% | 23.9 |

The [covariance score](theory.md#read-the-direction-before-the-bits) looks for a consistent channel direction across positions. At matched shortlist size and cutoff it gained 42.88 percentage points and helped in every pair. It recovered 139.5 correct packets in round one versus 60.2. The difference from the reconstruction was only −0.17 points with whole-frame bootstrap range −1.25 to +0.91. The 50-antenna test shows that a pilot-free solution can approach this point, with a substantial runtime cost. There is no measured 50-antenna dB gain. The four-level rule still needs a receiver that transfers to this regime. Elapsed times here are local averages excluding public setup and include contention. The pilot implementation stores the dense extended dictionary, about 500 MiB for M50 or 600 MiB for M8.

## Reproduce and audit

Run from the repository root in Bash with the locked environment. These commands run locally. [Separate cluster instructions](README.md#running-job-054-on-pbs) cover an optional independent repeat.

```bash
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
j=jobs/054_fading
uv run --no-sync python "$j/test_fading.py"
uv run --no-sync python "$j/test_transition.py"
bash "$j/curves.sh" smoke
uv run --no-sync python "$j/pbs.py" local
```

Use `local_merge` instead of `local` to score the 104 saved confirmation draws without running any receivers. Results are under `results/dec54_fading/comparison/confirmation/<source hash>/`. The common summary writes `nodes.csv`, paired differences at common energies, threshold brackets and an energy chart. In `thresholds.csv`, use `sum10` for Fig. 5 and `paper-half` for the four-level saving. `joint` requires both the 5% miss and 2% false limits. Report an open endpoint when a grid does not cover the target. `lo95/hi95` include grid uncertainty and resample matched frames, `linear_lo/linear_hi` rely on interpolation. A bootstrap draw preserves all energies and all receivers for that frame.

<details>
<summary>Initial sweeps, component tests and archived controls</summary>

```bash
panels='reference formats formats_long lengths long_grid occupied occupied_load occupied_floor fifty fifty_controls checks budget directions array dimensions quiet bridge bridge_known bridge_pilot installed real_grid sensitivity'
uv run --no-sync python "$j/compare.py" $panels --workers 2
uv run --no-sync python "$j/compare.py" {grid,equal}{100,150,200,250,300} --workers 2
uv run --no-sync python "$j/compare.py" $panels --summarize
uv run --no-sync python "$j/diagnose.py" curves controls discovery bridge meter
```

Use `uv run --no-sync python "$j/paper.py"` only to revisit the 70 development decisions. The initial sweeps and diagnostics cache validated draws by panel and seed. For changed experiments use a clean output directory. The three bridge panels require the [original Job 051 records](compare.py), and the quiet-meter replay uses the previous 054 confirmation under `results/dec54_fading/local/confirm`. Neither is needed for the independent confirmation above. The native kernel is built in temporary storage with wider workspace. The original 046 code and all earlier jobs stay unchanged.

The initial 32 panels cover 4,636 receiver decisions on 246 distinct observation seeds, including the 32 Job 051 seeds. The 104 separate confirmation draws add 1,696 decisions, for **6,332 total**. The validation checks the expected experimental cells, reconstructs the full 100-bit answers and truth multiplicities, and verifies energy, pilot detection, search traces and budgets. Ten fresh reruns across both receivers, lengths and tag rules reproduced the saved answers and non-timing metadata. The 25 numerical and protocol tests passed, including direct thermal-noise reconstruction, the entire 128-path SCL list at 1,024 bits against an independent Python traversal, both modulation formats, silence, and malformed records. The smoke case recovers all five reports at both energies, including one additional false report for the reconstruction at each point.

</details>
