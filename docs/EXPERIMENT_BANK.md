# Experiment bank

Updated **23 December 2026** · [Current decisions](CURRENT_STATE.md) · [Research tasks](TODO.md) · [Mathematical references](README.md#mathematical-references)

Use the job manifests and commands for exact run definitions. Dated plans are historical. Local results do not establish live scheduler status.

## Fading and recent paper comparisons

| Study | Question | Evidence and scope |
|---|---|---|
| [054 transition](../jobs/054_fading/transition.md) | Which GMAC results transfer to independent Rayleigh channels? | Normalization, pilot budget, polar block length and modulation. |
| [054 design](../jobs/054_fading/design.md) | Which choices follow from the service requirements? | Selection rule, geometry changes and the limits of calibration. |
| [054 arrays](../jobs/054_fading/array.md#research-map) | Which receiver changes help at a fixed transmitted energy? | Nine directions including spatial evidence, load, noise, repeated masks and power variation. |
| [054 confirmation](../jobs/054_fading/closure.md) | Does the fixed array design work on new frames? | 212 tasks and 2,564 decisions. [PBS and readback](../jobs/054_fading/README.md#running-job-054-on-pbs). |
| [054 bounds check](../jobs/055_comparisons/README.md#bounds-check) | Do existing sufficient-energy estimates explain the measured curve? | Numerical diagnostics only. The fixed-list theoretical and variable-list measured objectives differ. |
| [055 reconstruction](../jobs/055_comparisons/README.md) | Can we reproduce Li and Yan, including false returns? | Local paper checks and implementation limits. |
| [055 transfer](../jobs/055_comparisons/transfer.md#results) | How do fixed and calculated designs transfer? | Load curves at 10% and 2%, weak packets at four antennas, repeated placements on one. [Missing Li decisions and bounds](../jobs/055_comparisons/transfer.md#data-check). |
| [056 feedback](../jobs/056_feedback/README.md) | Do uncertain packets help each other under independent Rayleigh fading? | [1,896 decisions verified](../jobs/056_feedback/README.md#confirmed-results). Target-dependent gains at eight antennas and 0.58–0.63 dB at 50. |
| [056 power design](../jobs/056_feedback/allocation.md) | When does power variation help? | Load transition, power optimization and a finite-load miss bound. [Receiver tests at 10% and 2%](../jobs/056_feedback/README.md#power-and-reliability). |
| [059 confirmation](../jobs/059_confirmation/README.md) | Will the adaptive gains transfer? | Prepared 194 tasks for missing loads, receiver ablations, fresh capacity tests and Gaussian crossovers. |
| [058 adaptive](../jobs/058_capacity/findings.md) | Can a blind receiver restart cancellation? | 418 tasks and 24,662 scored lists with controls. [Two directions](../jobs/058_capacity/adaptive.md) saved 0.42 / 0.16 dB at four / eight antennas and 320 devices at 10%. |
| [058 capacity](../jobs/058_capacity/findings.md#choosing-a-transmitter-before-deployment) | When should the transmitter change? | Power crossover on the Gaussian channel, equal energy for strict eight-antenna service and [forecast errors](../jobs/058_capacity/README.md) at peak load. |
| [057 confirmation](../jobs/057_design/findings.md) | Which service choices and receiver operations transfer? | 765 tasks and 48,636 scored lists including controls. Capacity trade-offs, codebook sensitivity, staged ablations and a separate early scalar refit. |
| [057 design](../jobs/057_design/README.md#results) | How should peak load affect public packet energies? | Finite-load model, capacity controls, repeated installations and checks on two new services. |
| [057 repeated placements](../jobs/057_design/README.md#two-messages-on-the-same-placement) | Can two reports on the same mask be recovered? | Single-antenna review, joint pair estimates, matched cleanup and parity-checked Yan controls. |
| [GMAC correction](../jobs/052_blind_noise/reference.md) | Do the unequal-power scripts explain Figure 3? | Keeping 20 extra patterns across passes raised the local 5% crossing from 2.97 to 3.11 dB at 250 users. |

## Unknown active count and noise, Jobs 046–053

| Job | Main question | Evidence |
|---|---|---|
| [046](../jobs/046_unknown_load/README.md) | Is the load needed? | Energy estimation, one and three pilot sites, fitted counts and the covariance counterexample |
| [047](../jobs/047_overlap/README.md) | What can a rival reveal on an overlap? | Sparse stopping, likelihood guard, load feasibility and control experiments |
| [048](../jobs/048_interference/README.md) | Does polar structure help predict interference? | Signed likelihoods, moment identities and paired curves on the original transmitter |
| [049](../jobs/049_joint_design/README.md) | Which parts of the code and search matter? | Matched changes to the encoder, wider searches and limits on quadratic count estimation |
| [050](../jobs/050_robust_power/README.md) | Can one power allocation serve different loads? | Fixed and informed designs, an exact finite optimum for an ideal objective, transfer across receivers |
| [051](../jobs/051_stalls/README.md) | Can we identify and recover from stalls? | Finite interference criteria, same-placement correction, parity-aware interleaving, paired blind receivers and [contribution map](../jobs/051_stalls/contributions.tex) |
| [052](../jobs/052_blind_noise/stability.md) | Can the gateway also lack the noise variance? | Fixed four-level design, eight measurement sites, conditional retry and a separate high-SNR collision test. |
| [053](../jobs/053_joint/README.md) | Can uncertain payloads on different placements help one another? | Simultaneous signed inference, recovery controls, a fixed-bank check and an [11-load PBS comparison](../jobs/053_joint/README.md#running-job-053-on-pbs) with archive reuse. |

Each linked ledger contains its own commands. See [current assumptions](CURRENT_STATE.md#operating-assumptions) before comparing papers or crossing estimates.

## Job 045 — crossed K250 packet-power and receiver comparison, 30 November 2026

On the 14-bit, 256-chip scalar waveform, run equal and three-level packet energy through two Özates-style reconstructions, DEC-38 and the scalar full-user soft-output polar decoder. Twelve new pilot geometries select the common confirmation grid. The 256 Job 044 confirmation seeds then provide paired changes in required energy, weak-class misses, false reports and compute. The portable input includes the original Job 044 design pilots. Shared three-power receiver calls feed both reports on the same cluster release. The earlier Mac checkpoint stays separate. [Design, PBS submission and result paths](../jobs/045_polar_power/README.md)

The completed grid contains 40 energies and 64,000 transmitted reports per receiver and power at each energy. The [cluster readback](../results/dec45_power/analysis.md) reports the eight thresholds and paired differences. The [Figure 3 diagnostic](../jobs/044_polar_matched/reference.md#figure-3-replication-diagnostic) examines the remaining reproduction gap on the prior 16 pilot frames. Run one pilot with `uv run python jobs/044_polar_matched/replication_diagnostic.py 1164400` using the original Job 044 pilot receipts.

## Job 044 — matched K250, 30 November 2026

The three receivers see identical realizations of the Figure 3 waveform, including repeated placements. Two native controls use the complex and real residual magnitudes respectively. The DEC-38 transfer uses the known power attached to each candidate address in its placement evidence, signed-bit likelihoods, subtraction and count repair. Twelve scout geometries choose the confirmation energies; 256 new geometries per energy estimate the 5% crossings. The analysis replays the physical inputs and scores all three complete actions before computing frame-paired intervals. [Job and commands](../jobs/044_polar_matched/README.md) · [Reference settings and limits](../jobs/044_polar_matched/reference.md)

### First-round placement search

At K250 and 2.70 dB on 32 independent paired frames, 61.95% of transmitted copies had a prefix on the native top-255 complex-magnitude shortlist with the original 13/512 balanced geometry. Flattening the chips gave 61.64%. With flat chips, extending the prefix to 14 bits gave 52.71%, shortening the code to 256 chips gave 77.15%, and adding the three paper powers gave 69.84%. On the identical 14/256 support bank, the highest-power class rose from 77.29% to 97.97% while the weakest fell from 76.80% to 38.79%. This experiment measures blinded placement selection before the first polar decode. [Paired differences, costs and class readout](../jobs/044_polar_matched/placement_diagnostic.md)

### Serial cancellation and repair

On the separate 16-frame K250/2.70 dB panel, immediate subtraction within the simple shortlist-power receiver gave 2,097 misses against 2,182 with batch cancellation. The paired interval for the saving spans zero. DEC-38's front end alone missed 251 of the same 4,000 reports. The complete receiver missed 132. The later stages recovered 119 further true reports and added 18 false reports net. These are stage comparisons on the reused pilot frames. [Serial cancellation and repair attribution](../jobs/044_polar_matched/serial_attribution.md) · [Complete readback](../results/dec44_matched/serial_attribution/summary.json)

## Job 043 — four returned confirmation panels, 25 November 2026

The returned 830 scout and 11,520 paired confirmation observations account for 176.86 summed receiver-hours. At K50/K100/K200/K250 all 256 held-out geometries were present on the frozen 7/12/13/13-energy grids. The 1,118 unique seed/noise fingerprints were independently regenerated. The 5% DEC-38 minus DEC-39 energy contrasts were +0.002, −0.026, −0.300 and −0.661 dB. The paired pointwise 95% intervals allowing for the tested grid spacing were [−0.14, 0.19], [−0.12, 0.07], [−0.60, −0.10] and [−1.00, −0.30]. K150 and K300 retain 81 and 125 scout observations respectively and zero confirmation observations. The pilot failure occurred at 16 dB on three K150 seeds and 30 dB on one K300 seed. `uv run python jobs/043_polar_balanced_load/partial_return.py` validates the received data and regenerates the four-load readback. [Figure](../results/dec43_balanced_load/partial_load_return.pdf) · [Detailed return](../results/dec43_balanced_load/partial_load_return.json)

## Job 042 — matched receiver comparison and balancing control, 25 November 2026

The reducer reproduced the complete HPC summary from 6,656 flat and 192 paired balanced receipts. Native and catalogue-default DEC-35 reached 5% missed-copy PUPE at 0.249/0.073 dB (K50) and 0.509/0.458 dB (K100). DEC-38 reached −0.029/0.236 dB and DEC-39 reached 0.258 dB at K100. The DEC-38 saving over catalogue-default DEC-35 was 0.102 [0.091, 0.113] and 0.222 [0.205, 0.234] dB. All 6,656 observations and native actions match Job 039. Enabling the five Job 039 DEC-35 switches changed 1,052 of 3,584 K50 and 1,506 of 3,072 K100 actions relative to the default. An additional 5,000-draw whole-geometry paired comparison of DEC-38 against Job 039 count growth gave savings of 0.095 [0.085, 0.105] and 0.187 [0.159, 0.208] dB.

At 0.25/0.40/0.50 dB on the same 64 K100 geometries, balancing saved 25/3/3 misses for DEC-38 and 49/−8/−1 for DEC-39 per 6,400 transmissions. All twelve pointwise 95% intervals for missed-copy savings across the four receivers include zero. Run `uv run python jobs/042_polar_combinations/cross_job_curve.py` to verify the common observations and reproduce the additional paired contrasts. Run `uv run python jobs/042_polar_combinations/plot_returned_curves.py` to overlay the two flat studies. [Returned summary](../results/dec42_paper_curve/summary.json) · [Matched flat curves](../results/dec42_paper_curve/flat_receiver_curves.pdf)

## Job 039 — flat B100 paper curves and controls, 25 November 2026

The returned release contains all 6,656 paired curve observations (256 independent geometries per load, 14 energies at K50 and 12 at K100) and 128 independent K100 control frames. All 6,784 record hashes matched the merged manifest. List and count PUPE crossings agreed on these panels. Original DEC-35 saved 0.183/0.087 dB over the matched native SIC implementation at K50/K100. The paired 95% intervals were [0.172, 0.204] and [0.062, 0.125] dB. With the same 210 continuation calls at K100, reversible fitting saved 44 misses over add-only. With DEC-35's search schedule held fixed, updating the residual found 60 true IDs exclusive to the live replay against two exclusive to the frozen replay. [Release and analysis](../jobs/039_polar_paper/README.md) · [Thresholds](../jobs/039_polar_paper/results/required_energy.csv) · [Terminal increment](../jobs/039_polar_paper/results/terminal_energy.csv)

## Job 043 — balanced B100 load curve, 24 November 2026

Fixed balanced B100/b87, CRC16, polar-512, 8,192 placements, 30,000 real chips, IID complete messages and known load/noise. Two independent catalogue calls per physical observation. At each of six loads, a coarse pilot and three bracket refinements on 16 frames select a shared energy grid. The 5% crossing, testing bracket, pointwise uncertainty and paired DEC-38/39 energy difference use 256 separate confirmation frames and 2,000 geometry-level bootstrap resamples. Censored crossings and raw copy/false counts are retained. The eight-frame-per-load local preview is disjoint from both stages. Estimated thresholds for DEC-38/39 were 0.05/0.00 dB at K50 and 0.22/0.23 dB at K100, with four evaluated energies at each load. The twelve-frame local follow-up reused those eight, added four seeds, and tested midpoints down to 0.03 dB brackets. With 180 paired energy/geometry cases, DEC-38/39 gave 0.038/0.023 dB at K50 and 0.126/0.146 dB at K100. For the same twelve K100 frames the four-energy estimates were 0.217/0.231 dB. The independent 256-frame HPC study will report grid-aware and interpolated bootstrap intervals. Job 042 retains its two-load flat-energy and limited balanced-encoding comparisons. [Configuration and PBS workflow](../jobs/043_polar_balanced_load/README.md) · [Published and theoretical references](../jobs/043_polar_balanced_load/figure_notes.md)

## Study 042 — serial interference conditioning and constituent-based repair, 24 November 2026

Balanced B100/K100 with CRC16, $N_c=512$, $n=30000$, IID messages, known noise and load. The 0.5 dB primary sets are 984001–984064 and 984101–984164. The ordinary magnitude/SCL/SIC component, actual default DEC-35, magnitude-ending DEC-36, DEC-37, ordinary two-raw and ordinary scan ran on every observation. The development nominee combining DEC-36 with scan and rate-triggered restoration gave **39/44** misses, against 64/80 for DEC-36 and 163/260 for original DEC-35. It passed both accuracy gates, including comparison to both previously strong ordinary repair controls. The sparse within-queue serial implementation gave 47/43 with the same terminal policy, failing its incremental accuracy and timing gates at this energy. The collision-member addition saved a further pair on two primary frames, both in the second cohort. The strict replication gate stopped it. The bounded two-trajectory count box gave 37/38 for approximately twice the time, with excess false outputs in A. [All gates and controls](../jobs/042_polar_combinations/README.md) · [Count audit](../jobs/042_polar_combinations/audit.py) · [Results](../jobs/042_polar_combinations/results.md)

At 0.25 dB on the independent 989201–989224 and 989301–989324 cohorts, held-plus-two-raw missed **300/242**, tag-conditioned serial-plus-two-raw **112/106** and default DEC-38 **99/100**. The combined change saved 343 copies out of 4,800 against held-plus-two-raw. The physical moment check on twenty separate geometries found 13.57, 5.06 and 3.76 nats of diagonal-Gaussian excess loss per target for scalar, held-estimated and once-refreshed powers against the supplied-placement reference. Those losses are an oracle diagnostic. At 0.5 dB the dimension-203 fitted-word selection improved on the always-paid independent-sign rule on three fresh 64-frame cohorts (A/B above plus 997001–997032 and 997101–997132). The strong serial/scan fronts missed **46/43/53** with independent selection and **41/40/52** with DEC-39. The two costed receivers used one ordinary wide call each when fitted. Scalar-prefix confirmation uses the disjoint 987001–987128 observations. [Native and cost results](../jobs/042_polar_combinations/native_results.md) · [Selected repair and controls](../jobs/042_polar_combinations/innovation_results.md)

Use `uv run python jobs/042_polar_combinations/replay_paper_table.py` to regenerate the five matched balanced scalar rows from the sixteen public seeds; add `--seed 984001` for one full observation. Job 042 comprises 416 flat shards matching the Job 039 grid and 12 K100 encoder-control shards. The 6,656 flat observations compare native, default DEC-35 and DEC-38, plus DEC-39 where its 87-bit layout applies. The 192 additional balanced observations use the same source and standardized noise as their flat counterparts. [Exact curve contract and submission](../jobs/042_polar_combinations/curve_design.md) · [Paper comparison](../jobs/042_polar_combinations/paper_comparison.md)

**Paired signature control.** The 24 seeds 985001–985024 use balanced 0.25, balanced 0.40 and flat 0.40 dB. At matched 0.40 dB, native, original DEC-35, held scan/rate and DEC-38 missed 127/47/24/26 with flat and 299/117/23/21 with balanced signatures. The DEC-38 result is 5 fewer missed and 4 fewer false copies across 2,400 transmissions. The bootstrap interval for that miss saving includes zero. The archived bits, standardized noise, positions and information-set hashes agree in all three cells, and the amplitude hash changes only with the encoder. [Readback and uncertainty](../jobs/042_polar_combinations/results.md#does-balancing-help-at-b100)

The final bank and raw-list replay give a separate conditional ceiling. At 0.5 dB, after DEC-39, one oracle-selected unbanked raw or fitted signed query per frame could expose at most 31 directly missing copies over 192 frames before count fitting. For DEC-38 at 0.25 dB the corresponding number was 23 over 48 frames. Neither grants the receiver the placement or donor in operation. Repetition SCL in rollback and count growth saved 13.1% complete CPU on eight pairs. The separate scalar soft-output pair-sign rule recovered 107 versus 88 complete packets on 16 development frames and 97 versus 86 on 16 new frames. Its twelve-copy confirmation gate failed. [Oracle list checks](../jobs/042_polar_combinations/innovation_results.md#remaining-error-after-dec-39-and-dec-38) · [Soft-output study](../jobs/042_polar_combinations/paper_soft_results.md) · [Implementation clock](../jobs/042_polar_combinations/native_results.md)

In the final crossed full-trajectory comparison, the fixed 997811–997822 and 997823–997834 groups were observed under both energies. At 0.25 dB the exact restricted count box of DEC-38/39 output disagreements cut 24/10 misses to 20/7, at 1.93/1.95 times the single DEC-38 reference. Selecting one whole action by physical score had identical misses and five fewer false copies. At 0.5 dB both controls tied DEC-39 at 8/4 misses. One first-cohort seed panel is also the separate twelve-geometry two-energy ordering check. [Frozen criteria and shared cost](../jobs/042_polar_combinations/README.md#combining-the-two-registered-outputs-at-a-two-receiver-budget) · [Study readback](../jobs/042_polar_combinations/results.md)

## Study 041 — interference weighting and SCL repair, 23 November 2026

**DEC-37 and the simple scan.** The rate challenge ran on fresh paired cases 971001–971128 and 971129–971256. The incumbent missed 139/135 copies by cohort, the matched raw destination 135/127, weakest restoration 134/132, DEC-37 127/122 and always-paid signed restoration 124/117. DEC-37 spent 23+33 extra wide calls, improved 25 frames, regressed none, and reduced false counts by 20 for 0.74% more complete geometry-inclusive time. Twelve recoveries came from saturated fits. Six cold entry checks matched the ordered candidate lists and complete count actions. On the same 256 frames, allowing two raw SCL4096 queries with an intervening refit missed 98/97 and returned 67/82 false copies, for 3524.26 s versus 3446.23 s for terminal magnitude and 3471.86 s for DEC-37. This simple control saved 79 copies in 53 improved frames, with no harmed frame. The more elaborate routing rule tied it on cohort one and saved only one additional copy on cohort two. Separately, 972065–972128 tested scanning $\min(h+1,4)$ magnitude-ranked placements when $h>0$. The original one-slot finish, matched scan512, legal odd-XOR proposal and scan4096 gave 61/35, 58/35, 52/42 and 41/31 missed/false. The ordinary wide scan improved thirteen frames with zero regressions. Paired decoder-only time rose 687.74→712.18 s, with geometry supplied to all arms. All 64 standalone scan actions matched. The sparse candidate gate failed on excess false copies. These panels differ from the DEC-36 trials. [Rate, computation and scope](../jobs/041_polar_search/provisional_results.md) · [Scan and algebraic proposal](../jobs/041_polar_search/alternative_results.md) · [Catalogue](../framework/polar_catalogue.py)

**DEC-36, frozen complete comparison.** Each of 973001–973048 and 973049–973096 supplies 48 original balanced K100 geometries at 0.5 dB, with unknown placements and independent IID/noise draws. DEC-35 with terminal magnitude missed 124/68 copies by panel, its high-load native256 comparator 125/68 and DEC-36 51/56. Pooled false copies were 61/92/37 and geometry-inclusive seconds 1178.90/1356.74/1108.20. The cheaper-to-construct full-observation activity score gave 59/51 misses and 42 false copies. The held-versus-ordinary net 85 includes 70 on a single stall; removing it leaves 15. The paired frame bootstrap 95% interval for the count-PUPE saving is 0.010–2.469 percentage points. Bank floors reconciled to every miss. The separately declared 0.4 dB development screen failed its leave-best criterion against ordinary256, with 35 of 34 net saves on 975011. [Reproduction](../jobs/041_polar_search/README.md#reproduce-the-held-resource-receiver) · [All results](../jobs/041_polar_search/fold_results.md) · [Independent readback](../results/dec35_search_study/held_audit.json)

The [study index](../jobs/041_polar_search/README.md) groups the native-demapper, terminal-repair and affine-search trials. All use the original balanced 87-payload-bit/CRC16 encoder at K100 unless a population is labelled separately. In the native first-round comparison, each decoder received the same 105 magnitude-ranked unknown placements. Across 12 historical frames the ordinary128, ordinary256 and held-resource128 arms made 199/10, 229/12 and 278/1 correct/false first choices. Rotating the same variance estimates among coded chips gave 144/2. A three-atom replacement with the same means and variances gave 277/3. These are list choices before the subsequent physical cancellation and count readout. The separate 16-frame complete feasibility screen gave 15/12, 15/14 and 14/6 missed/false copies for ordinary128, ordinary256 and held-resource128. The ordinary128-plus-held and ordinary128-plus-wide unions gave 8/7 and 9/9; the one-frame advantage over the paid union missed its gate. [Mechanism and readbacks](../jobs/041_polar_search/fold_results.md) · [Complete-receiver declaration](../jobs/041_polar_search/chip_receiver_design.md)

## Reading the evidence

- **Algebra checks** verify finite identities/inequalities and exact endpoints, not an approximation's useful regime.
- **Structural audits** measure ranks, states or table sizes, not end-to-end runtime or physical PUPE.
- **Matched performance banks** evaluate native/learned receivers under their recorded contracts. Historical IID
  membership scores need the [metric correction](reports/07_polar_decoding_from_posterior.tex); distinct matched results remain interpretable
  where evaluated support/budget is unchanged.

Truth and exact posteriors supply evaluation labels only unless explicitly marked **oracle/reference-only**.
Generated JSON stays outside git. Prior temporary outputs may no longer exist; commands regenerate the panels.

## SCL-guided repair at B100 — 23 November 2026

[Study 040](../jobs/040_polar_repair/README.md) records the frozen constructions, full-message association, timing and decision gates. The 49 terminal queries reuse balanced seeds 7101–7228. Repair mechanisms on these same fits are paired comparisons. The separate occupied-placement confirmation uses all 128 seeds 7501–7628 and charges the existing complete magnitude prefix to every arm. Signed restoration and weakest-word restoration both saved two further copies on this panel. The false-output total fell by two. A different test at full fitted count had six development frames with genuine same-placement substitution headroom; the prespecified calibrated residual-correlation trigger fired zero times. [Occupied-word challenge](../jobs/040_polar_repair/bank_results.md) · [Full-fit gate](../jobs/040_polar_repair/guide_results.md)

Within the SCL search, preserved CRC/polar legality alone did not distinguish the missing word. On the terminal development queries, a single CRC-inverted interval admitted one true word across 271,788 distinct reconstructed candidates pooled by query. Ordinary4096 already found that word. A separate panel of 22 supplied two-user target contexts returned the same five targets under width 128 even when the exact companion waveform was subtracted. These are conditional discovery measurements. [CRC repair](../jobs/040_polar_repair/legal_results.md) · [Companion-sign experiment](../jobs/040_polar_repair/overlap_design.md) · [Two-bit and restart tests](../jobs/040_polar_repair/branch_design.md)

**Learned affine SCL.** On the 49 terminal development calls, intersecting the affine hull of the pre-CRC list with the CRC constraints retained 16 missing true frame/IDs. Five lay outside ordinary4096 in spaces of dimension 45–61. Reverse elimination makes the section searchable with width-128 SCL. Full affine, unanimous-bit plus CRC and CRC-only passes recovered 6/0/0 missing IDs, after identical input and readout checks. On fresh seeds 961001–961064, the complete two-pass arm missed 79/6,400 and returned 47 false copies; ordinary512 gave 79/46. The wide union gained one complete correct copy and lost one false copy versus ordinary4096, all on one frame, below its two-frame gate. The standalone receiver and two endpoint cold replays matched. [Design, table and measured work](../jobs/040_polar_repair/README.md#fresh-complete-receiver) · [Raw-data readback](../results/dec35_repair_study/legal/fresh_readback.json)

## DEC-35 paper experiment — 23 November 2026

[Job 039](../jobs/039_polar_paper/README.md) owns the runnable source, single-command PBS submission and analysis. The fixed-energy panel measured the receiver on both mappings. The new primary question is the required energy at 5% list PUPE on constant-amplitude packets. The two loads use 88/87 payload bits after the 12/13-bit pattern at K50/K100. Each seed is reused across energies within one load. The 6,656 energy/frame observations cover 512 independent geometries. The reducer reports count/list loss, false copies, operating-point uncertainty, threshold censoring and work. Separate detector sensitivity uses complex magnitudes in native ranking on the first 64 geometries at each load. [Curve design](../jobs/039_polar_paper/curve_design.md) · [Observation convention](../jobs/039_polar_paper/quadrature_design.md)

The separate matched-computation panel uses 128 additional independent flat K100 frames at .5 dB. Conventional SIC receives the registered continuation call budget and the measured wall-time budget. A second comparison holds the number of paid SCL128 calls at 210 for three complete actions. Conditional replay fixes the actual DEC-35 query schedule, queried pattern, list width and variance and changes the preceding fitted-interference numerator. It checks discovery, final count readout and retention of full words. This conditional readout and the autonomous complete receivers answer different questions. [Controls and advancement criteria](../jobs/039_polar_paper/control_design.md)

**Terminal confirmation.** Job 037 seeds 7501–7628 completed locally under the previously released design. Native CRC-SCL4096 searches one residual pattern when the fitted count leaves one slot. Reference, magnitude and folded selectors missed 198/186/185 of 12,800 copies and returned 117/110/109 false copies. Magnitude won 12 frames, tied 116 and lost zero. Folded beat magnitude on one. Shared-prefix total times were 1124.004/1132.026/1134.980 s. The independent audit reconstructed every eligible observation, checked ranks and refits, and matched eight cold receiver replays. The operator's previously queued run reuses the same seeds. The secondary Job 039 test charges this optional magnitude search on every flat-curve observation and reports paired 5% crossings. [Audit and commands](../jobs/039_polar_paper/README.md#local-verification) · [Flat secondary design](../jobs/039_polar_paper/terminal_design.md)

**Encoder control already complete.** On 64 separate paired B100/K100 frames at .5 dB, flat→balanced occupied-chip energies changed missed copies 292→226 for native SIC, 163→120 after rollback and 86→91 for registered DEC-35, each out of 6,400 users. The paired flat-minus-balanced 95% interval for DEC-35 was −0.313 to +0.141 percentage points. Keep energy balancing as a mapping control in this comparison.

**Retry allocation.** Two historical 128-frame panels tested unsigned physical displacement. A third 96-frame panel tested signed likelihood transport on old re-encoded CRC/polar hypotheses. Legal transport gained two IDs over folded activity across 19 eligible states, both later covered by the incumbent. In the subsequent complete trial, seeds 88001–88032, both receivers made 3,803 paid continuation calls, missed 48 copies and returned 37 false copies. A pattern-level audit checked all 735 calls in reordered blocks. The separate exact empty-list certificate reused zero of the 2,280 paid calls examined. [Panels, costs and gates](../jobs/039_polar_paper/retry_results.md) · [Certificate and finite checks](../jobs/039_polar_paper/retry_stability.md)

## Does fixed-support energy balancing help the complete B100 receiver? — 23 November 2026

**Encoder contrast.** The original polar/CRC generator, placements, packet energy, source, noise and receiver policy are paired. Flat energy assigns each occupied chip $1/N_c$. The balanced mapping rescales these same edges so every pattern has energy one and each resource receives total energy $P/n$ over the full bank. It requires no knowledge of the transmitted patterns. The physical signal changes on each arm. The receiver uses that arm's amplitudes for likelihoods and cancellation.

**Transfer from small B.** A new readback of Job035 reconstructed 196,608 archived outputs for native SIC and D2 across the original flat and balanced signatures. Each B/load/SNR/receiver/mapping cell has 256 frames on each of three geometries. At K26 the 4/10 dB native counts change from 9,461→8,367 and 4,129→3,448 at B12, and from 14,491→14,103 and 10,831→10,507 at B14, each out of 19,968 copies. Native improves in 26/32 and 30/32 pooled load/SNR cells respectively. The B12/K7/4 dB comparison goes the other way (214→229 out of 5,376 copies). D2 at B12/K26 improves at 4 dB (854→503), but loses six copies at 10 dB (85→91). D2 uses the calibration matched to each mapping. All 6,144 overlapping original-signature Job038 D2 predictions match the first 128 frames of the corresponding Job035 cells. The 54 production Job038 rows store D2 outputs only. The Job036 DEC-14 grid uses the balanced mapping only. The three geometry seeds recur throughout the grid. [Readback and source hashes](../results/polar_dec35_exploration_2026-11-11/paper_position/energy_balancing_lowB/results.json)

**Geometry.** Flat resource load is proportional to the number of candidate patterns covering that resource. For independent random supports the root-mean-square relative load variation is 33.1%, 16.5% and 8.38% at B12, B14 and B100. These are properties of $P,N_c,n$. The B100 original code has 512 distinct generator rows. Balancing reduces the expected squared inner product of two independent uniform words by about 0.70% on the six earlier B100 pilot placements. At the same time the expected sum of fourth powers of a packet's chip amplitudes rises by 0.713–0.719%. Balancing preserves the mean energy and changes both the resource loads and the amplitudes seen on collisions. The row-factor and pattern-normalizer representation reconstructs every B100 amplitude to within $7\times10^{-17}$ on these banks. It would store 38,192 factors instead of 4,194,304 amplitudes, with the physical indices still required. The receiver study times the existing explicit implementation. [Derivation and constraints](reports/08_polar_energy_geometry.pdf) · [Checked geometry](../results/polar_dec35_exploration_2026-11-11/paper_position/energy_geometry/readback.json) · [Geometry driver](../jobs/037_polar_tractable/diagnose_energy_displacement.py)

**Fresh B100 receiver comparison.** At .5 dB each of 64 previously unused seeds supplies a new placement bank, 100 IID complete messages and a new real Gaussian noise vector. Both mappings use 13 pattern bits, 87 coded payload bits, CRC16, $N_c=512$, $P=8192$, $n=30{,}000$ and known load/noise. Native SIC and ungated progressive rollback are the nested outputs of the usual registered DEC-35 run. Standalone native and rollback reproduce the preselected first and last outputs on both mappings. There were 43 excess pattern occurrences and zero repeated complete messages. All three outputs come from the observation. Count-PUPE uses actual returned multiplicities. [Frozen design](../results/polar_dec35_exploration_2026-11-11/paper_position/energy_balance_64/design.json) · [Complete results](../results/polar_dec35_exploration_2026-11-11/paper_position/energy_balance_64/main/summary.json) · [Driver](../jobs/037_polar_tractable/diagnose_energy_balance_confirmation.py)

| Receiver | Missed copies, flat → balanced | False copies, flat → balanced | Flat minus balanced PUPE, percentage points (paired 95% interval) | Frames better / tied / worse with balancing | Seconds including geometry, flat → balanced |
|---|---:|---:|---:|---:|---:|
| Native SCL128/SIC | 292 → 226 | 79 → 72 | +1.031 (−0.250, +3.109) | 23 / 23 / 18 | 298.3 → 320.1 |
| Progressive rollback | 163 → 120 | 73 → 71 | +0.672 (−0.469, +2.688) | 15 / 32 / 17 | 372.2 → 393.8 |
| DEC-35 count growth | 86 → 91 | 65 → 66 | −0.078 (−0.313, +0.141) | 13 / 37 / 14 | 474.9 → 494.0 |

Each arm uses 6,400 transmitted copies. The 50,000-resample intervals pair whole frames and are pointwise; all three Holm-adjusted two-sided sign-test $p$-values are 1. The best single frame accounts for 57 of 66 net saved copies at native and 59 of 43 at rollback. Dropping that frame from each comparison leaves +9 and −16 copies respectively. At DEC-35, dropping any one frame leaves a net loss of 2–8 copies with balancing. Native and rollback times charge their prefixes from the same execution. The full times include construction of each geometry and amplitude map. Mapping-specific preparation totals 24.8 s flat and 54.7 s balanced over the 64 geometries. For a deployed bank this cost is reusable. Full DEC-35 decoder time after setup totals 440.2 s flat and 429.4 s balanced. Generation, statistical readback and independent audits are separate.

On the same physical draws, moving from native to DEC-35 recovers 206 copies with flat amplitudes (+3.219 PUPE points, paired 95% interval +1.938 to +5.313) and 135 with balancing (+2.109, +1.641 to +2.641). Each comparison improves 54 frames and ties ten. The change in receiver gain across mappings is −1.109 points (−3.078 to +0.109). These secondary contrasts establish that the receiver gain persists on the constant-amplitude encoder used by the paper's K100 configuration. A required-energy comparison still needs a curve at the 5% target. [Secondary design](../results/polar_dec35_exploration_2026-11-11/paper_position/energy_balance_64/receiver_contrast_plan.md) · [Frame-paired receiver contrasts](../results/polar_dec35_exploration_2026-11-11/paper_position/energy_balance_64/receiver_contrast.json)

**First detection and later cancellation.** Balancing changed the membership of the first 105-pattern queue on 62/64 frames. The flat and balanced queues contained 5,157 and 5,171 transmitted copies, and the first SIC round accepted 1,046 and 1,062 correct full IDs, plus 15 and 17 false IDs. On the dominant frame (924132), first-round true accepts were 15 flat and 14 balanced. At native completion the same frame missed 62 versus 5 copies, at rollback 59 versus zero, and at DEC-35 just 3 versus zero. Thus the large difference on that frame developed after initial decoding. Many different trajectories reach similar final aggregate accuracy. The full DEC-35 outputs had 6,287 correct copies in common, 27 unique to flat and 22 unique to balanced. The independent readback regenerated 128 observations and native residuals, rescored 384 actions and verified the paired statistics. [First-round identities](../results/polar_dec35_exploration_2026-11-11/paper_position/energy_balance_64/first_pass.json) · [Independent audit](../results/polar_dec35_exploration_2026-11-11/paper_position/energy_balance_64/audit_result.json)

**A constant-amplitude control if placement design is reopened.** With $4{,}194{,}304$ incidences on $30{,}000$ resources, exact equal degrees are impossible. A bank with 24,304 degrees of 140 and 5,696 of 139 attains the smallest possible relative load variation (0.28052%) with unit-energy flat packets. To minimize support changes, assign the high targets to the largest present degrees; the sum of positive degree surpluses is a lower bound on the number of edges to move. It is attainable even with distinct patterns. For surplus resource $a$ and deficit resource $b$, the current degree of $a$ exceeds that of $b$. More patterns contain $a$ alone than $b$ alone, so swapping $a$ to $b$ in at least one pattern gives an unoccupied pattern. Each such move preserves packet weight and reduces surplus by one. Exhaustive enumeration confirms the count on all 120 labelled three-pattern banks of two-element subsets of four resources. On the six B100 pilot banks the minimum is 137,108–137,703 of the 4,194,304 incidences (3.27–3.28%). Re-sorting a changed physical support can reassign multiple polar coordinates. This proposed control would change the overlap structure and needs its own physical receiver trial. Regular LDS precedes this application. [Regular sparse NOMA](https://arxiv.org/pdf/1705.03326) · [Finite check and counts](../results/polar_dec35_exploration_2026-11-11/paper_position/energy_geometry/readback.json)

**Prior work and interpretation.** In low-density spreading, Asgharimoghaddam, Kaleva and Tölli derive the two energy margins in equations (16a,b) for a deterministic equivalent of fading ergodic mutual information. Equal powers and path losses give the unweighted row sums. Diamond and Boyd describe fixed-matrix two-sided equilibration. Liu, Xiao and Mheich vary the magnitudes of individual sparse spreading coefficients on a given graph for product distance, permitting unequal user energies. The direct ODMA–polar reference uses a single power at K100 and applies a scalar to each word in its higher-load power classes. These are precedents for the objective, algorithm and coefficients. Our contribution here is the finite ODMA–polar measurement with the fixed mask and complete decoder. [Sparse-uplink energy margins](https://arxiv.org/pdf/1911.11540) · [Equilibration, §3.1](https://web.stanford.edu/~boyd/papers/pdf/mf_equil.pdf) · [Weighted LDS, §III](https://arxiv.org/pdf/1909.11379) · [ODMA–polar, Table I](https://doi.org/10.1109/LWC.2024.3359270)

## DEC-35 application boundary and prior work — 23 November 2026

For sporadic short-packet uplinks, several devices can share one codebook and transmit simultaneously. A gateway seeks the packets, with the same payload allowed twice. DEC-35 can recreate the physical contribution of a complete candidate, change its integer count and decode again from the resulting residual. Sparse ODMA placements make those updates cheap. The reference is synchronized, real additive white Gaussian noise with known active count and known signal amplitudes. A dense spreading code can also specify a waveform for each packet. Its candidate generator, channel metrics and construction costs need separate measurements. In fading, two copies of one word can arrive with different complex gains, so a count alone does not determine what to subtract. A sourced receiver would also need its user-specific codebooks, activity constraints and identities.

**Prior work.** Özates, Kazemi and Duman already combine absolute-value pattern detection, polar list decoding, CRC and repeated cancellation on the Gaussian MAC. Their K100 comparison uses 100 message bits, 13 pattern bits, length 512, CRC16, list 128, 30,000 channel uses and one power class. Their curve reports energy at 5% PUPE. The K100 magenta marker in Fig. 3 reads approximately 0.4 dB (graphical estimate). Pradhan et al. already repeat single-user polar list decoding on the residual with random spreading and an MMSE front end. Li et al. feed bitwise polar soft information into activity detection and decoding under a MIMO model. Earlier CCS work also couples distinct inference stages. [ODMA–polar](https://repository.bilkent.edu.tr/server/api/core/bitstreams/8f945603-60c8-4ac2-bbf3-ce194fce9025/content) · [Random spreading](https://arxiv.org/abs/1911.01009) · [Soft-output ODMA](https://arxiv.org/abs/2608.28085) · [CCS–AMP and belief propagation](https://arxiv.org/abs/2010.04364)

Joint fitting has closer precedents than plain SIC. Vem et al., Eq. (7), search a thresholded candidate set for the combination of spreading indices that best explains a received sub-block. CHIRRUP alternates structured chirp discovery with a joint least-squares fit of the components found so far. Adaptive CRC-aided SCL also predates this receiver. The CRC/polar fixed first output for an even-weight CRC polynomial is explicitly described in prior work. For DEC-35 the proposed distinctions concern the *complete-message integer counts*, treatment of still-undiscovered packets, and the resulting feedback into affordable discovery. The particular use of a common signed prefix alongside all magnitudes to place a final deep query is a separate hypothesis. The cited mechanisms and the experiments give no basis for historical priority of the whole design. [Vem et al.](https://avinashvem.github.io/unsourcedma.pdf) · [CHIRRUP](https://ora.ox.ac.uk/objects/uuid%3Aee7f12d1-21ab-4fa4-bdfc-c09f36e77cc4/files/mabddf9dfea9afeba6c5cd1e7ad5daf2d) · [Adaptive SCL](https://arxiv.org/abs/1208.3091) · [CRC/polar fixed output](https://patents.google.com/patent/US11196444B2)

**Which algebra transfers.** Let a prescribed bank contain messages with IID source probabilities $p_i$, let $c_i$ be their counts, $q$ the total source mass outside the bank and $h=K-\sum c_i$. The exact prior for these bank counts is $K!q^h\prod_i p_i^{c_i}/(h!\prod_i c_i!)$. For $h>0$, moving a copy from outside to a bank word $j$ therefore multiplies the prior by $h p_j/[q(c_j+1)]$. This is the prior factor in an addition test. The observation likelihood must also favor replacing one unknown waveform by that particular packet. Conditional on those counts the remaining $h$ waveforms are independent draws from the outside source. Their exact summed contribution gives a generally expensive mixture likelihood. The implemented uniform-source count fit retains the factorials and exact in-bank waveforms, uses the outside mean and a scalar variance, and selects locally improving moves. This provides a cancellation estimate. The exact count-PUPE Bayes action would require count-tail probabilities. In a six-word nonpolar check with dense and sparse waveforms, unequal energies and two source laws, 184 distinct count cells, 1104 joint density comparisons and 1440 complete-state swap scores agree with ordered-tuple enumeration to $7\times10^{-15}$. Under the original uniform 100-bit model, the union bound on a repeated complete message among 100 users is $\binom{100}{2}/2^{100}<4\times10^{-27}$. The probability of a repeated 13-bit pattern is about 45.5%. Integer counts maintain the correct model; observed B100 benefits concern identifying and cancelling distinct messages. The finite check establishes algebraic transfer; decoding gains on another code require a separate experiment. [Finite design](../results/polar_dec35_exploration_2026-11-11/paper_position/transfer_design.md) · [Readback](../results/polar_dec35_exploration_2026-11-11/paper_position/transfer_check.json)

**How strong is the full-receiver comparison?** On 7301–7428 rollback misses 545/12,800 versus 258 for count-growth DEC-35, with 140→125 false copies. Gains occur on 41 frames with 87 ties and no regression. The local native SIC aggregate bounds are 785–828 misses. These are matched observations under the balanced encoder at .5 dB. For count growth alone, 270→258 misses arise from +3 and +9 on two frames. The paired frame standard error for its 0.09375 percentage-point reduction is 0.07394 points. On the earlier 32-frame equal-total-call comparison, the legacy and all-bank receivers cost 342.368/343.027 s and miss 109/79 copies. One stall contributes 31 against 30 net; allowing the accumulated IDs to influence the refit also changes future SCL inputs. The physical observations, seeds and controls are detailed in the [verified frame readback](../results/polar_dec35_exploration_2026-11-11/paper_position/receiver_evidence.json).

**Can the count fit be irreversible?** Suppress decrement and exchange moves in the first and all subsequent bank fits from the same saved rollback; keep the original addition gains, full bank, SCL query policy, termination and support completion. On 59 of 128 trajectories every winning move was already an addition, which certifies the same downstream action by induction. All 69 divergent branches were run. In the strict-growth policy the add-only version misses 302 copies with 154 false, compared with 258 and 125 for the reversible version. Twenty-eight frames improve, 99 tie and one loses one copy. Removing the best frame leaves 39 saved. Reversible fitting makes 16,876 actual continuation calls vs 15,771. On frames with more, equal or fewer actual calls it saves 38, three and three copies, respectively. These are groups defined after execution. With the earlier conditional-fourth stop, misses are 309→270. The growth-panel bank-floor difference accounts for 30 of the 44 saved copies and excess above the floor for 14; the two terms summarize final actions along different discovery paths. Original trajectories inherit the earlier physical audit; verification on the new branches checks all 11,025 LLR/association occurrences and 203 refits. This retrospective ablation measures the consequences of a move restriction under the original budget policy. Equal realized compute needs its own control. [Ablation](../results/polar_dec35_exploration_2026-11-11/paper_position/add_only/summary.json) · [Audit](../results/polar_dec35_exploration_2026-11-11/paper_position/add_only/audit.json) · [Realized work](../results/polar_dec35_exploration_2026-11-11/paper_position/add_only/work_comparison.json)

**Paper-scale single-power pilot.** The same six independent frame-zero draws, 923101–923106, enter every SNR and both mappings. Both encoders use unit packet energy and the same polar/CRC code and ODMA placements. One uses constant amplitudes on occupied chips and one uses the original resource balancing. The native comparator returns its actual accepted IDs. All four arms score both published list membership and multiplicity-aware count misses. The two metrics coincide on these draws. Each column has 600 transmitted copies per SNR. [Frozen design](../results/polar_dec35_exploration_2026-11-11/paper_position/benchmark_pilot/design.json) · [Complete pilot](../results/polar_dec35_exploration_2026-11-11/paper_position/benchmark_pilot/main/summary.json)

| $E_b/N_0$ | Constant native misses | Constant DEC-35 misses | Balanced native misses | Balanced DEC-35 misses |
|---|---:|---:|---:|---:|
| 0 dB | 504 | 474 | 496 | 473 |
| .5 dB | 36 | 16 | 23 | 15 |
| 1 dB | 12 | 8 | 14 | 8 |

At .5 dB, on constant amplitudes, the framewise savings are 0/2/4/4/8/2. False outputs fall 8→6. Times including geometry are 49.44→45.92 s; the native comparator uses ordinary SCL and the registered DEC-35 uses its optimized native provider. Times on constant amplitudes at 0 and 1 dB rise 42.00→45.06 and 26.13→32.47 s. Independent gains on more frames near the crossing, an equally optimized SIC control, and measured energy at target error are needed for the performance–cost comparison. Six frames and this grid cannot resolve a dB advantage over the published curve. The real BPSK observations and absolute-value detector, reliability ordering, CRC convention and numerical list ordering define the local reproduction. In particular, magnitudes of real and complex noisy samples need not give the same pattern ranking.

The independent audit reconstructs all 36 observations, checks 72 count and list actions and 36 native residual hashes, and directly replays the two preselected constant-amplitude native endpoints at .5 dB. The simulation took 445.62 s and the audit took 21.00 s. [Pilot audit](../results/polar_dec35_exploration_2026-11-11/paper_position/benchmark_pilot/audit_result.json)

Reproduction on the frozen workspace uses `uv run python jobs/037_polar_tractable/diagnose_paper_gmac_pilot.py --out /path/to/new-directory`. An existing source-matched preflight and the declared six seeds are required. A rerun of these seeds measures reproducibility.

## DEC-35: broader algebraic exploration — 11 November 2026

The user has reopened the pathway beyond the completed improvement phase below. [Report 9 Entry BH](reports/09_polar_bayesian_approximations.tex) records the new operations and boundaries. The root `results/polar_dec35_exploration_2026-11-11/` separates finite algebra, saved-context development and any subsequently licensed fresh receiver test. No single success or scoped failure completes this broader goal.

**Frozen-subtree computation.** `framework/polar_fast_scl.py` implements the established exact-log rate-zero collapse, with finite tests in `tests/polar_fast_scl_test.py`. A frozen three-round alternating replay of all630 raw128 queries from6501–6504 reproduces every ordered list, maximum metric discrepancy2.84e-13, and setup-plus-kernel time ratio.618774. `rate_zero/development/design.json`, `replay.py`, `source_freeze.json`, `reconstruction.json` and `summary.json` retain the protocol and evidence. The real-arithmetic identity is distinct from finite floating tie behavior.

The separately declared fresh16-frame complete-receiver comparison6701–6716 then passes every gate. Native-only replacement reduces total time including geometry181.111860→138.426283s (23.57%), preserving all native lists, full receiver banks/count moves/actions/stops and original caller inputs. Both receivers have74/1600 misses,19 false outputs and a74-copy bank floor. They both enable exact query reuse and terminal completion; rollback512 and continuation128 remain unchanged. Separate recorded native replay costs189.171s, with maximum metric difference6.82e-13. Total study494.440s/552.0MB includes this audit. The [design](../results/polar_dec35_exploration_2026-11-11/rate_zero/receiver/design.json), [preflight](../results/polar_dec35_exploration_2026-11-11/rate_zero/receiver/pre_main.json), [outcome](../results/polar_dec35_exploration_2026-11-11/rate_zero/receiver/main/summary.json) and19 frozen source copies retain the complete evidence. All76 focused post-integration tests pass. This is a cost saving against the repository implementation, not new decoding capability or a matched comparison to optimized published software.

```python
counts, meta = run("DEC-35", scenario, memoize=True, complete_support=True, native_rate_zero=True)
```

```bash
uv run python jobs/037_polar_tractable/diagnose_native_rate_zero.py --out results/polar_dec35_exploration_2026-11-11/rate_zero/receiver/reproduction
```

The latter requires the frozen `receiver/pre_main.json` and unchanged source versions, and a fresh output directory. Both complete receivers run independently in alternating order; the wrapper's setup is inside its measured call. Source generation and separate replay audit are not charged as deployable receiver work.

**Repetition constituents beyond rate-zero — 12 November.** `framework/polar_repetition_scl.py` adds only the established repetition-node operation ([SSCL, Eq.10a](https://arxiv.org/html/1701.08126)). If all subtree inputs except the last are frozen, the two legal outputs are the all-zero and all-one vectors, with completed metrics `PM + sum_i log(1+exp(-(1-2b)*alpha_i))`. No branching or reordering occurs before that last bit. Keeping incoming-parent order, bit0 thenbit1, therefore preserves the same single stable prune in real arithmetic; full input reconstruction and the terminal CRC check remain unchanged. The [algebra/census](../results/polar_dec35_exploration_2026-11-11/repetition/algebra.json) verifies98 exact metric identities and972 mixed-parent stable-pruning cases, including85 tied parent sets. The actual b87/CRC16/N512 tree has19 maximal repetition nodes. Beyond rate-zero, recursive calls fall311→227, path-row visits34585→26335 and logaddexp entries247861→234216; all103 branching sorts remain. These are operation counts, not measured runtime gains.

The [finite floating audit](../results/polar_dec35_exploration_2026-11-11/repetition/finite_full.json) records **17 ordered-list differences in1275 cases, including two first-candidate changes**, with no support differences and maximum same-word metric change3.55e-15. All17 complete discrepancy records are retained; no tie repair or fallback was added. Thus universal floating output equivalence is false. Nine focused provider/wrapper tests and a repeated-message complete smoke pass. The separately frozen [development replay](../results/polar_dec35_exploration_2026-11-11/repetition/development/summary.json) uses all630 previously paid6501–6504 contexts for three alternating rounds: zero ordered differences, maximum metric discrepancy2.84e-13, and setup-plus-query time14.981617→13.606984s, ratio.908245 (9.1755% saving), passing its5% gate. The [stored-result audit](../results/polar_dec35_exploration_2026-11-11/repetition/development/audit_review.json) reconciles ten sources,12 inputs and all1890 paired query timings. Repeated rounds are computational measurements, not independent population evidence.

The [fresh receiver declaration](../results/polar_dec35_exploration_2026-11-11/repetition/receiver/design.json) then fixes16 new IID frames6901–6916/frame0 under the original balanced B100/b87/CRC16/Nc512/P8192/n30000, K100, .5dB, known-K/noise contract. The reference already uses native rate-zero, exact query reuse and terminal completion. `framework/polar_native_repetition.py` changes only native SCL128; rollback512 and continuation128 retain their original constructors. Both complete receivers execute independently in alternating order, with geometry charged to each and wrapper preparation inside its measured call. The [complete outcome](../results/polar_dec35_exploration_2026-11-11/repetition/receiver/main/summary.json) passes every prospective gate: geometry-inclusive time131.729936→125.664072s, ratio.953952 (**4.60477% incremental saving**), and candidate faster on16/16 frames against required3% and12/16 gates. Both recover1581/1600 copies, with19 misses,13 false copies,1594 output copies and a19-copy bank floor. Native ordered lists/actual input bytes, full banks/count fits/actions/stops and caller inputs all agree; maximum native metric difference is4.55e-13.

Separate instrumented native replays cost137.512s and are excluded from deployable receiver time. The complete study takes380.034s with527.1MB peak RSS. The [independent stored-outcome audit](../results/polar_dec35_exploration_2026-11-11/repetition/receiver/audit_review.json) verifies24 frozen sources,21 evidence files,8829 native query pairs,2205 continuation pairs, complete semantic signatures, multiplicity metrics and every timing gate without rerunning geometry or SCL; its stored-record review costs.083s. This is a bounded computational gain over the repository's already optimized reference, not new discovery or a matched published-software comparison. Both arms retain terminal completion's false-output tradeoff. Do not compound this percentage with the earlier23.57% result from a different panel, or discard the finite tie counterexamples. The broader research goal remains active.

DEC-35 exposes this as an explicit alternative to `native_rate_zero=True`:

```python
counts, meta = run("DEC-35", scenario, memoize=True, complete_support=True, native_repetition=True)
```

The repetition provider already includes rate-zero collapse; supplying both native options is rejected. It requires `memoize=True` and `complete_support=True`, and the registered default remains unchanged. All77 focused post-integration tests pass in1.562s.

```bash
uv run python -m unittest tests.polar_repetition_scl_test tests.polar_native_repetition_test
uv run python results/polar_dec35_exploration_2026-11-11/repetition/replay.py --out results/polar_repetition_query_reproduction
uv run python jobs/037_polar_tractable/diagnose_native_repetition.py --out results/polar_native_repetition_reproduction
```

Use fresh output directories with the preserved source-matched passing preflights and cached evidence; run comparative timing sequentially. Replaying these seeds reproduces the same evidence. `repetition/algebra.py` and `finite.py` also regenerate their checks, but exclusively create result files: copy them into a fresh sibling directory under the same experiment root before execution to preserve the originals. The complete-receiver driver retains source/design/evidence hashes, per-frame costs and separate native traces.

**Repetition at all decoder stages — audited development and fresh confirmation.** Explicit constructor factories in progressive rollback and count feedback permit the same verified constituent operation at rollback SCL512 and continuation SCL128. Their defaults remain original `PolarCode`; native-only profiles keep their previous scope. The interface revision and optional, default-false fourth-block flag are separately versioned: old source copies/manifests remain preserved, default trajectories are verified against them, and the fourth-block flag is disabled throughout this computational comparison. [Interface review](../results/polar_dec35_exploration_2026-11-11/repetition/stage_extension/interface_review.json) · [Before-source records](../results/polar_dec35_exploration_2026-11-11/repetition/stage_extension/interface_before.json)

The [saved-context development](../results/polar_dec35_exploration_2026-11-11/repetition/stage_extension/development/summary.json) captures all 512 rollback and 1876 actual continuation calls from the already paid 6901–6916 histories. Three alternating rounds give 7164 paired calls, zero ordered-list differences and maximum metric discrepancy 6.25e-13. Setup-plus-kernel time falls 124.587354→77.000163 s, ratio .618042; stage ratios are .690647 for rollback and .565917 for continuation. This passes the fixed 15% pooled saving and neither-stage-slower gates. Capture costs 127.155 s separately; repeated timings are not additional population evidence. The [independent audit](../results/polar_dec35_exploration_2026-11-11/repetition/stage_extension/audit/outcomes.json) verifies 25 sources, all 96 stage/frame/round records, candidates, metrics and cost sums. A separate 255-case list512 finite study retains 18 ordered differences, including three first-candidate changes, with no support differences; these do not replace or erase the earlier 17/two counterexamples.

The [fresh complete-receiver test](../results/polar_dec35_exploration_2026-11-11/repetition/stage_extension/receiver/main/summary.json) then uses untouched seeds 7001–7016/frame0 under the same original B100/K100/.5dB IID contract. Both arms already use native repetition, exact memoization and terminal completion; only the candidate also substitutes repetition in rollback and continuation. Geometry-inclusive time falls **123.482799→106.815055 s (13.4980%)**, faster on 16/16 frames, passing the 3% and 12/16 gates. Both have 1508 matched copies, 92 misses, 12 false copies, 1520 outputs and a 92-copy bank floor. Every recorded native/rollback/continuation input byte string and ordered list, complete receiver signature, count fit and caller input agrees; maximum metric discrepancy is 4.55e-13. Separate full instrumented replays cost 197.709 s; total study time is 415.431 s. The [parent independent stored audit](../results/polar_dec35_exploration_2026-11-11/repetition/stage_extension/receiver/audit_review.json) reconciles 27 sources, 146 evidence files, 8244/512/2048 stage query pairs, 56 fits/50 moves and all cost gates in .197 s, without another channel or decoder run. This is an additional measured computational gain on its own panel, not a percentage to compound with previous panels or new discovery capability.

```python
counts, meta = run("DEC-35", scenario, memoize=True, complete_support=True, all_stage_repetition=True)
```

The registered `all_stage_repetition` Boolean requires both accompanying options and is mutually exclusive with either native-only provider flag. DEC-35's original default, three-block budget and 2000-move cap remain unchanged. The subsequent 77 focused integration tests pass in 2.440 s. No hidden tie repair or fallback is introduced.

```bash
uv run python jobs/037_polar_tractable/diagnose_stage_repetition.py --captured results/polar_dec35_exploration_2026-11-11/repetition/stage_extension/capture --out results/polar_all_stage_kernel_reproduction
uv run python jobs/037_polar_tractable/diagnose_all_stage_repetition.py --out results/polar_all_stage_receiver_reproduction
```

Use fresh output directories with the exact frozen source versions, passing preflights and captured evidence. Later constructor/default revisions are not silently treated as unchanged historical source. These commands reproduce existing evidence; they do not supply another independent confirmation.

**Persistent count hypotheses.** The [driver](../jobs/037_polar_tractable/diagnose_persistent_count.py) uses all64 already-completed frames6501–6532/6601–6632 as development contexts. The [declaration](../results/polar_dec35_exploration_2026-11-11/persistent/development/design.json) freezes one observation-selected historical lower-bound pin and five arms: persistent32, one-query32, unrestricted historical32, extra terminal12832 and terminal51212. Historical branches see only the contemporaneous bank; final reconciliation sees the complete primary/branch union. OriginalK, observation and full factorials are preserved. Common support completion applies to all arms and the baseline. The27 eligible frames determine actual work; no event triggers no branch in every arm. Advancement requires at least two distinct new retained true IDs absent from all control banks across two frames, two fewer aggregate misses than each control and baseline, completed fits and the count cap. Every branch call and shared selection cost is charged; old complete-receiver times are not mixed into a new timing claim.

```bash
uv run python -m unittest tests.polar_fast_scl_test tests.polar_persistent_count_test
uv run python jobs/037_polar_tractable/diagnose_persistent_count.py --out results/polar_dec35_exploration_2026-11-11/persistent/development
```

The driver requires matching declaration, passed preflight and source/data hashes, and refuses existing output artifacts. For reproduction, use a fresh output directory containing the frozen declaration/preflight and the corresponding source versions. Labels enter physical verification and observer metrics only. Results on these reused frames are not an independent population confirmation.

**Other finite operations.** `algebra/check_operations.py` verifies exact source-category collapse, outside covariance and a constructed two-copy local barrier. `pair_block_identity.py` checks550 block increments and75 normalized conditional laws. Exact covariance still leaves Gaussian shape error; conditional normalization does not recover the missing joint posterior. `sparse_llr_census.json` bounds partial-SCL reuse opportunity at1.362s of121.193s saved continuation decoding across64 frames, before overhead, so a complex reuse engine is not advanced. A dimension15 legal final polar/CRC subtree remains a separately gated candidate-generation lead, not a decoder result.

### Development outcomes and next gates — 12 November 2026

The persistent construction fails both scientific gates. All64 frames complete; the baseline and each historical branch have139 misses/44 false copies. Persistent864 queries produce no new full ID:853 return no CRC-valid candidate, and all returned IDs already belong to the primary bank. There are836 changed local contexts, so this is more than a duplicate-query explanation. Its13.553s supplemental cost is charged. The [independent audit](../results/polar_dec35_exploration_2026-11-11/persistent/audit/outcomes.json) verifies13 sources,6384 encoded bank words,365 fits,166 moves/531 states,3780 contexts,432 SCL replays and384 completions, maximum gain error3.70e-11. Park this fixed event selector/lower-bound/window; do not broaden it after the failed gate.

The controls finish at120 misses/44 false copies (terminal128,13.747s supplemental) and129/43 (terminal512,13.321s). [Causal attribution](../results/polar_dec35_exploration_2026-11-11/persistent/audit/causal.json) distinguishes two wider-list starts on6526/6618 at exact previously queried128 inputs, a subsequent6526 cancellation follow-up, and continuing6624 discovery. The19-copy terminal128 gain is entirely6624, whose last primary sweep already found and accepted12 true IDs before reaching its cap. These are development controls, not a fresh gain or a reason to reclassify the failed pin.

The frozen [pair/covariance opportunity pass](../results/polar_dec35_exploration_2026-11-11/algebra/opportunity/summary.json) evaluates153 chronological refit endpoints. At all104 eligible endpoints, the fixed pair rule immediately undoes its first forced move; no positive bridge or window is licensed. Across1,017,761 covariance-corrected neighbors, none becomes positive beyond the error envelope. Largest corrected gain−.268610 is far from the1.79e-6 maximum envelope; the current log-weight correction is not identically zero. These stop the specified rule and covariance substitution at these optima, not all count-block searches or interference models.

The CRC [checkpoint gate](../results/polar_dec35_exploration_2026-11-11/crc_tail/opportunity/summary.json) passes as necessary headroom only. Its281 supplied-target query occurrences deduplicate to270 LLR inputs; all instrumented final lists and metrics exactly match ordinary decoding. Six omitted true IDs retain their72-bit prefix on6506(four),6521(one),6527(one), with none on the second32-frame panel. This licensed the separately declared exact legal-tail test below; the checkpoint result alone is not a receiver claim.

The one-interferer [census](../results/polar_dec35_exploration_2026-11-11/algebra/one_outside_census.json) finds1347 unique pattern/LLR contexts at h2 on17 frames, with21 unreturned bank-omitted target IDs across13 frames. Tiny source-marginal/LLR checks, including constant coordinates and bank exclusion, pass to1.78e-15; an explicit joint/product discrepancy records lost nuisance dependence. This licensed the all-eligible-context mechanism test below, not a claim that exact scalar marginals solve joint interference. Opportunity and independent-audit elapsed costs remain separate from controlled receiver comparisons.

### Completed conditional tests and structural exclusions — 12 November 2026

**One-outside scalar bit metrics fail.** The [declaration](../results/polar_dec35_exploration_2026-11-11/one_outside/design.json) retains all1938 logical raw h2 contexts on17 saved frames. `framework/polar_one_outside.py` computes each resource's exact one-message source mixture over every unknown ODMA pattern, with the actual balanced amplitudes and constant polar character. Every distinct historical bank ID is removed once. Its LLR is the density ratio at raw residual minus/plus the target amplitude, without subtracting the outside mean again. Multiplying these scalar terms discards the nuisance word's common pattern/code dependence; the uniform complement is a fixed-state source law, not its observation-conditioned posterior. Repeated messages remain legal. All returned complete IDs enter a terminal bank union followed by the common free count fit and support completion.

The [main outcome](../results/polar_dec35_exploration_2026-11-11/one_outside/summary.json) fails both scientific gates: baseline, ordinary128 and marginal128 each have26 misses/22 false copies, while Gaussian512 has25/23. Marginal128 produces exactly the same ordered complete-ID list as ordinary128 on every logical query, hence no new ID of any kind. Private exact-input caches make1347/1538/1347 actual calls respectively; the marginal key includes raw bytes, pattern and full historical bank law, so the earlier1347 Gaussian-key census was not imposed on it. Supplemental costs including common context reconstruction are19.156/44.990/47.851s; geometry/source reconstruction17.119s is separate. The study takes128.362s/624.2MB. All fits and count caps pass. The [independent audit](../results/polar_dec35_exploration_2026-11-11/one_outside/audit/outcomes.json) verifies13 sources,1719 encoded bank words,83 fits/37 moves,5814 contexts,177 selected SCL replays and177 actual-source scalar histograms. This stops the specified h2 product-bit-metric construction on these saved histories; no fresh receiver phase, wider list or broader mixture-family conclusion follows.

**Distinct exterior conditioning also fails its verified gate.** The [new declaration](../results/polar_dec35_exploration_2026-11-11/exterior_magnitude/design.json) uses the same1938 historical contexts, with no additional population claim. Under a fixed correct full-bank-count h2 hypothesis, recipient-exterior magnitudes have an exact folded-normal likelihood conditional on the one nuisance pattern, independent of its correlated polar/CRC payload signs. Correctness includes the bank IDs assigned zero copies: every remaining true copy must lie outside the historical bank. Normalizing all8192 pattern weights therefore retains information absent from the failed source-only metric, while the payload remains uniform within each pattern's bank complement. Same-pattern nuisance and repeated messages remain legal. The inside-support product still discards the common nuisance pattern/payload dependence; surplus cancellation or an unaccepted true message still in the bank violates the ideal source hypothesis.

`framework/polar_exterior_magnitude.py` uses only dyadic nodes disjoint from recipient support, avoiding floating subtraction of an overlapping full score; inactive mixture mass uses positive log sums, not1 minus active probability. Independent [finite review](../results/polar_dec35_exploration_2026-11-11/algebra/exterior_magnitude_review.json) checks1152 scalar densities, exact recipient erasure, concentrated inactive mass and explicit joint/product and wrong-cancellation counterexamples. Eleven provider/driver tests and source-matched preflight pass before large-context outcomes. Full global residual byte strings are interned exactly; the query cache also includes pattern and historical bank law.

The [main](../results/polar_dec35_exploration_2026-11-11/exterior_magnitude/summary.json) completes every frame and context, leaving26 misses/22 false copies versus26/22 for baseline/ordinary128 and25/23 for Gaussian512. Nine ordered candidate lists change, but the only new bank ID is false; the true bank floor remains26 and no exclusive true ID is retained. Actual calls remain1347/1538/1347. Supplemental costs are19.304/117.816/47.650s; geometry/source reconstruction17.506s is separate. Each frame has one distinct global raw state:17 full field/tree builds cost1.507s, while exterior exclusion/normalization and positive inactive sums cost26.220/42.570s within the86.742s mixture total. These nested counters are not added again. Maximum tree storage is67,043,328 bytes and interned global raw storage240,000 bytes/frame; study200.905s/702.4MB. No runtime-ratio gate was imposed; discovery and completed count improvement both fail. The [independent audit](../results/polar_dec35_exploration_2026-11-11/exterior_magnitude/audit/outcomes.json) passes all14 source bindings,64 original inputs,5814 arm contexts,1719 encoded bank words,83 fits/37 moves and68 completions, with177 selected SCL replays,59 direct all-pattern posteriors and177 positive source-mixture checks. Maximum weighted-LLR discrepancy is2.22e-15; its126.133s/806.5MB diagnostic cost is separate. Preserve this exact exterior operation without advancing the failed scalar-product decoder or introducing a wider query/list construction.

A separately frozen [post-audit observer profile](../results/polar_dec35_exploration_2026-11-11/exterior_magnitude/profile.json) covers every context without new SCL calls. Of1938 logical contexts,551 have surplus accepted copies,360 have correct accepted copies but a true remainder still inside the historical bank, and1027 satisfy the complete bank-count hypothesis. Exact global-byte/pattern/bank dedup gives1538 contexts, split402/352/784. All42 remaining-target occurrences give40 distinct target-law contexts, split11/7/22; the22 valid contexts span10 frames and are not independent population samples. Their true companion pattern mass has minimum/median/maximum.002405/.997114/.999999991, with rank1 in15/22 and worst rank20. Actual target/companion overlap is4/9/13 coordinates; LLR-change L2 norm is.656/1.316/1.588, with no sign flips. Saved target inclusion remains5/22 for both128 metrics and6/22 for512. Thus exterior pattern information is often present, but this product-bit metric does not turn it into additional target discovery. Complete true-codeword channel metrics are retained in the artifact and are not coded-word posterior probabilities. The profile costs28.154s/699.6MB separately; it changes no gate, query or construction. Its [declaration](../results/polar_dec35_exploration_2026-11-11/exterior_magnitude/profile_design.json), [source](../results/polar_dec35_exploration_2026-11-11/exterior_magnitude/profile.py) and [input freeze](../results/polar_dec35_exploration_2026-11-11/exterior_magnitude/profile_freeze.json) preserve the all-case scope.

**CRC-tail capability passes narrowly; its proposed cost bound fails.** On all270 declared supplied-target LLRs, the exact dimension15 legal tail evaluates32768 completions for each retained72-bit prefix and selects four globally using the complete prefix-dependent metric. [Stage2](../results/polar_dec35_exploration_2026-11-11/crc_tail/stage2_main/summary.json) returns six distinct omitted true IDs across three frames, including two absent from the full per-frame SCL512 candidate unions on6521/6527. This meets the frozen conditional gate. SCL512 returns21 and SCL4096 returns59; all six tail IDs also occur in4096. Charged setup/query/reconstruction costs are52.527/9.401/56.846s, so tail costs92.4% of4096 while recovering far fewer target IDs. Maximum full-code metric discrepancy is6.25e-13. These reused supplied-target cases establish conditional candidate capability, not count-PUPE improvement, observation-driven allocation or affordable complete receiver admission of always-legal candidates.

The separately frozen [parent-bound census](../results/polar_dec35_exploration_2026-11-11/crc_tail/bound_opportunity/summary.json) combines exact equal-character grouping with the maximum of17 individual frozen/CRC parity lower bounds and an explicit floating-arithmetic guard. Only125/34560 parent transforms are certifiably skippable(.3617%), versus the required50%; the grouped bound alone skips none. Every selected top-four parent remains admissible and all checkpoints match, so this is a cost-opportunity failure rather than an invalid bound. The [independent review](../results/polar_dec35_exploration_2026-11-11/crc_tail/bound_opportunity/audit_review.json) reconciles nine sources,275 inputs and270 contexts. Its15.289s rational-arithmetic census is diagnostic, not an optimized decoder runtime. No bound-based implementation or stronger-check sweep is triggered.

**Cheap CRC-only completion also fails on these contexts.** The [frozen census](../results/polar_dec35_exploration_2026-11-11/crc_tail/crc_only/summary.json) reuses the existing `diagnose_crc_constraints.constrained_list` operation: ordinary list128 payload decisions first, then forced appended CRC bits, exact complete scalar scores and top-four/full-payload ties, with the ordinary legal list retained. This transfers an old operation to later count-feedback residuals; it is not new algebra. All 270 saved inputs and 275 supplied-target units are included. **No omitted target retains its full 87-bit payload prefix**, so the cheap completion recovers none and fails both exclusive-discovery gates. The six earlier legal-N32-tail hits were already lost during the last fifteen payload decisions; merely forcing CRC after them cannot recover those paths. Guaranteed legal output is not a CRC detection or an observation-driven admission rule. Existing-provider work costs 3.686 s and checkpoint verification 3.578 s separately, without a comparative runtime claim. The [stored audit](../results/polar_dec35_exploration_2026-11-11/crc_tail/crc_only/stored_audit.json) reconciles ten sources, 67 inputs, 34,560 legal candidate rows and all target memberships/gates. This stops the fixed late-completion construction, not every earlier use of CRC constraints.

**Consistent max-log prefix scoring fails its capability gate.** `framework/polar_maxlog.py` replaces relaxed future log sums by their minimum channel energy, consistently through min-plus polar recursion and rate-zero/repetition constituents. It preserves visited constraints and terminal CRC legality, then restores the common scalar-channel constant on full-word metrics. It drops relaxed completion multiplicity; both versions still relax future frozen/CRC restrictions. Finite examples demonstrate both better and worse legal decisions, so this is neither dominance nor calibrated evidence. The [frozen comparison](../results/polar_dec35_exploration_2026-11-11/maxlog/development/summary.json) executes ordinary128, exact repetition128, max-log128 and ordinary512 on all 270 reused supplied-target contexts, rotating all 24 orders. Only one ordered list changes. Max-log recovers one omitted target on 6506, already present in the full per-frame512 control union; ordinary512 recovers 21. There are no exclusive IDs or frames, so the fixed two-ID/two-frame gate fails despite a passing cost gate: 1.296314 s versus exact repetition128's 1.960143 s, ratio .661336, including setup and full-ID association. The [independent stored audit](../results/polar_dec35_exploration_2026-11-11/maxlog/stored_audit.json) checks 17 sources, 67 inputs, 272 control artifacts and all 28 saved candidate rows by independent CRC/polar encoding, maximum full-score error 5.12e-13. No complete receiver, new population claim, width/scale sweep or automatic rate-one extension follows.

```bash
uv run python results/polar_dec35_exploration_2026-11-11/crc_tail/crc_only_census.py --out results/polar_crc_only_reproduction
uv run python results/polar_dec35_exploration_2026-11-11/maxlog/census.py --out results/polar_maxlog_reproduction
```

These require the preserved passing preflights, source versions and original conditional inputs; outputs must be fresh directories. They reproduce dependent, truth-selected mechanism evidence, not an observation-driven receiver panel.

**Qualify the pin failure by queue coverage.** The saved [coverage audit](../results/polar_dec35_exploration_2026-11-11/persistent/audit/pin_queue_coverage.json) separates two actually tested empty lists from one untested pinned context. The omitted targets on6507/pattern4058 and6623/pattern3167 were each queried at index0 under their true pin and not returned. The other6507 target, pattern6817, never entered the persistent or one-query fixed queue; its pinned conditional decode was not tested. This does not change the failed selector/window gate and does not justify saying every true-pin target failed decoding.

**Independent terminal union is structurally excluded under its proposed discovery gate.** Before any6801–6832 frame was generated, the [containment proof](../results/polar_dec35_exploration_2026-11-11/terminal_union/structural_obstruction.json) showed that independent128×32 and512×12 windows are exact prefixes of identical128×64 and512×24 controls. Their candidate union is therefore contained in the two control banks' union; a final count fit or completion cannot create an outside ID. Requiring IDs absent from both control banks is impossible for this configuration. Five finite tests verify prefix containment, old32/12 trace equivalence and complete-bank reconciliation. The draft is unfrozen, all32 reserved seeds remain unused, and no full-receiver claim follows. A later proposal step after reconciliation or a different allocation would require a new operation and prospective declaration. The overarching research goal remains active; these are bounded conclusions, not family exhaustion.

```bash
uv run python -m unittest tests.polar_one_outside_test tests.polar_crc_tail_test tests.polar_terminal_rescue_test
uv run python -m unittest tests.polar_exterior_magnitude_test
h2_replay="results/polar_one_outside_replay_$(date -u +%Y%m%dT%H%M%SZ)"
mkdir "$h2_replay"
cp results/polar_dec35_exploration_2026-11-11/one_outside/{design.json,preflight.json} "$h2_replay/"
uv run python jobs/037_polar_tractable/diagnose_one_outside.py --out "$h2_replay"
exterior_replay="results/polar_exterior_magnitude_replay_$(date -u +%Y%m%dT%H%M%SZ)"
mkdir "$exterior_replay"
cp results/polar_dec35_exploration_2026-11-11/exterior_magnitude/{design.json,preflight.json} "$exterior_replay/"
uv run python jobs/037_polar_tractable/diagnose_exterior_magnitude.py --out "$exterior_replay"
uv run python results/polar_dec35_exploration_2026-11-11/crc_tail/stage2.py --out results/crc_tail_stage2_reproduction
uv run python results/polar_dec35_exploration_2026-11-11/crc_tail/bound_census.py --out results/crc_tail_bound_reproduction
```

Use fresh output directories and the preserved source-matched passing preflights and input artifacts; each driver rejects reuse or mismatched sources. Run comparative timing sequentially. These commands reproduce development evidence and consume no new independent population. There is no authorized main command for the structurally rejected terminal-union draft.

### Current-residual scheduling: fixed development gate failed — 12 November 2026

The exact placement update is `s'=s+A_T.T @ (abs(r'_T)-abs(r_T))`, where `s=A.T @ abs(r)` and `T` contains changed physical resources. The [algebra/prior assessment](../results/polar_dec35_exploration_2026-11-11/algebra/current_residual_schedule_assessment.json) verifies 200 finite actual-code cases. One changed word touches about 72,000 reverse incidences but nearly all 8192 pattern priorities; it does not justify a sparse heap of a few affected patterns. Earlier progressive rollback already reranks eight-query batches, so current-residual ranking itself is not a novelty claim. The proposed role is allocation after actual unrestricted CountBank changes inside DEC-35's fixed 105-query block.

The [shadow census](../results/polar_dec35_exploration_2026-11-11/scheduling/shadow_main/summary.json) verifies all 9450 old contexts on 64 frames without new SCL calls. There are 79 within-block action changes on fifteen frames, 63 on 6506/6624; first allocation divergence occurs on fifteen frames. Its 1430 subsequent static-trajectory differences are not adaptive receiver outcomes. Direct scans/sorts take 1.550 s in the 76.613 s diagnostic. This licenses the [separately frozen development test](../results/polar_dec35_exploration_2026-11-11/scheduling/development_design.json), not a discovery claim.

`framework/polar_dynamic_schedule.py` recomputes all scores directly after actual count changes, preserving three 105-query blocks, one visit per pattern per block, SCL128, the original count objective, private exact-byte cache and no-new-ID stopping. Both arms start from the same verified paid rollback/bank and receive common terminal completion. The [complete corrected outcome](../results/polar_dec35_exploration_2026-11-11/scheduling/development_corrected/summary.json) gives static/dynamic 139/136 misses and 44/46 false copies. The three-copy aggregate gain is twelve recovered copies on 6506 and nine lost on 6624; the other 62 frames tie. All thirteen retained true IDs outside the static bank occur on 6506. The two-frame exclusive-discovery gate fails, as does the leave-largest-gain-out gate, which gives −9. No fresh receiver panel or score/budget variation is triggered.

Both arms make 9450 logical queries; actual calls fall 7633→7438. New continuation wall time, including terminal completion, is 102.252→100.615 s, while ranking costs .872→1.640 s. Native/rollback initialization is not rerun: its paid historical time and any mixed-time standalone estimate remain explicitly separate from newly measured complete-receiver runtime. Completed study time is 272.325 s. The first attempt stopped at a post-timing tuple-versus-JSON-list verification mismatch before a frame result was saved. Its source/preflight/error remain in `scheduling/development/`; [the correction record](../results/polar_dec35_exploration_2026-11-11/scheduling/serialization_correction.json) changes only comparison representation, preserves the provider/scientific design, adds a guard test and refreezes all 64 cases. The stopped attempt's aggregate time was not separately saved.

The [independent audit](../results/polar_dec35_exploration_2026-11-11/scheduling/audit/outcomes.json) verifies 64 physical frames, 6373 independently encoded complete IDs, 18,900 full-LLR contexts, all 9450 dynamic unvisited current-score maxima, 310 fits/248 moves, 180 visited-once blocks, private caches and 128 completions. All 743 deterministic SCL replays pass, maximum direct physical-objective error 3.70e-11. Its 84.924 s is concurrent diagnostic work, excluded from comparative receiver costs. Eleven corrected finite tests pass. This closes the specified greedy allocation construction, not adaptive scheduling in general.

```bash
uv run python -m unittest tests.polar_dynamic_schedule_test tests.polar_dynamic_schedule_driver_test
uv run python jobs/037_polar_tractable/diagnose_dynamic_schedule.py --preflight results/polar_dec35_exploration_2026-11-11/scheduling/development_preflight_corrected.json --out results/polar_dynamic_schedule_reproduction
```

Use a fresh output directory with the corrected source-matched `scheduling/development_preflight_corrected.json`, the unchanged declaration and all 64 saved inputs. The old frames are development data, not another population confirmation. The overarching goal remains active.

### One conditional fourth block: audited development and fresh confirmation pass — 12 November 2026

The [algebra and prior-evidence assessment](../results/polar_dec35_exploration_2026-11-11/algebra/progress_triggered_continuation_assessment.json) distinguishes an interrupted cancellation cascade from a failed list search. If a complete fixed queue causes no action change at any query, repeating it gives the same ranking, LLRs and deterministic lists. Its terminal bank already contains every returned ID; no new ID means no refit, even if the preceding block enlarged the bank-dependent source objective. This is a fixed point of this policy, not a certificate of impossibility. Net equality of counts at block endpoints is insufficient; swaps and drops count as progress.

The [declaration](../results/polar_dec35_exploration_2026-11-11/progress_continuation/design.json) permits exactly one fourth original 105-query block after actual third-block count moves, preserving the same loop, bank, cache and rule of freezing each block's queue, ordinary128 decoder, complete-message association, count objective and terminal completion. No block-start refit or fifth block is introduced. All 96 previously inspected frames—6501–6532, 6601–6632, 6701–6716 and 6901–6916—are included, not only the three known opportunities. Both arms execute fresh ordinary128 continuations from verified paid initialization; old native providers differ and are not rerun. The default-false interface leaves the original three-block policy intact, with old source snapshots and default-trace comparisons explicitly retained.

The [completed development](../results/polar_dec35_exploration_2026-11-11/progress_continuation/development/summary.json) passes every frozen gate: **232→177 misses of 9600 copies**, 76 false copies in both arms, 55 new retained true IDs across three frames, no regression and 93 exact ties. Gains are 18 on 6506, 22 on 6624 and 15 on 6706; removing the best frame leaves 33. Final bank floors equal misses. All 315 extra LLRs are new exact-byte cache contexts. The fourth block makes 17 additions and one false-to-true swap on 6506, 22 additions on 6624 and 15 on 6706. All three still make count moves in block4; the frozen limit nevertheless ends execution and does not license a fifth block.

New continuation/completion wall time is 157.881695→162.424653 s. Measured geometry costs 94.036993 s; historical native/rollback initialization costs 709.918411 s. Their sums, 961.837098→966.380056 s, are **mixed-time estimates**, not newly measured complete-receiver runtimes. All three trigger frames happen to run the fourth-block arm first under the fixed alternating order. The [independent audit](../results/polar_dec35_exploration_2026-11-11/progress_continuation/audit/outcomes.json) verifies all 96 physical observations, 9583 complete encodings, 29,505 LLR/association contexts, 519 fits/433 moves, 281 queues and 192 completions. It replays every fourth query plus 439 baseline samples, verifies exact historical and paired prefixes, and reproduces all gates/costs; maximum direct objective error is 3.70e-11. Its 119.848 s is separate diagnostic work. This is substantive positive reused development, not fresh population confirmation or a measured combined acceleration percentage.

The [fresh128 design](../results/polar_dec35_exploration_2026-11-11/progress_continuation/confirmation/design.json) fixes seeds 7101–7228/frame0 and three independently initialized complete arms: original native/three blocks (A), native repetition/three blocks (B), and native repetition/conditional fourth block (C). Rollback512 and continuation128 remain original `PolarCode` in every arm; this phase does not use the all-stage repetition profile. All six whole-arm orders cycle, with private initialization, banks and caches. Capability requires at least four net saved copies versus B, two better frames, one net save after removing the best frame, no frame worse by more than two, and complete count/input/prefix checks. Reinvestment additionally requires C's newly measured geometry-inclusive cost and total misses no greater than A's. A/B empirical semantic identity is a separate acceleration-attribution gate. The [independent preflight](../results/polar_dec35_exploration_2026-11-11/progress_continuation/confirmation/pre_main.json) passes27 tests and18 finite complete repeated-message calls across all six orders before any fresh frame.

The [complete confirmation](../results/polar_dec35_exploration_2026-11-11/progress_continuation/confirmation/main/summary.json) passes all three gate groups under the original balanced b87/CRC16/Nc512/P8192/n30000, K100, .5dB, IID and known-K/noise contract:

| Arm | Missed copies / 12,800 | False copies | Output copies | Bank miss floor | Complete time including geometry |
|---|---:|---:|---:|---:|---:|
| A: original native, three blocks | 343 | 107 | 12,564 | 343 | 1393.681135 s |
| B: native repetition, three blocks | 343 | 107 | 12,564 | 343 | 1008.920086 s |
| C: native repetition, conditional fourth | 290 | 110 | 12,620 | 290 | 1015.962375 s |

C saves **53 copies across four improved frames**, with 124 exact ties and no regression. The four miss changes are 7108:8→6, 7147:34→11, 7169:45→31 and 7209:50→36; removing the best frame leaves 30 saved copies. Every gain is a newly discovered, retained true ID absent from B's full final bank. Three new false bank IDs account for the false-output increase: one on 7147 and two on 7209. The 7209 cancellation action also accepts one false copy; its count total grows 50→65 while matches grow 50→64. Count growth is therefore not a truth certificate. Completed outputs attain their bank floors in both arms, but remain partial count actions capped by K.

All 420 additional logical calls are actual SCL128 calls, with no extra cache hits. A/B/C have 20,160/20,160/20,580 logical continuation queries and 15,576/15,576/15,996 actual calls; each has 4584 cache hits. C costs **27.1022% less than A** and **0.6980% more than B** (+7.042290 s). Geometry 131.774953 s is charged once to each standalone arm; these are fresh complete timings, not historical initialization estimates or compounded percentages. The four blocks retain their frozen stopping rule even though all four trigger cases still increase cancellation counts. No fifth block is part of this result.

The [independent outcome audit](../results/polar_dec35_exploration_2026-11-11/progress_continuation/confirmation/audit/outcomes.json) verifies 27 frozen sources, all 128 independently regenerated physical observations, 12,753 complete bank encodings, 60,900 LLR-byte/association contexts, 1022 refits/828 moves, 1850 local-maximum checks, 580 all-pattern rankings and 384 terminal completions. It replays all 420 fourth-block queries plus 1204 fixed baseline samples. Native/rollback replays are limited to predeclared endpoint seeds 7101/7228: 1924 native and 128 rollback calls. A/B recorded native aggregates and complete semantic signatures agree on all 128; no unrecorded native ordered-list or universal floating-equivalence claim is made. Maximum direct physical objective discrepancy is 2.97e-11. Audit 196.185 s/649.7 MB is diagnostic; its [execution note](../results/polar_dec35_exploration_2026-11-11/progress_continuation/confirmation/audit/execution_note.json) records overlap with later finite checks and capture-only reconstruction.

The source contains 84 repeated-pattern copies and no repeated-message copies. Unknown patterns and full-message association are retained, and finite tests cover multiplicities; this panel is not an empirical repeated-message stress test. It establishes a bounded complete-receiver performance–cost improvement at one operating point, with the explicit three-false-copy cost. It does not establish normalized posterior inference, universal improvement, load/SNR scalability or numerical superiority over published implementations. The broader research goal remains active.

```bash
uv run python jobs/037_polar_tractable/diagnose_progress_confirmation.py --out results/polar_progress_confirmation_reproduction
uv run python results/polar_dec35_exploration_2026-11-11/progress_continuation/confirmation/audit/outcomes.py --folder results/polar_progress_confirmation_reproduction --out results/polar_progress_confirmation_reproduction/audit.json
```

Use a fresh output directory and the exact source-matched design, passing preflight and preserved prerequisite evidence. The first command reruns all128 complete cases; the second performs separate diagnostic verification. Reproducing the same seeds supplies no additional independent population evidence. The current provider is `framework/polar_progress_continuation.py::run`; source/interface history and earlier default behavior remain preserved.

```bash
uv run python -m unittest tests.polar_progress_continuation_test tests.polar_progress_continuation_driver_test
uv run python jobs/037_polar_tractable/diagnose_progress_continuation.py --out results/polar_progress_continuation_reproduction
```

Use the preserved source-matched `progress_continuation/pre_main.json`, declaration and 96 saved inputs with a fresh output directory. The separate confirmation driver is `jobs/037_polar_tractable/diagnose_progress_confirmation.py`; it requires independent preflight, the passing development audit and an explicitly released timing slot before any fresh frame. The broader research goal remains active.

### Count-growth continuation: audited reused128 development passes — 12 November 2026

The [prospective rule](../results/polar_dec35_exploration_2026-11-11/count_growth/design.json) preserves the existing first three blocks and conditional fourth, including the same bank, cache, fixed queues, original SCL128 and count fits. After block4 or any later completed block, another block starts only when its endpoint cancellation-count total strictly exceeds its starting total. Incomplete-fit and no-new-ID stops retain priority. Count-neutral swaps, temporary growth and terminal support completion do not trigger continuation. A growing block that reachesK permits one final block under this exact rule; no stop-atK modification is substituted.

If a growing fourth block ends atc4, at most `K-c4+1` additional blocks can start, including the last nongrowing/incomplete block. The universal K100 bound is104 total blocks and10,920 logical queries. This integer bound is not an accuracy or affordable-memory guarantee: false counts can trigger growth, and useful count-neutral corrections can be missed. It changes work allocation only; the original encoder, full discovery support, likelihood approximations and final support completion remain unchanged. Old interface/source versions remain archived, with default and conditional-fourth equivalence checked before this optional extension.

All128 previously inspected7101–7228 frames are included, not just the four known trigger cases. Both arms freshly execute continuation and terminal completion from the same saved native/rollback actions and complete base banks, using independent cold banks/caches. No final four-block bank is supplied at initialization. Alternating execution order, physical-input checks and reference replay bind the original trajectories. The [main development result](../results/polar_dec35_exploration_2026-11-11/count_growth/main/summary.json) passes every frozen gate:

| Newly executed continuation/decision | Misses /12,800 | False copies | Output copies | Bank miss floor | Seconds |
|---|---:|---:|---:|---:|---:|
| Conditional-fourth reference |290|110|12,620|290|216.590638|
| Strict count-growth continuation |214|106|12,692|214|233.557251|

The76 saved copies occur on7108:6→5,7147:11→1,7169:31→1 and7209:36→1. The other124 frames tie; none regresses, and removing the best35-copy frame leaves41. False-copy changes on those frames are+1/−2/−1/−2, so the aggregate improvement does not imply framewise false-output dominance. Both final actions attain their bank miss floors. These are newly generated messages along reused trajectories, not a fresh population confirmation.

The four cases add2/3/4/6 blocks,15 total. Logical queries rise20,580→22,155; actual SCL calls15,996→17,210; cache hits4584→4945. Thus1575 additional logical queries comprise1214 actual calls and361 hits. On7108 the last block inserts a bank ID without moving counts and stops for no endpoint growth. The other three stop after no new ID;7209 reaches cancellation count100 and executes the permitted final block. All fits/caps and integer allowances complete according to producer checks.

New continuation plus completion costs rise by16.966614 s. Geometry134.362524 s, source reconstruction1.898436 s and verification12.488027 s are separately recorded. **Historical** initialization components remain524.137397 s native,145.054152 s rollback and.046799 s native preparation; they were not rerun and are not advertised as a newly measured full-receiver runtime. Whole study elapsed601.245 s and peak577.1 MB include both arms and diagnostic work. The gate contains no retrospective runtime threshold.

The [independent outcome audit](../results/polar_dec35_exploration_2026-11-11/count_growth/audit/outcomes.json) passes all128 source/provenance, full-prefix, chronology, completion, metric, gate and cost checks. Six prospectively selected physical frames are regenerated, covering all extended trajectories:5565 LLR byte comparisons,437 count fits/428 moves,865 local maxima,607 independently encoded bank words, every1575 post-fourth logical-query SCL replay and12 fixed reference replays. The other122 physical histories inherit the bound previous all128 audit and exact archived-prefix/action/completion agreement; this is not a new physical regeneration of all128 frames. Audit cost31.754 s is diagnostic and excluded from receiver cost. Its SHA256 is `791fc11c58a2af66fb727f4c6ede72f442a32553cafc8349935e2f182134f22d`. A separately frozen fresh complete comparison on7301–7428 is now being prepared; no fresh result or registry promotion follows here. The broader goal remains active.

```bash
uv run python jobs/037_polar_tractable/diagnose_count_growth.py --out "$PWD/results/polar_count_growth_reproduction"
```

Use a fresh absolute output directory with the source-matched preflight and all128 retained initialization/input records. This repeats the development panel and does not create independent population evidence. Keep outcome audit and source reconstruction costs distinct from newly measured continuation work.

### Fresh count-growth confirmation — 18 November 2026

Each arm independently runs native discovery, rollback, all count fits, the continuation and terminal completion on every frame. Both use known K/noise, 87 payload bits, CRC16, 8192 unknown patterns, polar length 512 and n=30,000. The fresh panel uses the original IID source; its 85 repeated-pattern copies are retained. No full-message repeats occurred. [Frozen design](../results/polar_dec35_exploration_2026-11-11/count_growth/confirmation/design.json) [Complete outcome](../results/polar_dec35_exploration_2026-11-11/count_growth/confirmation/complete_128/summary.json)

| Complete receiver, seeds 7301–7428 | Misses /12,800 | False copies | Output copies | Actual continuation SCL calls | Seconds including geometry |
|---|---:|---:|---:|---:|---:|
| Conditional fourth |270|125|12,655|16,261|1107.542|
| Strict endpoint count growth |258|125|12,667|16,876|1108.339|

All 12 extra true IDs enter the final action. Both actions attain their bank miss floors. Gains are 3 on 7368 and 9 on 7391; 126 frames tie and none regresses. Four frames trigger the new rule, adding 2/1/5/1 blocks on 7368/7386/7391/7420. The nine blocks cost 945 logical queries with 330 exact cache hits. Continuation time increases 233.168→239.268 s. Geometry 140.356 s is charged to each standalone arm. The aggregate complete difference is +.798 s amid timing variation in common stages (native 577.912→573.662 s, rollback 155.536→154.484 s). Across the four extended frames complete time rises 9.042 s. The other 124 show an aggregate timing fluctuation of −8.244 s. The full paired study takes 2093.913 s. This single operating point passes the declared accuracy, concentration and integrity gates.

Independent physical replay regenerates all 128 noisy frames, checks 41,265 continuation LLRs, 393 rankings, 12,788 complete-word encodings, 851 fits (746 moves), 1597 local-optimum checks and 256 terminal completions. It replays all 945 post-fourth query occurrences and 256 fixed reference queries. Only the two predeclared endpoints receive native/rollback replay (1003/64 calls); the remaining upstream records are source- and aggregate-bound. The first ten interrupted rows agree on their full non-timing histories. Audit time 184.179 s and 458.0 MB peak are diagnostic. The local native SIC comparator on these same frames has 785–828 misses and 147–190 false copies; progressive rollback has 545 misses and 140 false copies. The count-growth action therefore recovers at least 527 further copies vs native and improves at least 107 frames. [Independent audit](../results/polar_dec35_exploration_2026-11-11/count_growth/confirmation/audit/outcomes.json) [Fresh native comparison](../results/polar_dec35_exploration_2026-11-11/count_growth/native_comparison/fresh.json)

```python
run("DEC-35", scenario, memoize=True, complete_support=True, native_repetition=True,
    progress_extra_sweep=True, count_growth=True)
```

The registered call uses the measured native-only repetition provider and the ordinary rollback/continuation codes. All 31 focused dispatch, physical contract, repeated-message and stopping checks pass. [Registry verification](../results/polar_dec35_exploration_2026-11-11/count_growth/confirmation/registry_verification.json)

### Count-feedback attribution and native readout — 18 November 2026

Every post-fourth query is replayed with the actual later pattern schedule and pre-query count states. Each entry counts distinct retained new true IDs found somewhere in that arm's whole frame trajectory. Both panels pass the attribution gate. The receiver times and paired count-PUPE comparisons remain those above. [Design](../results/polar_dec35_exploration_2026-11-11/count_growth/feedback_attribution/design.json) [Development](../results/polar_dec35_exploration_2026-11-11/count_growth/feedback_attribution/development/summary.json) [Fresh](../results/polar_dec35_exploration_2026-11-11/count_growth/feedback_attribution/fresh/summary.json)

| Panel | Retained new true IDs | Fixed numerator, fixed variance | Fixed numerator, live variance | Live numerator, fixed variance | Live numerator, live variance |
|---|---:|---:|---:|---:|---:|
| 7101–7228 development |76|27|27|76|76|
| 7301–7428 fresh |12|5|5|12|12|

At each target's first post-fourth discovery, an observer traces the original SCL128 leaf pruning. On development, all 49 affected targets are lost on payload bits, at polar input positions 350–484 (median 430, zero-based). At those positions the median rank is 153 on fixed input and 15 on live input. On fresh frames all seven affected targets are lost before CRC at positions 365–466 (median 411); the corresponding ranks have medians 157 and 52. One target is on 7368 and six are on 7391. The five other fresh targets survived both inputs. All 108 tiny traces agree with direct complete-suffix enumeration. The diagnostic costs 8.055/3.435 s for development/fresh, including 152/24 instrumented SCL calls. Each crossed control uses future states from the observed trajectory. [Observer design](../results/polar_dec35_exploration_2026-11-11/count_growth/feedback_attribution/pruning/design.json) [Development traces](../results/polar_dec35_exploration_2026-11-11/count_growth/feedback_attribution/pruning/development/summary.json) [Fresh traces](../results/polar_dec35_exploration_2026-11-11/count_growth/feedback_attribution/pruning/fresh/summary.json)

The separate native readout provider uses a 6656-byte table to obtain each final candidate's CRC syndrome from 103 polar partial sums. It reconstructs complete payloads only for the passing rows. On all 1736 native queries from 6901–6904, two counterbalanced rounds reduce constructor, decoding and full-ID association time from 26.306 to 23.448 s (10.87%), faster on all four frames. Only 391 queries had a nonempty CRC-valid list; two had multiple entries. All 6944 measured ordered lists and 1572 returned metric values agree byte-for-byte. Physical replay and geometry cost 5.040 s separately. [Binary proof and scope](../results/polar_dec35_exploration_2026-11-11/algebra/serial_next/assessment.md) [Frozen experiment](../results/polar_dec35_exploration_2026-11-11/algebra/serial_next/kernel_design.json) [Timing](../results/polar_dec35_exploration_2026-11-11/algebra/serial_next/main/summary.json) [Stored review](../results/polar_dec35_exploration_2026-11-11/algebra/serial_next/stored_review.json)

On 23 November, a paired test on fresh seeds 7701–7716 changed only the native provider in count-growth DEC-35. With geometry charged to each arm, complete time fell from 150.880 to 144.977 s (3.91%). Fifteen of sixteen frames were faster, with a median saving of 0.500 s and a paired bootstrap 95% interval of 1.31–5.78% for the pooled saving. Native time fell from 78.260 to 71.173 s. All 10,125 paired native inputs, ordered payloads and metric bytes agreed, including 8628 empty lists. The full count paths and sparse outputs also agreed, with 15 misses per 1600 transmitted copies and 12 false copies in each arm. The separate native replay and checks cost 152.274 s. [Complete comparison](../results/polar_dec35_exploration_2026-11-11/algebra/serial_next/receiver/main/summary.json) [Frame and order checks](../results/polar_dec35_exploration_2026-11-11/algebra/serial_next/receiver/stored_review.json)

### Matched native SIC comparison and one-slot terminal test — 18 November 2026

The native stage records its number of accepted complete IDs and the union of every CRC-valid list. Let their sizes be `R` and `V`, and let `T` be the number of distinct transmitted IDs in the union. Native accepts at most one copy of each word, so its matches lie between `max(0,R−(V−T))` and `min(R,T)`. The bounds are sharp for the reported aggregate information, as checked by 4097 enumerated subsets. The subsequent rollback and DEC-35 count actions are directly available. This allows a matched comparison despite the missing native acceptance order. [Declaration and finite calculation](../results/polar_dec35_exploration_2026-11-11/count_growth/native_comparison/declaration.json)

| Same 7101–7228 physical frames | Missed copies /12,800 | False copies |
|---|---:|---:|
| Local balanced ODMA–polar native SIC |725–763|149–187|
| Progressive ungated rollback |516|124|
| DEC-35 with conditional fourth sweep |290|110|
| Strict count growth from saved initialization |214|106|

Native misses are identified exactly on 96 frames. Relative to native, count growth recovers at least 511 additional copies, is better on at least 106 frames and can be worse on none under these bounds. The four-block and native endpoints come from the earlier complete comparison. The growth action uses the audited development continuation on the same inputs. The measured 524.137 s native and 145.054 s rollback figures are internal stage times. The published ODMA Gaussian-MAC comparison uses an energy crossing at 5% PUPE. The coordinate-balanced encoder, operating point and local implementation here define the numerical comparison. [Stored comparison](../results/polar_dec35_exploration_2026-11-11/count_growth/native_comparison/development.json)

The fresh count-growth run was interrupted with ten complete paired rows. Its original log and rows remain in `confirmation/main/`. The full panel restarts from 7301 in `confirmation/complete_128/` with the same sources, seeds, arm order and gates. Only the complete run contributes to metrics and timing. [Restart record](../results/polar_dec35_exploration_2026-11-11/count_growth/confirmation/restart_record.json)

A separate terminal test uses one SCL4096 call if the cancellation has exactly one slot left. Its two selectors are the existing full-support magnitude sum and an exact one-slot pattern probability for a common coarsening of the residual. Both use all signed measurements for SCL and refit the same complete bank when they find a new ID. The finite tests enumerate all payloads on two CRC8 layouts and verify absolute evidence, clipping at the first dependent prefix, physical sign erasure and multiplicity. A second finite calculation for shared magnitudes contracts the actual joint relative-sign image. Sixty direct comparisons over 10,854 ordered source tuples reach maximum log error 4.55e−13. These are conditional likelihood identities. The terminal test includes all 128 old endpoints, with no supplied patterns or cancellation-correctness filter. [Terminal declaration](../results/polar_dec35_exploration_2026-11-11/algebra/folded_terminal/design.json) [Overlap finite result](../results/polar_dec35_exploration_2026-11-11/algebra/folded_terminal/overlap_finite.json)

On all 128 saved endpoints, 49 trigger the final query. Of those, 40 have correct cancellations and nine contain a false copy. Each selector gets one wide query and the original count-growth output supplies the control.

| Reused 7101–7228 endpoints | Misses /12,800 | False copies | Improved / worse frames vs control | Terminal extension, s |
|---|---:|---:|---:|---:|
| Count growth |214|106|—|—|
| Magnitude, SCL4096 |191|89|23 / 0|13.451|
| Folded likelihood, SCL4096 |189|89|25 / 0|18.159|

All three actions attain their respective bank floors. The two selectors agree on 42 of 49 patterns. Folded allocation uniquely recovers a retained message on 7166 and 7214. Ranking costs .551 s for magnitude and 5.369 s for folded. The wide SCL searches cost 11.351 and 11.298 s. Geometry regeneration adds 52.225 s to the development diagnostic. Independent review checks every stored frame, all 51 changed fits and 147 eligible completions, with separate physical reconstruction and both wide queries on four preselected frames. [Development result](../results/polar_dec35_exploration_2026-11-11/algebra/folded_terminal/main/summary.json) · [Audit](../results/polar_dec35_exploration_2026-11-11/algebra/folded_terminal/audit/outcomes.json)

Fresh confirmation uses frame zero of 7501–7628. All three policies pay the full cold count-growth receiver including geometry and its original completion. The two supplements run independently from that same fit in alternating order. Ordinary complete receiver replays on the panel endpoints and first eligible frame of each half are charged separately. The two selector gates and their specificity test were frozen before these observations. [Design and costs](../results/polar_dec35_exploration_2026-11-11/algebra/folded_terminal/confirmation/design.json) · [Preflight](../results/polar_dec35_exploration_2026-11-11/algebra/folded_terminal/confirmation/preflight.json) · [PBS setup and return](../jobs/037_polar_tractable/README.md#fresh-b100-terminal-confirmation) · [Clean bundle check](../results/polar_dec35_exploration_2026-11-11/algebra/folded_terminal/confirmation/hpc/clean_extract_verification.json) · [Archived complete replay](../results/polar_dec35_exploration_2026-11-11/algebra/folded_terminal/confirmation/hpc/archived_frame_smoke.json)

The full-magnitude calculation also has a separate conditional cost test. Across four geometries and 16 supplied pattern multisets per geometry and load, the declared state/transition limits hold for 64/64 draws at each of 2, 4, 8 and 12 unresolved slots, 63/64 at 20, and 0/64 at 100. The one exceptional 20-slot draw includes a repeated pattern. A forced same-pattern pair has 512 relative bits and only 87 independent ones. Independent readback regenerates all 384 physical occupancies, checks the 319 exact ranks and 65 rank-bound exclusions, and measures rank 87 directly on all four forced pairs. No channel data or pattern proposal enter this test. [Readback](../results/polar_dec35_exploration_2026-11-11/algebra/folded_terminal/overlap_geometry_readback.json) · [Geometry results](../results/polar_dec35_exploration_2026-11-11/algebra/folded_terminal/overlap_geometry.json)

The terminal count state identifies which part of discovery still fails. Across the 128 development frames, 183 of the 214 unbanked true copies have a continuation query on their pattern at the **exact final fitted count action**. Two more have only an earlier-action query on that pattern, and 29 were never queried on their pattern during continuation. There are 49 one-slot frames. Nine have a false fitted copy; 48 of their collective 56 unbanked copies have a final-state pattern query. These are copy counts, and several copies can occur on one frame. This observer supplies neither a pattern nor a word to the receiver. [Archived endpoint census](../results/polar_dec35_exploration_2026-11-11/count_growth/feedback_attribution/archived_profile.json)

A separately frozen factorial replay isolates the two changes inside a later SCL measurement. Write $r_t=y-Xc_t$ and $v_t=\sigma^2+(K-|c_t|-1)_+/n$. On the actual later pattern sequence, replay the four combinations of the fourth-endpoint and current $r$ and $v$, preserving the complete-word association. The fixed arms receive future pattern choices from the executed receiver, so this is a conditional explanation of discovery. It leaves the timing and gates of the complete receiver comparison intact. [Attribution design](../results/polar_dec35_exploration_2026-11-11/count_growth/feedback_attribution/design.json)

### Constant-output shortening: one conditional discovery, repeatability gate fails — 12 November 2026

The actual CRC16 polynomial has root1, so the appended data have even parity and polar output `c[0]` is identically zero. For a fixed pattern's scalar query, its original channel factor is common to every legal word. Erasing only its LLR preserves legal-word likelihood ratios but relaxes this known support constraint in early prefix sums. Exact shortening instead uses weights `(1,0)` from the start, excludes zero-mass branches, and restores `logaddexp(0,-lambda0)` to each returned original-channel metric. Future frozen bits and the other CRC consequences remain relaxed, with the ordinary terminal CRC check unchanged. The physical observation remains relevant to activity and nuisance inference; this is not removal of a resource from the system.

This early support operation is already present in **AS** `project_channels` and its `projected_affine_scl` binary embedding. `framework/polar_shortened_scl.py` is a cheaper binary specialization for the current query role, with a hard flag propagated along the right spine and the existing rate-zero/repetition operations elsewhere. The [finite algebra](../results/polar_dec35_exploration_2026-11-11/algebra/constant_coordinate/assessment.json) checks 72 exact-rational prefix fixtures, actual code structure, metric restoration, zero mass and a counterexample to finite-beam dominance. Its original advisory input is preserved byte-for-byte; `advisory_revision.json` records the later text-only prior-work addition without rewriting the old manifest. The [implementation preflight](../results/polar_dec35_exploration_2026-11-11/shortening/pre_main.json) passes 19 tests plus independent positive exhaustive-prefix and five-provider occurrence checks before any saved large query.

The [frozen declaration](../results/polar_dec35_exploration_2026-11-11/shortening/design.json) includes every 2048 actual continuation call and all 2625 logical pattern occurrences from the paid original trajectories on 7001–7016. It selects no true pattern, missed message or difficult context. Ordinary128, repetition128, one-coordinate erasure128, exact shortening128 and ordinary512 each use these same fixed inputs, with every payload associated to every occurrence pattern and full frame unions retained. The capability gate requires two globally distinct true IDs absent from the original full final banks across two frames, including one absent from the full erasure union. The separate cost clause permits at most twice repetition128's setup/query/association cost. Ordinary512 is reported descriptively; its exclusivity is not a gate.

The [complete outcome](../results/polar_dec35_exploration_2026-11-11/shortening/main/summary.json) **fails the two-ID and two-frame gates**. Shortening finds one new true ID on 7010, absent from erasure but also found by512. Erasure adds none;512 adds nine. The primary-plus-query bank miss floors are 92/92/92/91/83 for ordinary128/repetition128/erasure/shortening/512. These are candidate-bank bounds, not complete-receiver count-PUPE. True/false IDs, counted once per frame, total 12/1, 12/1, 12/1, 14/3 and 21/15 respectively; extra returned candidates alone are not receiver gains.

Charged setup plus complete query/association times are 26.292678/14.986390/14.936352/14.989146/69.085618 s in the same order. Shortening/repetition ratio1.000184 passes the cost clause, but does not rescue the failed capability gate. The whole successful study takes140.740 s; capture-only reconstruction18.816 s is separate diagnostic work. Complete invocation timers include transformations and returned metadata; nested decode/association fields are not counted twice. The first main invocation failed on a relative-path `.relative_to` check before any candidate query or output directory; `main.log` and `invocation_error.json` preserve it. The unchanged sources then completed with absolute paths in `main_corrected.log`; the failed attempt's elapsed time was not separately recorded.

The [independent stored audit](../results/polar_dec35_exploration_2026-11-11/shortening/audit/outcomes.json) verifies 31 source files and both source snapshots, all 2048 raw-byte contexts against the original and repetition anchors, 2625 logical cache occurrences, 10,240 provider lists including empty outputs, 13,125 full-message associations, 28 stored fits/25 moves and all 96 returned candidate rows by independent CRC16/polar encoding. Original-channel metric error is at most5.12e-13; ordinary/repetition saved-anchor discrepancies are zero. It reconciles complete frame unions, globally deduplicated IDs, multiplicity-aware bank floors, costs and every gate. Its .523 s/64.75 MB is diagnostic and may overlap other finite checks. It does **not** independently regenerate physical frames or replay SCL: capture regenerated the original frames, and the earlier producer's live byte comparisons plus independent stored reconciliation remain explicitly bound evidence.

Stop this fixed c0-only implementation/role at its declared gate. One useful conditional witness remains, so the result is not an impossibility claim for support conditioning or selected nonlocal checks. No wider list, additional parity, fresh receiver or new decoder profile follows automatically. The original encoder/default and broader research goal remain unchanged.

```bash
uv run python jobs/037_polar_tractable/diagnose_shortening.py --mode capture --out "$PWD/results/polar_shortening_capture_reproduction"
uv run python jobs/037_polar_tractable/diagnose_shortening.py --mode run --capture "$PWD/results/polar_shortening_capture_reproduction" --out "$PWD/results/polar_shortening_query_reproduction"
uv run python results/polar_dec35_exploration_2026-11-11/shortening/audit/outcomes.py --folder "$PWD/results/polar_shortening_query_reproduction" --capture "$PWD/results/polar_shortening_capture_reproduction" --out "$PWD/results/polar_shortening_query_reproduction/audit.json" --cpu-released
```

Run from the repository root with fresh absolute output paths, the source-matched passing preflight and retained old16 inputs. Keep comparative query timing separate from capture/audit jobs. These commands reproduce reused evidence, not fresh population observations.

### Payload rate-one boundary pruning: no new returned support — 12 November 2026

The [prospective declaration](../results/polar_dec35_exploration_2026-11-11/rate_one_boundary/design.json) changes pruning at all19 maximal payload-bearing rate-one nodes, covering68 free inputs. The CRC-only496/16 node is excluded. For each incoming parent, a completed local word has metric `PM + sum softplus(-abs(alpha)) + sum flipped abs(alpha)`. A unique subset heap selects the global top128 local completions across parents, retains each parent's constant, reconstructs the local inputs and gathers the correct prior history/partial sums. Other nodes retain exact-sum prefix recursion and rate-zero/repetition compression; terminal CRC and the original encoder are unchanged. This is established constituent list-decoding machinery with a specified different boundary policy, not ordinary-SCL-preserving compression or a full legal-code posterior.

The heap uses declared `(computed score,parent,subset mask)` ties and canonical increasing-rank addition. Child keys are monotone; nonfinite arithmetic fails explicitly. Exact rational/dyadic finite evidence covers769 heap cases and12,104 parent reconstructions, with reachable examples where boundary pruning helps or harms terminal parity survival. The [independent preflight](../results/polar_dec35_exploration_2026-11-11/rate_one_boundary/pre_main.json) passes22 tests and binds37 sources,39 evidence artifacts, the actual19-node layout, old capture and both128 anchors. One initial synthetic driver-test failure came from shared fixture lists; the test-only correction is recorded before preflight/main, without changing the method or gates.

All2048 actual calls and2625 logical pattern occurrences from the same paid7001–7016 trajectories are used. Repetition128, original512, global-maxlog128 and boundary128 each receive identical raw LLRs; the candidate union pays for both repetition128 and boundary128 plus explicit union/association work. Full frame unions, rather than same-query comparisons, define exclusions. Mechanism gates require two globally distinct primary-final-bank-absent true IDs across two frames, one also absent from the full maxlog union, and paid-union cost no greater than512. Competitive advancement additionally requires at least512's new-ID rate per total paid second, or two512-exclusive IDs on two frames. This is reused conditional evidence, not a fresh receiver test.

The [complete outcome](../results/polar_dec35_exploration_2026-11-11/rate_one_boundary/main/summary.json) fails both scientific gates. Boundary128 has **zero ordered-list and zero returned-support differences from repetition128 across all2048 calls**. Each returns13 payload rows, with identical full frame banks and12 true/1 false ID-frame occurrences; the paid union adds nothing. This does not assert identical internal pruning histories. Global maxlog returns one primary-bank-absent true ID, already present in512;512 returns nine. Primary-plus-query bank miss floors are92/92/91/83 for repetition/boundary/maxlog/512; these are bank bounds, not count-PUPE actions. [Stored-list comparison](../results/polar_dec35_exploration_2026-11-11/rate_one_boundary/audit/descriptive.json)

Setup plus complete query/association costs are15.185846 s for repetition128,17.756520 s for boundary128,9.889616 s for maxlog128 and70.478053 s for512. The paid repetition-plus-boundary union costs32.949308 s, including.006942 s explicit union construction. Its cost clause passes, but its zero new discoveries fail the capability and competitive-rate clauses. The whole study costs114.186 s and peak281.3 MB. Across38,912 boundary calls, the implementation performs9,841,299 heap pushes,4,751,360 pops,6,099,636 canonical additions and18,120,704 inverse-transform XORs; maximum live heap is211. These counts document bounded work, not decoding progress.

The [independent stored audit](../results/polar_dec35_exploration_2026-11-11/rate_one_boundary/audit/outcomes.json) passes37 live/snapshot source checks, all2048 raw-byte inputs against both old128 anchors,2625 logical occurrences,8192 provider lists including empties,10,500 full-ID associations,28 stored fits/25 moves, all38,912 node work bounds and80 returned rows independently encoded with CRC16/polar. Original-channel metric error is at most5.12e-13; complete union costs and both gates reconcile. Audit.589 s is diagnostic, with possible concurrent finite checks recorded separately. It performs no independent physical regeneration or SCL replay; the bound capture producer's reconstruction and earlier live comparisons retain their explicitly narrower stored-audit scope.

Stop this fixed19-node/list128 paid union. Its no-change output result does not establish universal equality of the two beam policies, nor exhaust constituent decoding. No node subset, larger list, hybrid enumeration or temperature sweep follows automatically. The broader goal remains active.

```bash
uv run python jobs/037_polar_tractable/diagnose_rate_one_boundary.py --out "$PWD/results/polar_rate_one_boundary_reproduction"
uv run python results/polar_dec35_exploration_2026-11-11/rate_one_boundary/audit/outcomes.py --folder "$PWD/results/polar_rate_one_boundary_reproduction" --capture "$PWD/results/polar_dec35_exploration_2026-11-11/shortening/capture" --out "$PWD/results/polar_rate_one_boundary_reproduction/audit.json" --cpu-released
```

Use fresh absolute output paths, the source-matched passing preflight and retained capture/prerequisite evidence. Keep comparative queries separate from diagnostic execution. Repeating these old contexts is not independent population evidence.

### One selected nonlocal parity: local ranking changes without new messages — 12 November 2026

The [frozen check](../results/polar_dec35_exploration_2026-11-11/algebra/selected_parity/design.json) is the legal output parity corresponding to frozen input `u399`, supported on physical code coordinates399/415/431/447/463/479/495/511. Before outcomes it minimizes check weight among frozen inputs after the first width128 truncation, then chooses the latest index. `framework/polar_parity_scl.py` uses exact positive two-grade sum-product to condition relaxed prefix sums on this single check from the start. Visited frozen inputs, ordinary list128 and terminal CRC16 remain; other future constraints stay relaxed. Graded rate-zero/repetition numerators and parent-dependent denominators preserve both grades, and root check-mass restoration returns original-channel metrics. Structural zero masses are exact; no finite sentinel or signed subtraction is used. This adds one nonlocal future constraint, distinct from the earlier c0 singleton, without changing the encoder or claiming the complete legal-code posterior.

All2048 paid calls and2625 logical occurrences from the same old16 trajectories are used. Original128, hard-c0 shortening128, original512 and original4096 are matched controls. The proposed union pays original128 plus parity128 and explicit full-message association/union work. The mechanism gate requires two primary-final-bank-absent true IDs on two frames, an ID absent from each full-frame shortening/512 bank, complete legality/provenance and paid cost no greater than4096. Separate advancement requires at least4096's new-ID rate per paid second or two4096-exclusive IDs on two frames. The rate counts full `(frame,ID)` discoveries; repeated query occurrences cannot multiply it.

The [606.358 s main](../results/polar_dec35_exploration_2026-11-11/selected_parity/main/summary.json) fails both scientific gates. **Every parity128 ordered list, support and first candidate matches original128 across all2048 calls**:13 returned payload rows and2035 empty outputs. Both frame unions contain12 true/1 false ID-frame occurrences and add no primary-bank-absent true ID; the paid union adds nothing. Hard-c0 adds one such true ID,512 adds nine and4096 adds36. Their primary-plus-query bank floors are92/91/83/56 for ordinary-or-parity128/shortening/512/4096. These are conditional candidate-bank bounds, not decoded count-PUPE. Original4096 also returns113 false ID-frame occurrences, so its larger bank is not itself a final receiver action.

Setup plus complete query/association costs are26.666517 s original128,15.256244 s hard-c0,70.190277 s512,430.044933 s4096 and63.554473 s parity128. The paid original-plus-parity union costs90.232559 s. The cost ceiling passes while novelty and competitive-rate clauses fail; neither the exact identity nor its affordable cost supplies discovery. Peak main RSS426.1 MB is recorded. The [independent stored audit](../results/polar_dec35_exploration_2026-11-11/algebra/selected_parity/audit/outcomes.json) passes35 frozen sources and76 evidence bindings, all2048 contexts/both old anchors,10,240 provider lists and13,125 full-ID associations, independently restored metrics, whole-frame exclusions, costs and gates. Maximum original metric error is6.26e-13. Audit.697 s performs no independent physical regeneration or SCL replay; the bound producer/capture evidence retains its stated scope.

A separately frozen [post-outcome observer](../results/polar_dec35_exploration_2026-11-11/selected_parity/observer_main/summary.json) replays all2048 parity outputs and records6144 fixed cuts at252/319/383. Median within-pool log-guide ranges are.024323/.174153/.372377; none is flat at the declared1e-10 descriptive threshold. Against ordinary scoring **on the same conditional candidate pool**, the top128 set changes on428/1325/0 queries, with no cutoff ties. Direct versus accumulated guide discrepancy is at most5.76e-13. Root parity probability ranges.468081–.532777. Thus the constraint can alter local ranking despite zero new final messages. This does not show that true paths were usefully retained then lost: the observer neither traces truth nor reconstructs a complete counterfactual ordinary beam. Its66.281 s is separate concurrent diagnostic work and feeds no proposal or revised gate.

Park this fixed check399/list128/dense-grade paid union. No additional check, index, wider list, storage specialization or neighboring cost sweep is licensed by the failure. Single-check exact prefix conditioning remains an established operation with a scoped negative receiver-role result; no family exhaustion is inferred. The broader research goal stays active.

```bash
uv run python jobs/037_polar_tractable/diagnose_selected_parity.py --out "$PWD/results/polar_selected_parity_reproduction"
```

Use a fresh absolute output directory and the preserved source-matched design, preflight, capture and evidence. Later interface revisions do not rewrite the completed35-source freeze. The frozen observer and independent audit remain separate diagnostic commands in `algebra/selected_parity/`; repeating the old contexts adds no independent population sample.

### Minimum-resource groups: prefix moment gate passes, allocation untested — 12 November 2026

Sorted placements and the single constant code output put every pattern's positive chip at its minimum physical resource. Grouping patterns by that minimum gives full-source count probabilities `pi_t=|G_t|/P` and a multinomial count vector of known totalh. The actual512 output characters are distinct, so each group's exact conditional mean is `abar_t*e_t` and its covariance is **diagonal**, including balanced-amplitude variance at the minimum. Conditional on group counts, these means and covariances add. Diagonal covariance is not independence or Gaussianity. Finite bank exclusion can bias other means/correlations; this phase deliberately studies the full source and does not assume correct accepted cancellations imply correct counts for every bank ID.

The [approved bounded phase](../results/polar_dec35_exploration_2026-11-11/algebra/minimum_groups/design.json) tests a cumulative-count approximation. Under an equal-amplitude random-placement ensemble, replacing the weakly varying denominator `n-t-1` byn makes the variance at resourcej `noise+kappa*s`, where `s` is the earlier cumulative group count and `kappa=(Nc-1)/(Nc*n)`. Its mean is `a*C_j`. A positive forward/backward DP retains the multinomial factorials and totalh, with exact Gaussian factors for gaps between group locations. It costs `O(T*h^2)` transitions and `O(T*h)` forward/backward storage. After the last group, the surrogate tail depends only on final totalh and cancels from group probabilities. The selected observation target is explicitly the prefix through that last minimum; this is not a claim that the physical tail carries no information.

The code-only selection finds `PolarCode(7,16,8)` as the smallest tested N16/CRC8 configuration with16 distinct characters and exactlyc0=0; b4–6 do not have that structure. PhaseA uses this actual repository encoder with four fixed patterns, all512 legal words and all262144 ordered pairs, including identical messages. Equal and original-balanced amplitudes, h0/1/2, six fixed mathematical observation/noise combinations and prefix/full domains give72 likelihood cases. [All finite checks pass](../results/polar_dec35_exploration_2026-11-11/algebra/minimum_groups/finite_results.json): complete-source versus group-conditional likelihood, exact moments, source removal, row0 weighted compound law, h! evidence constants, repeats, gap compression and normalized DP marginals. The4.335 s run evaluates9,455,616 ordered tuple terms. Independent source/result read-review passes before PhaseB. These dense fixtures validate identities; their approximation error is not a sparse B100 rejection or success criterion.

PhaseB rebuilds only the four already-used geometries7001–7004, verifies their old input hashes, and generates16 multinomial prior count vectors at each ofh2/20/100:192 vectors, **no transmitted payloads or noisy observations**. All vectors are retained. Exact grouped diagonal moments are compared with the common-kappa/equal-amplitude approximation, noise-scaled over every resource. The primary gate is applied separately to each of12 bank/h strata on the used prefix: mean conditional-Gaussian KL at most1 nat, maximum at most4, and mean error at most one quarter of the conditional-moment contrast against the prior-moment Gaussian. This contrast is not exact mutual information.

| h | Range of mean prefix KL over four banks | Range of mean conditional-moment contrast |
|---|---:|---:|
|2|.01397–.02381|.43574–.45248|
|20|.13392–.19052|4.03216–4.24545|
|100|.37517–.45150|14.18026–15.02826|

[Every frozen prefix gate passes](../results/polar_dec35_exploration_2026-11-11/algebra/minimum_groups/moment_results.json); the largest individual prefix error is.64339 nat. The geometries have312–321 groups and450–551 prefix resources. Mean **full-domain** errors at h100 are27.25–32.66 nats, mainly in the discarded tail. The narrow pass therefore does not justify a full-observation Gaussian approximation. Even on the finite balanced fixture, cumulative posterior TV reaches.2110 on the prefix and.5851 on the full domain; using exact moments still reaches.0895/.4830. Gaussianization remains a distinct unvalidated step.

PhaseB costs6.763 s:3.606 geometry,.949 grouped construction and.645 moment evaluation, plus checks/serialization; peak RSS582.9 MB. The two retained grouped matrices use about61.6–62.3 MB per bank, processed one bank at a time. These are concurrent diagnostic costs, not a measured allocator or receiver runtime. The [independent PhaseA review](../results/polar_dec35_exploration_2026-11-11/algebra/minimum_groups/independent_finite_review.json) binds its sources/results. The [PhaseB audit](../results/polar_dec35_exploration_2026-11-11/algebra/minimum_groups/phase_b_audit.json) now passes all192 saved cases,12 gate sets, deterministic count draws and12 predeclared direct physical-scatter moment checks. Maximum independently recomputed KL discrepancy is3.55e-15. Its4.556 s is separate geometry-only diagnostic work, with no noisy data or SCL.

The same audit builds support an additional structural check without duplicate geometry. Since placements are sorted, a pattern restricted to the used physical prefix contains its firstk code outputs. Independently eliminating actual generator prefixes finds full nonconstant rank throughk31; the first deficit is atk32. The [four-bank census](../results/polar_dec35_exploration_2026-11-11/algebra/minimum_groups/prefix_geometry_counts.json) finds maximumk20/24/21/21, so **all32768 pattern projections have independent uniform nonconstant signs conditional on their pattern**. For `R_p=positions[p] intersect J`, the exact one-user group characteristic function is `Psi_t(omega)=mean_(p in G_t) exp(i*a_p0*omega_t)*product_(j in R_p except t) cos(a_pj*omega_j)`. Conditional on countsC, the exact noisy prefix characteristic function is `exp(-noise*||omega||^2/2)*product_t Psi_t(omega)^C_t`. IID users and repeated patterns/messages are retained; no distinct-message restriction is inserted.

This is an exact prefix compression, not a Gaussian or coordinate-factorization result after unknown patterns are averaged. Each pattern ties all its support indicators together, and the mixture of those supports remains nonfactorized. Conditional-pattern sign independence removes a code-dependence obstacle on these four prefixes but does not make multivariate inversion, normalized group inference or full-message association affordable. A positive ternary-compound scalar-factor surrogate and a proper prior-predictive count-information test are advisory leads only; no new samples or allocation were run here.

**Finite information-model implementation, completed separately.** The [frozen finite declaration](../results/polar_dec35_exploration_2026-11-11/algebra/minimum_groups/information/finite_design.json) implements three normalized prefix-count laws only: strong unary U uses exact group pilot means and the expected within-group variance `noise+h*sum pi_t*Cov(phi|G_t)`; G uses the cumulative Gaussian approximation; C replaces its Gaussian earlier-user factor by the positive common-q ternary compound mixture. U minimizes conditional Gaussian density cross-entropy among fixed diagonal variances, not posterior KL. C's shrinking positive recurrence uses `J*(h+1)^2` cells and retains resource-by-resource gap factors. All three retain the multinomial factorials, fixed totalh and a complete joint-count score; marginal probabilities are not multiplied into a purported joint posterior.

The [successful finite retry](../results/polar_dec35_exploration_2026-11-11/algebra/minimum_groups/information/attempt02/finite_results.json) passes330 full shrinking-row checks,360 exhaustive count-DP cases,3240 explicit gap checks, actual tiny CRC/polar image/preimage checks and deliberately dependent-projection rejection. h0, q0/q1, repeats, evidence constants and the proper whole-count score identity are included. Twelve **zero-observation** calculations on the already-used7001 geometry check U/G/C at h0/2/20/100; there are no source/noise draws or SCL queries. Maximum finite log-factor error is7.28e-12; complete-count log-posterior error5.33e-14. The separate [stored review](../results/polar_dec35_exploration_2026-11-11/algebra/minimum_groups/information/stored_review.json) binds14 sources/11 evidence artifacts and reconciles all counters, cost nesting and preserved attempts. It does not independently rerun likelihoods or geometry.

The first attempt completed the mathematical assertions and all12 smoke cases, then failed to serialize a NumPy integer counter; both original JSON files are invalid partial outputs, retained with their logs/source freeze. The only retry changes are explicit integer conversion and fresh output/review paths, independently rebound in `independent_source_review_retry.json`; model, declaration and gates are byte-identical. The passing retry takes2.359s/525.5MB, with.988s geometry and.022s setup. At h100 the zero-input U/G/C calculations take.216/.215/.286s; declared factor arrays use52.9MB, DP arrays.780MB, and C evaluates4,590,450 recurrence/base cells. These are diagnostic costs, not comparative receiver timings; the failed attempt's total elapsed time was not serialized. No noisy proper-information phase, probability-calibration claim, allocation implementation or receiver promotion is selected by these checks.

On 18 November a separate $h=1,2$ reference integrates the exact prefix likelihood over all 8192 unknown patterns or all 67,108,864 ordered pairs, including repeats. A positive overlap correction enforces one shared pair across the prefix. Tiny all-payload enumeration passes; the 7001 zero-input pair calculation takes 2.834 s with peak process RSS 562.2 MB. A finite excluded-ID bank changes the projected law very little on these four banks: each prefix cell has at least $2^{64}$ full-message preimages. The largest observed excluded fraction of a fiber is at most $4.24\times10^{-22}$. This bound is conditional on the original one/two-slot source model. [Exact prefix design](../results/polar_dec35_exploration_2026-11-11/algebra/minimum_groups/exact_prefix/design.json)

A population bound now rejects the 50% standalone prefix-queue target even under exact inference. For a designated slot and any distinct Q-pattern queue depending only on the common signed prefix, binary data processing bounds the KL of inclusion versus $Q/P$ by the information in the prefix. Revealing all other transmitted words provides a single-user upper bound at any load. Each included pilot contributes at most $\rho/2$ and each uniform independent chip at most $\frac12\log\cosh\rho$ nats, using its actual balanced energy-to-noise ratio $\rho$. For Q=105/P=8192 the four coverage ceilings are .249828/.272818/.255432/.263745. Even the largest contiguous independent prefixes (946/859/876/887 resources) have ceilings .362585/.342868/.346786/.349225. The same obstruction holds at every shorter contiguous independent prefix. It does not bound noncontiguous masks or full-resource statistics. [Numerical certificate](../results/polar_dec35_exploration_2026-11-11/algebra/minimum_groups/exact_prefix/information_bound/sharper_results.json) [Maximal-prefix certificate](../results/polar_dec35_exploration_2026-11-11/algebra/minimum_groups/exact_prefix/information_bound/maximal_results.json)

**Noisy proper-score and queue tests, 18 November.** Each of the four geometries 7001–7004 receives 16 new IID source/noise draws at each of $h=1,2$, under correct cancellation. The exact minimum-prefix top105 includes 10/64 copies at one slot and 14/128 at two. The full-resource magnitude queue used by DEC-35 and the full independent-sign score each include all 192. The prefix-optimal posterior coverage fraction averages .1046–.1286 across the eight strata. Distributing U's expected group counts uniformly across each group's patterns gives .0499–.0590. There are no repeated full messages or patterns in these draws. The finite reference explicitly includes both possibilities. [Controlled outcomes](../results/polar_dec35_exploration_2026-11-11/algebra/minimum_groups/exact_prefix/run/noisy.json)

U's stratum-mean whole-count posterior KL is .00965–.02937 nats. G and C reduce it by less than .00022 nat in every stratum, below the declared .01-nat and 10% gates. Median exact calculation time is 2.49 ms at $h=1$ and 3.022 s at $h=2$. The 128 exact calculations take 193.476 s in total, full magnitude ranking 1.889 s, and the complete diagnostic 217.139 s with peak RSS 472.0 MB. These timings overlap a separate physical audit. Independent review regenerates all 128 physical inputs and full-resource queues, re-sums all 64 one-slot pattern laws and two fixed two-slot endpoints by a separate pair calculation. Maximum differences in log evidence and coverage are $1.14\times10^{-13}$ and $3.34\times10^{-16}$. The remaining 62 two-slot cases have stored-outcome and gate checks. No SCL queries or complete receiver actions enter these diagnostics. [Audit](../results/polar_dec35_exploration_2026-11-11/algebra/minimum_groups/exact_prefix/run/audit.json)

The fixed-bank fiber calculation passes 40 restricted-source checks against tiny complete-word enumeration. With the actual four archived banks, the two-slot projected-posterior change is below $8.48\times10^{-22}$ in total variation for every signed-prefix observation. Inverting the coverage certificate gives necessary queue sizes of 655–775 on the minimum prefixes and 331–386 on the maximal independent prefixes to reach 50% expected coverage. Stop the standalone prefix queue and the two tested refinements over U at these loads. The separately assessed terminal rule retains observations from all resources. [Bank-exclusion calculation](../results/polar_dec35_exploration_2026-11-11/algebra/minimum_groups/exact_prefix/fiber/results.json) · [Necessary query counts](../results/polar_dec35_exploration_2026-11-11/algebra/minimum_groups/exact_prefix/information_bound/necessary_query_counts.json)

The fixed-bit independent BF already includes the constant chip per pattern, and the existing source mean already includes its first moment. Earlier Nov6 activity/cavity fits erased all possible constant-chip resources; earlier normalized unary-count laws already supply related coefficient machinery. The noisy experiment above isolates the proposed joint group-count/cumulative-variance contribution under the full-source prefix law.

```bash
prefix_out="$PWD/results/polar_exact_prefix_reproduction"
uv run python jobs/037_polar_tractable/diagnose_exact_prefix_patterns.py freeze --out "$prefix_out"
uv run python jobs/037_polar_tractable/diagnose_exact_prefix_patterns.py finite --out "$prefix_out"
uv run python jobs/037_polar_tractable/diagnose_exact_prefix_patterns.py noisy --out "$prefix_out"
```

The scripts write exclusively. Reproduce PhaseA in a fresh sibling directory with the retained source-matched original geometry/evidence; obtain a new bound independent finite review before running PhaseB:

```bash
group_replay="$PWD/results/polar_dec35_exploration_2026-11-11/algebra/minimum_groups_reproduction"
mkdir "$group_replay"
cp results/polar_dec35_exploration_2026-11-11/algebra/minimum_groups/design.json results/polar_dec35_exploration_2026-11-11/algebra/minimum_groups/finite.py results/polar_dec35_exploration_2026-11-11/algebra/minimum_groups/moment_error.py "$group_replay/"
uv run python "$group_replay/finite.py" freeze --cpu-released
uv run python "$group_replay/finite.py" run --cpu-released
# After the independent finite review is written and bound to this reproduction:
uv run python "$group_replay/moment_error.py" --cpu-released
```

Keep these diagnostics outside comparative receiver timing. Repeated prior vectors and old geometry seeds add no new noisy-frame population evidence.

## DEC-35: prospective exact query reuse and terminal count decision — 11 November 2026

The unchanged confirmed receiver is now DEC-35 in the existing registry. Its default continues to call raw128 without modifying any frozen confirmation source. The catalogue permits this decoder's partial sparse count output explicitly; it does not silently fill it toK. Nineteen focused registry/procedural/harness/DEC-14 combination checks pass, including a repeated-message scenario and query identity versus the direct provider.

The next phase separates a computational identity from a decision correction. A deterministic fixed-code SCL call on exactly the same LLR bytes has the same payload list, so a frame-local cache can replace that calculation while retaining the complete logical schedule, pattern association, candidate insertion, count refits and stopping decisions. The cache is not keyed solely by a probabilistic hash. All key/payload storage, lookup and actual decoding costs are charged. Separately, if final counts satisfy $d'\geq d$ componentwise with both totals at mostK, then $\sum_w\min(a_w,d'_w)\geq\sum_w\min(a_w,d_w)$ for every true multiset. Adding absent bank IDs only at final readout therefore cannot worsen count-PUPE. It can increase false copies; this is not false-output dominance, posterior calibration or new discovery. Existing multiplicities are preserved, while undercounted repeats on already-output IDs remain outside this particular completion.

The 32 former confirmation frames are now development evidence for these extensions. They contain 767 repeated contexts among 4620 SCL queries, corresponding to 9.912 s of previously paid decoding. Capped support completion changes 79→76 misses and 5→18 false copies; it fails the old +2 false-copy clause and does not repair any historical gate. The new criterion follows the declared count-PUPE decision objective and reports this tradeoff explicitly.

Before any new-panel observation, [the declaration](../results/polar_count_feedback_2026-11-11/design.json) fixes all 32 seeds 6601–6632/frame 0 under the original B100/K100/.5dB balanced IID known-K/noise contract. Both paths use the same native/rollback initialization, three-sweep raw128 schedule and 2000-move count limit. Alternating execution order controls gross timing order effects. Query reuse must preserve all states/outputs, remove at least 10% of physical SCL calls across at least four frames, reduce pooled continuation time by 10% and geometry-inclusive receiver time by 1%, and keep its cache below 8 MiB. Terminal completion must save two copies across two frames, preserve every prior count andK capacity, never increase misses, and add at most 5% receiver time. Both decisions require all 32 executions. No extra sweep, list or frame expansion repairs a failure. The [driver](../jobs/037_polar_tractable/diagnose_count_feedback.py) requires source-matched independent preflight before execution; no fresh outcome is claimed in this prospective entry.

### Fresh outcomes: both extension gates passed

All 32 fixed frames complete with source hashes unchanged. The reference and memoized paths have identical banks, queries, count moves, actions and stops. Both make 4830 logical queries; exact reuse executes 3780 SCL calls and serves 1050 hits on 12 frames. Maximum retained cache storage is 1,406,219 bytes including measured Python object overhead. Continuation wall time falls 64.086570→50.665145 s (20.94%); the complete receiver including geometry falls 382.595596→369.174171 s (3.508%). This meets all frozen computation gates without changing a single decoding result.

| Receiver / decision | Misses /3200 | False copies | Output copies | Bank miss floor | Seconds including geometry |
|---|---:|---:|---:|---:|---:|
| Ungated progressive rollback |106|30|3124|105|318.509026|
| Unchanged DEC-35 |66|6|3140|63|382.595596|
| DEC-35, exact query reuse |66|6|3140|63|369.174171|
| Reuse plus terminal support completion |63|26|3163|63|369.309868|

Terminal completion adds 23 copies: three true and 20 false. The three saves occur on 6602/6606/6623; no frame loses a match or exceedsK. Its .135698 s cost includes fresh bank construction and iterative F ranking when capacity is insufficient. It passes the separately declared count-PUPE gate, reducing 2.0625%→1.96875%, while worsening false outputs 6→26. The earlier +2 false-copy gate would fail and remains unchanged. This is a terminal decision improvement under the stated loss, not extra discovery, fewer false alarms or an optimal count-tail action.

Against rollback, unchanged DEC-35 improves seven frames, regresses one and ties 24, saving 40 copies overall. Deep stall 6624 supplies 32; the other 31 frames supply eight. Only 6624 hits the three-sweep cap with new IDs, so complete execution does not certify discovery convergence. This fresh observation supports the original receiver direction, but does not pool either confirmation panel or establish a general performance curve. [Complete result](../results/polar_count_feedback_2026-11-11/main/summary.json) · [Executed source freeze](../results/polar_count_feedback_2026-11-11/main/source_freeze.json)

**Independent verification.** The preflight exhausts 1940 loss cases, 4096 IID tuples, 700 provider action/truth cases and 21 direct objective additions; it checks 22 decision fixtures, six source/freeze guards, exact-byte cache identity/near-misses, cross-pattern reconstruction and repeated-message integration. The outcome audit verifies 12 frozen sources/ten unchanged shared sources, all 32 regenerated observations, 3198 independently encoded bank IDs, 78 count refits/67 moves/145 local states and all 9660 reference/reuse action–LLR contexts. All 4830 reuse inputs are reconstructed as full byte strings; 1050 hits and 3780 physical calls reconcile without relying on hash equality alone. All 32 completions and 12 ranked objective increments are independently checked. It replays 116 selected SCL calls and native/rollback on 6601/6632. Maximum physical gain discrepancy is 3.70e-11 and completion-increment discrepancy 1.72e-11. Audit 53.974 s/513.1 MB is separate; the study itself takes 435.150 s/516.0 MB. All 75 targeted tests pass. [Preflight](../results/polar_count_feedback_2026-11-11/audit/pre_main.json) · [Outcome audit](../results/polar_count_feedback_2026-11-11/audit/outcomes.json)

```sh
feedback_out="results/polar_count_feedback_replay_$(date -u +%Y%m%dT%H%M%SZ)"
uv run python -m unittest tests.polar_count_feedback_registry_test tests.polar_count_feedback_test
uv run python jobs/037_polar_tractable/diagnose_count_feedback.py --out "$feedback_out"
uv run python results/polar_count_feedback_2026-11-11/audit/outcomes.py --panel-dir "$feedback_out" --out "$feedback_out/outcomes_audit.json"
```

Use a fresh directory and the preserved source-matched passing preflight. Replaying these seeds is reproduction, not additional independent evidence. The registered default remains `run("DEC-35", scenario)`; `memoize=True` enables exact reuse and `complete_support=True` selects the separate terminal rule. Both preserve the fixed three-sweep/2000-move budgets; no additional decoder number is assigned. The full provider also retains `run(scenario, **params) -> (counts, meta)`, with cancellation and terminal actions separately recorded. The mathematical and implementation findings remain in Reports 9/10, in their existing structure.

The final Reports 9/10 contain 161/48 pages, with zero box warnings or undefined references. Their changed pages were visually inspected and canonical PDFs synchronized. Source/PDF hashes and the 75-test outcome are retained in the [final verification](../results/polar_count_feedback_2026-11-11/pdf_build/verification.json). The auxiliary [rate-zero algebra check](../results/polar_count_feedback_2026-11-11/audit/rate_zero_algebra.json) verifies79 rational identities and a static tree-operation census; it implements no optimized decoder and makes no runtime-gain claim. This completes the resumed goal's concrete-improvement criterion; the persistent-count and rate-zero directions remain untested receiver hypotheses.

## Prospective confirmation of the unchanged raw128 control — 11 November 2026

**Selection, not confirmation.** The unchanged `raw128`+CountBank control has63 misses against107 for rollback and105 for initial-bank refitting across the32 distinct frames of the three completed cavity/complementary panels. One frame contributes35 of the44 net gains; the other31 supply nine. This control is promoted **after inspecting those outcomes**. They motivate a fresh test, cannot be pooled into confirmation and reverse none of the failed cavity, complementary or changed-code gates. The primary code and parameters are unchanged. [Frozen declaration](../results/polar_continued_largeB_2026-11-11/raw_confirmation_design.json) · [Existing primary provider](../framework/polar_count_cavity.py) · [Driver](../jobs/037_polar_tractable/diagnose_raw_confirmation.py)

The original balanced B100/b87/CRC16/Nc512/P8192/n30000, K100, .5dB, known-K/noise IID source contract is fixed. Primary `continue_cavity(mode='raw128')` retains the native-plus-ungated-rollback initialization and all valid IDs, initial CountBank refitting, top105 raw absolute-residual patterns ranked at each sweep start, SCL128 on the latest count residual, and a refit only after a genuinely new bank ID. All legal IDs are retained; there are at most three sweeps and2000 moves per refit, with stopping after a whole no-new-ID sweep. The mechanism combines ordinary unknown-pattern discovery with unrestricted physical count updates. The pointwise IID category algebra is exact; Gaussian outside shape and local-mode readout remain approximations, and the final partial counts need not be the count-PUPE Bayes action.

**Matched readout-feedback control.** An independent legacy trajectory starts from common rollback and fixes `prepare(s,native_accepted)` and native valid IDs once. Its `fresh` set starts with actual progressive-query outputs and accumulates every subsequent query output. The whole initial bank is not inserted into `fresh`, which would bypass trusted-native repeat eligibility. A separate seen bank drives the same genuinely-new-ID trigger and stopping rule. Each triggered readout invokes unchanged `rollback_rescue.count_action`, preserving its two-weak-word/native-anchor rules, ten-candidate restriction, repeat eligibility and conditional-count-tail/partial modes. The same105-by-three ordinary query allocation uses its own latest residual. Per-query refits replace the old batch timing only in this control; equal allocation does not imply identical contexts or elapsed time. This tests the complete readout-feedback policy, not the Gaussian outside term alone. [Legacy wrapper](../framework/polar_legacy_continuation.py)

**Separate frozen decisions.** All32 fresh seeds6501–6532/frame0 must complete. Overall receiver success requires at least four fewer misses than rollback, four improved frames, at least two net recoveries after removing the largest per-frame improvement, and four globally distinct initial-bank-absent retained true IDs across three frames. False copies may exceed rollback by at most two overall, with no frame more than two misses worse. Both trajectories must finish without a count-move cap; a three-sweep stop with new IDs is reported rather than called discovery convergence. Separately, attribution requires at least two fewer misses than the matched legacy control. An overall pass remains a receiver result if attribution fails, but does not credit the new count formula or establish an optimal performance–cost frontier. Native, rollback and initial-refit controls remain explicit. There is no cost-ratio gate; all standalone setup, geometry, query and readout costs are charged. Overall failure parks this fixed budget/readout without expanding the panel or search to repair it.

**Preflight and current status.** Independent preflight passes before any new-panel observation:13 source hashes match, including the unchanged primary across the three earlier panels. It verifies512 finite IID samples/35 source categories/20 full-count endpoints, ten exact restricted conditional multiset states,18 gate fixtures, five freeze/provenance fixtures and a12-query/two-sweep synthetic legacy trajectory. The latter checks actual-discovery provenance, rediscovered native IDs, genuinely-new-ID triggers, latest-state residuals, fixed native inputs and cost reconciliation. Finite objective error is at most1.78e-15; restricted count-PUPE utility error is zero. These are implementation/algebra checks, not fresh receiver results. The separately frozen main panel is running; no partial outcome is used here. [Preflight source](../results/polar_continued_largeB_2026-11-11/raw_confirmation_audit/pre_main.py) · [Passed preflight](../results/polar_continued_largeB_2026-11-11/raw_confirmation_audit/pre_main.json)

```sh
raw_confirmation_out="results/polar_raw_confirmation_replay_$(date -u +%Y%m%dT%H%M%SZ)"
uv run python -m unittest tests.polar_legacy_continuation_test tests.polar_count_cavity_test tests.polar_full_pattern_test
# Reuse the preserved passing preflight; the driver verifies every declared source and design hash.
uv run python jobs/037_polar_tractable/diagnose_raw_confirmation.py --out "$raw_confirmation_out"
```

Use a fresh output directory and preserve the preflight JSON hashed by the primary source freeze. Replaying these same32 seeds is reproduction, not another independent confirmation. Full outcome auditing follows completion; no new decoder ID or algorithmic novelty is claimed by promoting a control.

## Unchanged section-code replication: observed capability gate failed — 11 November 2026

**Why reopen this fixed construction.** The historical eight-query changed-encoder experiment found4 targets versus1 for original SCL128, but failed its1.15× time gate at138.46× query cost. That decision remains unchanged below. The user subsequently permitted substantially higher costs, motivating a separately declared fresh replication of the **same** eight length64 polar parents, dimensions13×7+12, original global CRC16,128-bit positive-factor rounding and128 complete legal samples. There is no dimension, precision or sample sweep. This changes the code and remains separate from the original balanced reference. [Declaration](../results/polar_continued_largeB_2026-11-11/section_design.json) · [Provider](../framework/polar_sectioned.py) · [Driver](../jobs/037_polar_tractable/diagnose_sectioned_source.py)

The operation computes a globally CRC-conditioned one-user source law under a declared scalar Gaussian exterior. Exact integer XOR contractions join61440 local input states through65536 syndrome states; suffix conditioning reconstructs complete87-bit payloads. Exactness concerns the rounded positive factors. Physical exponentials, conditional probability conversion and RNG sampling remain floating computations. Local input/output factors and global CRC dependence are retained; original length512 polar coupling and non-Gaussian/correlated nuisance structure are lost. Unknown-pattern allocation and multiuser count readout are not implemented by this provider.

**Frozen paired panel.** Use all first16 source slots on fresh seeds6001–6004/frame0:64 supplied-pattern targets in four independent frames. Both encoders transmit the same100 IID full messages with the same original placements, balanced amplitudes and Gaussian noise, each using its own encoded waveforms. Payload/channel resource rates and unit energy are unchanged. Each query uses the untouched full observation, its encoder's exact unconditional mean and variance `noise+99/n`; no nuisance cancellation or isolation is supplied. All64 queried frame/pattern contexts are distinct in this realization; one target has a same-pattern companion elsewhere in its frame. Natural repeats remain allowed. SCL128/512/4096 controls run on the original encoder's paired observation.

The sampler uses exactly one fixed128-draw set per target. After all outputs are fixed, an observer records the target's exact rational probability under the rounded law and its nominal inclusion `1-(1-p)^128`. These are not calibrated probabilities for the original physical multiuser posterior. The capability gate requires observed hits and summed nominal expected hits each at least2 above SCL4096, at least4 sampled targets absent from **every** original SCL list across at least2 frames, and complete valid execution. There is no runtime-ratio gate.

| Conditional provider | Target hits /64 | Query seconds | Conditional seconds including geometry/setup |
|---|---:|---:|---:|
| Original SCL128 |12|.832|5.174|
| Original SCL512 |18|2.179|6.520|
| Original SCL4096 |23|13.289|17.631|
| Changed-code128 samples |23|129.018 weighting plus sampling|134.996|

Independent local hard section decisions recover0 targets. Changed-code nominal expected inclusion is25.45091098, and18 sampled targets absent from all original lists occur across all four frames. Expected-inclusion, exclusivity and integrity clauses pass. **Observed inclusion ties SCL4096 at23 instead of reaching25, so the frozen capability gate fails.** Expected recovery does not replace realized recovery. The18 exclusive targets arise from different transmitted codes and physical observations; their candidate banks cannot be united into a receiver for either system. No fresh resampling, budget increase, target selection or complete-receiver integration follows. [Primary summary](../results/polar_continued_largeB_2026-11-11/section_conditional/summary.json)

**Costs and numerics.** Weight construction/contraction costs47.062s, sampling81.956s and complete-ID reconstruction.056s. Reusable interface setup costs.203s; four changed-model constructions1.377s and common geometry4.340s are also charged. The changed conditional path is about7.66× the SCL4096 path, but cost is not the rejection clause. Study time151.858s and peak739.0MB include all arms; source generation.158s and observer work.246s remain separate from receiver-provider cost. The maximum local relative rounding bound is3.73e-16 against already computed binary floating factors; transformed integers reach1041bits. This bound does not cover exponentiation, floating sampling or the nuisance approximation.

**Independent verification.** Five implementation tests and a separate preflight cover three exhaustive small codes at three weight scales, exact integer normalizers/target probabilities,273 conditional prefixes, archived-versus-ported sample identity and the paired physical/source contract. Maximum conditional discrepancy is1.11e-16 and unrounded log-normalizer discrepancy2.85e-14. Seventeen synthetic gate/provenance cases check threshold boundaries, missing controls, frame coverage and stale-source rejection. The outcome audit checks9 frozen sources,4 reconstructed paired observations,128 LLR hashes,8192 independently encoded changed draws,58 ordinary candidate records, all64 target scores and rounded numerator/saved-denominator ratios, metrics and cost sums. Five predetermined queries—slot0 in every frame plus6001/slot15—independently reproduce their full integer normalizers and128-draw lists;15 original SCL replays match. Maximum physical-score discrepancy is1.28e-13. Audit18.265s and peak612.6MB are separately charged. These are numerical implementation checks, not a physical posterior or population performance certificate. [Preflight](../results/polar_continued_largeB_2026-11-11/section_audit/pre_main.json) · [Outcome audit source](../results/polar_continued_largeB_2026-11-11/section_audit/outcomes.py) · [Outcome audit](../results/polar_continued_largeB_2026-11-11/section_audit/outcomes.json)

Park this fixed standalone changed-code discovery construction at these budgets. Preserve its weighted-interface algebra and earlier cost-only failure without adopting the encoder or declaring redesigned codes exhausted. Report9 extends the existing EntryBD immediately beforeBE; Report10 extends the existing changed-encoder discussion. No new letter or decoder ID is created. The overarching large-B goal remains active.

```sh
section_out="results/polar_sectioned_replay_$(date -u +%Y%m%dT%H%M%SZ)"
uv run python -m tests.polar_sectioned_test
# Reuse the preserved passing preflight; the driver checks its design/source hashes.
uv run python jobs/037_polar_tractable/diagnose_sectioned_source.py --out "$section_out"
uv run python results/polar_continued_largeB_2026-11-11/section_audit/outcomes.py --source "$section_out" --out "$section_out/outcomes_audit.json"
```

Use fresh output directories and preserve the preflight artifact hashed by the primary source freeze. The panel is a reproduction of the declared four-frame conditional test, not additional population evidence. The audit's five replay indices are fixed before outcomes. A post-audit CLI amendment adds an optional `--out` and refuses an existing output path; its executed original source is preserved as `section_audit/outcomes_initial.py`, with source/result hashes in `output_cli_amendment.json`. The primary results and preflight are unchanged.

### Prospective original-encoder test: independent complementary discovery branches

A separate paid-bank diagnostic on all16 completed cavity frames refits the full union of the `all_ids` and `raw128` banks from their common rollback action. It retains complementary discoveries, giving14/5 development/validation misses versus15/6 for the cavity arm and16/6 for raw128. Those observations were already paid and inspected; this is post-outcome mechanism evidence, not fresh replication and not a reversal of either failed allocation gate. [Paid-union diagnostic](../results/polar_continued_largeB_2026-11-11/cavity_audit/paid_union_refit.json)

The separately frozen next hypothesis runs the two **unchanged** branches from the same native-plus-rollback counts and bank, preserving their independent state trajectories. It unites every complete candidate, including false candidates, and performs one final unchanged CountBank refit from the common rollback counts. Reused observations are not multiplied as independent evidence, branch outputs are not extra users, and final counts are not a componentwise maximum. The same original balanced encoder/IID contract applies. Both full branch costs plus union/refit work are charged after one shared initialization. A raw210 control uses210 ranked SCL128 queries per sweep and at most3 sweeps, matching the two branches'630-call maximum rather than claiming equal elapsed time.

Development uses all16 fresh frame-zero seeds6301–6316; only a complete pass licenses unchanged validation on all6401–6416. The union must save at least4 copies versus rollback, beat initial refit and both standalone branches strictly, and save at least2 versus raw210. It must retain4 globally distinct initial-bank-absent true IDs across3 frames, including2 absent from the raw210 bank across2 frames and1 absent from the standalone cavity bank. False-copy, per-frame regression and completion clauses apply independently on each panel. The declaration permits no pooling or adjacent branch/order/budget sweep after failure. **No fresh complementary-receiver outcome is claimed here.** [Prospective declaration](../results/polar_continued_largeB_2026-11-11/complementary_design.json)

## Original-encoder raw continuation: independent confirmation passed — 11 November 2026

**Outcome.** The unchanged raw128+CountBank receiver passes both independently frozen confirmation gates on32 untouched frames6501–6532/frame0. It misses79 of3200 copies, versus115 for native-plus-progressive rollback and109 for a legacy readout using the same105-by-three raw-query allocation. Geometry-inclusive time rises from281.860s rollback to343.027s, about22%; the legacy control costs342.368s. This supplies the intended positive research outcome: a substantiated algebraic route with a measured complete large-B receiver improvement at the declared cost and operating point. It is not a universal decoder, full-posterior solution or performance–cost frontier claim. The research phase is complete, including final report/PDF verification, with the limitations below preserved. [Frozen declaration](../results/polar_continued_largeB_2026-11-11/raw_confirmation_design.json) · [Driver](../jobs/037_polar_tractable/diagnose_raw_confirmation.py) · [Complete result](../results/polar_continued_largeB_2026-11-11/raw_confirmation/summary.json)

**Selection and exact construction.** The primary was an ordinary raw128 control in three previous panels. Those32 distinct frames gave107 rollback misses versus63 raw128, but35 of44 gains came from one frame. Promotion was explicitly post-outcome selection, recorded before the new confirmation; those old panels are not pooled with the fresh32 to repair a gate. The primary implementation and its shared encoder/initialization sources remain byte-identical to the prior freeze. Earlier failed projection, conditional, cavity, union and changed-encoder allocations retain their scoped conclusions.

The reference is the unchanged original balanced B100/b87/CRC16/Nc512/P8192/n30000 encoder, K100, Eb/N0=.5dB (`noise_variance=1/(200*10**.05)`), IID uniform messages and known K/noise. Patterns and complete messages are unknown to the receiver. Native decoding and ungated progressive rollback provide the initial action and every observed valid ID. CountBank then fits unrestricted nonnegative integer counts over this complete bank. Each of at most three sweeps freezes105 raw-absolute-residual patterns, queries SCL128 using the latest count residual and variance `noise+max(h-1,0)/n` with `h=K-sum(counts)`, retains every valid complete ID, and refits after a genuinely new bank ID. A full sweep with no new IDs stops discovery. Count refits retain the2000-move cap; no parameter was changed for confirmation. Repeated patterns/messages remain legal, with complete CRC/polar identities and physical atom interactions preserved.

For a fixed bank, the IID outside-category coefficient, outside mean and covariance trace are exact; the omitted sum's isotropic Gaussian shape and the local add/drop/swap count mode are approximations. Code, placement and physical interactions between explicit complete candidates are retained. Restricting discovery to bounded SCL lists discards undiscovered messages; the outside category represents their count and approximate aggregate contribution rather than excluding them from the source law. This is a targeted discovery/conditioning/readout approximation, not reconstruction of a normalized full posterior. Final partial actions are evaluated directly by multiplicity-aware count-PUPE, with false copies and output size also reported. [Primary API](../framework/polar_count_cavity.py) · [Count objective](../framework/polar_full_pattern.py)

The attribution control uses the unchanged legacy `prepare`/`count_action` calculation: preparation on original native accepted IDs once, fixed native-valid IDs, and `fresh` initialized to **actual progressive discoveries**, separately from the complete seen bank. Every query output enters `fresh`, including an already-seen native ID; only a genuinely new seen ID triggers readout. Both paths receive the same105-by-three SCL128 allocation, but their count feedback can create different later contexts. The old two-weak-native/top-ten restrictions and partial/conditional count-tail modes remain unchanged. This comparison identifies the complete readout-feedback policy, not a unique contribution from the Gaussian outside formula. [Legacy provider](../framework/polar_legacy_continuation.py)

**Fresh confirmation and concentration.** The overall gate requires four net saved copies, four individually improved frames, at least two net saves after removing the single largest improvement, four globally distinct new retained IDs across three frames, false-copy/regression limits, and all32 complete executions. Separate attribution requires at least two fewer misses than the legacy control; attribution failure would not erase an overall positive result.

| Receiver | Count misses /3200 | False copies | Output copies | Bank miss floor | Seconds including geometry |
|---|---:|---:|---:|---:|---:|
| Native |174|23|3049|173|245.653|
| Progressive rollback |115|19|3104|114|281.860|
| Initial-bank refit |117|5|3088|114|282.802|
| Fixed raw128+CountBank |79|5|3126|76|343.027|
| Same-allocation legacy readout |109|18|3109|99|342.368|

The observed count-PUPE falls from3.59375% to2.46875% against rollback. There are eight improved, two regressed and22 tied frames;38 new true IDs survive across seven frames. Both declared gates pass. Nevertheless,31 of36 net saves occur on the single severe-stall frame6506, where77 misses become46 while the legacy control stays at77. On the other31 frames the primary saves five net copies versus rollback and loses one net copy versus legacy. Thus the whole-policy attribution advantage is dominated by that one stalled frame;31 recovered users are not31 independent population replications. The confirmation spread gate passes without making this concentration disappear.

**Why6506 separates the policies.** Native decoding accepts16 distinct IDs,15 true and one false; rollback reaches23 true copies plus that false copy. Initial CountBank refitting makes no move. At query18 both paths discover the same new true ID from the same count state. CountBank adds it at declared objective gain9.860941458. The legacy top-ten list excludes it and keeps its action unchanged, so subsequent cancellation feedback differs.

All nine legacy readouts on this frame use partial mode with h=86. They preserve the16 original native IDs, and two weak-native reservations consume two of the ten candidate slots, leaving at most eight additional distinct identities. All100 true messages in this frame are distinct. With one false fixed native ID, this policy can therefore match at most23 true copies on this frame, even though repeated output counts remain legal. It reaches that ceiling. Its full bank covers32 true IDs, while the primary covers and retains54. The31-copy action gap decomposes into22 additional true bank IDs and nine avoided in-bank readout losses. This is concrete evidence for unrestricted retention and cancellation feedback relative to that restricted policy; another unrestricted readout might achieve similar gains. It does not isolate the Gaussian approximation as the cause. [Causal reconciliation](../results/polar_continued_largeB_2026-11-11/raw_confirmation_audit/causal.json)

**Readout harm remains visible.** Initial-bank refitting alone worsens115 misses to117. Correct-word deletions cause the final primary's three in-bank misses: one on6507 and two on6517. An initial true-word replacement on6516 offsets one lost copy in the aggregate. These moves increase the implemented objective and are independently verified, but that objective is not a count-PUPE certificate. The primary's regressions are exactly +1/+2 copies on6507/6517; no post-outcome hybrid removes them. Its bank floor76 remains below its79 actual misses.

**Actual work and reproducibility.** Both paths execute4620 SCL calls and44 sweeps across the panel. Primary SCL costs59.178s, total continuation61.164s; CountBank refits cost.837s, initial banks.450s, ranking.434s, and LLR preparation.063s. Legacy SCL costs59.199s, total continuation60.506s, preparation.426s and readouts.028s; atom/residual reconstruction and all remaining setup/update/hash costs are charged. Bank-construction counters overlap initial/update timings and are not added twice. Common geometry costs32.563s, source generation.500s, complete all-arm study405.300s and peak RSS525.6MB. On6506 the primary reaches the declared third-sweep cap with new IDs still arriving; its other31 frames and all32 legacy trajectories stop after a no-new-ID sweep. No count cap is hit. This establishes completion of the finite allocation, not discovery convergence on6506.

Independent preflight checks unchanged primary provenance, source algebra, exact finite legacy count-tail readout,18 gate fixtures and five freeze fixtures, including that overall success remains distinct from attribution. The outcome audit verifies13 frozen sources, ten unchanged shared sources,32 independently regenerated frames, all9240 action/LLR hashes,3162 encoded bank words,75 CountBank refits/55 moves/130 local states, and148 selected SCL replays. Native/rollback initialization is replayed on6501/6532. All20 legacy readouts reproduce the old function and independently satisfy weak/top-ten selection plus14 partial-rule checks or six conditional count-tail calculations over222 states. Maximum physical gain discrepancy is2.18e-11; conditional utility discrepancy is zero. All metrics, concentration/spread gates, global-ID novelty, costs and both passed decisions reconcile. Audit cost49.992s, peak513.1MB, is separate. Audit-time Python/NumPy/SciPy/platform versions and `uv.lock`/`pyproject.toml` hashes are retained as environment provenance. [Preflight](../results/polar_continued_largeB_2026-11-11/raw_confirmation_audit/pre_main.json) · [Audit source](../results/polar_continued_largeB_2026-11-11/raw_confirmation_audit/outcomes.py) · [Outcome audit](../results/polar_continued_largeB_2026-11-11/raw_confirmation_audit/outcomes.json)

The phase's combined62-test suite passes. Final Reports9/10 contain159/46 pages, with zero box warnings or undefined references; the added outcome pages were visually inspected. Source/PDF hashes, passed outcome/audit artifacts and these checks are retained in the [final verification](../results/polar_continued_largeB_2026-11-11/pdf_build/verification_raw_confirmation.json). The positive result is limited to this source, known-K/noise contract, code, load, operating point and fixed budget; performance under other loads, SNRs, source laws or heavier multiplicities remains open. The approximately22% cost increase over rollback and nearly equal cost against legacy are measured, not an optimal tradeoff guarantee. No extra frame, list, query or sweep expansion is needed to complete this frozen investigation. Earlier negative constructions remain parked; the separate small-alphabet final experiments and paper remain outside scope.

```sh
raw_confirmation_out="results/polar_raw_confirmation_replay_$(date -u +%Y%m%dT%H%M%SZ)"
uv run python -m unittest tests.polar_legacy_continuation_test tests.polar_count_cavity_test tests.polar_full_pattern_test
uv run python jobs/037_polar_tractable/diagnose_raw_confirmation.py --out "$raw_confirmation_out"
uv run python results/polar_continued_largeB_2026-11-11/raw_confirmation_audit/outcomes.py --panel-dir "$raw_confirmation_out" --out "$raw_confirmation_out/outcomes_audit.json"
```

For a constructed scenario, the receiver contract remains `framework.polar_count_cavity.run(scenario, mode="raw128") -> (counts, meta)`. Use fresh output paths and source-matched preflight artifacts. The commands replay the existing confirmation cases; they are not another independent confirmation.

## Complementary cavity/raw branches: strong-control gate failed — 11 November 2026

**Result and scope.** A separately frozen complete receiver under the unchanged original balanced B100/b87/CRC16/Nc512/P8192/n30000, K100, .5dB, known-noise IID contract misses40 of1600 transmitted copies, versus82 for progressive rollback and41 for each ordinary raw continuation. The combination therefore gains only one copy over the strong raw210 control and produces only one raw210-bank-exclusive true ID on one frame. It **fails** the declared two-copy and two-exclusive-ID/two-frame clauses. No reserved6401–6416 validation is triggered. This is an observation-driven complete receiver result with a real restoration witness; it establishes neither a repeatable advantage over the strong control nor a family-wide negative result. The overarching large-B goal remains **active**. [Declaration](../results/polar_continued_largeB_2026-11-11/complementary_design.json) · [Provider](../framework/polar_complementary_cavity.py) · [Driver](../jobs/037_polar_tractable/diagnose_complementary_cavity.py)

**Why this was a distinct bounded test.** The preceding105-call shared allocation made current-ID repair compete with raw unknown-pattern discovery. A post-outcome diagnostic on all16 already-paid6101–6108/6201–6208 frames unions every all_ids/raw128 bank ID and runs one CountBank refit from common rollback counts. It yields14/5 misses and zero false copies, against15/6 for all_ids and16/6 for raw128; bank floors are13/5. The4/2 new retained IDs span two frames in each old panel. All16 refits and15 moves were independently verified, with no new SCL calls. These reused panels motivate separate allocation; they do not repair the old validation failure or constitute new population evidence. [Saved support analysis](../results/polar_continued_largeB_2026-11-11/cavity_audit/paid_union_saved.json) · [Frozen post-outcome diagnostic](../results/polar_continued_largeB_2026-11-11/cavity_audit/paid_union_refit_design.json) · [Refit result](../results/polar_continued_largeB_2026-11-11/cavity_audit/paid_union_refit.json)

The new receiver runs the unchanged all_ids and raw128 branches in **independent count trajectories**, both initialized from exactly the same native-plus-rollback counts and complete bank. Each retains its105 SCL128 calls/sweep, at most three sweeps, and existing stop/refit rules. Every complete valid ID from both banks, including false candidates, enters one union. A single unchanged CountBank refit starts again from common rollback, not either branch's final action or their componentwise maximum. Candidate discovery is the approximation being combined. Original CRC/polar codewords, ODMA placement, complete-message association and repeated integer counts remain exact. The final bank uses its fixed-bank IID source coefficient and exact outside moments once, with the existing Gaussian-isotropic outside shape and local-mode approximations. Shared observations and repeated discoveries are not multiplied as independent likelihoods or counted as additional users.

The stronger raw210 control starts independently from the same rollback state, freezes the top210 raw absolute-residual patterns at each sweep start, and queries them using the latest residual with SCL128. It keeps all valid IDs and refits after new IDs. Its maximum630-call budget matches the two105-by-three branches combined; equal elapsed time is not assumed. The frozen gates require four fewer misses than rollback, strict improvement over each branch and refit-only, two fewer than raw210, four globally distinct new retained IDs across three frames, two raw210-bank-exclusive retained IDs across two frames, and one retained ID absent the all_ids bank. False-copy, per-frame regression and completed-execution clauses also apply. Fresh validation must pass independently if development licenses it.

**All16 fresh development frames6301–6316/frame0.** Times include one geometry/native/rollback initialization per receiver; the complementary receiver pays both branch searches, both bank constructions/refits, union construction and its final count refit.

| Receiver | Count misses /1600 | False copies | Output copies | Bank miss floor | Seconds including geometry |
|---|---:|---:|---:|---:|---:|
| Native |110|21|1511|110|119.887|
| Progressive rollback |82|15|1533|80|138.196|
| Initial-bank refit |80|1|1521|80|138.668|
| Current-ID all_ids |58|0|1542|57|171.783|
| Ranked raw128 |41|1|1560|41|171.808|
| Ranked raw210 |41|1|1560|41|207.305|
| Complementary union |40|0|1560|40|205.901|

The union retains40 previously absent true IDs across6301/6302/6303/6306/6310/6316;17 are absent from the all_ids bank. The only raw210-exclusive ID is on6310. All other gate clauses pass, including the four-copy rollback gain and strict improvement over both branches. Union miss floor40 equals its actual misses, so its remaining failures are not in-bank readout exclusions. Initial banks total1550 IDs; union banks1601. [Complete summary](../results/polar_continued_largeB_2026-11-11/complementary_development/summary.json)

**Gain concentration and the actual witness.** Of42 net copies saved against rollback,35 occur in the single stalled6303 frame:57 misses become22 under raw128, raw210 and the union. The other15 frames supply seven net saves, including two already produced by initial-bank refitting. Those35 discoveries are dependent successes in one frame, not35 population replications. Raw210 adds no recovered copy over raw128 in this panel despite its larger allocation. On6303 all three underlying policies finish their declared third sweep with new IDs still arriving; the other15 frames stop after a no-new-ID sweep. No count-move cap is hit. Thus the bounded executions are complete, while discovery convergence on6303 is not established. The observed cap does not automatically license more sweeps or a larger query budget.

On6310/pattern4620, all_ids query61 restores a current false word and finds a different true payload. The current count state contains the other99 true copies, so the restored observation is exactly the target waveform plus physical noise. Raw210 query145 visits the **same pattern from the identical count state** and returns no valid payload; raw128 never visits that pattern. The successful full-count replacement has physical log-posterior gain17.427315086. This supplies a direct observation-level restoration witness, beyond merely querying a pattern missed by ranking. It remains one ID/frame, below the frozen repeated-capability criterion. Indices are zero-based. [Saved-trace causal analysis](../results/polar_continued_largeB_2026-11-11/complementary_audit/causal.json)

**Work and verification.** The underlying all_ids/raw128/raw210 searches make2520/2520/5250 SCL calls, costing32.087/32.352/67.660s respectively. Their total continuation costs are33.586/33.611/69.107s. Complementary continuation beyond rollback costs67.704s, including.503s union work (.226s bank construction and.275s final count refits); its final refits accept48 moves. Counting actual underlying work once gives10290 queries,180 count refits and190 moves across all arms. Standalone branch records duplicate already-paid wrapper executions and add no work. There are5768 distinct within-frame `(pattern, LLR hash)` contexts; all4522 repeated calls remain charged. Geometry costs16.966s, source generation.255s, total all-arm study276.139s, peak RSS467.3MB. No elapsed-cost gate causes the failure.

The independent preflight binds the exact design and13 sources, checks512 finite IID samples/35 count categories/20 full-count physical endpoints,20 gate cases, six provenance cases, independent branch trajectories, duplicate-ID handling and latest-state raw210 scheduling. The outcome audit regenerates all16 frames, verifies all10290 action/LLR hashes and2351 candidate records, checks180 refits/190 moves/370 local states, and replays118 predetermined SCL queries plus native/rollback initialization on6301/6316. All16 union decisions start from common rollback; all costs, complete counts, floors, global-ID attribution and failed gates reconcile. Maximum physical gain discrepancy is2.78e-11. Audit cost35.112s and peak555.8MB are separate. [Preflight](../results/polar_continued_largeB_2026-11-11/complementary_audit/pre_main.json) · [Audit source](../results/polar_continued_largeB_2026-11-11/complementary_audit/outcomes.py) · [Outcome audit](../results/polar_continued_largeB_2026-11-11/complementary_audit/outcomes_development.json)

Park this frozen independent-branch combination after its strong-control gate fails. Preserve the real restoration witness, the ordinary raw-continuation gains and their concentration; do not turn them into a validated complementary-receiver claim, a relaxed gate or an automatic budget escalation. No algorithmic family is exhausted and the separate small-alphabet paper remains outside this workstream.

```sh
complementary_out="results/polar_complementary_replay_$(date -u +%Y%m%dT%H%M%SZ)"
uv run python -m unittest tests.polar_complementary_cavity_test tests.polar_count_cavity_test tests.polar_full_pattern_test
uv run python jobs/037_polar_tractable/diagnose_complementary_cavity.py --panel development --out "$complementary_out/development"
uv run python results/polar_continued_largeB_2026-11-11/complementary_audit/outcomes.py --panel-dir "$complementary_out/development" --out "$complementary_out/development/outcomes_audit.json"
```

Use fresh output paths. These commands reproduce the existing development panel; they do not create an independent population replication. The driver requires the source-matched preflight and rejects validation after a failed development gate.

## Bounded current-ID cavities: development pass, fresh validation failure — 11 November 2026

**Question and exact boundary.** The preceding full-pattern witness motivates a bounded allocation that revisits current decoded IDs. If a false canceled word u substitutes for a true word w on the same pattern, and all other cancellations are correct, the raw residual is `phi(w)-phi(u)+noise`; restoring one copy of u gives the exact original single-user observation for w. Unknown companions or other cancellation errors invalidate the isolated-channel conclusion. Correctly canceled companions, including repeated copies, do not. The receiver never knows which ID is false: patterns and restoration candidates come only from its current counts and observation rankings. All original CRC/polar constraints, IID repeats and complete-message identities remain in the decoder. The shared CountBank objective retains its stated Gaussian-outside and local-mode approximations. [Declaration](../results/polar_continued_largeB_2026-11-11/cavity_design.json) · [Implementation](../framework/polar_count_cavity.py) · [Prior-policy audit](../results/polar_continued_largeB_2026-11-11/full_coverage_audit/cavity_policy_prior_audit.json)

This is a comparison of specific allocations under the unchanged original balanced B100 reference, not a claim that cavity decoding is new. The nearest existing operations include weak one/two-copy rollback, restored top24 patterns with restricted native-anchored readout, and random-slot cavity proposals. All new arms start from exactly the same native-plus-rollback action and complete bank, with the same unrestricted initial CountBank refit. No supplied pattern or truth-dependent acceptance is used.

**Frozen policies.** `all_ids` freezes the sorted current distinct-ID queue at each sweep, queries one restored copy per still-occupied ID with SCL128, then ranks raw patterns using the latest residual and fills the remaining105-call budget. Withdrawn queue IDs are skipped. `ranked_restore` instead takes105 patterns from the sweep-start raw residual ranking and restores all current copies on each queried pattern. `raw128` queries105 ranked raw contexts; `raw512` queries40 with SCL512. The latter is a stronger ordinary search control with approximately comparable measured cost, not an asserted exact time match. Each query uses the latest count state, retains every valid ID and refits only after genuinely new IDs. Stop after a whole sweep with no new IDs or explicitly at three sweeps; count-move caps cannot pass. One-copy, whole-pattern and raw variances are `noise+h/n`, `noise+max(h+restored-1,0)/n`, and `noise+max(h-1,0)/n` respectively.

Development includes all eight fresh frames6101–6108/frame0. Each restoration arm must save at least two copies versus rollback, beat both raw controls and refit-only strictly, retain at least two globally distinct new IDs across at least two frames, and retain an ID absent from **both raw candidate banks**. False-copy, per-frame regression and complete-execution clauses also apply. The frozen choice among eligible restoration arms uses misses, false copies, measured geometry-inclusive time, then `all_ids` for an exact tie. The selected arm and both raw controls must independently pass the same gates on all6201–6208; validation is never pooled with development to repair failure.

**Completed receiver results.** Each panel contains800 transmitted copies across eight independent frames. Times include geometry and each receiver's baseline initialization.

| Receiver | Dev misses | Dev false | Dev seconds | Validation misses | Validation false | Validation seconds |
|---|---:|---:|---:|---:|---:|---:|
| Native |28|11|65.600|21|7|76.382|
| Progressive rollback |18|9|74.659|7|5|85.456|
| Initial-bank refit |18|2|74.900|7|1|85.696|
| Current-ID `all_ids` |15|0|92.817|6|0|100.762|
| Ranked whole-pattern restoration |16|2|88.636|—|—|—|
| Ranked raw SCL128 |16|2|88.669|6|1|99.342|
| Ranked raw SCL512 |16|2|91.354|6|1|100.743|

Development `all_ids` passes every gate: three retained new IDs on6104/6107, two absent from both raw banks. Ranked restoration fails strict superiority, two-frame novelty and raw-bank exclusivity. The selected unchanged `all_ids` policy then **fails fresh validation**: it saves only one copy versus rollback, ties both raw controls, and supplies only one new retained ID on6208. That ID is raw-bank exclusive, but cannot satisfy the other clauses. All arms finish declared sweeps without a count cap, stopping on no new IDs; this failure is neither incomplete execution nor a cost-only rejection. Output totals for all_ids are785/794 in development/validation; both raw controls output786/795. [Development summary](../results/polar_continued_largeB_2026-11-11/cavity_development_corrected/summary.json) · [Validation summary](../results/polar_continued_largeB_2026-11-11/cavity_validation/summary.json)

Development query totals are1365/1050/1050/480 for all_ids/ranked_restore/raw128/raw512; validation uses1155/1050/440 for all_ids/raw128/raw512. All_ids SCL costs17.363/14.650s across the two panels, versus18.157/15.306s total continuation work beyond rollback. Its count refits cost.280/.204s, initial banks.113/.114s, ranking.123/.103s and LLR preparation.207/.177s; query-code setup, updates, hashing, conversions and remaining overhead are recorded separately. Bank-construction counters overlap initial-bank/update timings and are not added twice. Common geometry costs7.959/8.171s. Complete all-arm study times are137.961/130.381s, peak RSS572.2/507.8MB. The fresh all_ids/raw512 receiver times are nearly equal, but their count misses tie; the phase establishes no validated primary-metric advantage at that measured cost.

**What the discoveries actually show.** The two exclusive development rescues occur in one-copy queries6104/pattern2452/index30 and6107/pattern830/index8. Fresh validation has the same kind of event on6208/pattern3711/index50. Each restores a current **false ID** and immediately replaces it with a **different true ID** on the same pattern. Both raw controls—and the development ranked-restoration control—never query the relevant pattern. Every such pattern has one fitted and one true copy, so these cases distinguish current-ID scheduling from residual ranking; they do not establish superiority of one-copy over whole-pattern restoration. The exact isolated-noise identity is realized on6104. Five unknown true companions remain for the6107 query and one for6208, so those proposal channels retain their approximation.

The third development discovery,6107/pattern5902/query95, comes from raw fill and is shared with all controls. Conversely, all_ids never queries the true patterns4946 on6107 and4346 on6206 that raw controls decode. This exposes competition between current-ID coverage and raw discovery within the fixed105-call budget. Most one-copy calls reconfirm their restored ID:1265 of1277 development calls and1080 of1093 validation calls; these counts can overlap with calls returning additional IDs. Only9/5 one-copy calls add any new bank ID. [Both-panel causal trace](../results/polar_continued_largeB_2026-11-11/cavity_audit/panels_causal.json)

Development all_ids has15 misses against bank floor14. The sole gap is a correct word dropped by the common initial CountBank refit on6106 at objective gain1.617123799, also lost by every continuation control. That local move is implemented correctly; its objective is not a count-PUPE decision certificate. A correct initial-bank replacement on6103 offsets that loss in the aggregate refit-only count. Validation all_ids reaches its bank floor6. Discovery, count readout and false-output cleanup therefore remain distinct evidence.

**Frozen correction and independent verification.** The first development attempt stopped at the first progress callback because `mode` was supplied twice to logging. It produced no completed frame or outcome artifact. The failed directory/log remain preserved; a minimal callback-only fix was recorded before restarting in `cavity_development_corrected`. Numerical code, policy, source, panel and gates are identical. Independent diff review verifies that single change and the validation snapshot's exact match to corrected development. [Correction note](../results/polar_continued_largeB_2026-11-11/cavity_logging_correction.json) · [Logging audit](../results/polar_continued_largeB_2026-11-11/cavity_audit/logging_review.json)

The outcome audits independently regenerate all16 frames, verify12 source copies per panel, and check every action/LLR hash, context, queue, ranking, budget and bank update:3945 development and2645 validation queries. They verify52/36 refits,93/51 local count states,41/15 moves,1307/1103 candidate records and81/63 selected SCL replays. First/last baseline frames are replayed; stored native IDs and rollback batches establish provenance for all other initial banks. Maximum objective-increment discrepancies are2.42e-11/2.58e-11. Global-ID deduplication, separate two-frame novelty, raw-bank exclusivity, mode selection, validation provenance and all costs reconcile. Audit costs30.005/37.154s, peak493.5/549.1MB, are separate. The causal audit uses saved traces only. [Audit source](../results/polar_continued_largeB_2026-11-11/cavity_audit/outcomes.py) · [Development audit](../results/polar_continued_largeB_2026-11-11/cavity_audit/outcomes_development.json) · [Validation audit](../results/polar_continued_largeB_2026-11-11/cavity_audit/outcomes_validation.json)

**Decision and reproduction.** Park these declared policies and budgets after the fresh gate failure; no neighboring width/sweep/query-budget change follows automatically from that gate. The actual cancellation repairs and false-output improvements remain evidence, without a family-wide closure or a validated receiver claim. The overarching goal remains **active**. The previously defined section-code weighted interface, held unchanged, is a separate prospective lead under the user's higher cost tolerance; it uses a changed encoder and must keep its rate, energy, resource and receiver costs separate from the original reference. No new section-interface outcome is claimed here.

```sh
cavity_out="results/polar_cavity_replay_$(date -u +%Y%m%dT%H%M%SZ)"
uv run python -m unittest tests.polar_count_cavity_test tests.polar_full_pattern_test
uv run python jobs/037_polar_tractable/diagnose_count_cavity.py --panel development --out "$cavity_out/development"
uv run python results/polar_continued_largeB_2026-11-11/cavity_audit/outcomes.py --panel-dir "$cavity_out/development" --out "$cavity_out/development/outcomes_audit.json"
# The frozen selection must pass before validation; the validation driver enforces this.
uv run python jobs/037_polar_tractable/diagnose_count_cavity.py --panel validation --development-dir "$cavity_out/development" --out "$cavity_out/validation"
uv run python results/polar_continued_largeB_2026-11-11/cavity_audit/outcomes.py --panel-dir "$cavity_out/validation" --development-dir "$cavity_out/development" --out "$cavity_out/validation/outcomes_audit.json"
```

Use fresh directories; source snapshots and audit results are never overwritten. The commands reproduce the declared two-panel sequence, not an additional population replication or a relaxed validation gate.

## Complete finite-pattern receiver and count refit: 11 November 2026

**Frozen construction and evidence tier.** This is an observation-driven complete bounded receiver under the original balanced B100/b87/CRC16/Nc512/P8192/n30000, K100, .5dB, known-noise IID source contract. No true pattern, companion or candidate bank is supplied. The overarching large-B investigation remains **active**. The full-pass allocation fails its declared gate, while preserving one verified complete-message rescue. The small-alphabet final experiments and paper remain separate. [Declaration](../results/polar_continued_largeB_2026-11-11/full_pattern_design.json) · [Implementation](../framework/polar_full_pattern.py) · [Report 9, BG](reports/09_polar_bayesian_approximations.tex) · [Report 10](reports/10_polar_decoder_designs.tex)

For a bank of J complete IDs with counts a and h unresolved copies, exact aggregation of the IID source gives category weight proportional to `(M-J)^h/(h! product a_w!)`. Its exact outside mean and covariance trace determine an explicitly approximate isotropic Gaussian exterior. The resulting objective retains the changing Gaussian determinant, physical residual, outside source volume and factorial terms. At h=0 its objective equals restricted-bank physical multiset MAP; local ascent and the count-PUPE Bayes action remain distinct. The implementation checks every legal one-copy addition, deletion and replacement over the entire bank, with no fixed native anchors or top-ten cutoff, and records incomplete status at2000 moves. Bank growth recomputes the outside law; gains are compared only within a fixed bank.

Initialization is the established native receiver followed by ungated progressive rollback. Every valid ID from both enters the initial bank, and an initial-bank-only refit is the readout control. Discovery uses ordinary SCL128 for at most three full passes over all8192 patterns, ordered by absolute residual. Each pattern receives the current raw cancellation residual; occupied patterns also receive a context restoring all their fitted copies. Both contexts use the same pre-query action. All valid complete IDs are retained and genuinely new IDs trigger another refit. A full pass with no new IDs stops the receiver. Repeated patterns, repeated messages, complete-message association and output counts remain legal.

**Complete development outcomes.** All four predetermined frames5701–5704/frame0 finish two full passes without a resource cap. There are397 initial-bank IDs and463 final-bank IDs across frames. Of66 added IDs, one is a previously absent true message and survives final readout. The final bank's multiplicity-capable miss floor is5, equal to all remaining misses.

| Receiver | Count misses /400 | False output copies | Output copies | Receiver seconds including geometry |
|---|---:|---:|---:|---:|
| Native |10|2|392|37.590|
| Progressive rollback |6|2|396|42.122|
| Initial-bank count refit |6|1|395|42.245|
| Full-pattern continuation |5|0|395|892.976|

The observed count-PUPE is1.50% for rollback and1.25% for the full receiver. One saved copy and one new true ID are below both frozen minima of two. The false-copy, per-frame regression, retained-novelty, improvement-over-refit-only and complete-execution clauses pass. Initial rollback has6 misses and6 bank-absent true IDs, so the opportunity rule is **satisfied**: no development extension or reserved validation is triggered. Four frames and a single rescue do not demonstrate repeatability or a performance–cost advantage. [Summary](../results/polar_continued_largeB_2026-11-11/full_pattern_development/summary.json) · [Completion](../results/polar_continued_largeB_2026-11-11/full_pattern_development/completion.json)

There are66,322 continuation calls:65,536 raw plus786 restored contexts. SCL consumes848.661s; LLR preparation.665s, ranking.105s, bank construction.107s and all70 count refits1.094s. Only two moves are accepted: an initial-bank false-word deletion on5703 and a same-pattern replacement after discovery on5702. Full receiver cost excluding common4.115s geometry is888.861s, versus38.007s for rollback. Frame-source generation.062s, evaluation and artifact serialization.383s are separate; total study time before summary serialization is893.571s and peak RSS497.7MB. There was no runtime-ratio gate, but approximately21.2× the charged receiver time does not establish better cost.

**Causal witness and its limit.** On5702, initial-bank refitting makes no move. At the fourth pattern,7392, raw query index3 produces no valid payload; restored query index4 produces the new true ID. Indices are zero-based. The current canceled word is a false native payload on the same pattern, whose true source occupancy is one. The count refit replaces it with the new true word at exact gain55.763312295 in the declared fixed-bank Gaussian-outside objective, leaving h=3. This is not an exact full-posterior gain. The false word has native-removal rank3, outside the old readout's two reconsiderable native words.

Giving the old anchored readout the **already-paid final bank** also yields97 true matches on this frame, but100 outputs with3 false copies; the new action yields the same97 matches with0 false copies and97 outputs. The true ID is present in the old ten-word list. The diagnostic therefore establishes false-output cleanup without proving that unrestricted replacement was uniquely necessary for the count-PUPE gain. It is a post-outcome bank/readout comparison, not a newly validated complete receiver. Discovery at query4 also does not establish that querying all8192 patterns was needed. [Verified causal replay](../results/polar_continued_largeB_2026-11-11/full_coverage_audit/causal_verified.json)

**Independent verification.** [Audit source](../results/polar_continued_largeB_2026-11-11/full_coverage_audit/outcomes.py) and [result](../results/polar_continued_largeB_2026-11-11/full_coverage_audit/outcomes_development.json) check10 frozen source copies, regenerate four waveforms independently, replay native/rollback initialization, encode all463 final-bank words, reconstruct every query context and pass order, and physically score908 returned candidate records. All70 refits and72 count states have independently evaluated neighboring objectives; both moves agree within1.08e-11. Twenty-one selected SCL queries reproduce candidate IDs. Metrics, bank floors, novelty, source hashes, costs and the sufficient-opportunity failure decision reconcile. Audit cost44.273s and peak556.9MB are separate; the causal replay costs9.316s. An audit-only Counter adapter was corrected before the final causal check; its corrected replay leaves the reported diagnostic unchanged. Floating comparisons are not interval certificates.

**Decision and reproduction.** Park the frozen exhaustive allocation without relaxing its minimum improvement/novelty gates or running reserved validation. A cheaper policy motivated by the early restored-context witness is under prospective consideration only. It has no new outcome or success claim here. The broader goal, source/code families and distinct original-channel discovery mechanisms remain open. Reproduce the declared development panel and audit in a fresh directory; this reruns the expensive complete receiver:

```sh
full_out="results/polar_full_pattern_replay_$(date -u +%Y%m%dT%H%M%SZ)"
uv run python -m unittest tests.polar_full_pattern_test
uv run python jobs/037_polar_tractable/diagnose_full_pattern.py --panel development --out "$full_out"
uv run python results/polar_continued_largeB_2026-11-11/full_coverage_audit/outcomes.py --panel-dir "$full_out" --out "$full_out/outcomes_audit.json"
```

The driver and audit refuse existing evidence outputs. Fresh validation is governed by the original declaration: all5705–5708 only after a sufficient, passing initial development panel; if development is expanded, all5901–5908 must separately pass the same gates. The recorded sufficient-opportunity failure triggers neither route.

## Original-channel discovery and pattern evidence: 11 November 2026

**Continuing objective and frozen scope.** The overarching large-B decoder goal remains **active**. Four distinct constructions following the derivative-join failure have now completed their declared gates. Substantially higher cost than SCL was permitted for repeatable capability; these gates do not require immediate runtime competitiveness. Their failures close the stated allocations, not their algorithmic families or the broader investigation. The separate small-alphabet final experiments and paper remain outside this work. [Declaration](../results/polar_continued_largeB_2026-11-11/design.json) · [Report 9, BF](reports/09_polar_bayesian_approximations.tex) · [Report 10](reports/10_polar_decoder_designs.tex)

The original balanced encoder and physical/source contract are unchanged: B100, b87, CRC16, Nc512, P8192, n30000, K100, .5dB, IID uniform messages and known K/noise. Query tests use the first eight source slots of frame0 on each fresh bank5601–5604, giving32 paired targets across **four independent frames**. Mixed queries use the untouched observation and `variance = noise + 99/n`; isolated queries retain one target waveform and the same physical noise, using `variance = noise`. Both use `LLR_i = 2*amplitude_i*observation_i/variance`. Supplied patterns and oracle isolation are explicit diagnostics. The isolated single-user likelihood is exact; the mixed scalar Gaussian exterior is approximate. No restricted candidate bank supplies either proposed query. Ordinary SCL128/512/4096 receive identical LLRs. Truth labels are computed after discovery, outside receiver timing.

**Root Plotkin conditional reconstruction.** The actual root has11 left payload bits and76 right payload bits, with all16 CRC inputs on the right. Independent finite checks verify both actual constituent information sets and the CRC-only affine coset. An exact Walsh calculation ranks all2048 left words; the first64 each receive an independent right SCL128 query using the original-observation conditional LLR. Full original payloads are reconstructed and physically reranked. The prefix score allocates work only and is not added to the conditional likelihood. This preserves the orientation information lost by the earlier additive derivative surrogate, while finite prefix allocation and finite right search remain approximations. [Implementation](../framework/polar_conditional_projection.py) · [Rows](../results/polar_continued_largeB_2026-11-11/conditional/rows.jsonl)

**Locally constrained raw-coordinate enumeration.** Select87 reliable independent rows of the actual CRC/polar generator and16 additional reliable nonconstant rows. Their rank87 image has exact check matrix `H=[R,I16]`; hard-decision errors obey `H e = H hard`. A suffix minimum-cost syndrome table and best-first search emit4096 locally cheapest legal errors, each identifying one complete payload. The queue omits the other409 original coordinates from its priority; all512 are restored at final scoring. The fixed zero output is excluded from local selection because it cannot rank payloads, but remains in full scoring. The table has104×65536 entries, or54,525,952 bytes. Two-million popped-node and live-heap caps report incomplete search with a retained frontier. The δ0 weighted-codeword-guessing control uses the same4096-candidate and resource budgets. This is established LC-OSD/GCD methodology applied to the actual generator, distinct from the earlier fixed-radius/ascent/width8 basis schedules. [Implementation](../framework/polar_local_syndrome.py) · [Primary LC-OSD source](https://arxiv.org/abs/2401.16709) · [Rows](../results/polar_continued_largeB_2026-11-11/local/rows.jsonl)

| Query | Mixed hits /32 | Isolated hits /32 | Mixed query seconds | Isolated query seconds |
|---|---:|---:|---:|---:|
| Root conditional,64×SCL128 |7|32|14.308|14.203|
| Local syndrome,δ16,4096 words |0|14|16.826|16.922|
| Weighted guessing,δ0,4096 words |0|7|8.392|8.587|
| Ordinary SCL128 |6|32|.411|.407|
| Ordinary SCL512 |9|32|1.073|1.076|
| Ordinary SCL4096 |9|32|6.599|6.514|

All hits are also first-ranked outputs. SCL times shown are from the conditional run; the separately timed local controls reproduce every hit. Conditional/local reusable setup costs.013/.012s and four-bank geometry4.046/4.092s. Plain queries exclude the separately measured.015/.066s truth-observer work. Frame generation, noise extraction and LLR preparation are separately recorded; full study elapsed times48.812/76.006s and peak RSS526.3/666.9MB include all arms and artifact work. Legal candidate totals are9 mixed/37 isolated for conditional reconstruction and131072 per mode for each4096-word enumerator; these are candidate counts, not successful decisions. [Conditional summary](../results/polar_continued_largeB_2026-11-11/conditional/summary.json) · [Local summary](../results/polar_continued_largeB_2026-11-11/local/summary.json)

The common capability gate requires at least two distinct mixed target IDs absent from SCL512, at least90% of its mixed hits, and at least90% of SCL128's isolated hits. Local constraints additionally require two mixed IDs absent from δ0 and no lower mixed hit count. δ0 has its own capability gate. Integration also requires an ID absent from SCL4096 or a performance-cost advantage over it. Exclusive IDs are deduplicated by `(seed,frame,target)` so repeated slots cannot multiply evidence. **Every provider/control advancement gate fails.** Conditional search retains the true prefix in28 mixed queries, but21 of those right queries still fail; only four failures are prefix omissions. Both words lost relative to SCL512 have retained true prefixes, ranked1 and3. All32 isolated queries succeed, repairing the earlier projection construction's isolated capability failure without a mixed discovery advantage.

All128 local/δ0 queries complete4096 candidates; none reaches a resource cap. Every missed target has4096 strictly better local-metric words, so the failure cannot be attributed to heap exhaustion or incorrect final sorting. For mixed δ16 queries, truth exceeds the remaining-frontier local cost by3.773–29.599, median14.398. Reliable-basis errors range5–16, median10; isolated errors range1–8, median5. Local constraints improve isolated recovery14 versus7 without finding any mixed target. The independent original-channel scoring audit confirms a substantial omission problem: missing truth scores above every returned δ16 word on30/32 mixed queries and all18 isolated misses. Increasing candidate budgets does not follow from these failures; a new explanation must address the discarded observations or the search ordering.

**Unknown-pattern supercode evidence.** A separate observation-only first pass exactly integrates the declared supercode `C''={c:D8 c in D8 C,c0=0}` under a uniform supercode source and independent Gaussian exterior. Dimension266 retains245 derivative constraints beyond the fixed-bit independent control and relaxes179 further original-code constraints. All255 free pair orientations and2048 derivative words are summed using each raw observation once. Ranking uses `variance=noise+99/n` and nuisance mean `99*model.mean`; the unchanged SCL128 queries use raw LLRs. The score is an uncalibrated original-model ranking surrogate, not an occupancy posterior. All8192 patterns are scored, and each arm queries its top105. First-valid distinct-ID actions are capped atK while their banks retain every valid ID. Repeated true copies remain in count-PUPE and the oracle bank floor. [Implementation](../framework/polar_pattern_evidence.py) · [Gate interpretation](../results/polar_continued_largeB_2026-11-11/screen/gate_interpretation.json)

Across the **same four frames**, code/independent-bit/absolute-residual rankings match67/69/67 of400 copies, with one false output each and zero code-bank true IDs absent from both controls. Receiver work is7.982/5.696/5.351s; standalone totals including common4.057s geometry and applicable setup are12.041/9.753/9.408s. The code scorer costs2.694s over the four frames and184,549,376 Walsh additions per frame; each arm pays420 SCL128 queries over the panel. The code arm fails both the four-new-ID and improved-match gates; its false-output gate passes. This is a measured bounded first-pass action, not a complete iterative SIC/count receiver. Reusing these frames across constructions is not independent replication. [Summary](../results/polar_continued_largeB_2026-11-11/screen/summary.json)

**Independent outcome audit.** [Audit source](../results/polar_continued_largeB_2026-11-11/audit/run.py) and [result](../results/polar_continued_largeB_2026-11-11/audit/result.json) verify32 frozen source copies, independently regenerate all four frames using a separately written CRC register and polar transform, and re-encode524590 candidate IDs. All576 provider/control queries,1260 pattern queries, gates, count actions and timing sums reconcile. Forty-six selected supercode scores agree with direct raw-orientation summation without Walsh transforms, maximum difference4.27e-14. Six fixed-index provider replays reproduce IDs and observer invariance; six fixed pattern queries reproduce SCL outputs. Maximum physical-score discrepancy is1.14e-13. Audit cost15.743s, peak689.2MB, separately charged. Numerical comparisons are floating checks, not interval certificates.

**Exact projected-code extrinsics, followed by original SCL.** A fourth, separately frozen mechanism uses directions128/256/384 with image ranks17/11/17. For each direction, pair LLRs are `q_j=boxplus(L_x,L_partner)`. Exact projected-code contraction gives the parity posterior; subtracting the pair's own `q_j` yields the leave-one-pair LLR `E_j`. The incoming message to `x` is `boxplus(E_j,L_partner)`. Thus `L_x+message_x` is the exact scalar marginal for the uniform-kernel supercode `{c:D_a c in D_a C}` under independent channel observations. This relaxation does not additionally enforce the original fixed coordinate. Repeated projected characters retain every other pair's contribution. Independent check-space elimination confirms direction384 adds no constraint beyond the128/256 supercodes: their combined check rank is356 with or without384. A different pair decomposition can still change its individual message; the messages are dependent.

The frozen search adds the arithmetic mean of these three incoming messages to the original LLR, runs original-code SCL128 once, and physically reranks valid complete words. An ordinary SCL128 call supplies a separately charged union control. The individual supercode marginals are exact; their average is an uncalibrated search surrogate. It preserves original orientation observations and full completion legality without selecting hard projected words, while discarding constraints outside each supercode and dependence between directions. Mixed observations still use the native scalar Gaussian exterior. [Declaration](../results/polar_continued_largeB_2026-11-11/extrinsic_design.json) · [Implementation](../framework/polar_projection_extrinsic.py)

This panel uses **new** banks5801–5804/frame0, slots0–7:32 paired supplied-pattern targets across four independent frames, separate from the5601–5604 panel above. Feedback alone finds2 mixed/31 isolated targets; its ordinary128 union finds4/32. Ordinary SCL128/512/4096 finds4/7/12 mixed targets and32 isolated targets each. All hits are first-ranked. Feedback returns3 mixed/31 isolated candidates, and the union5/32. Feedback contributes zero mixed target IDs absent from both ordinary128/512, and zero absent from all three controls. The union retains4/7 of SCL512's mixed hits; the isolated standalone clause passes31/32. Consequently the declared novelty and mixed retention gates fail, independent of runtime. The two feedback losses to ordinary128 occur on5803/slots1,2; its isolated loss is5804/slot1. SCL lists need not be nested: the declaration explicitly excludes inherited128-only gains from feedback novelty. [Rows](../results/polar_continued_largeB_2026-11-11/extrinsic/rows.jsonl) · [Summary](../results/polar_continued_largeB_2026-11-11/extrinsic/summary.json)

Mixed/isolated feedback work is17.282/17.485s; including ordinary128 and union rescoring costs17.695/17.903s. Ordinary128/512/4096 totals over both modes are.825/2.163/13.284s. Reusable setup costs.097s and caches33,685,504bytes of parity masks. Each query pays264192 score-table entries,4478976 Walsh additions,33685504 subgroup-logsumexp terms,1536 lifted messages and one modified SCL128 query. Message calculation accounts for33.920 of34.767 feedback seconds over64 queries; modified SCL costs.835s. Common geometry costs4.127s; frame/noise/LLR preparation is separately recorded. The complete study costs55.411s and peak602.4MB with all controls. No cost-ratio gate rejects this mechanism.

[Independent extrinsic audit](../results/polar_continued_largeB_2026-11-11/audit/extrinsic_result.json) verifies11 source snapshots, regenerates the four frames, re-encodes all199 returned candidate records across320 arm records, reconciles gates/costs, and replays two feedback queries with observer checks plus six ordinary queries. Eighteen exhaustive small supercodes validate216 scalar marginals, maximum error4.45e-15. Six independently enumerated large projected images validate72 selected cavity messages, maximum error1.17e-14. An [exact check-space audit](../results/polar_continued_largeB_2026-11-11/audit/extrinsic_constraint_result.json) verifies the stated redundancy. Outcome-audit cost8.948s and peak758.6MB are separate. These checks support the individual message identity and the recorded bounded failure; they do not calibrate the aggregate or establish multiuser decoding capability.

**Decision and reproduction.** Park these four declared allocations and δ0 at their tested budgets. Fresh end-to-end banks5701–5708 are **not triggered by these results**. The failed extrinsic gate also triggers no direction/strength/iteration/list sweep. Original-code decoding, stronger conditional providers, useful dependent constraints and higher-cost mechanisms remain open within the active overarching investigation; no family-wide impossibility or complete-receiver success is claimed. Reproduce in fresh directories, preserving the archived outcomes:

```sh
study_out="results/polar_continued_largeB_replay_$(date -u +%Y%m%dT%H%M%SZ)"
uv run python -m unittest tests.polar_conditional_projection_test tests.polar_local_syndrome_test tests.polar_pattern_evidence_test tests.polar_projection_extrinsic_test
uv run python jobs/037_polar_tractable/diagnose_large_b_discovery.py --provider conditional --out "$study_out/conditional"
uv run python jobs/037_polar_tractable/diagnose_large_b_discovery.py --provider local --out "$study_out/local"
uv run python jobs/037_polar_tractable/diagnose_pattern_evidence.py --out "$study_out/screen"
uv run python jobs/037_polar_tractable/diagnose_projection_extrinsic.py --out "$study_out/extrinsic"
uv run python - "$study_out" <<'PY'
from pathlib import Path
import runpy, sys
namespace = runpy.run_path("results/polar_continued_largeB_2026-11-11/audit/run.py", run_name="audit_replay")
replay = Path(sys.argv[1]).resolve()
(replay / "audit").mkdir(exist_ok=False)
with (replay / "design.json").open("xb") as handle:
    handle.write((replay / "conditional/design.json").read_bytes())
namespace["main"].__globals__["BASE"] = replay
namespace["main"]()
extrinsic = runpy.run_path("results/polar_continued_largeB_2026-11-11/audit/extrinsic_audit.py", run_name="extrinsic_replay")
extrinsic["main"].__globals__["OUT"] = replay / "extrinsic"
extrinsic["main"].__globals__["DESTINATION"] = replay / "audit/extrinsic_result.json"
extrinsic["main"]()
PY
```

The drivers snapshot sources and the declaration before channel execution and refuse existing evidence files. The audit also refuses to replace its result. Its saved run checks the exact frozen source hashes; modifying implementations requires a new declaration rather than relabeling the old evidence.

## Coordinate-derivative code discovery: 11 November 2026

**Question and contract.** Can exact small projected-code scores preserve enough noisy information to discover complete large-B messages affordably? This phase retains the original balanced B100/b87/CRC16/Nc512/P8192/n30000, K100, .5dB, IID known-K/noise contract. It addresses a supplied-pattern candidate query, not normalized original evidence or complete count decoding. The prior evidence audit separates the replicated SCL rollback gain from later conditional mechanisms and reused hard roots. Small-alphabet final experiments/paper are outside this phase.

**Structural findings.** Independent CRC polynomial division and a direct polar matrix reproduce the production generator. First-coordinate ranks are `[42,40,37,36,30,29,24,17,11]`. All 36 second derivatives have ranks 0–16 and stacked rank87; depths3/4/5 retain59/12/0 dimensions. Exhaustive b3/N16/CRC4 and b6/N32/CRC8 checks verify image sizes, uniform fibers and reconstruction; 68 large payload checks include repeats. Over all511 first directions, ranks at most29 retain only72 dimensions; rank30 is needed for87. These are fixed-code facts, not algorithmic lower bounds.

**Frozen operation.** `results/polar_projection_2026-11-11/design.json` predates channel outcomes. Its explicit pre-execution amendment removes second derivatives containing either included first direction: their observations are deterministic coarsenings, and their code constraints are already in the exact parent image. The scored bank is first axes8/7 (ranks11/17) plus all21 second-coordinate pairs from0–6. A second exact optimization exploits disjoint first-image source spaces: retain local top64 assignments and combine64×64 instead of materializing64×2^17. Neither amendment used channel outcomes or changed the gate.

`framework/polar_projected_code.py` uses stable boxplus on disjoint cosets, sparse Walsh transforms for every exact image score, and a common binary payload basis. First leaves are ordered by rank; subsequent choices maximize new rank divided by table size with deterministic ties. Each whole-leaf extension scores all newly evaluable factors before retaining64 states. The rank87 inverse produces complete legal payloads, reranked by original-channel likelihood. The 23 scores reuse observations and are an uncalibrated composite proposal, not independent evidence. Scalar Gaussian nuisance is an approximation; the isolated transformed channel is exact. No SCL bank constrains candidate support.

**Prospective gate and panel.** Four untouched banks5401–5404/frame0, source slots0–15, yield64 target messages. Each receives a raw K100 query and an isolated query with its original physical noise. The supplied pattern is oracle information in both cases. SCL128 and SCL512 receive identical LLRs; arm order rotates deterministically. All clauses are required: mixed target hits at least SCL512's, at least two exclusive discoveries, isolated hits at least80% of SCL128's, and total projection query time no more than4× SCL512. Passing would only license a separately frozen complete-receiver experiment.

| Query context | Projection hits /64 | SCL128 hits /64 | SCL512 hits /64 | Projection / SCL128 / SCL512 seconds |
|---|---:|---:|---:|---:|
| Raw mixed-pattern observation | 0 | 13 | 18 | .727793 / .825529 / 2.166966 |
| Isolated target, same physical noise | 0 | 63 | 63 | .717233 / .820276 / 2.152345 |

Every listed hit is also the first candidate for the SCL controls. There are no exclusive projection discoveries. The capability clauses fail; cost passes at .33455× SCL512. This is not a PUPE curve: targets are paired and clustered within four frames. Unknown patterns and full count readout are untested because the declared mechanism gate failed.

**Charged work.** Code setup costs .066921s and common four-bank geometry4.120827s; frame/noise generation .117994s, observer replays2.505352s, complete primary study14.352320s, process peak527581184 bytes. Each query constructs270208 score outputs with4245952 Walsh additions, evaluates158464 local score entries, enumerates133610 new assignments and35520 Cartesian pairs. The conceptual expansion total8422016 is distinct from actual work; the maximum materialized array has131072 entries. Stored score tables alone use2161664 bytes as float64. An all8192-pattern pass would require34782838784 Walsh additions plus joining, gathering and re-encoding; it was not executed. Every new residual requires new tables. Shared setup and local speed do not remove pattern selection or association costs.

**Failure localization.** Mixed true prefixes first disappear at ranks11/28/33/38/44 in5/39/16/3/1 queries. Isolated prefixes first disappear at ranks28/33/38/44/49/53/60 in5/7/27/18/4/2/1 queries. Six isolated true payloads beat every returned candidate under the complete composite score, so pruning contributes separately. For the other58 isolated and all64 mixed queries, at least one legal returned candidate beats truth under that score; this is a score ordering witness, not proof about its global optimum. Original-channel rescoring is exact single-user AWGN for isolated queries and the common scalar Gaussian-exterior score for mixed queries; it is not exact full multiuser likelihood. No width or alternative-order sweep follows.

**Independent information checks.** Exact rational compressed-channel/boxplus checks, unequal-amplitude Gaussian mixtures, dependent-code fibers and a correlated-nuisance counterexample pass in `model_independent/`. For isolated balanced target patterns, the selected second-order channels have numerically evaluated information upper bounds .950873–.956607 bits per projected observation. The scalar mixed-Gaussian surrogate gives .163663–.164788; those latter values are not bounds for actual ODMA interference. The positive moment expansion has an explicit analytic remainder; quadrature80/160 convergence is2.52e-12, not a certified interval. Individual-channel and list-Fano bounds cannot be summed into a joint bound for overlapping projections. The exact source model and all multiplicities remain unchanged.

**Verification and scope.** Nine focused tests and an independent finite implementation audit verify Walsh scores, exhaustive composite-score beams, shared-payload reconstruction, original-channel reranking, separable joins, truth-observer invariance and caps. `outcome_audit.json` checks all128 rows, independently regenerates all four source/frame and128 LLR hashes, verifies source snapshots and every gate, and exactly replays one query in each mode for all three arms. Independent physical scoring prefers truth to every returned candidate in128/128 queries, with median log-score gaps90.44 mixed/166.60 isolated. The122 opposite composite orderings are therefore explicit surrogate-loss witnesses. Isolated first-axis8 top1/8 hits are60/64 and64/64, axis7 hits46/64 and59/64; this local capability does not survive reconstruction. Generic RPA, subcode projection decoding and unique-projection reuse are established prior art; Report9 BE cites primary papers. The substantive result is an affordable exact-image operation and a fresh failure of this specific noisy discovery construction. Retain the primitives; park this bank/additive-score/width64 policy. Dependence-aware joint projection decoding and other uses of projected constraints remain open. No new DEC identifier or changed encoder is adopted.

Reproduce the main panel into a fresh directory, preserving the original evidence:

```bash
uv run python -m unittest tests.polar_projected_code_test
uv run python jobs/037_polar_tractable/diagnose_coordinate_projections.py --out results/polar_projection_replay
PYTHONPATH=. uv run python results/polar_projection_2026-11-11/algebra_independent/audit.py
uv run python results/polar_projection_2026-11-11/model_independent/audit.py
uv run python results/polar_projection_2026-11-11/implementation_audit.py
uv run python results/polar_projection_2026-11-11/implementation_audit.py --outcomes
uv run --with pymupdf python results/polar_projection_2026-11-11/phase_audit.py
```

Final reconciliation passes in `phase_verification.json`. It checks the frozen executed source, refreshed finite audit, complete outcome audit and report hashes. The initial reconciler expected a top-level audit flag instead of its three finite-case flags; it also detected a stale pre-cost-counter finite-audit source hash. The finite checker was rerun against the executed source, with all checks passing and primary rows/outcomes unchanged. Reports9/10 rebuild to144/40 pages with zero box warnings or undefined references; changed and adjacent pages are visually checked. Existing report structure, notation and shared style are retained.

## Remaining large-B questions: 11 November 2026

Artifacts: `results/polar_remaining_questions_2026-11-11/`. The user authorized a bounded follow-up of the remaining mechanisms. The original balanced B100/b87/Nc512/CRC16/P8192/n30000, K100, .5dB, known-noise IID contract is unchanged in the three fixed-encoder studies. Conditional tests do not count as complete receivers. Source declarations precede outcomes; independent checks and measured costs are retained per work package. No new DEC identifier is introduced.

### Representative failure opportunity

`opportunity/design.json` freezes all16 frames at banks5101–5104/frames0–3 without outcome selection. Native SCL128 SIC has unknown patterns. The diagnostic cascade receives the entire true pattern multiset from initialization, accepts first CRC-valid SCL128 words without payload truth filtering, and retains repeated slots. Every native-missed ID also receives a supplied-pattern terminal-residual query and an isolated-waveform query with the original noise and physical noise variance. These are explicitly oracle diagnostics.

The archived256-frame bank has757 rollback misses,743 absent from its candidate bank. Only130 misses belong to its worst two frames, versus145/181 in the more recent32-frame panel. There are171 frames with1–9 rollback misses;72/757 misses lie on repeated patterns. Fresh native/pattern-oracle misses are127/51 of1600, with13/12 false copies. One unselected stall accounts for65/76 net benefit (70→5 misses); fourteen ordinary nonzero-error frames change57→46, with11 false copies in each arm. The oracle rescues80 native-missed copies but loses4 native-correct copies, winning9 frames, losing1 and tying6. Static supplied-pattern queries hit10/127; isolated queries hit108/127 (ordinary subsets7/57 and40/57). Isolated SCL failure is not a Bayes impossibility result. The actual mixed-pattern overlap graph has mean degree98.956 of99 and minimum97; sparse placements do not supply small exact user components.

Construction and full study cost213.292s in-process, including4.192s geometry; native116.738s/8886 calls, pattern oracle88.189s/6683 calls, local observer3.905s/254 calls, peak470.1MB. Audit19.725s is separate. `verification.json` checks all count actions,42 local replays across four banks, one complete native/cascade replay, duplicates and nine source hashes. A native-step-map Counter interface correction was recorded before fresh outcomes in `pre_execution_amendment.json`. This panel supports distinguishing cascade selection from ordinary code/interference discovery; it validates no observation-driven receiver improvement.

### Non-SCL soft feedback: failed conditional capability gate

`feedback/design.json` fixes four fresh banks5201–5204/frame0, supplies only the true pattern multiset, and compares static CRC/polar BP80 against four cold-reset20-iteration BP/channel exchanges. Both charge80 inner BP iterations, damping.5 and message cap30. Resource messages remove the recipient's own mean and variance; Gaussian interference and cyclic BP remain approximations. Repeated-pattern slots stay separate and symmetric. Hard readout requires full graph validity and independent physical re-encoding. Supplied-pattern static SCL128 and four-round SCL128 SIC are controls; no SCL is used in either BP arm.

Static/coupled BP recover1/0 of400 copies, with no false outputs. Static SCL recovers140 (one false); SIC recovers381 (one false). Mean query-loop times are1.098/1.173/1.315/2.866s; including per-frame geometry and appropriate graph setup gives2.112/2.188/2.324/3.875s. The declared coupled-BP capability gate fails, so unknown-pattern activity integration and schedule sweeps are not triggered. This is not a rejection of every soft decoder. Tree controls verify evidence/extrinsic messages to floating precision; a cyclic small code already has log-evidence error.432 and extrinsic error1.001. Bethe evidence is approximate, not an exact source normalizer. Independent scalar-versus-batch BP, complete seed5201 replay, source hashes and16 count actions pass; a separate cross-agent review checks120 actual-code payloads (including all87 basis words), four strong isolated-channel decodes, direct channel exclusion and all four coupled replays. It finds zero correct hard payloads across all16 coupled outer rounds, so strict acceptance hides no coupled discovery. Static hard candidates contain four correct copies but only one graph-valid output. The independent review costs13.417s and changes no frozen outcome.

### Decision-focused boundary

For any action restricted to a fixed generated bank, every true copy whose full ID is absent must be missed. Thus even an oracle optimal count readout can repair at most14/757 archived256-frame rollback misses (absolute PUPE reduction at most14/25600=.000546875), and3/181 on the archived32-frame panel (3/3200=.0009375). This is a bank-support bound, not a claim that these repairs are achievable or that decision-focused discovery is impossible. Combined with zero correct coupled-BP hard payloads, it rules out changing only the readout as a substantial repair of these particular experiments. Exact-mean/contrast identities remain useful targets but lack a new inexpensive discovery/conditioning provider; no separate sampler or root-tilt sweep is justified by this phase.

### Early global consistency: failed full-cover search gate

`consistency/design.json` freezes4096 created nodes and2048 live cells on the three reused hard same-pattern roots4511/1,4513/0,4515/0. Physical sum splits impose exact affine equations immediately; a zero sum imposes only XOR and leaves orientation unresolved. Best-first search retains the full unexplored cover and uses original-channel maximum bounds, unlike the prior beam's approximate mass pruning or terminal-only sum testing. No supplied payload is used to select splits.

All three roots hit the live-cell cap after3371/3213/3128 created nodes. No complete sum fiber or complete message is found; deepest popped cells retain62/80/84 free bits. Early source propagation rejects602/283/113 nominal branches but remaining maximum gaps above SCL512 witnesses are209.530/178.911/171.328 log units; source-normalized evidence intervals remain358.322/344.993/342.295 log units wide. Search costs29.400s total versus1.503s for matched conditional SCL512, with409.5MB process peak. The declared gate fails; no larger cap or fresh receiver panel follows. This closes the tested early-feasibility bound/split policy, not all global constraints. A max/fiber result would still require separate identity and count readout.

Verification checks24 exhaustive finite cases (cover, fiber cardinality, bounds and leading maximum),36864 independent dense affine-support checks,1152 independent physical-score checks,72 source-volume checks, input/source hashes and caps/timing sums. Floating tests are not directed-rounding certificates.

Reproduction: run the scripts in each work-package directory from the repository root with `uv run python`; inspect their frozen `design.json` first. Original outcome files are evidence and must not be overwritten. `opportunity/run.py`, `summarize.py`, `audit.py`; `feedback/gate.py`, `audit.py`; `consistency/gate.py`, `audit.py` preserve the executed constructions. The completed encoder-interface gate and independent reviews follow below.

### Changed-encoder weighted interface: accuracy/cost gate failed

`feedback/encoder_design.json` prospectively fixes a new diagnostic encoder: eight disjoint length64 polar parents with dimensions13×7+12, encoding87 payload bits plus the existing globalCRC16. Original placements/energies, full100-bit messages, K100/n30000 and .5dB source/noise are paired. This code is not adopted as the decoder reference. Exact local tables (61440 input states) and16-bit syndrome XOR convolution implement complete one-user input/output weighting. Arbitrary-precision integer Walsh transforms of128-bit positive rounded factors preserve all source support and exact zero masks; initial floating factors and floating sampling conversions remain separately numerical. Complete legal samples use suffix-syndrome conditioning. This is a single-user Gaussian-exterior reference query, not exact multiuser inference or a MAP provider.

Fresh bank5301/frame0, first eight transmitted slots,128 samples/query: four redesigned-code target hits versus one original-code SCL128 hit and zero redesigned independent-local hard hits. All four new hits are exclusive; the original hit is lost. Total query/sampling14.788666s versus.106810s (138.458×); new reusable setup.55594s plus common geometry1.09166s. The declared gate requires better target discovery within1.15× query time, and fails. No all-pattern integration, dimension/precision/sample sweep or encoder adoption follows. All-pattern and repeated-context work, multiplicities and count readout remain unresolved. This is useful weighted-interface algebra but not a strong matched-cost receiver direction. A pre-outcome amendment corrects quantization-error reporting only; original source/declaration and amendment remain archived.

The exact finite interface tests compare source-normalized evidence and source conditional probabilities against direct enumeration, including concentrated factors. Independent review in `opportunity/encoder_review.json` passes:61440 local syndromes match independent polynomial division;100 encodings match an independent polar transform and the full generator has rank87; eight tiny weighted queries and88 conditional prefixes agree (maximum probability error2.22e-16 and log-evidence error3.55e-14); exact integer convolutions, support-loss refusal, paired waveform hashes and all eight outcome rows are checked. The review corrected an audit-only integer-versus-bit-vector adapter before passing; no receiver result changed. Reports9/10 distinguish this changed-code conditional component from all fixed-encoder claims.

## Exact dependent-output joins and partial-readout boundary: 6 November

**Question and frozen contract.** After the retrospective, test one algebraic mechanism before a new search: retain the entire affine image of each legal pair cell on connected supports of short generator dependencies, and sum exact block maxima. This avoids BD's wrong complementary anchors and includes all overlapping checks inside each component. It is a maximum-leaf upper bound, not posterior mass or count-tail inference. The fixed B100 encoder, IID source, supplied containing pair cells and Gaussian outside likelihood are unchanged. `results/polar_pair_dependency_bounds_2026-11-06/` holds the declaration, executed-source/input hashes, driver, complete results and independent audit. The pre-run amendment corrects only the generator-digest metadata; no result or gate was changed.

**Structural boundary.** Of the 511 nonconstant generator rows, all 381 four-row and three three-row dependencies span 192 checks. Their supports give 63 eight-output/rank 5 components and one seven-output/rank 4 component, plus the constant output. Exact joint tables use at most 1024 entries. The product of exact component images has single-user dimension 319, versus 87 for the actual code. For a restricted pair cell C with r free bits and local image dimensions d_S, the remaining affine consistency rank is sum(d_S)-r. It equals 464 on every root and all 768 frontier cells. The uniform-product legal fraction is therefore 2^-464; this is neither posterior probability nor an algorithmic lower bound. Report9 BD owns the derivation and explains that the summed maxima are already the exact optimum of this product relaxation.

**Matched finite gate.** Every root is split to depth 8 using the existing receiver-only relational rule, keeping both children and no pruning. Truth does not select a block, split or bound. Compare all 256 identical cells per context. Rerun projected SCL512 for legal lower witnesses, charge it, and evaluate truth only after all bounds are fixed.

| Supplied context | True-cell rank, equal-span / component bound | Smallest component-bound gap above the true leaf | Component scoring, root +256 cells | Frontier construction | SCL512 + physical scoring |
|---|---:|---:|---:|---:|---:|
| 4511/1 | 7 /10 | 89.180 | 4.023s | .919s | .490s |
| 4513/0 | 28 /13 | 91.725 | 4.217s | .929s | .499s |
| 4515/0 | 1 /1 | 79.571 | 4.265s | .936s | .491s |

Single-output support ranks are 6/24/1 and take .233–.234s per frontier. Every containing cell was already retained at width 32 by every control; no new retention is demonstrated. Shared code/component setup costs .126s. Component evaluation uses 12.44–13.45 million table entries and 99.49–107.55 million factor evaluations per context; no full-payload alphabet is built. Tables stream with at most 1024 entries, while the 256-cell frontier retains 262,144 output masks plus phases and affine paths. The declaration/results charge source-cell preparation, query work, candidate scores and observers separately. No new word, normalized joint law or count readout is produced; these are conditional-query costs, not complete-receiver costs.

**Independent checks and decision.** All 47 focused tests pass, including four new exhaustive image/bound checks. `audit.py` eliminates payload variables from augmented original-generator/output equations, independently checking 50,115 block images and 38,679,075 states; all ranks and maxima agree, with maximum score difference zero. The complete four-output relation inventory has 384 relations of rank 192, agreeing with the nonconstant-row analysis. Keep the exact projection primitive and scoped product-relaxation boundary. Do not integrate this bound into a receiver or automatically enlarge blocks. The remaining task is an affordable way to enforce/use cross-component dependence while leaving values uncertain; the present gate gives no fresh-context or full-system progress.

The initial component-only reports rebuilt to134/37 pages; `verification.json` preserves that checkpoint. The shared-parity extension below has its own report verification record.

**Global shared-parity join.** The `shared/` subdirectory freezes a second, algebraically distinct gate on exactly the same roots and768 cells. All64 nonconstant component spans share one parity per user, identified independently as the dimension-one length64 repetition constituent of the fixed polar decomposition. Keep a four-state maximum-score message for this parity in each component, sum the messages, then maximize once globally. Both users' uncertain values remain available. Every local image is scored once; table entries and physical factor evaluations are identical to the separate-max control. The join enforces126 consistency equations, leaving338 in every audited sector. It is still a maximum-leaf relaxation, not a normalized group mass, complete-message generator or count action.

| Supplied context | True-cell rank, separate / joined | Frontier bound tightening | Smallest joined gap above true leaf | Separate / joined scoring, root +256 cells |
|---|---:|---:|---:|---:|
|4511/1|10 /14|10.095–15.046|75.936|4.001 /4.604s|
|4513/0|13 /18|9.231–14.773|79.302|4.188 /4.863s|
|4515/0|1 /1|8.382–10.045|70.788|4.306 /4.873s|

Control/joined call order alternates. The extra scoring cost is13–16%, with260 four-sector message entries including the constant block. Common-parity construction costs .035s in addition to the original .126s setup. Reconstructing the frozen cells costs .059–.090s per context; original frontier construction (.919–.936s) and SCL witnesses (.490–.499s) remain explicitly charged. Source reduction, expression construction and sector binning counts are in `shared/summary.json`. Local scoring totals are not full-receiver runtimes. A pre-run amendment preserves relative paths in source snapshots to prevent two `gate.py` basenames colliding; it changes no experimental logic.

All50 focused tests pass, including contradictory block preferences, exact repeated-word pair enumeration and affine/dependent/fixed sector cases. Independent augmented-equation elimination verifies200,460 block images,38,681,388 image states and all3,084 sectors with zero score discrepancy. The joined bound tightens every cell but earns no new retention. Retain the operation; park both standalone bounds. No further beam, block-size or iteration sweep follows from this result.

**Structural cost audit.** `shared/constituent_widths.json` records length64 constituent dimensions11,1,16,23,52 and single-user bit-reversal trellis widths5,1,8,11,6 (natural-order widths10,1,14,17,11). All16 CRC input coordinates lie in the last constituent, while the CRC equations couple constituents. This motivated the declared whole-constituent gate below; individual widths do not bound the coupled decoder cost. The generalized-concatenation view is established prior art: [Lee et al., 2021](https://link.springer.com/article/10.1186/s13638-021-02042-x).

The first dimension11 constituent has1,580 single-user trellis transitions; its ordered-pair product has45,352 transitions and at most1,024 boundary states. The historical `shared/structure_audit.py` requires its frozen source snapshot; current transition costs are reproduced by the constituent gate below.

The consolidated Reports9/10 rebuild to134/37 pages. The affected algebra, following page flow, conditional-component assessment and bibliography were visually inspected; final logs have no warnings, unresolved references or overfull boxes. `shared/verification.json` records source/PDF hashes, frozen-source guards, test/audit status and inspected pages. No new letter or DEC ID was added.

**Whole-constituent gate.** `constituent/` freezes the same three roots and768 cells before observation-weighted scoring. Each eight-output column keeps a16-entry maximum-score table indexed by shared parity and the two constituent3 symbols. `PairMaxTrellis` joins these tables over both complete dimension11 constituent codewords, retaining all values until maximization and providing exact backward paths. Each query evaluates181,408 pair transitions, stores1,024 local scores and161,188 backward entries, and has4,096 peak frontier entries across four sectors. Reusable edge arrays occupy544,224 bytes; generator/trellis setup takes .044s. Paths identify constituent sequences, not complete messages. Source support across the omitted constituents and CRC is still relaxed.

| Supplied context | True-cell rank, shared / constituent | Additional frontier tightening | Smallest gap above true leaf | Shared / constituent query time, root +256 cells | True partial-pair rank in root |
|---|---:|---:|---:|---:|---:|
|4511/1|14 /3|26.874–33.028|45.469|4.624 /4.948s|1428|
|4513/0|18 /25|22.197–33.925|50.031|4.853 /5.131s|723|
|4515/0|1 /2|20.861–28.347|46.627|4.899 /5.230s|37|

The full containing-cell retention curves are saved for budgets1–256; no favorable width is chosen afterward. Width32 already retained every containing cell under each control. The join improves one rank and worsens two for6–7% additional query time. Trellis/trace work totals .705–.736s per root/frontier and46,621,856 transition evaluations; all projection/scoring, source reconstruction and original frontier/SCL costs remain charged. Aggregated `trellis_work.max_frontier_entries` and `stored_backpointer_entries` in the summary sum per-query quantities; the peaks above are per query, not those sums.

**Independent exclusion result.** All64 focused tests pass. Augmented output equations check all771 affine relaxations: the shared plus constituent join enforces232 of the original464 joining equations, leaving232. Independent root images check155,040 states with zero table discrepancy. Exhaustive evaluation of16,777,216 projected pairs per root (50,331,648 total; observer-only, about1.95s per root) verifies the root optima within2.28e-13 and gives the last table column. Role-swapped actual pairs are outside each supplied source cell. Thus a top32 partial-pair readout from this exact relaxed score necessarily omits all three correct partial pairs; later completion cannot repair that irreversible selection. This is specific to this score/readout and these cells, not a posterior-error, general beam-search or complexity lower bound. No source truth selects a block, score or path.

Retain the exact pair-trellis operation and the finite exclusion. Do not promote the mixed rank gain into fresh receiver testing or automatically add constituents, iterations or beam width. The missing operation must account for cross-constituent compatibility in a way that produces useful complete-message combinations, with normalization/count readout still required. Architectural reassessment is next; a strategic emphasis question was sent to the user. This is a narrowed boundary, not a completed decoder goal.

The independent top32 observer also checks association: presence of the two true role-specific parity/constituent components is `(false,true)`, `(true,false)`, `(true,false)`. Even recombining the retained role components cannot form the correct pair. Repair requires new discovery of an omitted component or a different score; this does not exclude algorithms that keep broader uncertainty or generate new components. The top32 records are preserved in `constituent/audit.json`.

Reports9/10 remain134/37 pages after consolidation. The new algebra, following page flow and conditional-component assessment were rendered and visually checked; final logs have no warnings, unresolved references or overfull boxes. `constituent/verification.json` records current source/PDF hashes and passing source-snapshot guards. Historical verification files remain point-in-time records. No new entry or DEC ID was created.

**Architectural consistency certificate.** `consistency/` records an algebraic gate rather than another receiver. Consider exact whole-constituent input/output factors, an exact full CRC/source factor, and exact physical-column factors, with agreement only on each two-user bit's four-state distribution. Such LP/dual-consistency methods have established [graph-cover/pseudocodeword theory](https://arxiv.org/abs/cs/0512078) and [coarse-cluster refinements](https://proceedings.neurips.cc/paper/2008/hash/a1140a3d0df1c81e24ae954d935e8926-Abstract.html). The gate tests the information lost by these specific interfaces before building a solver.

The fixed seed20261106 and32-attempt cap find a witness on the first draw. For a CRC-valid parent-input difference d, input/output weights are50/272. Parent changes supported on differing outputs form only span(d), with zero CRC syndrome. In contrast, the CRC matrix restricted to differing input positions has rank16. An invalid parent pair with common nonzero syndrome therefore has no legal CRC pair with the same physical sum, while a different CRC-valid pair has identical unordered input-bit pairs. Symmetrize the invalid parent pair separately in each exact constituent and physical column; symmetrize the valid pair in the exact CRC factor. All103 input and512 intermediate-output four-state marginals agree, yet no global pair can produce the selected sum. These are variational factor beliefs, not a changed source distribution or a transmission of invalid messages. The parent is only an auxiliary witness; the actual encoder and IID source stay fixed.

The constant-free channel score of this feasible fractional law is0. Every legal same-pattern pair has score at most -0.40723099 under the archived positive amplitudes/conditional diagonal variances; the rank/support argument holds for any positive variances. Thus both a feasible primal law and the factorwise score ceiling certify an exact relaxation gap without LP optimization. No message schedule over these unchanged interfaces can close it. The observation is constructed, not a fresh noise draw or population experiment, and other patterns/users remain outside the claim.

A relative parity at parent-input indices2 and0 (zero-based, both in constituent3) has pair value00 in the constituent law and11 in the CRC law. Matching that parity distribution excludes the current witness without fixing either input bit. Given singleton pair marginals, a spanning tree of relative parities on differing coordinates identifies a symmetrized unordered pair; this two-point statement is not a guarantee for arbitrary mixtures. The marked constituent boundary rank is5→6, so its pair state peak is1024→4096. Evaluating the separator from explicit two-point laws is linear in input length. The stronger full-CRC factor would still require2^32 pair states on its natural trellis; these are inspected-layout costs, not universal lower bounds. Removal of this witness does not show the reoptimized relaxation tight or establish a tractable refinement schedule.

The construction takes .016s; the independent audit uses a Kronecker polar matrix, integer-polynomial CRC calculation and dense binary elimination. Global feasibility has matrix/augmented ranks102/103. It checks768 small output-support cases (456 impossible),768 input-support cases,602 two-point parity separators and728 relative-parity-tree cases. The initial audit's asserted full rank was corrected from103 to102: the valid difference remains in the homogeneous nullspace; the rank gap and witness are unchanged. All corrected checks pass. `design.json`, frozen sources, `witness.npz`, `result.json`, and `audit.json` preserve the exact construction and independent evidence. No production decoder was added or changed by this gate, so unrelated decoder tests were not rerun.

The consistency gate's `verification.json` records passing source/input/snapshot hashes and final report hashes. Reports9/10 rebuild to135/37 pages with clean final logs; affected pages, section flow and the added references were rendered and visually inspected. Earlier verification records retain their historical PDF hashes.

**Separator-family audit.** The same `consistency/` folder now contains `separation_design.json`, `separation.py`, `separation_witness.npz`, `separation.json` and an independent `separation_audit.py`/JSON. The original two-input cut leaves rank17 on50 differing inputs, hence2^33 ordered or2^32 unordered CRC-valid pairs with matching singleton/marker marginals. A saved alternative verifies this directly. It need not reproduce the complete constituent laws; it is another source-factor belief compatible with their specified interfaces.

For fixed two-atom constituent laws, the vectors f_l=H(d restricted to constituent l) have rank3. Binary elimination finds a CRC dual vector orthogonal to every f_l but not to the common nonzero syndrome. Its local parity restrictions have odd total value on the constituent laws, whereas every legal input has even total value. There are four new nonsingleton markers; a fifth nonzero restriction is already a fixed singleton. Matching all these distributions excludes every source belief on this fixed face, with feasibility/augmented ranks19/20. The construction took .0048s excluding imports, using the previously constructed H; the original witness gate owns CRC/encoder preparation. It requires no transmitted-word oracle or candidate list. This is a source-consistency certificate, not proof that reoptimizing all factor laws closes the original likelihood gap.

The declared1,024 small cases include30 repeated-word cases,8,192 exhaustive constituent-role flips and15,072 orientation checks;679 admit the separator. An independent CRC long-division and dense-rank audit passes, as do128 exhaustive four-state weighted-XOR join checks. Explicit single-code trellises verify all ten original/marked pair transition counts without allocating pair tables. Marked constituent3/4/5/6/7 widths are6/1/9/12/7. The largest, constituent6, grows from77,654,824 to251,743,208 pair transitions and from2^22 to2^24 peak pair states. Materializing three int32 edge arrays there would occupy3,020,918,496 bytes, with205,164,521 backward entries if all are retained. Streaming or omitting readout storage may reduce memory; these counts are for the inspected layout, not universal lower bounds or measured query runtimes. The four-state XOR join is cheap once weighted sector scores exist; the scores, repeated contexts, normalization and complete-message readout remain unprovided. No full weighted solver or fresh receiver run follows from this gate.

The separator results reproduce exactly apart from timing. The first replay omitted script copies needed for the audit hash list; the corrected copy list below passes. `separation_verification.json` records current report/source hashes, passing declarations/snapshots and the replay. Reports9/10 remain135/37 pages; the affected algebra, following flow and assessment were rendered and visually inspected, with clean final logs. The duplicate replay directory was removed after its result comparison; original evidence remains.

Reproduce the separator audit in a fresh destination:

```bash
uv run python - <<'PYSEPARATOR'
import importlib.util
from pathlib import Path
import shutil
source = Path.cwd() / 'results/polar_pair_dependency_bounds_2026-11-06/consistency'
out = Path.cwd() / 'results/polar_pair_dependency_bounds_separator_replay'
out.mkdir(exist_ok=False)
for name in ('gate.py', 'audit.py', 'separation.py', 'separation_audit.py', 'witness.npz', 'result.json'):
    shutil.copy2(source / name, out / name)
for name, actions in [('separation', ('declare', 'main')), ('separation_audit', ('main',))]:
    spec = importlib.util.spec_from_file_location(name, source / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.OUT = out
    for action in actions:
        getattr(module, action)()
PYSEPARATOR
```

**Dual-space weighted CRC query.** The `dual_convolution/` sibling directory contains the frozen algebra/arithmetic gate and independent audit. This extends Report7's existing primal XOR contraction to the actual rank16 CRC dual code using established [Fourier/MacWilliams duality](https://arxiv.org/abs/0911.5508). The object is the uniform legal ordered-pair average of a product of four-state input factors, plus every input-bit pair marginal. All CRC constraints and repeated words remain present. It is a sum-product query, not a max-product source oracle, a full posterior or a complete-message bank.

A nonzero Fourier factor splits into three possibly complex one-bit factors. Their products over dual words form three arrays of length2^16; a triple XOR convolution computes the normalizer. Three reverse contractions give all103 four-state marginals. This replaces an explicit4^16 dual-pair census, not a measured optimized full-table runtime. A float64 table of4^16 entries alone would need34.36GB and was not allocated. Dual geometry takes .0147s and stores6,751,032 bytes. The process peak is390.61MB, including controls and integer work; it is not a per-query allocation measurement.

Ordinary floating transforms return zero for the positive uniform-factor controls with XOR Fourier coefficients2^-20 and2^-40. Each true dual normalizer is within3.47e-18 of one. Integer Walsh arithmetic recovers the value: arrays are rounded to48-bit mantissas with shared exponents, then all transform arithmetic is exact in Gaussian integers. The largest input/intermediate integers are2,111/4,283 bits; the4,096-bit declared cap applies to inputs. A real query with all marginals uses9 scalar transforms/9,437,184 additions; a complex query uses18/18,874,368. Integer multiplication, conversion, coefficient construction and marginal extraction are included in the reported times. Initial Fourier/logarithm error and genuine dual cancellation are not removed, and there is no rounding certificate.

| Query | Integer normalizer + all marginals (s) | Independent control |
|---|---:|---|
|uniform_eta_0.0625|0.509|Dual-distance bound, d=30|
|uniform_eta_9.5367431640625e-07|1.696|Dual-distance bound, d=30|
|uniform_eta_9.094947017729282e-13|4.858|Dual-distance bound, d=30|
|fresh_weak_fourier_0|1.168|Dual-distance bound, d=30|
|fresh_weak_fourier_1|1.140|Dual-distance bound, d=30|
|fresh_weak_fourier_2|1.155|Dual-distance bound, d=30|
|conditional_payload_4|0.756|Positive sum of 256 ordered pairs|
|conditional_payload_6|0.784|Positive sum of 4,096 ordered pairs|
|conditional_payload_8|0.824|Positive sum of 65,536 ordered pairs|

The first32 small positive controls agree with exhaustive normalized sums within6.67e-14 relatively and7.22e-14 in marginals. The independent audit verifies the actual H by integer CRC polynomial division. Of32 integer-weight finite cases,12 satisfy the nonzero-Fourier contract and pass exact integer pair sums (worst error1.07e-14);20 explicitly exercise the zero-Fourier refusal. Six full-source synthetic cases use independent rational coefficient bounds from dual minimum weight30; all normalizers and all103 joint-bit marginals pass, with deviations at most5.69e-14/5.56e-17 from the reference centers. These are synthetic factor queries, not fresh received frames. The three pinned-source controls use original legal CRC words, explicit original-source normalization and positive exhaustive pair sums; their worst marginal error is3.39e-14. No source truth selects a factor or numerical parameter.

Two further, prospectively declared controls prefer an invalid CRC word with independent-user bit-flip rates2^-20 and2^-26. Exact integer single-CRC polynomials supply normalizers and every joint-bit marginal, without enumerating legal payloads. Genuine dual cancellation ratios are approximately2^40/2^52; the observed worst normalizer/marginal errors are1.12e-9, within the declared1e-8 tolerance. An absolute-dual contraction estimates those ratios and costs an extra .156–.158s in these controls. Tiny negative marginal entries down to-1.68e-17 were retained, not clipped. This validates these finite queries, not all strongly conditioned factors.

**Initial scope.** That first gate refuses zero Fourier coefficients. The extension below covers affine zero supports and prices four added markers; three-point Fourier supports remain outside the implementation. Actual likelihood-driven factor construction, complete-message discovery, other constituents, unknown patterns and count readout remain open. The gain is an implemented weighted-source query with a smaller arithmetic exponent, not a completed receiver or a reason to restart a BP/LP variant.

The initial run completed scientific checks but strict JSON rejected the expected nonfinite floating-control result. `initial_design.json`, `initial_sources/` and `initial_run.log` retain that attempt; the amendment changes only result encoding, interval display and the input-cap label. Current sources and guards are in `design.json`/`sources/`; `audit_design.json` declares the additional controls. Reproduce in a fresh directory:

```bash
uv run python - <<'PYCRC'
from pathlib import Path
import shutil, subprocess, sys
source = Path('results/polar_pair_dependency_bounds_2026-11-06/dual_convolution')
out = Path('results/polar_dual_convolution_replay')
out.mkdir(exist_ok=False)
for name in ('gate', 'audit'):
    shutil.copy2(source / (name + '.py'), out / (name + '.py'))
    for action in ('declare', 'run'):
        with (out / (name + '_' + action + '.log')).open('w') as log:
            subprocess.run([sys.executable, str(out / (name + '.py')), action], check=True, stdout=log, stderr=subprocess.STDOUT)
PYCRC
```

The query and independent audit reproduce all scientific fields exactly apart from timing/process-memory measurements. `dual_convolution/verification.json` records passing current/initial snapshot guards, final source/PDF hashes and inspected pages. Reports9/10 rebuild to136/37 pages with clean final logs; the derivation, section flow, added reference and consolidated assessment were visually inspected. Only the redundant replay and a superseded rendered spill page created during this gate were removed. No production decoder changed, and unrelated tests were not repeated.

**Affine Fourier zeros and four-marker extension.** `zero_gate.py`/`zero_design.json` retain support sizes1,2,4 exactly, with source-primal affine feasibility checked before normalization. A missing Fourier coefficient can have a nonzero derivative: replace that factor by a point mass and contract only if the other dual-support equations allow it. At most4r corrections survive the rank test. Point factors constrain both dual variables to affine cosets with the same nullspace; substitution reduces every contraction exactly, including its phases. These are receiver-internal coordinates, not fixed source parities or encoder changes.

The first, unreduced run is retained in `zero_initial_*` and its frozen source directory. The amendment keeps all factors, seeds and tolerances unchanged and adds only the coordinate reduction plus a clear three-point-support refusal. All48 small positive controls pass. Full CRC16 controls use normalized Fourier entries[1,1/16,1/16,1/16], with the specified leading coordinates made uniform. Their normalizers and marginals agree with the prior dual-distance bounds (d=30); the XOR-only case uses[1,0,0,1/8]. Geometry construction takes .00994s/6.75MB. Query times include support elimination, factor construction, integer arithmetic, corrections and all marginals, but exclude this reusable geometry.

| Uniform coordinates | Correction contractions | Effective dual rank | Unreduced / reduced seconds | Unreduced / reduced transform additions |
|---:|---:|---:|---:|---:|
|0|0|16|.831 / .878|9,437,184 / 9,437,184|
|1|3|15|2.171 / 1.088|18,874,368 / 8,847,360|
|8|24|8|11.328 / .134|84,934,656 / 165,888|
|20|12|0|5.722 / .047|47,185,920 / 0|
|103|0|0|.526 / .043|9,437,184 / 0|

The XOR-only query remains rank16 and takes .617s with no corrections; all206 absent derivatives are proved zero. A rank-zero transform has no additions but still incurs masks, factor arithmetic, support elimination and readout. The repeated elimination is not claimed optimal. Comparisons are local wall-clock measurements, not population receiver speedups.

The four previously declared nonsingleton marker rows extend H to [[H,0],[R,I4]], preserving the87-dimensional legal source while raising the dual rank to20. The dense symmetric factor query takes19.001s for its normalizer and all107 pair marginals; geometry costs .406s and112,198,488 bytes. It uses9 scalar transforms/188,743,680 additions, with input/intermediate integers263/804 bits. The full gate process peaks at1,457,324,032 bytes, including all controls/caches; this is not an isolated query allocation. The output normalizer is1.00000286111049, so the marked source coupling is small but nonzero in this synthetic diagnostic.

`zero_audit.py`/`zero_audit_design.json` independently verify28 exact integer finite sums (worst error1.60e-14),20 explicit three-point-support refusals,32 affine-offset contractions (worst error1.33e-14), and242 exhaustively enumerated support feasibility decisions. A two-input repetition-code example gives Z=3 and marginal[2/3,1/12,1/12,1/6] at a uniform-factor coordinate: setting missing derivatives to zero would err by5/12. The fullCRC repeated-zero and distinct legal ordered pairs each have source mass2^-174; an invalid pinned repeat is detected as exactly impossible. Thus repeats were not removed or divided by an unordered-pair convention.

The marked reference independently constructs the actual CRC by integer polynomial division, enumerates dual words by row XOR, and performs reverse-order floating Walsh transforms on exact dyadic A(s)=2^(-2wt(s)). Its l1 mass is1.00098455327 and extended dual minimum weight5. A standard IEEE forward-error bound, inflated16-fold for bound evaluation, gives normalizer/marginal absolute radii1.461e-13/1.204e-12; observed differences are3.31e-14/5.56e-17. The symmetric formulas are separately checked by direct small dual-pair sums. This bounded reference verifies this query, not arbitrary signed/ill-conditioned factors or a general interval-arithmetic implementation. No SCL initialization, pattern information or received truth is used.

Reproduce the unchanged frozen extension and its independent audit in a fresh directory, retaining the saved unreduced control for comparison:

```bash
uv run python - <<'PYZERO'
from pathlib import Path
import importlib.util, shutil
source = Path('results/polar_pair_dependency_bounds_2026-11-06/dual_convolution').resolve()
out = source / 'zero_replay'
out.mkdir(exist_ok=False)
for name in ('zero_design.json', 'zero_audit_design.json', 'zero_initial_result.json', 'zero_initial_inputs.npz'):
    shutil.copy2(source / name, out / name)
for name in ('zero_gate', 'zero_audit'):
    spec = importlib.util.spec_from_file_location(name, source / (name + '.py'))
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    module.OUT = out; module.main()
PYZERO
```

**Goal checkpoint.** Affine zero uncertainty and four selected markers now have implemented, verified weighted-source queries. The improved zero-support cost is exact algebra on identical inputs. The19-second dense marked query is a measured repeated-context concern, not evidence for a tractable full receiver. Other weighted constituents, general numerical conditioning, observation-guided discovery/retention, unknown patterns and multiplicity-aware complete-message readout remain unresolved. No new decoder ID or iterative receiver is selected.

Fresh replay matches all scientific JSON fields and input/marginal arrays exactly, excluding timing/process-memory fields. `zero_verification.json` owns the snapshot guards and final hashes. Reports9/10 rebuild to137/37 pages; affected pages129–131/137 and37 were visually inspected, with clean final logs. The redundant replay directory was removed after verification; its log and all original/reduced controls remain. No production decoder changed.

**Complete weighted constituent interface audit.** `consistency/weighted_interface.py`, its frozen design/sources and `weighted_interface.json` audit a cost omitted from the earlier output/marker trellises. A constituent attached to the CRC factor receives input-bit weights as well as output/marker weights. The full query sums their product over two ordered local inputs, using code generator[I_k,G,h] and optional local-source normalization4^-k. It is a local factor query, not full ODMA evidence. Neither uncertain source values nor repeats are removed.

Positive input factors generally cannot be absorbed into unary output factors. With one role fixed, logarithms of output/marker factors span the constant and Walsh characters at columns of[G,h]. A missing input basis character e_i is orthogonal to that span. The actual constituents have10/0/15/22/51 such missing input forms. This is an exact obstruction to that factor substitution, not a general representation or complexity lower bound.

The audit prescribes four orders without observations or layout search: input coordinates followed by bit-reversed outputs; the reverse concatenation; natural matched input/output positions; and bit-reversed matched positions. The marker is appended. Exact fusion multiplies tables on identical nonzero forms and removes constant forms, keeping the first occurrence in each prescribed order. Fusion completely collapses the dimension-one repetition factor; it does not lower the other peak widths.

| Constituent / dimension | Earlier output+marker width | Full fused widths: input-first / output-first / natural matched / bit-reversed matched | Fused primal / dual dimensions |
|---|---:|---|---|
|3 /11|6|11 /11 /11 /9|11 /64|
|4 /1|1|0 /0 /0 /0|1 /0|
|5 /16|9|16 /16 /16 /12|16 /64|
|6 /23|12|23 /23 /20 /17|23 /64|
|7 /52|7|52 /52 /33 /30|52 /64|

For the bit-reversed matched order, fused pair transition counts are2,299,944;4;135,261,224;202,762,141,992;5,324,245,755,963,441,128. The dimension23 frontier alone would use137.44GB at float64; the dimension52 frontier has2^60 entries and would use2^63 bytes. These are exact representation counts, not allocations or timings. Before input weights, the dimension52 output/marker dual rank was13; the full fused query has dual rank64 and primal rank52, so the current three-array construction cannot retain its small dual array. No exponentially large table was allocated.

Every cut rank is cross-checked by separate dense GF(2) elimination; the fixed64-bit transform is checked independently by Kronecker and butterfly constructions. Thirty-two small positive integer queries verify weighted trellis sums, source normalization, ordered repeats, exact factor fusion and explicit transition counts against exhaustive pairs. Thirty-seven missing-character checks verify the unary absorption obstruction. The audit takes1.96s locally. The first run lacked the fusion comparison; `weighted_interface_initial_*` retains that valid but incomplete profile, and the amended declaration adds only exact fusion on the same layouts. Fresh replay reproduces every scientific field exactly.

Reproduce without modifying declarations or historical inputs:

```bash
uv run python - <<'PYINTERFACE'
from pathlib import Path
import importlib.util, shutil
source = Path('results/polar_pair_dependency_bounds_2026-11-06/consistency').resolve()
out = source / 'weighted_interface_replay'
out.mkdir(exist_ok=False)
shutil.copy2(source / 'weighted_interface_design.json', out / 'weighted_interface_design.json')
spec = importlib.util.spec_from_file_location('weighted_interface', source / 'weighted_interface.py')
module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
module.OUT = out; module.main()
PYINTERFACE
```

**Goal checkpoint.** This is a verified boundary for the proposed coupled-oracle assembly: the cheap CRC normalizer and low-width output-only constituent queries do not supply affordable complete interfaces. Uniform/specially restricted input factors remain useful special cases. The audit does not rule out other layouts, approximate queries, different auxiliary representations or decoders; none is selected automatically. A next proposal must address full input/output weighting and observation-driven complete-message construction together, rather than defer either cost. No new receiver, entry or DEC ID is added.

`weighted_interface_verification.json` records passing current/initial snapshot guards, exact replay equality and final hashes. Reports9/10 remain137/37 pages with clean final logs and visually inspected affected pages. The redundant replay directory was removed after verification; original profiles and its replay log remain.

**Terminal sum-guessing workload certificate.** `sum_guessing.py`, its frozen declaration/sources, result JSON and independent `sum_guessing_audit.py`/JSON remain in the parent results directory. This is an observer-only rejection gate, not a new receiver. Exact same-pattern sum membership follows the existing affine-fiber identity: encoded XOR is fixed by zero coordinates, signs constrain the first word elsewhere, and cell equations determine the remaining affine family. Its ordered source mass is fiber size/original cell size, including repeated words. Channel-only ordering targets pair likelihood, not group mass or count-PUPE. [Joint-detection GRAND](https://arxiv.org/abs/2207.10836) and [polar/NOMA CRC-SGRAND](https://ieeexplore.ieee.org/document/10571013/) are existing methods; this audit makes no novelty or literature-performance transfer claim.

For each disjoint block, use the actual sum plus all strictly higher-scoring distinct sums; product_j(1+b_j)-1 complete sums strictly outrank the actual pair. Merge the01/10 physical collision before counting. For a stronger message-discovery diagnostic, fix either actual word in any admissible role and maximize its partner independently in each exact projected block. The maximum over these role/word bounds is U, an upper bound on every globally legal pair containing either actual word. The top two distinct sums in each of the64 blocks have a worst-combination score strictly above U on all three contexts. Thus every one of2^64 distinct complete guesses precedes ANY correct message under channel ordering with terminal source testing. Each block choice is source-cell admissible locally; joint compatibility across blocks is intentionally deferred by this class of search.

| Archived context | Coordinate rank lower bound, log2 | Eight-output block rank lower bound, log2 | Shared/whole-constituent-conditioned actual-pair rank lower bound, log2 | Eight-output guesses before any correct message |
|---|---:|---:|---:|---:|
|4511/1|250.134|226.846|86.872|2^64|
|4513/0|236.549|227.788|88.413|2^64|
|4515/0|251.644|230.898|91.754|2^64|

The first three columns concern the actual complete pair, not any correct word. For the joined column, the observer restricts to the actual shared sector and complete dimension11 constituent pair; this is a subset of the earlier join's search space, not information given to a receiver. Its any-correct-message threshold bound is vacuous on all three contexts and is retained as such. Do not extend the2^64 any-word conclusion to that joined family. The coordinate-level any-word powers are314/300/293; the block result is the more informative supported control.

All comparisons use exact integer scaling of stored float channel entries. Each actual sum has exactly one ordered pair in its supplied cell, so extra sum aliasing does not explain these failures. The source-fiber verifier checks3,618 finite ternary sums, including104 repeated pairs;2,592 exhaustive score combinations check rank inequalities. Independent augmented-output elimination matches155,040 projected ordered block states. The separate audit reconstructs CRC by integer polynomial division and the polar transform by Kronecker products, solves each user's source cell by dense elimination, enumerates independent local images, and verifies all block counts and role thresholds. It saves two concrete sum choices per block and their exact scores: their minimum combined score exceeds U, giving a compact2^64 certificate without enumerating that family. Primary/audit times are .766/.367s locally; preprocessing and observers are included, while archived context construction remains previously charged work. No new SCL initialization or full-message dictionary is used.

Reproduce the frozen diagnostic and independent certificate in a fresh directory:

```bash
uv run python - <<'PYSUM'
from pathlib import Path
import importlib.util, shutil
source = Path('results/polar_pair_dependency_bounds_2026-11-06').resolve()
out = source / 'sum_guessing_replay'
out.mkdir(exist_ok=False)
for name in ('sum_guessing_design.json', 'sum_guessing_audit_design.json'):
    shutil.copy2(source / name, out / name)
for name in ('sum_guessing', 'sum_guessing_audit'):
    spec = importlib.util.spec_from_file_location(name, source / (name + '.py'))
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    module.OUT = out; module.main()
PYSUM
```

**Scope and strategic checkpoint.** This rejects complete-sum likelihood ordering with terminal membership checks at useful budgets on the three reused supplied contexts. It does not bound early rejection of entire incompatible families, alternative orderings, unknown-pattern decoding, or population count-PUPE. No guessing receiver is implemented from this failed premise. Together with the full weighted-interface audit and earlier discovery/retention failures, the evidence leaves no selected, substantiated route to the requested decoder. The recommended closure is a negative research assessment with reusable exact primitives and scoped boundaries, not a successful B100 decoder or an impossibility theorem. A distinct new premise is needed before another implementation; user direction on pausing/reframing the active goal is pending.

Frozen replay reproduces all scientific fields exactly; `sum_guessing_verification.json` records guards and final hashes. Reports9/10 rebuild to138/37 pages with clean final logs and visually inspected affected pages. The redundant replay and a superseded reference-only spill image were removed; all scientific certificates, logs and source snapshots remain.

The generic bound/local-consistency idea is established: [Dechter and Rish, 2003](https://ics.uci.edu/~dechter/publications/r62.pdf); short-dual-check decoding also has [Santi, Häger and Pfister, 2018](https://arxiv.org/abs/1804.10319) as prior art. No novelty claim is made. Reproduce the frozen gate into a new results directory (change the final directory name if it already exists):

```bash
uv run python - <<'PYREPLAY'
import importlib.util
from pathlib import Path
source = Path('results/polar_pair_dependency_bounds_2026-11-06')
out = Path.cwd() / 'results/polar_pair_dependency_bounds_2026-11-06_replay'
out.mkdir(exist_ok=False)
for name, actions in [('gate', ('declare', 'run')), ('audit', ('main',))]:
    spec = importlib.util.spec_from_file_location(name, source / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.OUT = out
    for action in actions:
        getattr(module, action)()
PYREPLAY
uv run python -m unittest tests.polar_cell_relational_test tests.polar_cell_joint_constraints_test tests.polar_pair_parity_blocks_test tests.polar_joint_prefix_test
```

For the shared-parity gate, use the same replay pattern with `source` ending in `/shared`, a fresh `out`, and actions `[('gate', ('declare', 'main')), ('audit', ('main',))]`. Its declaration retains the original frozen frontier and input dependencies. Historical source snapshots reproduce the initial component gate if subsequent substantive source changes trip its hash guard; do not overwrite historical declarations.

For the whole-constituent gate, use `source` ending in `/constituent`, a fresh `out`, and the same `declare`/`main` actions. Its saved source/input snapshots and hash guards remain authoritative. The focused check includes `tests.polar_cell_trellis_test` in addition to the four modules above. The independent observer remains `constituent/audit.py`; no full87-bit payload dictionary is used by the query or observer.

For the architectural certificate, use `source` ending in `/consistency`, a fresh `out`, and the same `declare`/`main` replay pattern. Its audit is structural and exhausts only the declared small cases; the B100 witness is certified by binary ranks, not full-alphabet enumeration.

## Retrospective of the grouped-decoder study: 5 November

**Decision.** The long-running goal was cleared for assessment. No new decoder experiment was launched in this review. The thematic conclusions and narrow reopening criteria now lead [CURRENT_STATE.md](CURRENT_STATE.md); earlier dated next-step statements remain historical. The latest full-cover/Hölder-bound idea reached only an initial literature/algebra review and is not a completed construction, promising result or selected next run.

**Evidence hierarchy.** Eighteen entries AM–BD added exact operations, counterexamples and tested approximations. Exact support projection and paired parity coordinates produced local controlled improvements. The former's broader search failed fresh replication; the latter's substantial small-law gains failed the large conditional discovery gate. Most subsequent large variants reuse those same three hard pair contexts. They provide failure diagnosis, not independent population evidence or a new PUPE curve. The earlier B100 progressive SIC/rollback controls remain a separate result and do not validate the non-SCL grouped approach.

**Retention and closure.** Keep exact source/quotient moments, relational support, conditional normalization, count-state transitions and bounded Walsh scoring. Keep the model-specific information-loss, boundary/rank, survival and anchor results, with their stated limits and prior-art qualifications. Park the tested Gaussian/marginal escalation, fixed-budget BP/LP/local basis controls, single/fractional-pass trains, activation/filtering and anchored searches. A failed heuristic's reproducer remains useful when it supports one of these conclusions; it is not an active decoder option. No implementation or result archive was deleted, and no new DEC ID was assigned.

**Document audit.** The preserved 3 November restructure PDFs have 85/28 pages; pre-review reports have 133/37. That checkpoint predates, but is not an exact snapshot of, the long goal's start. Report ownership and lettered/DEC numbering survived; prose drifted toward experimental chronology and included stale current-stage statements. This review replaces the handover chronology with a thematic assessment, clarifies registered receivers versus conditional components in Report 10, adds a concise assessment in Report 9, and shortens repeated BD experiment descriptions while preserving its displayed identities. Detailed run histories remain below. `results/polar_research_review_2026-11-05/` preserves pre-edit sources, the evidence inventory and report checks.

## Likelihood-defined parity blocks and incorrect anchors: 5 November

**Declared gate.** `results/polar_pair_parity_blocks_2026-11-05/` freezes source/input hashes and contains 24 reference-bank rows plus six large rows. `diagnose_pair_parity_blocks.py` frees eight independent likelihood parities and anchors a complementary basis at the current candidate. Guided selection prioritizes negative current contributions; the control chooses random free rows. Both anchor strongest signed current contributions. An exact restricted Walsh transform scores all 256 members using every target factor; basis construction, native parity evaluations, member enumeration/storage and readout are charged. Selection is discovery, not an invariant sampler.

**Reference controls.** All six saved blocks of dimensions 9–16 and four banks per block receive one sweep of eight groups around one center. Twelve banks use preferred equations; twelve retain their truth-observer conditioning label. Fresh 1024-draw estimates compare original proposals with half-original/half-target-restricted proposals on the bank alone, or bank plus guided/random discoveries: 96 estimates total. On preferred banks, median added mass is .00468/.01146 for guided/random blocks. Only 1/12 guided and 2/12 random corrected estimates are within a factor of two, versus 1/12 bank-only and 2/12 original. These are soft-reference blocks, not whole-posterior evidence. Median search times are .00132/.00183 seconds, with original source/guide/bank and fresh-readout costs retained separately.

**Original large contexts.** The three supplied pair cells have 135/141/144 free coordinates and retain the original four-state physical factors with Gaussian outside interference. All SCL512 candidates initialize the search; width four, eight groups per center and ceil(r/8) rounds are fixed, followed by physical top128 readout. No truth selects a group. All six arms generate zero true components. The table gives the true-pair log score minus the best discovered score; positive gaps mean the missing pair is better.

| Seed | Initial SCL512 | Guided | Random | Whole-factor correction |
|---|---:|---:|---:|---:|
|4511|62.176|44.902|43.366|42.972|
|4513|40.082|34.034|31.984|34.034|
|4515|37.336|37.336|35.685|35.685|

Guided/random searches generate 65,759–86,316 new pairs per row. Total local-query times are 2.14–2.61 seconds, including source construction, SCL initialization, readout and component-observer bookkeeping; independent audit work and file I/O are excluded.

**Failure diagnosis and separate correction.** Every tested group excludes the true pair. Closest guided groups retain 17/18/10 wrong independent anchors. Merely deleting violated anchors while preserving other values requires at least 2^25/2^26/2^18 members, even with oracle deletions; this does not bound other group constructions. Also, 32–39% of selected negative characters originate only in already optimal four-state factors: a negative cross term is not necessarily a physical error. The separately declared `results/polar_pair_parity_blocks_2026-11-05_verification/factor_gate/` instead prioritizes whole-factor regret and frees both users' parities together. All three rows still generate zero true components, with at least 18/18/11 wrong anchors. Adjusted total times are 2.389/2.615/2.498 seconds, adding the separately recorded geometry preparation to each base row. Report 9 BD derives the exact local-factor slack identity.

**Verification and decision.** All 29 focused tests pass, plus the correction's finite check. `results/polar_pair_parity_blocks_2026-11-05_verification/audit.py` verifies frozen hashes, 4,979 group definitions/masses, all 98,304 fresh reference draws, and 685,809 cached pairs through independent original-code encoding and physical scoring. Maximum physical discrepancy is 4.55e-13. Retain the exact scorer and park these anchored searches. Next test full-cover bounds retaining complementary parity uncertainty, before pruning or receiver integration. No complete-receiver PUPE or scalability gain is established; Report 10 extends the existing control role without a DEC ID.

```bash
uv run python jobs/037_polar_tractable/diagnose_pair_parity_blocks.py --source results/polar_cell_joint_search_replication_2026-11-05 --reference results/polar_pair_guided_groups_2026-11-05 --out results/polar_pair_parity_blocks_NEW --declare-only
uv run python jobs/037_polar_tractable/diagnose_pair_parity_blocks.py --source results/polar_cell_joint_search_replication_2026-11-05 --reference results/polar_pair_guided_groups_2026-11-05 --out results/polar_pair_parity_blocks_NEW
uv run python -m unittest tests.polar_pair_parity_blocks_test tests.polar_pair_flat_search_test tests.polar_pair_guided_groups_test tests.polar_pair_activation_test
```

## Bounded affine-flat search and joint completion barriers: 5 November

**Declared gate.** `results/polar_pair_flat_search_2026-11-05/` freezes source/input hashes and implements all six earlier adaptive blocks with 9–16 free coordinates, four saved banks each: 24 rows. The best bank point anchors each flat. The beam uses differences to the next sixteen distinct points, keeps four flats by exact local mass at each rank, and stops at rank eight. Canonical binary elimination deduplicates flats; their final union is explicitly normalized without double counting overlap. Its target-restricted law is mixed equally with the original full-support proposal. This remains a conditional soft-reference test. Three blocks are ordinary preferred-equation queries; three retain their truth-observer conditioning label.

**Controls and work.** The old greedy rank-eight closure uses all bank directions. Additional ordinary draws use exactly as many new target evaluations as the beam, with independent declared seeds. Each original, greedy-corrected and beam-corrected proposal then supplies 1024 fresh samples: 72 estimates. All input bank, guide and source costs are retained; reconstruction, search, density evaluation and readout are separately timed. Exact evaluation and file I/O are excluded. Fixed rank/width bounds member enumeration; it is still charged, not treated as free symbolic compression.

| Preferred block / dimension | Initial bank mass | Greedy flat mass | Beam union mass | Bank plus matched extra draws |
|---|---:|---:|---:|---:|
|4511 / 15|0.3961|0.3962–0.9402|0.4002–0.9470|0.3961–0.3963|
|4513 / 11|0.0532–0.0631|0.0503–0.8937|0.9526–0.9944|0.0611–0.9552|
|4515 / 16|0.3303–0.6812|0.3282–0.8788|0.3418–0.9102|0.3953–0.7392|

Ranges cover four banks, not confidence intervals. Search plus bank inspects 60–86% of the 11-bit block, versus 3–6% of the other two spaces. Thus the strongest row is not scaling evidence. Ordinary extra draws beat even the beam's complete visited bank on three of twelve preferred rows. Median beam search costs 0.0190 s on those twelve, versus 0.00506 s for matched additional draws; equal new-target counts do not imply equal total work. Fresh preferred-block evidence estimates lie within a factor of two in 4/12 original, 3/12 greedy-corrected and 6/12 beam-corrected rows. Median absolute log errors are 0.8663, 0.9689 and 0.4004 respectively. No calibration or full-receiver gain is established.

**Failure separation.** All generated flats lie in the selected candidate-difference span. A rank-k flat assembled from those directions can only contain points expressible using at most k pool directions, even with unlimited width. Independent breadth-first distance profiles show 0.20258 probability at minimum distance ten in 4515's second bank, beyond rank eight. In 4511's first bank, the pool span contains 0.94434 probability but the beam union captures 0.40024; 0.54409 first appears at distance four. A separate exact two-bit example in BD proves group-mass gains need not diminish: a weak individual direction can acquire arbitrarily large value in combination. Re-expressing these targets in the strongest-independent-character basis still places dominant omitted modes five to seven bit flips from the bank center. A simple radius-two replacement has no support from this diagnosis.

**Verification and decision.** All 28 focused checks pass, including seven new affine-search tests. `results/polar_pair_flat_search_2026-11-05_verification/audit.py` independently solves the native character equations, checks 46,394 cached scores and 120 final flats, and replays all 73,728 fresh samples. Maximum score/log-evidence/marginal discrepancies are 1.78e-14, 1.43e-14 and 2.71e-14. Direction-distance profiles and the diminishing-returns example are post-hoc diagnostics; they did not guide the fixed search. Retain the bounded comparator and park width-only expansion. Next investigate likelihood-defined affine blocks that free conflicting parities together, with explicit bounded construction and matched total work. BD and the existing Report 10 control role were updated; no new DEC ID.

```bash
uv run python jobs/037_polar_tractable/diagnose_pair_flat_search.py --source results/polar_pair_guided_groups_2026-11-05 --out results/polar_pair_flat_search_NEW --declare-only
uv run python jobs/037_polar_tractable/diagnose_pair_flat_search.py --source results/polar_pair_guided_groups_2026-11-05 --out results/polar_pair_flat_search_NEW
uv run python -m unittest tests.polar_pair_flat_search_test tests.polar_pair_guided_groups_test tests.polar_pair_soft_groups_test tests.polar_pair_groups_test
```

## Guided group queries and affine completion: 5 November

**Declared gate.** `results/polar_pair_guided_groups_2026-11-05/` contains the design, declared source/input snapshots, 576 rows, saved guides/draws and completion marker. `diagnose_pair_guided_groups.py` uses all 48 prior query points with component exponent at least 8: 22 whole-query exact controls and 26 unresolved queries. It estimates the same soft-reference mass P0(C), not the full physical posterior. Four replicates use 1024 draws per nontrivial independent block; rank-one blocks are exact. No truth changes the guide, schedule or sampling; the earlier truth-observer groups retain their oracle label.

**Matched controls.** The basis arm samples a product on the strongest independent characters. Static BP uses 50 damped iterations and ten checkpoints on one fundamental-check graph. Adaptive guidance uses ten five-iteration rounds, rebuilding the graph from previous posterior reliabilities while resetting each round to the original unary likelihood. This is inspired by known parity-check adaptation, not a paper-faithful ABP implementation. Both guided arms mix the original product and ten checkpoint products uniformly. Proposal LLRs are capped at 12; BP messages at 30, with damping 0.5. Every mixture density is evaluated exactly, and importance weights use the unchanged target and uniform-source volume. Guide construction is fixed before samples. Independent block estimates multiply; their logarithms and self-normalized marginals are not unbiased.

| Proposal | Median absolute log-mass error, 88 exact rows | Exact rows within factor 2 | Median maximum block-marginal error | Median query time, all 192 rows |
|---|---:|---:|---:|---:|
|Basis|.25225|74/88|.17251|.00788 s|
|Static BP|.24929|78/88|.16884|.03395 s|
|Adaptive basis|.23501|77/88|.16217|.04083 s|

Adaptive guidance improves the worst observed absolute log error from 18.89 to 1.23, but typical accuracy changes little. Timings charge contraction, guide construction, RNG initialization, sampling and exact density/target evaluation to every replicate, even when guides are reused. File output, exact controls and harness overhead are excluded. Matched sample/iteration budgets do not imply equal total work. The 26 unresolved whole-query estimates remain uncertified.

**Exact omission diagnosis.** `results/polar_pair_guided_groups_2026-11-05_verification/overlap.py` enumerates all ten sampled blocks with at most 16 free coordinates. For normalized target pi, proposal q and N=1024, define A by pi/q>N. On seed 4511/preferred/rank 120's 15-dimensional block, pi(A)=.59696534 and q(A)=1.873082e-5, giving no draw from A with probability 0.98100224. This directly proves poor overlap at the declared budget. Controls replacing guide means by exact marginal probabilities sometimes help, but products still lose joint dependence; very small target tails can also dominate second moments. Neither empirical ESS nor a large second moment alone describes how much practically relevant mass is missed.

**Affine completion, post-hoc mechanism check.** `closure.py` fits a rank-eight flat from descending original-target scores in each saved adaptive bank on all six blocks with 9–16 free coordinates: 24 fits. It enumerates at most 256 locally scored members, with no exhaustive probabilities used in fitting. The locally normalized target on that flat is mixed half-and-half with the original proposal. This retains full support and bounds the normalized second moment by twice the original value. It does not guarantee improved coverage. On the omission case above, one flat covers 0.940237 target mass from sampled points covering 0.396134; .544103 is newly reached mass. Three other fits remain at 0.396218–0.400233. Across 24 fits, four add more than 0.01 unsampled mass; median added mass is 4.37e-5. No fresh proposal sampling, full-message recovery or receiver improvement is claimed.

**Verification and decision.** Independent binary-array checks validate 1,130,496 sampled character assignments and 8,667,136 component-density evaluations. Original-target log weights agree within 5.69e-14; weighted marginals within 2.76e-14. All 67 focused tests pass, including seven new guide/density/reference tests. Retain the corrected guide as a comparator, but park it as a calibrated group scorer without an iteration/temperature sweep. Next test bounded alternative-flat search with exact local mass ranking, charging the original candidate bank and all closure/member/density work against the same bank without closure. Report 9 BD and Report 10 were updated in place, with no new DEC ID.

```bash
uv run python jobs/037_polar_tractable/diagnose_pair_guided_groups.py --source results/polar_pair_soft_groups_2026-11-05 --out results/polar_pair_guided_groups_NEW --declare-only
uv run python jobs/037_polar_tractable/diagnose_pair_guided_groups.py --source results/polar_pair_soft_groups_2026-11-05 --out results/polar_pair_guided_groups_NEW
uv run python -m unittest tests.polar_pair_guided_groups_test
```

## Biased affine-group normalization and intermediate cost: 5 November

**Fixed audit.** `results/polar_pair_soft_groups_2026-11-05/` contains the prospective design, declared source/input snapshots,846 profiles, three basis records and completion marker. `diagnose_pair_soft_groups.py` preserves the strongest independent character factors as an exact soft product P0. Remaining characters are considered in descending absolute field, and every independent one is added to a nested constraint path. Preferred and truth-observer right-hand sides share that path; truth never selects coordinates or constraints. This audits reference probabilities P0(C), not full posterior group scores, particle trajectories, discovery or PUPE.

**Exact primitive.** Condition the soft product on the group equations, fold fixed bits, combine equivalent characters with their phases, and split their spans into standard binary-matroid direct-sum components. A component with m terms and rank d costs2^min(d,m-d) states using its smaller primal or dual sum. Source-volume normalization is retained. Query ranks are0,4,8,12,16,20,28,40,60,80,100,120 and full rank, with exponent16 as a per-component cap. All78 query points are attempted:52 complete,26 are refused before enumeration. Completed queries enumerate420,402 states in total; the separate per-query maxima are65,792 states across components and.0136s. These timings cover only the local reference operation.

| Seed | Largest component exponent along path | First rank attaining it | Harder-block trellis width, numeric / greedy order |
|---|---:|---:|---:|
|4511|35|75|33 / 30|
|4513|38|80|36 / 34|
|4515|38|76|34 / 32|

Both right-hand-side arms have these maximum exponents. The whole source and fully fixed groups are easy, but intermediate restrictions couple many soft coordinates. The trellis check is a post-hoc structural follow-up on the first worst-cost group of each context; it tests numeric-character order and greedy minimization of the next exact span boundary. It does not search for optimal layouts or establish an inference lower bound. The other blocks have lower widths. No high-cost table is allocated.

**Independent verification.** `results/polar_pair_soft_groups_2026-11-05_verification/` checks all declared hashes,5,604 component ranks by binary-array elimination, and every completed mass with an independent positive syndrome convolution or image sum. Maximum log-mass discrepancy is1.43e-14. The largest signed-dual cancellation ratio has log2.8373; no floating-point certificate is claimed. All55 focused pair/prefix tests pass, including seven new tests for coordinates/circuits, component invariance, exhaustive normalization/refinement, signed sums, fixed/merged fields, caps and the unchanged code likelihood.

**Decision and next gate.** Retain the affordable exact reference; park full intermediate-rank contraction as an inner beam query. The proposed next control uses reliability-adapted parity checks to guide full-support sampling inside a joint affine group, with explicit proposal probabilities and original-target importance weights. Matrix adaptation is established prior art ([Deng et al.](https://arxiv.org/abs/2012.10743)); the [direct-sum operation](https://macaulay2.com/doc/Macaulay2/share/doc/Macaulay2/Matroids/html/_components_lp__Matroid_rp.html) is standard too. Neither implies calibrated probabilities here. First compare approximate masses and sampling laws with solvable queries; finite importance ESS alone must not certify unsolved large queries. All physical interaction terms remain in the target. Report9 BD was updated in place and Report10 keeps this as an unregistered reference; no receiver gain is claimed.

```bash
uv run python jobs/037_polar_tractable/diagnose_pair_soft_groups.py --source results/polar_cell_joint_search_replication_2026-11-05 --out results/polar_pair_soft_groups_NEW --declare-only
uv run python jobs/037_polar_tractable/diagnose_pair_soft_groups.py --source results/polar_cell_joint_search_replication_2026-11-05 --out results/polar_pair_soft_groups_NEW
uv run python -m unittest tests.polar_pair_soft_groups_test
```

## Forward affine groups and premature hard restrictions: 5 November

**Fixed gate.** `results/polar_pair_groups_2026-11-05/` contains source/input snapshots, 128 small rows, 12 large rows, final compressed group snapshots and a completion marker. `diagnose_pair_groups.py` starts 512 unrestricted uniform affine groups, processes combined characters in descending absolute field (ties by key), resamples parents using exact processed-factor integrated weights, and samples the exact active-intersection branch. Equal weights preserve parent indices. Four replicates cover all32 stored soft cases and all3 supplied b87 contexts. There is no complete-message initialization, SCL injection, rejuvenation or tuning sweep. The outside-user Gaussian model and supplied large pair cells are unchanged; these are conditional diagnostics, not full receivers.

**Joint observer and readout.** Track every legal role assignment of the true multiset, first extinction and its cause, compatible component fraction, represented true-pair probability and compatible group dimension. Overlapping component weights are not disjoint group-event probabilities. Truth never changes choices; three large replays without an observer return identical groups and evidence. Draw one uniform pair per terminal particle and physically rank unique pairs for a top128 list. Time includes source setup, RNG initialization, filtering, observer bookkeeping, pair draws and evaluation; exhaustive small references and file output are excluded. Work counters include elimination XORs, logical stored rows, basis copies, branch draws and resampling.

| Large seed | First loss, four replicates | Minimum compatible free bits just before loss | Time per query |
|---|---:|---:|---:|
|4511|44–46|98–103|2.556–2.605 s|
|4513|21–53|101–126|2.752–2.772 s|
|4515|33–56|99–118|2.761–2.880 s|

All12 large rows lose truth through branch sampling before any parent resampling and generate zero true components. Every terminal group is a singleton; estimated evidence lies37.52–80.45 log units below the contribution of the true pair alone. Small rows retain the true pair in115/128; the other13 lose all compatible groups. Median unordered TV is.16995, maximum absolute log-evidence error1.28747, and mean/max conditional count-action regret.01877/.61941. These results do not establish improvement over the prior train or full SCL lists.

**Exact failure mechanism.** The first134/132/143 characters are globally independent. Hence each is free within every current group, all parent weights are equal, and a fixed point survives one particle with probability `p=product(1-tanh(abs(t_j)))` over preferred equations that it violates. Independent branch draws give width-W survival `1-(1-p)^W`. The actual pairs violate23/19/16 of those equations. At W512, survival through the independent prefixes is2.456e-12/9.102e-10/4.792e-8. This explains the declared filter's failure without a width sweep; it does not rule out other orders or soft representations.

**Verification and next question.** `results/polar_pair_groups_2026-11-05_verification/` independently reconstructs all128 small mixture laws (maximum TV discrepancy2.23e-16), checks1,621 physical pair scores exactly, and verifies the large prefix ranks by binary-array elimination. All187 focused tests pass, including seven new group tests. Exhaustive controls check16 survival probabilities and six biased-affine query identities. The independent soft law fits a product in parity coordinates and can retain every alternative without sampling restrictions. This revisits BC's exact-coordinate initialization. Conditioning that product on additional affine equations requires weighted probabilities, not rank alone; the checked dual sum costs exponentially in their rank and can suffer cancellation. Completing the strongest basis leaves1,323–1,330 dependent factors, with median coordinate support37–38 and only84–100 supports of size at most8. Park the uniform-group filter; audit biased-group normalization/compression before another receiver gate. BD was updated in place; Report10 records the unregistered controls.

```bash
uv run python jobs/037_polar_tractable/diagnose_pair_groups.py --source results/polar_cell_joint_search_replication_2026-11-05 --small-source results/polar_pair_amplitude_2026-11-05_soft --out results/polar_pair_groups_NEW --declare-only
uv run python jobs/037_polar_tractable/diagnose_pair_groups.py --source results/polar_cell_joint_search_replication_2026-11-05 --small-source results/polar_pair_amplitude_2026-11-05_soft --out results/polar_pair_groups_NEW
uv run python -m unittest tests.polar_pair_groups_test
```

## Corrected affine activation and full-pair discovery bound: 5 November

**Declared gate.** `results/polar_pair_activation_corrected_2026-11-05/` contains source/input snapshots, 128 small rows, 48 large rows and a completion marker. `diagnose_pair_activation.py` combines the conditional log-channel characters, chooses an observation/source-fixed scale with `sum(1-exp(-2*alpha*abs(t)))=r/2` (capped at one), draws an exact uniform nullspace displacement, and applies the remaining-likelihood Metropolis correction. The scale never uses the current state or truth. Full-strength activation is the matched control. Run 256 steps from a source draw and the best physically rescored projected-SCL pair; small SCL width is 32, large width 512. Use all 32 stored soft cases with one replicate, and all three supplied b87 contexts with four replicates. These are conditional pair tests with the existing Gaussian outside model, not full receivers.

**Readout and cost.** Record all proposed and all visited states separately, then re-encode and physically rank their unique pairs with a common top-128 readout. Retaining rejected proposals is an explicit discovery diagnostic. Small occupation laws use all 256 states with no stationarity or burn-in claim. Setup, chain construction, free-bit draws, elimination rows/XORs, character evaluations and physical readout are charged. Each SCL-start row also charges the full SCL initialization cost, even though it was reused across the declared chains. Component timers exclude Python harness/RNG setup and the one initial r-bit source draw per replicate; they are not end-to-end receiver latency. Only its best pair initializes the chain; this is not a claim of improvement over the complete starting SCL list.

| Large start / arm | Accepted changes, out of 3,072 | Range of mean free bits | Generated true components | Component time per chain |
|---|---:|---:|---:|---:|
| Source / full | 0 | 0 | 0 | .259–.302 s |
| Source / partial | 91 | 96.82–104.47 | 0 | .0722–.0744 s |
| SCL / full | 0 | 0 | 0 | .803–.826 s |
| SCL / partial | 0 | 90.85–96.38 | 0 | .534–.546 s |

The large scales are .05851085/.06379118/.06472748. Mean acceptance probabilities for the partial SCL rows are 2.53e-54–6.63e-40. Partial source rows improve their best physical score by 35.64–95.61 log units but discover no true word. Full activation freezes throughout. On the 32 small cases, partial activation generates true pairs in 21/24 source/SCL rows versus 1/6 for full activation; corresponding finite occupation TV medians remain .7540/.5817. These are finite conditional movement results, not PUPE or a full-list SCL comparison.

**Algebraic diagnosis.** Given an active system A, a specified point has proposal probability either zero or `2^(rank(A)-r)`. Independence of the activation indicators and `rank(A)<=|A|` yield the directional product bound in BD, and hence the uniform bound `exp(-r*log(2)+sum(p_j))`. Under the declared scale rule, this is at most `exp(-(log(2)-1/2)*r)`: 4.74e-12/1.49e-12/8.33e-13 per proposal for r=135/141/144. The union bound over 256 proposals from any incorrect start is below 1.22e-9. Rejection cannot increase discovery. This concerns complete-pair proposals; it does not bound word marginals or recombined readouts. The bound was derived after declaration and applies uniformly, rather than extrapolating only from the observed paths. Park this calibrated move without a temperature sweep.

**Independent verification.** `results/polar_pair_activation_corrected_2026-11-05_verification/` checks 21,731 per-chain unique states and all 45,056 step scores/acceptance ratios against re-encoding, with maximum score discrepancy 2.28e-13. All small occupation laws agree with independent symmetrization within 3.34e-16; six large partial chains replay exactly. Sixty-four exhaustive small proposal entries verify both point bounds. All 180 focused tests pass, including seven new tests for exact source/physical targets, uniform nullspace draws, scale bounds, detailed balance, fixed sources, legal chains and invalid inputs.

**Forward group identity and next action.** Keep a uniform affine group C through each character factor. Its exact update has the unchanged group and its intersection with the preferred parity, weighted by `exp(-abs(t))` and `exp(-abs(t))*(exp(2*abs(t))-1)*q`, where q is 0, 1/2 or 1 by binary elimination. The groups overlap; the unchanged child is not the complementary parity cell. The integrated multipliers are `exp(-abs(t))`, `cosh(t)`, or `exp(abs(t))`. `forward_identity.py` and `forward-identity.json` verify all five prefixes of an exhaustive eight-state example, ending with 18 distinct groups and maximum point error 2.23e-16. This is an identity check, not a bounded or large decoder result.

Next implement a bounded weighted-particle version, retaining group equations until final readout. Use established [sequential importance/resampling](https://www.stats.ox.ac.uk/~doucet/delmoral_doucet_jasra_sequentialmontecarlosamplersJRSSB.pdf), and measure true-group extinction as well as candidate discovery. All-group growth is exponential; finite resampling and unavailable future likelihoods remain the risks. BD was updated in place; Report 10 only updates the implementation role. The broad goal remains active.

```bash
uv run python jobs/037_polar_tractable/diagnose_pair_activation.py --source results/polar_cell_joint_search_replication_2026-11-05 --small-source results/polar_pair_amplitude_2026-11-05_soft --out results/polar_pair_activation_NEW --declare-only
uv run python jobs/037_polar_tractable/diagnose_pair_activation.py --source results/polar_cell_joint_search_replication_2026-11-05 --small-source results/polar_pair_amplitude_2026-11-05_soft --out results/polar_pair_activation_NEW
uv run python -m unittest tests.polar_pair_activation_test
```

## Fractional passes and affine activation: 5 November

**Fixed compression follow-up.** `results/polar_pair_fractional_2026-11-05/` contains the prospective design, source/input hashes, 96 small rows, nine large rows, saved large cores and completion marker. The existing coordinate diagnostic now supports four quarter-strength likelihood passes at rank 8, with one-pass ranks 8/16 as controls. Every local and remaining factor contributes total power one; the uniform source prior is included once. Local diagonal updates use exact QR normalization without truncation, with error transport through the normalization. All cases, coordinate bases, remaining-factor order and width-512/top-128 readout are unchanged. Construction, setup, search, physical rescoring and snapshot writing are charged.

| Schedule | Median unordered TV, 32 small cases | Maximum absolute log-evidence error | Median construction time |
|---|---:|---:|---:|
| One pass, rank 8 | .03401 | .4983 | .0123 s |
| One pass, rank 16 | .00345 | .0140 | .0336 s |
| Four passes, rank 8 | .07883 | .9526 | .0492 s |

The fractional arm changes one optimal conditional count decision: mean regret 6.959e-5, maximum .002227. Neither single-pass control has positive regret. These remain conditional-law diagnostics, not population PUPE.

**Large result.** All nine rows discover zero true components. Fractional queries cost 20.90/22.53/21.48 s on seeds 4511/4513/4515, versus 29.36/31.16/29.76 s for one-pass rank 16. The fractional arm processes 127.5/135.2/126.3 million SVD input entries, compared with 126.0/133.7/124.8 million, but uses four times as many decompositions. This is a comparison at similar measured matrix-entry work, not identical FLOPs. It leaves truth below every one of the 512 generated pairs under its approximate law. Physical truth-minus-best gaps are 106.25/84.99/76.90, worse than either control; evidence violates the single-true-term lower bound by 80.21/71.71/65.39 log units. Park both tested compression schedules. Further pass/rank/beam tuning is not justified by this gate.

**Verification.** `results/polar_pair_fractional_2026-11-05_verification/` independently verifies all 4,608 generated physical scores with zero discrepancy, loads and checks all nine saved laws, and replays all 32 fractional small laws. Independent unordered TV agrees within 1.12e-16. All 64 small and six large one-pass controls reproduce the preceding panel. All 173 focused tests pass, including four new fractional target, source normalization, transported-error and schedule checks. One shell redirection preceded completion of the declaration command; no experiment started in that attempt. After the declaration handle completed, the only primary experiment ran to completion.

**Alternative representation and first failure check.** `results/polar_affine_activation_2026-11-05/` holds a fixed one-off probe, declaration, results and independent rank check. Expand the physical log channel into one-user and cross-user characters, condition on the same affine source cells and combine repeated rows. Each exponential character is a positive constant-plus-parity-indicator mixture. An active set defines an affine group with source mass `2^(-rank)` if consistent. Conditional activation probabilities and uniform sampling inside that group define an exact auxiliary Gibbs kernel; the sum over activation sets still obstructs normalized group scoring.

The three contexts have 135/141/144 free joint bits and 1,458/1,470/1,474 nonconstant character terms. At each context, fix one source draw, the best archived joint-SCL512 pair and a truth-only observer point; draw 256 activation sets at each. All 2,304 systems have full rank, so their conditional groups are singletons and cannot move. Mean active-equation counts range from 350.8 to 486.3. This is a finite freezing diagnostic, not a global mixing theorem. An exhaustive eight-state example verifies the mixture, source-averaged evidence and detailed balance. Independent binary-array elimination confirms 27 selected large ranks; 96 random legal pair scores verify the conditioned log-character expansion within 1e-10. No new decoder implementation or identifier is added.

**Prior art and follow-up.** This is an application of established auxiliary-variable methods: [Edwards and Sokal](https://doi.org/10.1103/PhysRevD.38.2009) give the general cluster representation, and [Higdon](https://doi.org/10.1080/01621459.1998.10473712) discusses partial decoupling. BD derives the specialized parity equations. The corrected partial-activation gate and its point-discovery bound are completed above; freeing dimensions did not yield useful large discovery.

```bash
uv run python jobs/037_polar_tractable/diagnose_pair_coordinates.py --source results/polar_cell_joint_search_replication_2026-11-05 --small-source results/polar_pair_amplitude_2026-11-05_soft --out results/polar_pair_fractional_NEW --fractional --declare-only
uv run python jobs/037_polar_tractable/diagnose_pair_coordinates.py --source results/polar_cell_joint_search_replication_2026-11-05 --small-source results/polar_pair_amplitude_2026-11-05_soft --out results/polar_pair_fractional_NEW --fractional
```

## Paired parity coordinates and omitted-mass diagnosis: 5 November

**Completed numerical gate.** `results/polar_pair_amplitude_large_2026-11-05_v2/` completes all 18 declared rows using the explicit `gesvd` driver. Across all three supplied b87 pair contexts, neither native/bit-reversed train at rank 8/16 nor either SCL control finds a true component. Train queries cost 6.2–7.7 s at rank 8 and31.3–34.0 s at rank 16; projected joint SCL512 costs .48–.50 s and XOR32-by-128 .69–.70 s. The initial failed run below is preserved separately. This is a negative conditional-discovery gate, not a full receiver comparison.

**Exact coordinate reference.** `diagnose_pair_coordinates.py` implements the BC preconditioner. After affine source parameterization, greedily select informative output rows independent in both roles, extend each to an invertible basis, and use the selected parity pairs as tensor sites. Selection uses four-state channel information relative to uniform and never truth. Complete the bases with native unit rows. Absorb every factor touching at most one paired site exactly, including constants, with its source normalization. This retains between-user coupling within each four-state site at tensor rank one across sites. Apply the remaining factors in native order, then inverse-map proposed words and rank by original channel likelihood. No parity is hard-decided and no alphabet is enumerated. Its relation to the reliability-basis primitive is algebraic; it does not enumerate a Hamming ball.

**Matched panel.** `results/polar_pair_coordinates_2026-11-05/` contains the prospective design, snapshots, 192 small rows, 12 large rows and completion marker. Use all 32 stored BB soft observations at ranks 8/16 with native, local-factor-first order-only, and parity-coordinate arms. The repaired driver is common to all arms, so the earlier BB numerical results are not silently reused as this comparison. Use all three AT large contexts with the same ranks and the order-only/parity arms; each generates at most512 pairs with a physically ranked top 128 output. Basis setup and original scoring are charged. All observations, source cells, noise/uncertainty factors and code generators remain fixed.

**Small result.** At rank 8/16, parity-coordinate median unordered TV is .03401/.003453 versus .55079/.19230 natively and .38660/.09340 for the order-only control. Maximum absolute log-evidence error is .49830/.01404 versus 3.30960/1.55936 natively. Both parity-coordinate ranks have zero conditional count-action regret on all 32 cases. These are conditional posterior diagnostics, not population PUPE. The method absorbs 7–9 of 32 factors; median construction costs .01254/.03423 s, compared with .01632/.04693 s natively. Report 9 BC contains the concise comparison table; `results/polar_pair_coordinates_2026-11-05_verification/summary.json` owns the remaining metrics.

**Large result.** The basis chooses 59/61/68 paired rows and absorbs 71/69/80 factors. Neither rank in either arm discovers any true component. Parity queries cost 5.62–6.04 s at rank 8 and29.43–31.08 s at rank 16. Their best physical pair improves over raw trains but trails the SCL controls. Thus the small-law benefit is real within this panel but has not transferred to useful large discovery.

**Failure localization, observer-only.** Replaying the three rank 16 parity trains reproduces their generated pools exactly. Truth leaves the width 512 prefix beam at depths 14/15/15, with frontier ranks 673/1441/1406. More decisively, every generated pair has greater approximate probability than truth: the weakest exceeds it by 49.81/61.62/43.33 log units. Under the original physical factors, truth exceeds the best returned pair by 76.32/78.01/74.87. Exact top512 search of this unchanged approximate law would still exclude truth. Its log evidence also violates the valid single-true-term lower bound by 42.65/34.95/35.40. This diagnoses missing mass without enumerating the full posterior; truth is not supplied to receiver construction or decisions.

**Verification and upkeep.** `results/polar_pair_coordinates_2026-11-05_verification/` verifies both completed panels' source/input hashes and all 26112 generated physical pair scores (zero discrepancy). It replays all 32 small rank 16 parity laws and independently aggregates unordered TV, agreeing within 5.6e-17. Three large replays verify the approximate probability and prefix-loss diagnosis. All 169 focused tests pass, including six new coordinate tests for source bijections, exact local reference/evidence, full-rank endpoints, fixed-role constants, the rank-one parity example and legal bounded candidates. The existing BC section and Report 10 subsection were updated rather than creating another report entry; detailed tables remain here/in JSON.

```bash
uv run python jobs/037_polar_tractable/diagnose_pair_coordinates.py --source results/polar_cell_joint_search_replication_2026-11-05 --small-source results/polar_pair_amplitude_2026-11-05_soft --out results/polar_pair_coordinates_NEW --declare-only
uv run python jobs/037_polar_tractable/diagnose_pair_coordinates.py --source results/polar_cell_joint_search_replication_2026-11-05 --small-source results/polar_pair_amplitude_2026-11-05_soft --out results/polar_pair_coordinates_NEW
uv run python -m unittest tests.polar_pair_coordinates_test
```

**Decision.** Keep the exact parity-coordinate reference and park the single-pass guide and direct evidence use. The fractional-pass follow-up is completed above; it also fails the large discovery gate.

## Joint train large gate and crossing-parity spectrum: 5 November

The following records the initial partial run and algebraic diagnosis. The completed repaired run and coordinate experiment are recorded immediately above.

**Declared gate, incomplete.** `diagnose_pair_amplitude_large.py` uses all three archived AT contexts from `results/polar_cell_joint_search_replication_2026-11-05/`. These supply the true pair's containing affine cells and retain Gaussian outside-user uncertainty; they are not complete-receiver inputs. Each role is parameterized by its independent free coordinates, with deterministic padding for unequal dimensions. No legal alphabet is listed. The declaration fixes ranks8/16, native/bit-reversed observation schedules, joint-prefix width512, projected joint SCL512 and XOR32-by-128 controls. All generated pairs are rescored with the original four-state factors; top128 is the common output criterion. Truth enters evaluation only. The primary source uses NumPy SVD; the later driver fix is not part of these results.

Only the following first-context rows completed (seed4511/frame1). All five find neither true component; the paired truth has a higher original score than every returned candidate.

| Arm | Unique generated pairs | Total receiver seconds | True score minus best returned score |
|---|---:|---:|---:|
| Projected joint SCL512 | 512 | .481 | 62.176 |
| XOR32-by-128 | 4096 | .699 | 66.442 |
| Train rank8, native | 512 | 6.314 | 179.417 |
| Train rank8, bit reverse | 512 | 6.112 | 167.808 |
| Train rank16, native | 512 | 28.312 | 156.001 |

**Numerical failure and repair.** The rank16 bit-reversed arm stops on `numpy.linalg.LinAlgError: SVD did not converge`. A separate diagnostic reproduces this and saves a finite64×64 matrix, norm .61756. No further retry of that run is made. Explicit SciPy `gesvd` reconstructs the saved matrix with Frobenius error2.6103e-15 and orthogonality errors below9.4e-15. The implementation now uses that driver directly, with no hidden fallback. [NumPy](https://numpy.org/doc/stable/reference/generated/numpy.linalg.svd.html) documents its divide-and-conquer driver; [SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.svd.html) documents the explicit driver choice. This verifies a specific numerical repair, not a completed large-panel rerun. Earlier BB snapshots/results retain their original driver and are not overwritten.

**Exact representation diagnostic.** Across a single-user payload cut, choose generator rows whose restrictions are independently ranked on both sides. For amplitude `exp(sum_i t_i chi_left_i chi_right_i)`, Walsh orthogonality gives squared singular values equal to a product Bernoulli law with `p_i=tanh(t_i)^2/(1+tanh(t_i)^2)`. The actual b87/CRC16 generator has43 such rows at its43/44 cut, verified independently. At equal field .1/.2/.5, best rank16 captures .75115/.30631/.001021 of squared norm;99% requires928/819310/about8.87e10 components. These are selected-observation controls, not typical full-posterior claims. Six oracle-companion contexts supply29–40 independent crossing rows with actual-field rank16 fractions .310–.604; omitted observations can change the spectrum.

In the sharp limit, the same law is uniform on a compact affine cell. Any normalized signed amplitude of matrix rankR approximating its2^m matched parity groups has classical affinity at most `sqrt(R/2^m)`, hence TV at least `1−sqrt(R/2^m)`. This is a basis/cut obstruction, not universal decoder hardness: an invertible parity-coordinate basis can make the selected-factor law a product. Report9 BC gives the short proof and motivates absorbing informative independent output parities as exact local factors before compressing the remaining evidence. That preconditioner is not yet implemented.

**Artifacts and checks.** `results/polar_pair_amplitude_large_2026-11-05/` preserves declaration, source snapshots, five completed rows, run log and `failure.json`; it has no completion marker. `results/polar_pair_amplitude_large_2026-11-05_verification/` holds the failing matrix, driver checks, spectrum audit and independent verification. The audit verifies all source/input hashes and6144 generated physical pair scores. Seventy-digit arithmetic confirms the displayed99% rank thresholds; at field1 the initial double result differs by one at approximately6.24e12, corrected explicitly in `audit.json`. All163 focused checks pass:139 cell,9 prefix and15 amplitude/affine/spectrum tests. The next large run must use a fresh directory/declaration and the new source hash.

```bash
uv run python jobs/037_polar_tractable/diagnose_pair_amplitude_large.py --source results/polar_cell_joint_search_replication_2026-11-05 --out results/polar_pair_amplitude_large_NEW --declare-only
uv run python jobs/037_polar_tractable/diagnose_pair_amplitude_large.py --source results/polar_cell_joint_search_replication_2026-11-05 --out results/polar_pair_amplitude_large_NEW
```

**Decision.** Finish the bounded numerical gate before integrating the proposer. Keep direct group-evidence use parked. The parity-coordinate preconditioner is the next specific construction to test; no broader rank/order sweep, full receiver or PUPE claim follows from these partial results.

## Procedural square-root joint compression: 5 November

**Question and construction.** Report9 BB follows BA's exact width audit. The roughly10^28 two-user count is not2^28 and is not a new approximation of the2^87 payload alphabet. `diagnose_pair_amplitude.py` instead factors the square root of the complete two-user payload likelihood along paired input bits. Each received-coordinate factor has an exact four-character Walsh expansion. Block-diagonal multiplication and QR/SVD rounding construct a rank-capped train without any payload dictionary. Its square is a positive approximate joint law, including code/CRC and between-user effects. Selected count tails use three masked contractions; right-canonical joint-prefix masses generate width32 pair lists. This is an established tensor-train/Born representation specialized to the encoder, not generic novelty or a full URA decoder.

**Declared physical-noise panel.** `results/polar_pair_amplitude_2026-11-05/` contains immutable design, source snapshots,32 records and completion marker. Use archived balanced B14 encoders at seeds3202/3203, patterns0/17, physical noise variances labelled4/10dB by the archived B14 convention, four new IID two-user frames per combination, RNG55119, b6/Nc32/CRC8. Patterns and exactly two users are supplied. This favorable conditional experiment does not simulate26 users or establish population PUPE. Ranks1/2/4/8/16/32 and observation prefixes8/16/24/32 were declared before running. The4096-entry pair table is used only for exact evidence/law/readout evaluation, exact remaining-factor continuation, and exhaustive marginal-product/top32/top128 controls. It does not feed train construction, selected-word queries or its prefix beam.

**Soft stress panel.** `results/polar_pair_amplitude_2026-11-05_soft/` reuses the same settings, transmitted pairs and standardized Gaussian draws, adding variance24/256=.09375. This is a synthetic Gaussian uncertainty model, not24 additional coded users. The optional variance-offset argument was added after the first panel; both runs retain their own source hashes. Both completed32 cases. No primary result was overwritten.

| Soft-panel rank | Retained entries | Median unordered TV | Mean/max conditional count regret | Truth in width32 pair list | Max absolute log-evidence error |
|---|---:|---:|---:|---:|---:|
| 8 | 800 | .56777 | .12130/.52793 | 29/32 | 3.30890 |
| 16 | 2592 | .19248 | .01983/.19461 | 30/32 | 1.55936 |
| 32 | 4640 | .03927 | .00397/.12470 | 31/32 | .98186 |

Exact width32 prefix search retains truth in31/32 soft cases and32/32 physical-noise cases. These are case counts, not a claim that both searches retain exactly the same cases. At physical noise, rank8 retains all32, has maximum unordered TV1.72448e-5 and zero conditional count regret, but maximum log-evidence error5.52619; rank32 still has log-evidence error1.54338. Rank8's maximum prefix-eight unordered TV is .898405. A correct normalized terminal law does not imply reliable evidence or early group ranking. The full-table marginal-product control has soft median unordered TV .48152 but zero count-action regret on these cases. Exhaustive top32 unordered support has median TV .00711 but uses full-table discovery. Count regret means excess expected multiplicity-aware loss under the exact conditional posterior, normalized by two, not measured full-system PUPE.

**Costs and limits.** Rank8/16/32 soft median construction times are .01558/.04059/.05417s plus .00078/.00081/.00085s joint-prefix search. Stored parameters are800/2592/4640; temporary expanded cores reach12416/41088/73856 entries before QR/SVD workspace. The largest retained representation already exceeds the tiny exhaustive table. General fixed-two-user costs are O(Nc b R^3) construction, O(b R^2) cores, and O(b R^3+b W R^2) canonicalization/search. This does not bound the rank required for accuracy. Direct K-user physical sites have2^K symbols. A b87 one-factor unit test checks procedural operations, not decoding performance. Reference table costs and per-prefix audit times are separate in every row.

**Consistency and error.** All queries contracted from one squared train share one positive law, so disjoint payload-prefix refinements add; separately reconstructed cells need not. Compression can break label-swap symmetry, so both labelled and unordered errors are recorded. With normalized approximate amplitude and accumulated scaled error epsilon, one normalized channel update/rounding obeys epsilon_new <= (epsilon+delta)/s. This yields a TV bound and evidence interval when informative. It is vacuous in every final soft case at ranks8/16/32; floating-point QR/SVD error is not enclosed. No numerical certificate is claimed.

**Verification.** `results/polar_pair_amplitude_2026-11-05_verification/audit.py` verifies every source/input hash, independently reconstructs all64 exact likelihoods, computes exact prefix-beam controls, and checks full-rank64 train evidence and laws on one case from each panel. `audit.json` owns summaries. All155 focused tests pass:139 cell tests,9 joint-prefix tests,7 new amplitude tests. The latter check arbitrary/zero characters, actual CRC-code evidence, transported errors, exact prefix masses, selected count tails, source refinement, multiplicity readout and procedural b87 queries. The original panel snapshots precede only the optional variance-offset interface addition.

```bash
uv run python jobs/037_polar_tractable/diagnose_pair_amplitude.py --out results/polar_pair_amplitude_NEW
uv run python jobs/037_polar_tractable/diagnose_pair_amplitude.py --out results/polar_pair_amplitude_soft_NEW --variance-offset 0.09375
uv run python -m unittest tests.polar_pair_amplitude_test
```

**Decision.** Keep the positive joint proposal primitive; park its direct group-evidence use. Next compare supplied-pair b87 discovery with existing joint/XOR SCL on fixed contexts and charged work, without truth-driven rank/order selection. A small positive terminal result is insufficient for large-payload inference, unknown patterns or multiuser continuation. Reports9/10 record the distinction; no DEC ID or full receiver is introduced. The broad goal remains active.

## Exact count trellises and boundary width: 5 November

**Question and exact conditional operation.** Following AZ's failed marginal-product gate, `diagnose_cell_trellis.py` implements a common-pattern, common-affine-cell multiset recursion. At a coordinate cut, the intersection of processed/unprocessed output-character spans gives the minimal single-user boundary; its rank is `rank(G_past)+rank(G_future)−rank(G)`. The forward state is a histogram of complete boundary values. Exact multinomial transition counts retain user associations through shared parity values, physical sum likelihoods and the IID source. An optional per-user complete-word prefix-match flag returns a selected word's multiplicity distribution. No pattern allocation, query-word discovery or outside-user inference is supplied by this primitive; it is not a complete decoder.

**Positive control.** For the three-input/four-output polar code without CRC, the maximum boundary rank is1. Evidence at2/10/100 users uses3/11/101 interior histograms and31/711/364101 allocation entries. Primary times are0.000098/0.000766/0.407515s. An independent110-decimal-digit calculation expands the even-parity generating polynomial into a sum of `m+1` separable products and contracts their integer coefficients with Gaussian likelihoods. All three log evidences agree at displayed double precision. The final implementation explicitly records265 underflowed scalar emission values on the100-user example; this does not change its replayed evidence, and no numerical enclosure of tiny probabilities is claimed. The100-user result is evidence on a four-symbol code, not a B100 decoder or full count-readout benchmark.

**Declared sequential profiles.** Inspect6 fixture/parent codes, with all cyclic polar-axis orders and reversed cyclic orders plus8 fixed-seed random coordinate permutations. This is18 orders for each length32 code and26 for each length512 code, totaling140. Parents without CRC use the same information positions and free all those bits; their rate differs. They are structural controls, not matched receiver alternatives. The two binary trees below are a separate fixed native/bit-reversed follow-up, not optimized over all trees.

| Payload / length / CRC | Native sequential maximum | Best tested sequential maximum | Bit-reversed tree edge maximum | Bit-reversed tree constraint maximum |
|---|---:|---:|---:|---:|
| 6 / 32 / 8 | 6 | 6 | 6 | 6 |
| 14 / 32 / 0 | 11 | 7 | 4 | 7 |
| 87 / 512 / 16 | 87 | 47 | 36 | 59 |
| 103 / 512 / 0 | 92 | 32 | 21 | 29 |
| 88 / 512 / 16 | 88 | 48 | 37 | 60 |
| 104 / 512 / 0 | 91 | 33 | 22 | 30 |

For `r` boundary bits and `m` interchangeable same-pattern users, the histogram quotient has `binom(m+2^r−1,m)` states. At the b87 best tested sequential boundary, m2 gives about9.90e27 states; the36-bit tree edge still gives2.36e21. A direct transition can enumerate a product of `(n_s+1)` allocation choices, reaching `2^m` when m occupied source states each contain one user. A single sparse histogram is cheap to store; the number of competing histograms is not thereby small. These counts apply to this exact representation, not a proof that all histograms have distinct aggregate-signal continuation laws or that all decoders need these tables.

For a degree-three tree vertex separating coordinate sets A/B/C, the local constraint dimension is `rank(G_AB)+rank(G_AC)+rank(G_BC)−2*rank(G)`. The b87 bit-reversed tree thus has `2^59` legal local triples before further factorization/compression. Both edge-state and local-constraint sizes matter. The twelve inspected native/bit-reversed trees are not an optimal-code-treewidth calculation.

**Placement check.** Instantiate only the declared B100 placement/code bank with seed6101, P8192, n30000, Nc512 and CRC16; energy balancing and a noisy frame are unnecessary for this rank check. All8192 sorted supports have215–307 active symbols before physical resource15000, and every such one-pattern boundary has rank87. Positions SHA256: `dc9c9abc6758284e6abfcbb57ad37d5053dc9be2a6c857bca31eec6f8b731bac`. A code-coordinate bit reversal cannot simply be assumed to give one aligned physical schedule for all unknown patterns.

**Conditioning tradeoff.** For a codimension-c linear subcode, each punctured rank drops by an amount in[0,c], so at a fixed cut `r'=r+c−alpha_past−alpha_future` and `r−c <= r' <= r+c`. Extra constraints can therefore increase boundary width. A full-rate four-bit code has rank0 at every cut; one parity check makes the interior rank1. CRC16 increases the inspected bit-reversed large maximum32→47 or33→48, while the small CRC8 control changes7→6. At least37 independent constraints are necessary to reduce the inspected47-bit sequential maximum below11; ten bits already allow524800 two-user histograms, eleven allow2098176. This necessary condition neither finds good grouping constraints nor establishes a universal complexity lower bound.

**Verification.** All148 focused tests pass, including12 new boundary/count tests. Actual six-bit/CRC8 two-user evidence and complete-word multiplicity agree with ordered enumeration; tests also verify exact affine splitting, uniform source paths, future-extension classes, marker normalization, boundary-bit-count failure, tree joint-image ranks and caps. Independent binary-array elimination checks the maximum cut of all140 sequential profiles and both maxima of all12 trees. Histogram log counts match exact integer binomials within4.548e-13. Source/input hashes and the low-width controls replay. The mathematical recursion is exact; double-precision arithmetic is not a formal error certificate.

The initial unit test indexed a NumPy vector with a tuple and was corrected to use a list before the experiment. The initial primary driver computed its profiles and controls but failed JSON serialization because coordinate permutations contained NumPy integers. Its design/source snapshot remains in `results/polar_cell_trellis_2026-11-05/`; no completion marker or results file was written. Explicit Python integer coordinates fixed the output path. The immutable successful run is `results/polar_cell_trellis_2026-11-05_v2/{design.json,profiles.json,complete.json,sources/}`. Later tree/underflow metadata additions are preserved separately in `results/polar_cell_trellis_2026-11-05_verification/final_sources/`, with `audit.py`, `audit.json`, `final_control_replay.json`, `tests-final-full.log` and `verification.json`.

```bash
uv run python jobs/037_polar_tractable/diagnose_cell_trellis.py --out results/polar_cell_trellis_replay
uv run python -m unittest tests.polar_cell_trellis_test
```

**Prior art and decision.** Minimal trellis states, minimal tree realizations and exchangeability reductions are established; Report9 BA cites Forney's state-space theorem, Kashyap's tree realization work and Niepert/Van den Broeck's exchangeability framework. No generic novelty is claimed. Retain the exact low-width conditional operation and park full target-generator tables. Next test observation-weighted joint-boundary compression on the enumerable six-bit/two-user code, measuring affine-cell likelihood contrasts and complete-word tails rather than only a tensor reconstruction norm. Charge the full table as reference-only and require an explicit large-B construction before interpreting a small result as a scalable method. Unknown pattern allocation and full multiuser continuation remain open; no new DEC ID or PUPE result is claimed.

## Projected scalar gate and pattern information tradeoff: 5 November

**Declared practical gate.** AY's next experiment is complete in `diagnose_cell_projected_marginals.py`. All eight AW child sets, source priors and parent sets are unchanged. Current parent weights determine expected cell occupancy and coordinate variance. Minimal four-character circuits of the reduced affine-cell output keys supply candidate physical blocks; their occupancy-weighted absolute amplitude product divided by the square root of the variance product is the selection guide. Greedy descending selection with lexicographic ties picks eight disjoint blocks. This is a parity-strength heuristic, not an exact mixture cumulant or child-discrimination criterion. A 100,000-circuit cap fails explicitly. Truth labels never guide selection or scoring.

Four arms share the selected32 coordinate union: identity; Hadamard on the parity blocks; fixed-seed Haar on the same blocks; and Hadamard after fixed-seed shuffling/repartitioning. Control seed20261105 is fixed before outcomes. The controls' coordinate union is code-selected; they are not globally code-unaware placement choices. Local sign images have at most16 assignments per pattern. Exact local means, variances, radii and scalar characteristic functions feed the Fourier evaluator. A common conservative selected-coordinate norm bound gives identical periods/orders across arms, including the shuffled blocks. `ScalarMarginals` gained projection hooks and an optional minimum distance; defaults replay all archived scalar scores exactly.

**Primary outcomes.** Case order is `(3202,4dB,0)`, `(3202,4dB,2)`, `(3202,10dB,2)`, `(3203,4dB,0)`, repeated for early `mass_entropy` and `density` cuts. Every primary rank interval is a singleton. Lower ranks are better; width32 retains ranks1–32.

| Cut | Children | Identity | Parity Hadamard | Same-block Haar | Shuffled Hadamard | Gaussian parity | Parity evaluator s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Early1 | 334 | 121 | 147 | 138 | 146 | 154 | .527 |
| Early2 | 441 | 68 | 89 | 82 | 81 | 97 | .567 |
| Early3 | 300 | 186 | 205 | 194 | 196 | 207 | .842 |
| Early4 | 299 | 83 | 84 | 87 | 86 | 91 | .452 |
| Density1 | 52 | 34 | 33 | 32 | 29 | 35 | .155 |
| Density2 | 42 | 36 | 36 | 36 | 36 | 36 | .148 |
| Density3 | 47 | 37 | 39 | 38 | 38 | 39 | .262 |
| Density4 | 779 | 58 | 59 | 58 | 58 | 58 | 1.099 |

The parity arm rescues0/8. Both rotation controls rescue only Density1, already rank24 under full covariance and rank31 under the new shuffled Gaussian control. There is no gain attributable to parity alignment, no completed receiver and no PUPE improvement.

**Post-hoc subset diagnostic, explicitly oracle.** For each of the three rotation families, exhaust all256 subsets of the selected eight blocks, leaving unselected blocks in identity coordinates. The best parity-subset ranks are118/61/184/79 and32/36/36/57. Haar gives118/62/184/81 and32/36/37/56; shuffled gives120/65/184/77 and27/36/36/54. On the other seven cuts every subset's numerical rank lower bound exceeds32. Thus choosing a better subset of these particular blocks cannot add a rescue. Selection of a best mask uses truth and is never a receiver operation. The initial subset audit used an epsilon in interval comparisons; the final audit uses strict/weak comparisons and explicit self exclusion matching `rank_interval`, with unchanged outcomes.

**Work.** Block selection costs .677–.720s/cut and examines123759–131036 cell/pattern/circuit entries, aggregating123702–128781 distinct physical blocks. Parity evaluation costs .148–1.099s/cut including local-law geometry and all2550 states/parents across eight cuts. Reconstruction adds .005–.056s and common-radius setup .004–.011s. The common grid uses165–371 frequencies. Complex powers cost16.15–171.70million entries/cut, with equal product work, plus native scalar characteristic construction, projected atom-frequency work and integration. Cache sizes are4.08–28.87 decimal MB for scalar arrays plus .131–.257MB for local laws; transient arrays, state objects and outputs are additional. Primary JSON is159577143 bytes. Gaussian controls have separate timings; their variance transformations are included in the recorded projection-work counts. Original AW source extraction remains a separate cost. There is no B100 execution or useful scaling claim in this panel.

**Independent audit.** All source snapshots, input hashes, selected blocks, guides and common grids are verified. Refining all2611200 scalar values with margin11/tail1e-15 preserves every point rank and interval; max density change7.816e-14. Identity densities agree with archived AW within1.375e-13 despite the different common grid; default unprojected scores replay exactly. Sixty-four continuous Fourier integrals use explicit small-payload polar encoding rather than the local character-image implementation. Max integral difference1.322e-13; quadrature order320/512 difference1.086e-13; explicit characteristic discrepancy4.997e-15. Across128 fixed waveform residual checks, squared norms differ by at most7.106e-15. All136 focused tests pass, including9 new tests. Numerical allowances are not formal outward-rounded certificates. The first audit script referenced nonexistent `PolarModel.V/M` convenience attributes and stopped before output records; `audit_initial.py/log` preserve that failure. Corrected explicit payload/message counts leave the primary experiment unchanged.

**Exact caution.** A uniform three-input/four-output polar code, amplitudes1/2 and placements `(0,1,2,3)` versus `(1,2,3,4)` distinguish their patterns in native coordinate0/4 marginals. Rotating `(0,1,2,4)` by the same Hadamard matrix makes every mixed scalar a sum of three independent signs of amplitude1/4 under either pattern; the untouched scalar is also identical. Thus the rotated scalar products coincide for every observation, although the full likelihood retains the pattern distinction. A separate fixed-pattern payload split confirms that normalized projected products need not satisfy source-refinement consistency. These are exact small counterexamples, not an attributed cause of every practical failure.

Artifacts: `results/polar_cell_projected_marginals_2026-11-05/{design.json,cuts.jsonl,complete.json,sources/}` and `results/polar_cell_projected_marginals_2026-11-05_verification/{audit.py,audit.json,subset_audit.py,subset_audit.json,tests.log,verification.json}`. Use a fresh output directory for reproduction:

```bash
uv run python jobs/037_polar_tractable/diagnose_cell_projected_marginals.py --out results/polar_cell_projected_marginals_replay
uv run python -m unittest tests.polar_cell_projected_marginals_test tests.polar_cell_tree_marginals_test tests.polar_cell_pair_marginals_test tests.polar_cell_marginals_test
```

**Decision.** Retain the exact local law and parity-exposure insight; park the tested score and stop broader local-marginal block/rotation/coverage tuning. The accumulated failures lower confidence in this family, not prove impossibility of a scalable joint decoder. Before implementing another candidate, identify a specific joint constraint that a compact contraction/frontier retains and these products lose, then audit source refinement and separator/state growth against existing Report9 derivations. Require an affordable operation before a further sweep, a matched frozen-cut gain before fresh replication, and full receiver evidence before a B100 claim. Report9 AZ and Report10 record the result; the broad research goal remains active.

## Tree coverage and orthogonal projections: 5 November

**Progress and declared gate.** The previous goal turn completed AX's eight-pair experiment and audits. This turn executes its proposed all-coordinate tree on the same eight saved AW child sets and priors. `diagnose_cell_tree_marginals.py` uses Kruskal's maximum spanning tree with the same parent covariance/fourth-cumulant guide, descending weight and lexicographic ties. Every tree has255 edges on256 coordinates; all children and parents share it. No transmitted word or true child informs selection or scores. Observation and geometry hashes are checked, and scalar controls replay exactly.

The shared `PairMarginals` evaluator now accepts an explicit acyclic forest, with scalar exponent1−degree instead of disjoint-block scalar omission. It still defaults to disjoint pairs. Negative scalar exponents reverse interval endpoints; Jensen log lower bounds prevent division by an asserted zero when relative precision is unresolved. All eight archived AX pair controls replay after this extension, including selected pairs and rank intervals, with maximum point-score difference2.274e-13.

**Normalization scope.** Compatible positive marginals define a normalized density for a fixed tree; integrating leaves also preserves every selected edge marginal. This does not restore source-cell splitting consistency. Further, the receiver's tree depends on the observation through parent weights: the adaptive map from observation to selected-tree density is not claimed globally normalized. A finite test shows that choosing the larger of two normalized tree densities pointwise has total mass above one. The tree criterion maximizes its heuristic edge weights, not true mutual information or decoder performance.

| Schedule | Seed / EbN0 / frame | Children | Scalar rank | Full covariance | Tree point rank / interval | Gaussian tree | Evaluator seconds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Early balanced | 3202 /4 /0 | 334 | 121 | 110 | 122 /[122,122] | 123 | 26.394 |
| Early balanced | 3202 /4 /2 | 441 | 68 | 66 | 61 /[61,61] | 78 | 28.811 |
| Early balanced | 3202 /10 /2 | 300 | 186 | 188 | 182 /[182,182] | 186 | 78.326 |
| Early balanced | 3203 /4 /0 | 299 | 83 | 101 | 94 /[94,94] | 95 | 25.446 |
| Density isolate | 3202 /4 /0 | 52 | 34 | 24 | 35 /[35,35] | 32 | 4.876 |
| Density isolate | 3202 /4 /2 | 42 | 36 | 36 | 37 /[37,37] | 36 | 4.392 |
| Density isolate | 3202 /10 /2 | 47 | 37 | 40 | 37 /[37,37] | 38 | 13.402 |
| Density isolate | 3203 /4 /0 | 779 | 58 | 62 | 61 /[61,549] | 60 | 49.929 |

None of eight true groups enters width32. The last exact rank remains unresolved within the stated interval, but its lower endpoint already excludes retention. Gaussian controls use moment-matched scalar and pair marginals on the identical trees; they retain the first density case at rank32. Expanding non-Gaussian pair coverage loses AX's single already-existing-control rescue. These are frozen-cut diagnostics, not full-receiver PUPE results or evidence that every pair selection fails.

**Costs and uncertainty.** There are2,294 child plus256 parent states and650,250 edge likelihoods. Tree selection costs0.037–0.050s per cut; evaluator timings include scalar and pair setup plus all parent/child scores. Reconstruction and audit are separate. Half-plane frequency areas remain10,296–37,401; edge power work grows to0.895–14.916 billion complex entries per cut, plus equal product work and scalar costs. The one-edge-at-a-time declared cache stays3.39–21.59 decimal MB, excluding output records, transient arrays, states and process overhead. The primary JSON is about99MiB. Dense guide moments and quadratic coordinate-pair selection are also charged; none of this demonstrates efficient B100 decoding. Tree maximum degrees range6–10. In the last cut,1,778 child-edge likelihoods have unresolved relative precision and491 children have at least one unresolved scalar divisor. The bounds retain this uncertainty instead of silently flooring it.

True-parent log refinement gaps in table order are0.015766,0.340542,0.171512,0.405861,0,0.489416,−0.043951,−0.026130. Even a normalized fixed-tree density does not make grouped refinement source-consistent.

**Independent audit.** All650,250 edge values are recomputed with period `d+11*sigma` and scalar frequency tail1e-15. No point rank or rank interval changes; maximum density discrepancy3.358e-13. Explicitly encoded small-payload atom laws validate characteristic functions to1.222e-15. Thirty-two independent two-dimensional320/512-node Gauss–Legendre integrals agree with primary values within6.995e-14, and with one another within1.604e-13. The original analytic truncation/alias bounds plus declared floating allowance are not formal outward-rounded certificates. The first audit attempt completed one case but failed writing a NumPy integer to JSON; its script/log are preserved and explicit integer conversion fixed the output. The primary run and numerical method were unchanged.

**Exact orthogonal-projection finding.** Reuse AX's even/odd four-output-parity cells of the full four-bit polar transform, amplitudes1/2, full support, `y=(.5,.5,.5,.5)` and noise variance.01. Apply a fixed4×4 Hadamard matrix divided by2. It is orthogonal, so it changes neither white-noise covariance nor any complete-waveform likelihood. The even cell becomes the eight signed coordinate vectors. Its scalar marginals have mass3/4 at0 and1/8 at either±1. Each odd-cell rotated scalar is±1/2 with equal probability. Although all original pair laws coincide, the rotated scalar laws distinguish the cells.

Even-minus-odd log-likelihood contrasts are0 for original scalar products,47.75065942152477 for rotated scalar products, and48.6137056388801 for the full physical law. The rotated value equals50+log(27/256) at displayed precision. It remains approximate joint evidence and is not a practical-frame result. The independently enumerated normalized physical logs are3.4551446974776563 and−45.15856094140244; rotated-product logs are2.5920984801223144 and−45.158560941402456.

`projected_characteristic` computes a scalar projection on one to four physical coordinates. For each pattern, reduce the relevant affine output characters to their GF(2) rank and enumerate only those independent character bits. Rank is at most4, so at most16 local sign assignments are required per pattern regardless of payload length. Average their one-dimensional complex phases, then average over cell patterns. This includes existing polar/CRC and affine-cell constraints; it does not enumerate whole payloads. The implementation records support scans, local assignments and atom-frequency entries. Every small affine-cell law agrees with explicit encoding; the parity example has maximum characteristic discrepancy1.111e-16. A b87/Nc512/CRC16 one-pattern probe uses8 assignments and24 atom-frequency terms for three frequencies, plus512 support scans. This is bounded local execution, not B100 multiuser decoding or cheap block selection.

Artifacts:

- `results/polar_cell_tree_marginals_2026-11-05/`: prospective design, executed tree/shared-evaluator source snapshots, all eight complete records and completion marker. Its source/test snapshot precedes the added projection primitive and later conceptual checks.
- `results/polar_cell_tree_marginals_2026-11-05_verification/`: all-edge refinement and independent integrals, Gaussian-tree and all-AX replay controls, initial audit serialization error, exact projection audit, latest tests/sources, builds/renders and verification. The projection audit's first invocation needed the repository root added to its import path; the corrected audit passes.

```bash
uv run python jobs/037_polar_tractable/diagnose_cell_tree_marginals.py --out results/polar_cell_tree_marginals_2026-11-05
uv run python -m unittest tests.polar_cell_tree_marginals_test
```

All127 focused tests pass. The final tree/projection module's11 checks were also rerun after adding direct projected-character comparisons to the parity example. No full-receiver or new DEC claim is made. Report9 AY owns the normalization, projection identity and limitations; Report10 records the unregistered primitives.

**Prior-art boundary.** The primary [Friedman–Stuetzle–Schroeder projection-pursuit density-estimation report](https://www.slac.stanford.edu/pubs/slacpubs/3000/slac-pub-3215.pdf), revised March1984, already approximates multivariate densities using selected scalar projections. Here the encoder supplies analytically computable local projection laws. No generic rotation/projection novelty is claimed; a useful code-aware construction and matched decoder gain remain to be established. Report9 records this related precedent without importing its empirical density-estimation performance.

**Decision and next gate.** Park further widening of the tested tree. Predeclare a bounded receiver-only selection of disjoint four-coordinate blocks aligned with short output-parity relations; apply one common block-orthogonal transform and leave other coordinates unchanged. Build an exact projected-scalar evaluator with correct transformed noise, radius, source volume and numerical bounds. Compare identity and code-unaware rotations at matched block count/work on the same eight child sets and priors, charging block discovery and all repeated queries. The full scorer, selection rule and practical retention gain remain unimplemented. The exact toy changes the next question from buying a larger Fourier dimension to exposing relevant structure before a scalar approximation; discovery and useful joint B100 decoding remain open.

## Joint-coordinate marginals and coverage: 5 November

**Declared gate.** `diagnose_cell_pair_marginals.py` restores exactly AW's eight saved child sets and parents from `results/polar_cell_marginals_2026-11-05/cuts.jsonl`. All original source priors and observation/geometry hashes are preserved; scalar controls replay with zero score discrepancy. The prospective design fixes eight disjoint coordinate pairs and the selection rule before any new ranks are observed. Truth only identifies the compatible child afterward.

For each common retained parent, add cell covariances and centered mixed fourth cumulants with occupancy; noise adds only diagonal variance. Average `(abs(kappa_iijj)+2*cov_ij^2)/(var_i*var_j)` with the parent's existing diagonal-Gaussian score weights. Greedily select disjoint pairs in descending guide order, with lexicographic ties. This is a heuristic selection criterion, not an optimality claim. All children receive the same pairs. Exact affine sign means and product means determine each cell pair characteristic, including ODMA pattern co-activity; occupancy powers include repeated IID draws. Only patterns covering both coordinates contribute beyond the two scalar characteristics.

**Numerical contract.** Reuse AW's common period and scalar tail settings. With Gaussian peakC, scalar alias bounda and scalar frequency tailepsilon, the joint alias bound is `2*C*a+a*a`; the square-frequency tail is at most `2*epsilon*(1/T+C)`. Conjugate symmetry uses `(M+1)*(2*M+1)` grid entries. The implementation adds1e-10/sigma² floating allowance, uses interval midpoints for point scores and Jensen log lower bounds when relative precision is unresolved. Score/rank bounds are conditional on that allowance, not formal outward-rounded certificates. Disjoint pair likelihoods replace their two scalar factors; all other scalar factors and the prior remain unchanged.

| Schedule | Seed / EbN0 / frame | Children | Scalar rank | Full covariance | Pair rank / interval | Gaussian pair | Best subset, oracle | Evaluator seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Early balanced | 3202 /4 /0 | 334 | 121 | 110 | 123 /[123,123] | 124 | 120 | 1.047 |
| Early balanced | 3202 /4 /2 | 441 | 68 | 66 | 72 /[72,72] | 68 | 67 | 1.138 |
| Early balanced | 3202 /10 /2 | 300 | 186 | 188 | 186 /[186,186] | 186 | 186 | 2.753 |
| Early balanced | 3203 /4 /0 | 299 | 83 | 101 | 83 /[83,83] | 84 | 82 | .971 |
| Density isolate | 3202 /4 /0 | 52 | 34 | 24 | 31 /[31,31] | 30 | 29 | .197 |
| Density isolate | 3202 /4 /2 | 42 | 36 | 36 | 36 /[36,36] | 36 | 36 | .175 |
| Density isolate | 3202 /10 /2 | 47 | 37 | 40 | 40 /[40,40] | 39 | 37 | .478 |
| Density isolate | 3203 /4 /0 | 779 | 58 | 62 | 59 /[59,59] | 59 | 58 | 1.945 |

Only one correct group enters width32, already rescued by full covariance and by the same eight pair blocks with moment-matched Gaussian densities. The latter control keeps exact scalar densities outside those blocks. The best-subset control exhausts all256 subsets of the selected pairs, using truth to choose the best rank; no additional rescue occurs. All2,048 subset rank intervals collapse under the declared floating-point allowance, checked separately in `audit_subsets.py`. It is an observer-only ceiling for those eight pairs, not a receiver selection rule, a certified global optimum or a bound over all coordinate pairs. No complete decoder or PUPE gain is established.

**Work.** There are2,294 child plus256 parent evaluations and20,400 pair likelihoods. Selection adds0.032–0.042s per cut; reconstruction adds0.0045–0.0571s. Evaluator timing includes scalar setup/scores and all pair setup/scores, excluding selection/reconstruction and audit. Half-plane frequency area ranges10,296–37,401. Pair power work is28.09–467.96 million complex entries per cut, plus equal product work and integration terms; scalar work is additional. One-pair-at-a-time caching uses3.39–21.59 decimal MB of declared arrays including scalar cache and lookup, excluding states, temporary arrays and process overhead. Selection's moment arrays occupy3.15–16.78MB during that separate stage. These are small-B timings, not B100 execution evidence. The last density cut has55 unresolved child-pair densities, minimum raw value1.0470494506369533e-10; all other cuts have none. Rank intervals remain singletons under the stated allowance.

True-parent log refinement gaps in table order are0.016404,0.314118,0.101924,0.423525,0,0.424936,−0.438909,−0.029140. Pair source-mixture identities do not make the product of blocks a source-consistent joint likelihood.

**Independent audit.** Recompute all20,400 pair densities at period `d+11*sigma` and scalar tail tolerance1e-15. No rank changes; maximum density difference1.401e-13. Explicit small-payload atom laws validate pair characteristics to1.111e-15. Thirty-two independent two-dimensional Gauss–Legendre integrals at320/512 nodes agree with the primary densities within9.615e-14 and with one another within1.852e-13. Integration truncates each frequency at9/sigma; the Gaussian union tail bound is negligible at this precision. The initial192-node grid failed its convergence check on an early10dB query by5.745e-7, while320 already matched the primary calculation to6.973e-14. Its script and failure record are preserved; the audit was refined to320/512 before acceptance. The primary panel is unchanged.

**All-pair limitation.** A full four-bit polar transform, no CRC, one full support and amplitudes1/2 yields two eight-word affine cells by fixing the XOR of all four output bits to0 or1. Every projection on at most three coordinates is uniform and identical between the cells. Thus every pair law, including Gaussian noise, is identical. At `y=(.5,.5,.5,.5)` and noise variance.01, their exact joint log-likelihood contrast is48.613705639, equal to50−log4 at displayed precision. This is an exact finite counterexample, not a diagnosis of the practical frames. The earlier co-activity toy is distinguished by the selected disjoint pairs, but its block-product contrast17.920558469 differs from its full joint contrast18.613705639. An initial test incorrectly used the latter as a threshold; it was corrected to compare with independently enumerated block likelihoods before the primary panel.

Artifacts:

- `results/polar_cell_pair_marginals_2026-11-05/`: prospective design, executed code/test snapshots, all eight records with per-pair numerical bounds and work, completion marker.
- `results/polar_cell_pair_marginals_2026-11-05_verification/`: source/input hash audit, all-value refinement,32 independent integrals, Gaussian-pair and all256-subset controls, initial quadrature convergence failure, final tests and report verification. The primary test snapshot has eight new checks; the final test source adds the ninth all-pair parity example.

```bash
uv run python jobs/037_polar_tractable/diagnose_cell_pair_marginals.py --out results/polar_cell_pair_marginals_2026-11-05
uv run python -m unittest tests.polar_cell_pair_marginals_test
```

All116 focused checks pass. Report9 AX owns the formulas, parity boundary and proposed normalized tree construction; Report10 records the unregistered pair evaluator. The prior goal turn completed AW's verification and report review; this turn implements and audits the new pair gate, so both changed the research record rather than merely restating status.

**Decision and next gate.** Park the tested eight-pair product as the primary retention fix. Before increasing integration dimension, distinguish limited coverage from higher-order information using a common maximum-weight spanning tree on all256 coordinates, selected from the same receiver parent guide. Its normalized density is the product of255 pair marginals divided by repeated scalar marginals with exponentsdegree−1; integrating leaves proves normalization when inputs are compatible positive marginals. Implement finite checks, propagate denominator uncertainty and charge every edge on the same eight cuts. This is a proposed coverage control, not an implemented gain; it cannot distinguish the parity example. Discovery and useful multiuser B100 total cost remain open.

## Scalar marginals and ODMA co-activity: 5 November

**Declared gate.** `diagnose_cell_marginals.py` uses all four non-oracle balanced/mass-entropy first-loss cuts from `polar_cell_beam_2026-11-05_small` and all four isolate/density cuts from `polar_cell_beam_2026-11-05_density_small`. No frame is added after observing ranks. All unpruned children and their source priors are preserved. Waveform/observation hashes are checked; truth only identifies the compatible child after scoring. These are selected mechanism diagnostics, not a PUPE panel or full receiver.

For a user in a cell, average the exact scalar characteristic function over its patterns. On a supported coordinate it is `cos(t*a) + i*mu*sin(t*a)`, where the affine-character mean `mu` is−1,0 or1; off support the factor is1. Known cell occupancies raise these factors to integer powers, including repeated IID draws. Gaussian smoothing yields a one-dimensional Fourier integral. The product of these scalar likelihoods still omits dependence between coordinates.

**Numerical contract.** Over the declared parents and children, bound each summed coordinate by the occupancy-weighted maximum cell amplitudes. Put `d=max(|y|+A)`, choose period `T=d+9*sigma`, and truncate at frequency orderM making the analytic Gaussian tail at most1e-13. Gaussian periodization has an explicit positive alias bound, so truncation error and aliasing enter separately. Add the declared floating-point allowance1e-10/sigma; this is not a formal outward-rounded certificate for library trigonometry. Use midpoint scalar intervals for point scores and propagate lower/upper likelihoods into rank intervals. Jensen provides a positive log lower bound when cancellation leaves a tiny density unresolved; these cases are flagged rather than silently floored.

| Schedule | Seed / EbN0 / frame | Cut | Children | Diagonal rank | Full-covariance rank | Marginal rank / interval | Marginal seconds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Early balanced | 3202 /4 /0 | 4 | 334 | 125 | 110 | 121 /[121,121] | .211 |
| Early balanced | 3202 /4 /2 | 3 | 441 | 84 | 66 | 68 /[68,68] | .225 |
| Early balanced | 3202 /10 /2 | 4 | 300 | 189 | 188 | 186 /[186,186] | .377 |
| Early balanced | 3203 /4 /0 | 4 | 299 | 92 | 101 | 83 /[83,83] | .189 |
| Density isolate | 3202 /4 /0 | 27 | 52 | 33 | 24 | 34 /[34,34] | .042 |
| Density isolate | 3202 /4 /2 | 90 | 42 | 36 | 36 | 36 /[36,36] | .038 |
| Density isolate | 3202 /10 /2 | 53 | 47 | 38 | 40 | 37 /[37,37] | .066 |
| Density isolate | 3203 /4 /0 | 93 | 779 | 60 | 62 | 58 /[58,58] | .375 |

None of eight correct groups reaches width32 under the scalar product. Full covariance rescues the first density cut locally; the earlier four full-covariance controls are reproduced exactly. The density group comparison adds that control on later cuts, not a complete-decoder gain.

**Work and numerical limits.** There are2,294 children and256 parent evaluations. Per cut, the evaluator uses72–137 nonnegative frequency samples,1.82–10.35MB of cached complex arrays (decimal, excluding source states/moments),6.29–70.37 million complex powers plus corresponding products, and0.038–0.377s for marginal setup and all parent/child scores. Full-covariance rescoring separately costs0.007–0.132s. Source extraction, saved-cut reconstruction and auditing are excluded; these timings do not establish B100 feasibility. The last density cut has542 child-coordinate evaluations with unresolved relative precision and a minimum raw estimate−1.962e-14. Their broad intervals still permit only the reported correct-group rank under the declared roundoff allowance. No such unresolved child coordinate occurs in the other seven cuts.

True-parent product-score refinement gaps, in table order, are0.030729,0.318829,0.091684,0.426064,0,0.676455,−0.113310,−0.029576 log units. Exact scalar mixture identities do not make their product a source-consistent joint group likelihood; a zero discrepancy on one parent does not certify its overall ranking.

**Independent audit.** Re-evaluate every one of587,264 child scalar likelihoods with period `d+11*sigma` and analytic tail1e-15. All correct-group rank intervals are unchanged; maximum density difference is6.040e-14. Sixty-eight independent adaptive continuous Fourier integrals use explicitly enumerated small-payload scalar atom laws, not the reduced-character implementation, and agree within3.609e-14. Those atom laws verify sampled characteristic values to1.222e-15. The comparisons validate the recorded numerical precision; adaptive quadrature error estimates and the floating allowance are not rigorous machine-arithmetic proofs.

**Exact co-activity counterexample.** Use one common four-pattern bank with supports `{1,2},{3,4},{1,3},{2,4}`, full two-bit polar encoding, no CRC, and amplitudes1/sqrt(2). Two equal-volume cells take the first two or last two patterns. Both have zero mean, covarianceI/4, and every scalar marginal assigns probability1/2 to zero and1/4 to either sign. At `y=(1,1,0,0)/sqrt(2)` with noise variance0.025 their exact joint log likelihoods are1.622563234 and−16.991142405: a difference18.613705639. Their scalar-product log likelihoods are both−0.456605919. A mixed fourth cumulant is+1/16 versus−1/16, recording joint versus exclusive activity of coordinates1 and2. This is a finite limitation of scalar/covariance descriptions, not a diagnosis of every practical error or an encoder change.

Artifacts:

- `results/polar_cell_marginals_2026-11-05/`: prospective design, executed source/test snapshots, all2,550 queries within eight cut records and completion marker.
- `results/polar_cell_marginals_2026-11-05_verification/`: full refinement audit,68 independent integrals, co-activity example, latest tests, report builds/render checks and verification.

Recorded commands (fresh output path required):

```bash
uv run python jobs/037_polar_tractable/diagnose_cell_marginals.py --out results/polar_cell_marginals_2026-11-05
uv run python -m unittest tests.polar_cell_marginals_test
```

Nine new checks bring the focused suite to107 passes. An initial endpoint assertion differed by one floating-point ulp and now uses1e-12 comparison tolerance. The added toy initially violated the model's unit-energy contract; it was normalized before any accepted example result. No failed large run was substituted or omitted. Report9 AW owns the scalar bounds and counterexample; Report10 records the unregistered evaluator.

**Next gate.** Keep the scalar evaluator as a control and test eight disjoint receiver-selected coordinate pairs on the same cuts. Their exact characteristic function includes the affine means of each sign and their product; it retains co-activity even at zero covariance. Select pairs from the common retained parents using covariance and mixed fourth-cumulant information, not truth. Validate exact finite pair laws and two-dimensional numerical bounds, retain the same children/priors, and charge selection, pattern overlap and frequency area. Pair blocks may still miss higher-order code dependence. No pair implementation, retention gain, complete decoder or B100 scaling result is asserted yet.

## Conditional BP and affine graph contraction: 5 November

**Fixed gate and comparison correction.** All six actual-companion directional contexts from AT/AU receive native CRC/polar BP at50 iterations, damping0.5, cap30 and checkpoints5/20/50. Each checkpoint supplies an affine-projected hard payload and an SCL128 list. Union with original-channel SCL128, deduplicate, and score with the original binary conditional factors. Projected512 is a separate control; it is not claimed equal in runtime. Actual unknown messages are used only afterward for evaluation; the companion and containing cell remain oracle context.

The initial run uses ordinary finite-LLR binary SCL without AS's exact output-support projection. Its128-wide baseline recovers only two of the four prior conditional successes. This is a distinct control, not a matched replacement for AT. The explicit correction embeds the binary query in the checked four-state engine with an auxiliary all-zero codeword, restores the added Nc log2 normalization and retains the original cell dimension. All six projected128 word lists match the archived paired conditional lists in the same order, with physical scores agreeing within5.685e-13. The matched BP-guided lists use that support operation too. BP posterior LLRs only guide proposals; the original channel supplies all physical masses and bounds.

**Exact affine graph quotient.** Every internal node is a linear payload bit. After restricting to the supplied affine cell, remove fixed nodes, merge nodes with the same reduced character while retaining their phases, substitute into every original parity equation, cancel repeated variables modulo2 and remove redundant identical equations. The resulting graph has a bijection with the original legal assignments. Add each original observation exactly once to its quotient variable with the phase-adjusted sign; fixed observations contribute constants. The code, physical likelihood and2^r source volume are unchanged. Loopy BP remains an approximation on the transformed graph.

| Context / fixed role | Projected128 | Projected512 | Native projected BP union | Quotient BP union | Quotient variables / edges |
| --- | --- | --- | --- | --- | --- |
| 4511/frame1 /0 | 1 | 1 | 1 | 1 | 1517 /5298 |
| 4511/frame1 /1 | 1 | 1 | 1 | 1 | 1595 /4980 |
| 4513/frame0 /0 | Missing | Missing | Missing | Missing | 1542 /5417 |
| 4513/frame0 /1 | 1 | 1 | 1 | 1 | 1615 /4900 |
| 4515/frame0 /0 | 1 | 1 | 1 | 1 | 1555 /5122 |
| 4515/frame0 /1 | Missing | Missing | Missing | Missing | 1596 /4934 |

Native graphs have1654 variables,4993–5669 edges. Contraction removes8–35 constants and merges31–102 other nodes. All six quotient parity systems independently retain exactly the intended free dimension. Native projected BP alone finds actual words in directions4511/0 and4515/0; quotient BP alone additionally finds4513/1, already present in the original128 list. Thus union results add no discovery. BP hard internal assignments still violate76–235 quotient checks at iteration50; these counts are not directly comparable to violations in graphs with different redundant checks.

Native projected BP with its original128 seed and setup costs0.780–0.846s; quotient BP costs0.782–0.848s. Plain projected512 costs0.436–0.455s in the quotient panel. The reusable four-state adapter is not an optimized binary kernel. Quotient unions have297–404 unique words and99.54–139.43-log-unit mass gaps. On the two hard directions, the actual pair still exceeds the best union score by20.474818/19.010020 log units. The original discarded-prefix upper bound covers the full conditional code; list/union size never replaces2^r in its mean normalization. Pair-root unions would still use the full pair-root denominator.

**Relaxed-cell diagnostic.** After the matched BP failures, declare all six contexts and widths128/512, omit only the additional affine group constraints during ordinary CRC/polar SCL, and then filter candidates into the original cell. The12 queries return respectively1/1,1/5,0/0,0/5,1/1,0/2 valid words (width128/512, table order). Neither hard word is found. Three existing directions are recovered by512; this proposal does not rescue the missing pair components. Empty filtered lists are not cell-mass estimates. The same original channel is used throughout.

Artifacts, all complete and separately snapshotted:

- `results/polar_cell_conditional_bp_2026-11-05/`: six initial unprojected controls, preserved rather than relabelled.
- `results/polar_cell_conditional_bp_2026-11-05_projected/`: six corrected support-matched native BP queries.
- `results/polar_cell_conditional_bp_2026-11-05_quotient/`: six subsequent fixed-budget quotient BP queries.
- `results/polar_cell_conditional_relaxation_2026-11-05/`: twelve relaxed-discovery/filter queries and the standalone executed driver.
- `results/polar_cell_conditional_bp_2026-11-05_verification/`: audits, source/result hashes, tests and report build/render checks.

Recorded commands (fresh paths required for replay; archived snapshots preserve earlier source revisions):

```bash
uv run python jobs/037_polar_tractable/diagnose_cell_conditional_bp.py --source results/polar_cell_joint_search_replication_2026-11-05 --out results/polar_cell_conditional_bp_2026-11-05
uv run python jobs/037_polar_tractable/diagnose_cell_conditional_bp.py --source results/polar_cell_joint_search_replication_2026-11-05 --out results/polar_cell_conditional_bp_2026-11-05_projected --projected
uv run python jobs/037_polar_tractable/diagnose_cell_conditional_bp.py --source results/polar_cell_joint_search_replication_2026-11-05 --out results/polar_cell_conditional_bp_2026-11-05_quotient --projected --contracted
uv run python -m unittest tests.polar_cell_conditional_bp_test tests.polar_cell_graph_quotient_test
```

**Verification.** Seven new tests bring the focused suite to98 passes. Independent checks cover26,184 physical scores,382,653 affine constraints, twelve archived projected-list comparisons (six in each matched panel), and all six quotient dimensions. Maximum physical discrepancy is5.685e-13. Source/input snapshots are checked for every run. Report9 AV derives the exact contraction and records the comparison correction; Report10 describes local providers without adding a DEC ID.

**Next gate.** Park these tested inner schedules. The small-B loss of correct groups with fully available local candidates is independent of this discovery problem. Evaluate exact scalar interference marginals on those identical unpruned child sets: each cell's single-coordinate characteristic function is available from its pattern support and affine-character means; known group counts raise these functions to occupancy powers. Gaussian smoothing then gives a one-dimensional Fourier integral. A product across coordinates still drops cross-coordinate code dependence and is not exact group evidence. Implement explicit periodization/truncation bounds, validate tiny enumerations/endpoints, and charge pattern/frequency/coordinate work before comparing ranks with the archived diagonal/full-covariance guides. This is proposed only; no new retention or B100 performance is claimed.

## Affine-basis search and local-path obstruction: 5 November

**Contract.** This executes AT's stated next gate on all six directional conditional queries from the three saved fresh pair contexts. The correct companion and containing cell are supplied oracle context; the outside-user surrogate remains frozen Gaussian. Basis selection, ball enumeration, ascent and beam decisions never receive the unknown actual word. It is used afterward for containment and for separately labelled error-subcube diagnostics. There is no full receiver or PUPE measurement.

`diagnose_cell_affine_basis.py` eliminates the supplied affine equations, combines equal reduced output characters, and selects a maximum-reliability independent basis. Its inverse maps every coordinate assignment to a legal original CRC/polar word. Complete radii0/1/2 and cap4096 were declared before the eighteen queries; an insufficient cap raises an error. Physical scores are computed by re-encoding. The exact listed mass plus the independent-basis outside-ball tail times a dependent-character envelope bounds full cell mass. Divide by2^r, never by list length; pair-root unions retain AT's full-root denominator. The log-domain Poisson-binomial overflow calculation avoids subtraction from one.

| Context | Fixed role | Free bits | Actual basis distance | Radius-two words | Radius-two actual rank | SCL128 actual rank |
| --- | --- | --- | --- | --- | --- | --- |
| 4511/frame1 | 0 | 59 | 2 | 1771 | 1 | 1 |
| 4511/frame1 | 1 | 76 | 5 | 2927 | Missing | 1 |
| 4513/frame0 | 0 | 61 | 9 | 1892 | Missing | Missing |
| 4513/frame0 | 1 | 80 | 11 | 3241 | Missing | 1 |
| 4515/frame0 | 0 | 68 | 6 | 2347 | Missing | 1 |
| 4515/frame0 | 1 | 76 | 11 | 2927 | Missing | Missing |

Each radius-two query takes0.068–0.148s. Full ball mass gaps are94.86–129.94 log units. To reach the two targeted words by complete-radius enlargement would require20,784,896,306 /6,845,434,298,567 candidates. This is a coordinate-specific radius count, not an impossibility result for weighted enumeration or a different basis.

**Exact local moves.** `diagnose_cell_basis_landscape.py` uses the complete physical gain `-2 sum_{h: h.d=1} alpha_h (-1)^(h.v)`, including dependent terms. Output-toggle matrices make all one/two-basis-coordinate moves legal and score them without separate full encodings. For every context, declare three starts (basis mode, best radius-two candidate, best saved SCL128 candidate), orders1/2 and at most32 accepted moves. Retain the best128 unique evaluated candidates. All36 ascents stop at local optima within two moves and repair neither targeted failure. The two failed SCL starts have best two-coordinate gains−9.2618/−6.9991 and cannot leave by improving moves of that order. Oracle results never enter a receiver pool.

**Oracle route and subsequent declared beam.** Enumerating the subcube of incorrect basis decisions reveals a strictly improving two-coordinate correction path to each hard answer (512/2048 vertices). These supplied error locations are not search inputs. Motivated by that finding, a separate design fixes width8, eight rounds and the three same initial words, with complete one/two-coordinate neighborhoods, duplicate merging, no re-expansion and best128 output. It is post-hoc mechanism work on these six contexts, not fresh validation.

| Context / fixed role | Beam actual rank | Unique evaluated words | Expanded states | Beam seconds | Including recorded seeds/setup |
| --- | --- | --- | --- | --- | --- |
| 4511/1 /0 | 1 | 94,554 | 58 | .1376 | .3834 |
| 4511/1 /1 | 1 | 163,257 | 59 | .1956 | .4906 |
| 4513/0 /0 | Missing | 104,037 | 59 | .1137 | .3653 |
| 4513/0 /1 | 1 | 180,926 | 59 | .2212 | .5332 |
| 4515/0 /0 | 1 | 129,961 | 59 | .1434 | .4131 |
| 4515/0 /1 | Missing | 163,596 | 59 | .1979 | .5259 |

The beam preserves four existing SCL successes and adds none. Each query processes52.56–97.87 million symbol-gain terms; its precomputed float toggle matrix occupies7.25–13.27MB (decimal), excluding Python state dictionaries and other arrays. Timings exclude context extraction, reporting and audit. Seed/setup totals explicitly charge the saved SCL128 and radius-two queries. No matched-work advantage is claimed, and these maxima/leaf pools are not calibrated group evidence.

**Exact restricted path-rank diagnostic.** Among strictly improving paths which only correct one/two currently wrong basis coordinates, minimize the maximum local child rank over the route. Each rank compares against *all* legal one/two-coordinate neighbors under the original likelihood, not just the oracle subcube. Dynamic programming gives minima662/549 for the hard4513/4515 directions, with witness ranks `[662,430,202,80,1]` / `[549,218,64,26,19,1]`. The true endpoints are not supplied to any candidate provider. This calculation uses512/2048 oracle vertices, costs0.048/0.199s locally and explicitly processes495,714,304 /3,068,133,376 symbol-gain terms. It is a finite diagnostic, not a scalable operation when the error set is unknown. Gain and strict-rank comparisons use1e-9 tolerance. It is not a universal beam-width lower bound: detours, downhill steps, other coordinates and nonlocal moves lie outside the path class.

Artifacts, all complete:

- `results/polar_cell_affine_basis_2026-11-05/`: eighteen ball queries, prospective design and source/input hashes.
- `results/polar_cell_basis_landscape_2026-11-05/`: six contexts,36 ascents and six explicitly oracle error subcubes; frozen pre-beam source.
- `results/polar_cell_basis_beam_2026-11-05/`: separately declared six beam runs and executed source snapshot.
- `results/polar_cell_affine_basis_2026-11-05_verification/`: independent physical/constraint audit, restricted path-rank witnesses, current diagnostic/test snapshots, test/build/render records and final verification.

Recorded commands (use fresh output directories):

```bash
uv run python jobs/037_polar_tractable/diagnose_cell_affine_basis.py --source results/polar_cell_joint_search_replication_2026-11-05 --reference results/polar_cell_joint_search_replication_2026-11-05_verification --out results/polar_cell_affine_basis_2026-11-05
uv run python jobs/037_polar_tractable/diagnose_cell_basis_landscape.py --source results/polar_cell_joint_search_replication_2026-11-05 --basis results/polar_cell_affine_basis_2026-11-05 --reference results/polar_cell_joint_search_replication_2026-11-05_verification --out results/polar_cell_basis_landscape_2026-11-05
uv run python jobs/037_polar_tractable/diagnose_cell_basis_landscape.py --source results/polar_cell_joint_search_replication_2026-11-05 --basis results/polar_cell_affine_basis_2026-11-05 --reference results/polar_cell_joint_search_replication_2026-11-05_verification --out results/polar_cell_basis_beam_2026-11-05 --beam
uv run python -m unittest tests.polar_cell_affine_basis_test tests.polar_cell_basis_landscape_test
```

**Verification and decision.** Twelve new finite tests bring the focused suite to91 passing tests. The independent audit checks source/input snapshots, all stored candidate physical scores and affine constraints, observer-free radius-two replay, and complete physical neighborhoods along the two oracle witnesses:47,224 scores,315,992 constraints, maximum discrepancy2.274e-13. No failed mathematical check is hidden; an initial audit launcher import-path error was fixed before accepted verification. Report9 AU derives the basis/tail/gain/path identities; Report10 records the unregistered providers. Park blind radius enlargement and this local beam. Next apply the existing whole-code BP guide to these exact conditional queries with its fixed50-iteration schedule/list128 checkpoints and original physical rescoring. That is proposed, not run here. Any positive result then needs receiver-generated companions, fresh contexts and group-retention evaluation. The multiset objective remains active.

## Fresh pair replication and conditional-code failures: 5 November

**Declared gate.** `replicate_cell_joint_search.py` fixes placement seeds4510–4515 and frames0/1 before generating observations, with B100/K100, the original balanced encoder and0.5dB. The source grouped beam uses width32, density priority, pattern isolation and cap256. Every first-loss outcome is retained. Each eligible two-copy focus receives causal/projected group search (beam4, list128,255 queries), projected root32768/root65536, and the same eight-companion association in every arm. Truth selects the compatible local context and evaluates outputs; it never supplies a proposer word. The local outside-user continuation is still frozen Gaussian. Either legal ordering of the actual multiset is accepted.

**All twelve source outcomes.** Pair contexts occur at4511/frame1,4513/frame0 and4515/frame0. Five frames first lose a single-copy focus; four have no loss before cap256 and remain incomplete. No frames are added after observing outcomes. This is a local mechanism gate, not twelve complete decoding trials.

| Pair context | Causal group after association | Projected group after association | Projected root32768 | Projected root65536 |
|---|---|---|---|---|
| 4511/1 | Missing | Missing | Missing | Missing |
| 4513/0 | Missing | Missing | Missing | Missing |
| 4515/0 | Missing | Missing | Missing | Missing |

Causal first-loss depth/ranks are4/5,3/5,5/5; projected are3/8,3/5,13/8. Projected pools contain neither actual component in the first two contexts and only the second in4515/0. Both root widths contain only the second actual component in4511/1 and4515/0, and neither in4513/0. The projected group log-mass gaps remain277.125/273.336/248.586. Their actual pairs score31.615/20.488/4.875 log units above the best generated and associated pair, respectively: useful local likelihood is still missing.

| Arm | Total query/search plus association time | Polar channel entries |
|---|---:|---:|
| Causal/projected group | 47.224–48.038s | 308,940,864–308,953,920 |
| Projected root32768 | 29.606–29.718s | 303,164,608 |
| Projected root65536 | 64.731–69.675s | 605,809,856 |

Association adds36.09–91.71 million interaction entries for grouped pools,101.92–129.38 million for root32768 and200.83–252.91 million for root65536. Those matrix-product entries are distinct from polar-recursion entries. Source extraction, physical verification and JSON reporting are separately charged or excluded from receiver timings. The gate fails: zero of three eligible pairs recovered. It does not invalidate the exact projection identity, but does not justify this search schedule's promotion.

**Separately declared low-cost control.** Inspection of AS's earlier projected root128 lists showed one actual component already ranked first in each. `conditional_candidates` keeps the best eight generated components per role, fixes each by affine equations and calls projected SCL128 on its companion. There is one round and at most17 queries; all joint alternatives and original likelihoods survive in a deduplicated union with the full root-volume denominator. Final association uses the same fixed-eight rule. The exact conditional field is `2*(h + J*t)`, so the between-user term is retained. This is a local candidate operation, not committed full-system cancellation.

| Context | Conditional calls including root | Pair before/after association | Total time | Channel entries |
|---|---:|---|---:|---:|
| Earlier4501/0 | 17 | Rank1 / Rank1 | 3.196s | 20,405,696 |
| Earlier4502/1 | 11 | Rank1 / Rank1 | 2.065s | 13,207,904 |
| Fresh4511/1 | 17 | Missing / Missing | 3.192s | 20,405,696 |
| Fresh4513/0 | 11 | Missing / Missing | 2.110s | 13,207,904 |
| Fresh4515/0 | 17 | Missing / Missing | 3.186s | 20,405,696 |

The expensive grouped construction was unnecessary for AS's two selected recoveries. The cheap control also fails the fresh contexts, generating neither actual component. Its design was frozen separately, after inspecting the earlier root lists and during the prospective panel; it is not retrospectively counted among that panel's four predeclared arms.

**Post-hoc seed/conditional separation.** Reuse the saved root32768 pools, choose eight companions in each role, and apply conditional SCL128 without new root generation. This recovers4511/1 first but misses4513/0 and4515/0. Including the previously paid root cost, root-plus-new-query-plus-association time is32.43–32.55s; this sum excludes small caller bookkeeping and independent audit overhead and is not a full timed execution benchmark.

Separately supplying each actual companion gives pair ranks `(1,1)`, `(missing,1)`, `(1,missing)` for4511/1,4513/0,4515/0, where the first/second entry fixes the first/second role. These are **oracle-only** queries and their outputs never enter the receiver pool. The failed conditional queries still miss a true pair that scores23.259/35.550 log units above their best returned pair. Thus seed absence alone does not explain the remaining failures; the constrained single-code search can fail even with its same-pattern companion known.

**Algebraic exclusion.** Report9 AT proves that applying any common invertible binary basis change to both users' coordinates, while transforming the affine equations and four-state channel consistently, only relabels paired SCL prefixes. Pruning after each complete four-symbol branch is invariant, up to tie policy and floating point. Exact support projection commutes with the relabelling. Forty-eight finite comparisons cover all six bases, four widths and both projection modes. A word/XOR relabelling alone is therefore not a new discovery engine. Different monotone inter-user schedules are an established polar-MAC option, referenced in AT, but are not implemented or claimed effective here.

**Artifacts and verification.** `results/polar_cell_joint_search_replication_2026-11-05/` contains the declared twelve-frame design, executed source snapshots, all source outcomes, exactly saved local channel arrays, three context records, twelve query records and completion marker. `results/polar_cell_companion_conditioning_2026-11-05/` contains the separately frozen control and five completed records. `results/polar_cell_joint_search_replication_2026-11-05_verification/` contains the post-hoc diagnostic design, oracle-labelled queries, physical rescoring,79-test output, final hashes and PDF review. The independent audit checks425,254 physical pair scores and630,438 root/descendant constraints, with maximum log-weight discrepancy1.933e-12. It verifies executed source/input hashes and reconstructs the stored channel from its amplitude, residual and outside variance. The query driver additionally verifies all associated root memberships. Retain executed snapshots: conditional helpers/tests were added after the main panel started.

```sh
uv run python jobs/037_polar_tractable/replicate_cell_joint_search.py --out results/polar_cell_joint_replication_NEW
uv run python jobs/037_polar_tractable/diagnose_cell_companion_conditioning.py --source results/polar_cell_joint_replication_NEW --out results/polar_cell_conditional_NEW --declare-only
uv run python jobs/037_polar_tractable/diagnose_cell_companion_conditioning.py --source results/polar_cell_joint_replication_NEW --out results/polar_cell_conditional_NEW
uv run python -m unittest tests.polar_cell_joint_constraints_test tests.polar_cell_basis_invariance_test
```

**Decision.** Park the255-query difference-splitting schedule as primary. Keep support projection, exact association and conditional lists as checked ingredients. Next apply an affine-compatible version of the existing reliability-basis/flip primitive to the two failed oracle conditional queries, with bounded candidates, explicit encoding work and exact small references. Measure the actual unknown word's selected-basis flip distance to distinguish a bad coordinate choice from insufficient enumeration. These diagnostic companion inputs cannot establish receiver discovery or full multiset performance. Unknown patterns, physical outside continuation, calibrated group scores and the separate small-B retention failures remain open; the overall goal remains active.

## Early joint support and component association: 5 November

**Scope.** Report9 AS continues the two oracle-selected B100 pair contexts (old seed4501/frame0 and fresh seed4502/frame1). The same Gaussian outside continuation and balanced encoder remain fixed. These are reused diagnostic cases, not independent receiver trials. Truth only evaluates paths/candidates after the supplied context is selected. No new DEC entry is adopted.

**Exact operation.** `diagnose_cell_joint_constraints.py` eliminates arbitrary joint affine equations into causal paired-payload rules. It also projects each output's four-state channel onto the exact support implied by the cell. Restore the product of the removed channel normalizers in all original likelihoods and bounds; source volume remains determined by affine rank. The projection is the maximal per-coordinate hard mask preserving every legal pair, but it omits cross-coordinate dependence. Complete valid XOR conditioning reduces to the checked binary conditional channel. Thirteen tests verify these operations, exhaustive tiny masses, zero-likelihood/empty-list handling, observer independence, large-bitmask execution and bounded search bookkeeping.

**Frozen frontier, completed before the root-search design.** Replay AR's difference-only width32 search to the first loss (depth17 old,19 fresh), and score all64 children with causal/projected SCL128.

| Context | Original true rank | Causal list rank | Projected list rank | True pair in either true-child list |
|---|---:|---:|---:|---|
| Old | 39 | 38 | 2 | No |
| Fresh | 60 | 39 | 2 | No |

The old true child's first additional causal check is at paired payload decision50, after causal SCL loses its actual prefix at34/rank220. In the fresh child the corresponding points are28 and31/rank188. Projected true-child losses move to58/rank171 and40/rank429. Their exact masks restrict21/31 of512 output coordinates, including11/25 singleton coordinates. Projected lists contain both actual components separately in the old child and one in the fresh child. Retention and complete-pair discovery therefore remain distinct.

Each64-query arm uses77,541,376 channel entries and11.47–11.74s **decoding only**. Those archived timings exclude normalization/projection preparation and frontier extraction; extraction is stored separately. Root8192 uses75,951,296 channel entries and6.52–6.81s. Projected root8192 recovers the old pair first, with three returned pairs in its true frontier child; the fresh true child has no root-list representative. All causal controls and projected root128 miss both pairs. Affine-check work differs: grouped old/fresh arms use42,762,240/71,270,400 entries, versus18,530,304/44,187,648 for root8192. The later helper additionally records complete query-preparation time; preserve the executed snapshots rather than retrospectively changing old timings.

**Declared bounded root search.** `diagnose_cell_joint_search.py` makes255 projected SCL128 queries, retaining beam4 or8 and splitting by AR's difference-character confidence rule. It scores by listed physical mass and unions all unique physical pairs, including earlier ancestors. A disjoint omitted/live cell cover supplies the upper bound; deduplicated pairs supply the lower bound. The full root denominator is never replaced by a list size. This is not certified posterior coverage.

| Context / beam | Depth reached | First true-branch loss | Actual pair before association | Total search time |
|---|---:|---|---|---:|
| Old / 4 | 33 | None | Rank1, first found query139/depth19 | 46.743s |
| Old / 8 | 18 | Depth11/rank11 | Missing | 46.858s |
| Fresh / 4 | 33 | Depth15/rank5 | Missing | 47.516s |
| Fresh / 8 | 18 | Depth15/rank10 | Missing | 47.238s |

Every arm uses308,953,920 channel entries and about0.44–0.48s of branch-factor work, included in total time. Affine checking adds133.4–275.7 million entries. The lower/upper log-mass gaps are230.64,249.79,248.81,248.25. Projected root32768 uses303,164,608 channel entries and29.714/28.680s, recovering the old pair first but missing the fresh one. Thus this declared panel alone gives no grouping-efficiency advantage.

**Post-hoc association discriminator.** Every grouped pool contains both actual components, with best-companion role ranks1/1,28/1,175/1,248/1 respectively. The fixed top8-by-top8 mix in the declared design misses the last three actual pairs. Inspecting this failure motivated a new fixed rule: join *all* generated first components with the best eight second components, and the reverse. This is explicitly a post-hoc diagnostic, not a prospectively validated tuning result. The rule uses receiver scores only; it does not insert a true word or select a width using its observed rank.

For each original four-state log factor, the exact expansion `c + h*s + g*t + J*s*t` permits scoring via encoded component matrices. The interaction term remains present. Each role retains its original root constraints; newly joined pairs may leave any individual descendant cell. The work is linear in the generated component count for fixed eight companions, with encoding, matrix products, deduplication and storage charged.

| Context / beam | Role pool sizes | Pair products | Interaction entries | Added time | Actual pair rank |
|---|---|---:|---:|---:|---:|
| Old / 4 | 11,357 / 10,955 | 178,496 | 91,389,952 | 0.440s | 1 |
| Old / 8 | 10,211 / 7,291 | 140,016 | 71,688,192 | 0.347s | 1 |
| Fresh / 4 | 13,959 / 9,163 | 184,976 | 94,707,712 | 0.469s | 1 |
| Fresh / 8 | 11,895 / 3,841 | 125,888 | 64,454,656 | 0.317s | 1 |

The largest union has202,442 pairs. These matrix-product entries are reported separately from polar-recursion channel entries; they are not identical-cost operations. The same association on projected root32768 retains old-case success and fresh-case failure, adding0.321/0.685s. A subsequent larger root65536 bracket also recovers only the old pair, taking63.921/63.533s plus0.606/1.405s association. It is a larger-work control, not an exact runtime match. This supports a local mechanism: group-conditioned lists can generate components missed by much wider root lists, and cheap exact joins can assemble them. It is not a full-K receiver or a general performance claim.

**Verification and artifacts.** Frozen cuts: `results/polar_cell_joint_constraints_2026-11-05/`; declared search: `results/polar_cell_joint_search_2026-11-05/`. Both have designs, executed source snapshots, input hashes, outputs and completion markers. `results/polar_cell_joint_constraints_2026-11-05_verification/` holds the post-hoc association design/script, larger-root designs/results, audit and final verification. The audit checks executed source/input hashes, every saved affine constraint, and1,465,266 original physical pair scores with maximum log-weight discrepancy1.933e-12; both larger-control pools receive separate full physical rescoring. The nine-module focused suite passes75 tests. Generated artifacts stay outside git.

```sh
uv run python -m unittest tests.polar_cell_joint_constraints_test
uv run python jobs/037_polar_tractable/diagnose_cell_joint_constraints.py --out results/polar_cell_joint_constraints_NEW
uv run python jobs/037_polar_tractable/diagnose_cell_joint_search.py --out results/polar_cell_joint_search_NEW
uv run python results/polar_cell_joint_constraints_2026-11-05_verification/audit.py
```

**Decision.** Keep the exact support operation and the fixed-companion association as local ingredients. Prospectively replicate fixed budgets on fresh contexts against projected root controls, reporting discovery, retention and association separately. Do not promote to a new DEC ID yet. Group-mass accuracy, unknown patterns, physical outside-user continuation and full multiset-state retention remain open. Cross-coordinate projection is an algebraic follow-up if the current gain survives replication.

## Partial relational search and factor-score failure: 5 November

**Scope.** Execute AQ's partial joint-affine search gate on the original B100 seed4501/frame0 and fresh seed4502/frame1 pair contexts. These are oracle-selected contexts already used in AN/AQ; there is no new population sample. Truth observes branch survival and evaluates returned pairs but does not select coordinates, scores or proposals. Other users keep the same frozen diagonal-Gaussian continuation. `diagnose_cell_relational.py` is an unregistered local operation, not a complete receiver.

**Construction and exact pieces.** Each node represents two payloads under affine equations. Reduce the two output characters at each coordinate, retain their affine phases and original four-state channel factor, and merge factors with identical spans exactly. The product of block averages is only a guide: dependencies across distinct spans remain. Individual splits allow either user's output characters; relational splits also allow their XOR. Choose the largest absolute summed block log odds. Both children have exactly half their parent's source volume. Jensen and factor-maximum bounds are retained for every pruned cell; leaf scores use the original normalized channel. The full pruned-plus-live partition gives valid local mass bounds. Ten tests include exhaustive small pair masses, source splits, canonical spans, observer independence and a factor-product counterexample.

**Matched width32 gate.** Both arms retain the same width and score the same number of cells at each depth. A cap of 50,000 nodes is declared but not reached. These are complete local pair-list searches; no full multiset decoding is implied.

| Context | Coordinate family | Nodes / factor entries | First true-branch loss depth / rank | Time | Best-pair log likelihood below truth |
| --- | --- | --- | --- | ---: | ---: |
| Old | Individual | 10,047 / 15,583,148 | 28 / 47 | 14.260 s | 42.898 |
| Old | Mixed relational | 10,047 / 15,586,236 | 28 / 47 | 15.573 s | 42.835 |
| Fresh | Individual | 8,895 / 14,577,900 | 19 / 37 | 12.637 s | 32.630 |
| Fresh | Mixed relational | 8,895 / 14,580,212 | 19 / 37 | 13.504 s | 32.630 |

Each final list has 32 ordered pairs and contains neither actual word. The true-branch traces agree through first loss: allowing cross-user splits does not force this confidence rule to use them early enough. Times include observer work, exclude shared scenario extraction, and describe this Python implementation. Bounds remain too wide to certify useful ranking.

**Exploratory difference-first control.** After the matched failure, force XOR-only refinement until the difference is complete. Complete every generated difference by conditional affine SCL128. This changes the schedule, not the encoder or original physical score. It never supplies the actual difference. The two roots have 161/143 free pair bits, and their difference projections have 84/78 free bits.

| Context | Difference width | Nodes / factor entries | First loss depth / rank | Search + conditional time | Completed pairs |
| --- | ---: | --- | --- | --- | ---: |
| Old | 32 | 5,119 / 10,259,588 | 17 / 39 | 8.277 + 0.625 s | 4096 |
| Old | 128 | 19,967 / 40,014,980 | 19 / 176 | 32.898 + 2.562 s | 16384 |
| Fresh | 32 | 4,735 / 9,197,100 | 19 / 60 | 7.749 + 0.621 s | 4096 |
| Fresh | 128 | 18,431 / 35,783,724 | 20 / 251 | 30.459 + 2.481 s | 16384 |

None of the four difference lists contains the true XOR; none of the conditional pair lists contains either actual word. The root source denominator remains 2^161/2^143, not the number of listed pairs. Conditional SCL bounds include their physical channel prefactor and are combined with the pruned-difference bounds. Difference-stage records correctly say `complete=false`, `reason=difference_resolved`: first-word uncertainty remains until conditional readout. Across all eight arms the final mass intervals span 262.9–321.3 natural-log units.

**A verified score-error witness.** For a containing cell with q free bits and a known true leaf of log likelihood l, the exact conditional mean is at least exp(l-q log2). At matched first losses, this single-leaf contribution exceeds the entire block-product guide by at least exp(24.34026) in the old context and exp(20.67987) in the fresh one. The difference-first witnesses give log gaps 21.29212–25.30645. This is an oracle-labelled diagnostic, not a candidate generation method or a proof of the exact competing-group ranking. It locates a severe score problem before useful combinations can be retained.

**Information diagnostic, not a physical-channel bound.** For uniform BPSK users at per-user symbol SNR rho, the single-symbol joint information is rho/log2 + O(rho^2), but XOR information is rho^2/log2 + O(rho^3). The exact two-mixture XOR density yields this expansion. Under the frozen Gaussian outside variances and exact root symbol marginals, summed joint/XOR informations are 149.04408/26.36092 bits (old) and 146.03507/26.80441 bits (fresh). The memoryless XOR model therefore exposes little symbolwise information compared with 84/78 free difference bits. These sums are not the information in the full coded observation about XOR: its companion has cross-coordinate code constraints. No URA capacity, frame-error lower bound or joint-decoding impossibility is asserted. Decoding linear combinations has existing [compute-and-forward prior art](https://arxiv.org/abs/1407.8463); that paper's construction is different.

A preliminary 48/96-node quadrature failed the chosen 1e-8 convergence check and produced no accepted artifact. The saved diagnostic uses 64/128/256 nodes; the last two agree within 1.6e-12 bits in the sums. Independent unit tests check zero/high-SNR limits and both low-SNR orders. `diagnostics.py` is saved with its output/source hashes under the verification folder.

**Decision and next gate.** Park this block-product scorer and further widening of the tested difference-first schedule. Keep the joint affine representation, exact local factors/source splits and omitted-mass ledger. First audit visibility of partial cross-user equations in the paired polar recursion. Then compare a joint-affine SCL/coupled-code continuation on identical partial cells, preserving physical scores, full source volumes and a fixed total query budget. A late forced check cannot recover an earlier lost path; useful continuation must expose more of the code dependence before pruning. Distinguish new leaf discovery from better group ranking, retain exact small references and keep unknown patterns, outside continuation and full multiset association open.

**Artifacts and commands.** `results/polar_cell_relational_2026-11-05_width32/` and `results/polar_cell_relational_2026-11-05_difference/` contain declared designs, executed snapshots, inputs hashes, all query traces and completion markers. The current source additionally has later diagnostic helpers; snapshots remain authoritative. Final checks, witness/information diagnostics and report hashes are under `results/polar_cell_relational_2026-11-05_verification/`.

```bash
uv run python -m unittest tests.polar_cell_relational_test
uv run python jobs/037_polar_tractable/diagnose_cell_relational.py --out results/polar_cell_relational_NEW --widths 32
uv run python jobs/037_polar_tractable/diagnose_cell_relational.py --out results/polar_cell_difference_NEW --widths 32 128 --modes difference
uv run python results/polar_cell_relational_2026-11-05_verification/diagnostics.py
```

No production encoder/decoder, historical control, lockfile or HPC submission changed.

## Coupled pair discovery, recombination and relational cells: 5 November

**Scope and progression.** Execute AP's coupled-code gate on exactly the AN frozen pair-query contexts. `diagnose_cell_pair_bp.py` carries four-state joint bit messages through the common polar/CRC circuit, with full or component-only affine parity constraints. Exact local XOR convolutions use prefix/suffix products, damping 0.5 and finite log-message range 30. BP50 checkpoints 5/20/50 each guide affine joint SCL128; projected hard pairs are also proposals. Every output is checked and rescored under the original four-symbol likelihood. BP normalization is not used as evidence. Compare the union with native joint128 against an ordinary joint512 union. Reuse original one-copy queries for states with fewer than two focus copies. No pattern or message label enters the proposer. Joint polar MAC decoding has prior art: [Marshakov et al.](https://arxiv.org/abs/1901.07297), [Ebada et al.](https://arxiv.org/abs/2012.01075). These are different receiver contracts; no published performance is transferred here.

**Initial results.** Across the three small cuts, 17 pair contexts are evaluated and 71 one-copy contexts reused. The pair baseline and both unions retain ranks 25/35/36; exact-local failures remain. On the original B100 cut there are 34 pair contexts and 10 reused single contexts. Native joint128 contains neither actual word in the true child. BP-guided and joint512 pools both contain the previously missing word in cell 22, with incorrect companions, but neither contains the true pair. The true group's rank remains 13. Its baseline/BP/wide log listed masses are -700.32350/-669.96762/-661.98230. Discovery has improved at the component level, not the full pair.

**Exploratory component recombination.** After observing that the correct cell-8 companion is first in the single-query list, fix two single-list seeds per cell and apply the same rule to all children: retain every original pair, join each first seed with every generated second component, join every generated first component with each second seed, and add the seed-by-seed pairs. For identical cells include exchanged orders and retain repeats. Deduplicate ordered pairs and preserve the full product-cell source denominator. `diagnose_cell_pair_mix.py` makes no new decoder calls. This is a post-result exploratory intervention, not a held-out claim.

With either single512 or single128 seeds, both BP and wide-joint pools now contain the true ordered pair, at physical local rank 1. Its log weight is -578.29422 and its whole mixed-list log mass -578.29422 to displayed precision. The true group moves to rank 1. Narrow joint128 plus the same seeds remains without the true pair and gives group rank 3; seed pairs alone give rank 8 with single128 (10 with single512). The three small union-recombination ranks stay 25/35/36; the seed-only arm has different truncated ranks and supplies no improvement claim.

| Original B100 operation | Additional local time | Work / reuse |
| --- | ---: | --- |
| BP50 plus three joint128 guided lists | 28.731 s | 34 queries; 34,044,600 scalar edge entries |
| Ordinary joint512 | 14.589 s | 34 pair queries |
| Graph construction for BP | 0.235 s | Cached by ordered cell pair |
| BP-component mixing and physical scoring | 0.889 s | 23,820 ordered pairs across contexts |
| Wide-component mixing and physical scoring | 1.542 s | 41,143 ordered pairs across contexts |
| Common context/mix preparation | 0.086 s | All mixing arms in one pass |

These times exclude reused single128 discovery (1.344 s), native joint128 discovery (6.197 s), source extraction and bank construction. The original BP panel also physically validates its unions before the later recombination pass; those costs are in the raw records. Timing is descriptive local execution, not a matched hardware comparison. Joint512 is the cheaper successful local provider here; no claim of useful full-beam total work follows.

**Prospective fresh-frame gate.** `replicate_cell_pair_mix.py` writes its design before generating banks 4502/4503, frames 0/1, at B100/K100/EbN0=0.5 dB. Lock density-isolate grouping, W32, cap 256, single128, joint128/512 and two seeds per cell. Every first-loss outcome is reported. Truth selects and labels the diagnostic cut but never a candidate, seed or score. The source beam is not replaced by the local query provider.

| Seed / frame | First loss | True focus copies | Native joint128 rank | Wide union + mixing rank | Result |
| --- | --- | ---: | ---: | ---: | --- |
| 4502 / 0 | Payload step 58 | 1 | 1 | 1 | Reused single128 contains the actual word; no pair query |
| 4502 / 1 | Payload step 23 | 2 | 19 | 48 | Neither actual word appears in the single/joint pools |
| 4503 / 0 | Payload step 72 | 1 | 20 | 20 | Reused single128 still misses the actual word |
| 4503 / 1 | No loss through cap 256 | — | — | — | Incomplete source beam; not a decoding success |

For the new two-copy cut, standalone joint512 rank is 42; union with joint128 gives 41. The subsequent fixed BP50 follow-up on all three eligible cuts finds no new true word in that two-copy query; its union rank is 42 and its mixed rank 47. Narrow pair mixing gives rank 43 and seed-only gives 45. The wider-list result used for this follow-up is replayed from saved lists, not regenerated. Each list's lower mass increases while relative ranking worsens. No interval or physical-posterior rank certificate is obtained.

The new two-copy cut has 54 pair and 2 single contexts. Native joint128 and joint512 passes take 9.872 s and 24.636 s; BP guidance adds 52.062 s, 58,240,000 scalar edge entries and 0.378 s graph construction. The mixed BP/wide arms score 53,503/76,738 pairs in 2.046/2.927 s. Source/observer, extraction, one-copy, replay and rescore costs are separately preserved. No full receiver is run with the mixed scores and no population PUPE is claimed.

**Oracle localization, explicitly separate.** In the two inspected two-copy contexts, supplying the true XOR difference lets the conditional affine SCL128 return the true pair first. The memoryless difference guide and the difference marginal of the four-state BP beliefs at checkpoints 5/20/50 all miss the true XOR at widths 128 and 512. The original/fresh true-pair weights exceed the native pair128 listed masses by exp(122.02928)/exp(97.16346). Supplying a true companion has asymmetric outcomes: at width128 the original case still misses either unknown companion, while the fresh case recovers the second given the first but not the reverse; width512 recovers both original conditionals, but the fresh reverse still fails. None of these truth-conditioned lists is added to measured proposals.

For the noiseless sum, rank of the first/second cell checks plus the code rows on agreeing coordinates gives a zero-dimensional ordered sum fiber in both cases. Without cell checks the fiber dimension is one, the two swapped orders. This excludes an extra exact alias in these two instances, not worst-case aliases of the encoder. `oracle_observers.py` and its JSON under the verification folder reproduce these labelled calculations; an initial import-path error was fixed before any output was accepted.

**New algebra and next gate.** Report 9 AQ derives an ordered joint affine pair cell in 2b variables. A cross-user parity equation can make a channel-coordinate sum exactly zero, or double its prior variance, while leaving both user means zero. `paired_affine_moments` computes exact pair-sum mean/diagonal variance by character elimination and exact cell cardinality by rank, without a payload alphabet. Ten pair tests include exhaustive small moments, large integer masks and independently enumerated sum fibers. The next gate compares individual-user versus XOR-parity splitting of these relational cells, with exact source volumes and original physical scoring or explicit bounds. This is a local operation to investigate, not a full multiset state implementation. Gaussian moment likelihoods, omitted mass, outside users, unknown patterns and association remain unresolved.

**Artifacts and reproducibility.** Completed initial panels: `results/polar_cell_pair_bp_2026-11-05_{small,large}/` and `results/polar_cell_pair_mix_2026-11-05_{small,large,large128}/`. Prospective replication: `results/polar_cell_pair_replication_2026-11-05/`, including all source frames, eligible cuts, single/joint lists and the lossless list adapter. Fixed-BP follow-up: `results/polar_cell_pair_bp_2026-11-05_replication/` and `results/polar_cell_pair_mix_2026-11-05_replication/`. Final test, source/result/report hashes and PDF checks are in `results/polar_cell_pair_2026-11-05_verification/verification.json`. Preserve the executed snapshots: the final source additionally contains the checked relational-moment helper.

```bash
uv run python jobs/037_polar_tractable/diagnose_cell_pair_bp.py --source results/polar_cell_beam_2026-11-05_density_large --lists results/polar_cell_likelihood_2026-11-05_pair_large --out results/polar_cell_pair_bp_NEW --large
uv run python jobs/037_polar_tractable/diagnose_cell_pair_mix.py --source results/polar_cell_beam_2026-11-05_density_large --joint results/polar_cell_pair_bp_2026-11-05_large --singles results/polar_cell_likelihood_2026-11-05_large --out results/polar_cell_pair_mix_NEW --large --single-width 128
uv run python jobs/037_polar_tractable/replicate_cell_pair_mix.py --out results/polar_cell_pair_replication_NEW
```

For the fixed-BP follow-up point the BP driver at the replication `query_source` and `joint` folders and add `--reuse-wide`; then run the mixing driver with its `single` folder and `--single-width 128`. No production encoder/decoder or HPC job changed.

## Integral-code reference and adaptive output cuts: 5 November

**Scope.** Continue the fixed grouped-search goal with a bounded optimizer on the exact one-copy local objective from Entry AN. Report 9 AP derives the binary-circuit objective and the distinction between a maximum and a group partition; Report 10 records the local reference. `diagnose_cell_integer.py` is not a complete decoder. The small panel covers every one-copy query at the same three cuts; the large panel selects only the two queries in the true child, explicitly using an oracle context label. Truth never supplies a solver word, parity cut or objective. Other users retain the same Gaussian approximation.

**Formulation and controls.** Every XOR has its four triangle inequalities and binary variables; affine cell equations are extra XOR chains with fixed final bits. The leaf objective is linear in the original coded bits. Every supplied or returned incumbent is re-encoded and checked. All 512 native SCL words are rescored; their best cost supplies a feasible cutoff. SciPy 1.18.0 supplies no starting assignment, so a follow-up uses direct HiGHS 1.15.1 with the best SCL circuit assignment, both with and without presolve. These are exploratory solver/interface controls, not a version-matched ablation or hardware speed comparison. HiGHS is loaded via `uv run --with highspy==1.15.1`; no lockfile or production dependency changed.

**Small reference.** All 95 one-copy queries reach numerical optimality. Their maximum log weights agree with the already exhaustive lists within 1.1e-14; total solver time is 1.683 s, excluding setup and reused discovery. This is a check of maxima, not another complete receiver or improved group ranking.

**B100 reference.** Every integer call has a ten-second limit. The following table reports maximum-leaf log-weight upper bounds; more negative is tighter. A bound is not a word or partition estimate.

| Operation | Cell 8 upper bound | Cell 22 upper bound | New feasible word |
| --- | ---: | ---: | --- |
| SciPy cutoff-only | unavailable | unavailable | none |
| Direct feasible start, presolve on | -253.63368 | -253.81552 | none |
| Direct feasible start, presolve off | -253.89257 | -253.70988 | none |
| Initial exact-gate LP | -251.04180 | -251.11134 | none |
| Adaptive output-cut LP, last completed solve | -257.99827 | -257.65459 | none |

SciPy times out with no primal point or finite solver dual bound; its recorded fallback is the explicit independent-symbol upper bound, never a solver certificate. Direct starts preserve the existing words and report zero completed branch nodes at timeout. Each call takes about 10.0–10.1 s locally, plus setup. The two circuits have 1,770/2,010 binary variables and 6,732/7,692 XOR inequalities before the objective cutoff. The retained best leaf scores are -284.53967/-325.65344; the missing true word in cell 22 has score -297.88705. No optimizer finds or excludes that better word. All physical input hashes match the original frozen queries. Costs exclude the original SCL discovery and are not throughput measurements; some independent controls ran concurrently.

**Adaptive algebraic cuts.** Relax the circuit to [0,1], choose the most integral output coordinates first as a generator basis, and eliminate them with the affine cell equations. Each dependent output yields a parity equation of the original code. Find the nearest forbidden binary corner of each check and add its violated inequality. At most eight cut rounds and ten seconds of solve/cut work are allowed per query. Cell 8 adds 2,937 cuts and completes nine LP solves in 8.375 s, ending with 1,457 fractional circuit variables. Cell 22 adds 2,913 cuts and times out during its ninth LP solve after 10.018 s; its last completed optimum has 1,655 fractional variables. Its incomplete solve supplies no new bound. Setup costs another 0.013 s per query. These cuts preserve the exact integral code, but this particular basis schedule does not exhaust all useful cuts. Adaptive polar LP decoding has established prior art: [Taranalli and Siegel](https://arxiv.org/abs/1403.7851). The solver interface follows the [HiGHS Python API](https://ergo-code.github.io/HiGHS/stable/interfaces/python/example-py/).

**Implementation correction.** The initial adaptive attempt stopped before producing a query result because NumPy integer output indices caused bit-mask shifts above 63 to overflow. Python-integer shifts and an independent Nc512 parity-check regression fix it. The failed folder has an explicit failure record; only the completed `adaptive_v2` panel is research evidence. This was an implementation error, not a model failure.

**Interpretation and next gate.** Park the specified one-code optimization schedules. Even a solved maximum would not calibrate group mass: the unlisted contribution can be as large as the number of remaining words times its maximum weight. Next test coupled two-code messages with the exact summed-channel factor and both CRC/polar constraints active, comparing against the existing same-cell joint SCL/XOR controls. Start with finite exact checks, then the previously identified missing-pair witness; original likelihoods, full source volumes and all pair/graph/list work remain mandatory. Other users and wrong-pattern alternatives still need explicit treatment. The independent exact-local B14 retention failures remain open.

Artifacts: `results/polar_cell_integer_2026-11-05_{small,large,warm,warm_no_presolve,adaptive_v2}/`, each with completion markers, source snapshots and input hashes. The failed initial adaptive folder is separate. Verification and the adaptive replay driver are under `results/polar_cell_integer_2026-11-05_verification/`. Reproduce into fresh destinations:

```bash
uv run python jobs/037_polar_tractable/diagnose_cell_integer.py --source results/polar_cell_beam_2026-11-05_density_large --lists results/polar_cell_likelihood_2026-11-05_large --out results/polar_cell_integer_NEW --large --seconds 10 --selection true-child
uv run --with highspy==1.15.1 python jobs/037_polar_tractable/diagnose_cell_integer.py --source results/polar_cell_beam_2026-11-05_density_large --lists results/polar_cell_likelihood_2026-11-05_large --out results/polar_cell_integer_warm_NEW --large --seconds 10 --selection true-child --engine highs-start
uv run python results/polar_cell_integer_2026-11-05_verification/adaptive_replay.py results/polar_cell_integer_adaptive_NEW
```

For the no-presolve control add `--no-presolve`; for the small panel use the small source/list folders, omit `--large`, and set `--selection all --seconds 2`. The focused verification suite includes all eight integer/cut tests, including the explicit warm-start test. Report builds and changed-page visual checks are recorded with final file hashes in the verification manifest.

## Whole-constraint discovery and equivalent orders: 5 November

**Scope.** Continue the grouped-search goal at exactly the affine-cell query contexts frozen in the earlier likelihood study. The three small cuts and one B100 cut are selected failure diagnostics, not held-out frames or complete receiver runs. Truth labels the cut and evaluates returned words; it does not enter a proposer or ranking. The encoder, candidate children, source volumes, original local likelihood and Gaussian outside continuation are fixed. Report 9 Entry AO holds the algebra; Report 10 describes the two unregistered local providers.

**BP control.** `diagnose_cell_bp.py` builds the exact polar/CRC XOR graph plus cell parity equations. Sum-product uses damping 0.5, finite LLR cap 30, and either 50 iterations with checkpoints 5/20/50 or 200 with checkpoints 50/100/200. Each checkpoint supplies an SCL128 guide and an affine-projected hard payload. Rescore every legal union word with the original LLRs. An alternate exact representation balances CRC XOR trees and reverses polar stages. Five finite tests include tree-exact marginals and independent small/large encoder checks; no claim of exact loopy beliefs is made. The initial proposal was tested before the two longer schedules; their exploratory design is saved separately.

**Equivalent-order control.** `diagnose_cell_permuted.py` permutes input/output tensor axes consistently, triangularizes the original affine input subspace, and forces dependent inputs as functions of earlier branch decisions. It tries every cyclic axis shift and reversal, giving six orders for Nc32 and ten for Nc512, each at SCL32. Deduplicate original payloads and sum original-channel leaf weights with the unchanged cell-size denominator. Upper mass bounds from different orders cover the same target and are intersected, not added. Four finite tests verify exact small-cell lists, metrics, singleton restrictions, native-order replay, upper/lower bounds, a large execution, and the CRC timing bound.

**Results.** All small variants preserve exact-local true-child ranks 28/35/36; the latter two remain outside W32. In the B100 true child, the native SCL512 list contains one of its two actual words. None of the following finds the other:

| Provider on all 76 one-copy contexts | True words in the true child | True-child rank | Extra proposal seconds | Union validation/scoring seconds |
| --- | --- | --- | --- | --- |
| Native SCL512 reference | 1/2 | 9 | reused | 1.01 |
| SCL512 union ordinary SCL2048 | 1/2 | 9 | 9.37–9.51 | 4.03–4.10 |
| SCL512 union native BP50 guidance | 1/2 | 9 | 5.10 | 1.28 |
| SCL512 union native BP200 guidance | 1/2 | 9 | 7.50 | 1.36 |
| SCL512 union alternate-graph BP200 | 1/2 | 9 | 7.94 | 1.06 |
| Ten-order SCL32 alone | 0/2 | 10 | 9.09 | 0.61 |
| SCL512 union ten-order SCL32 | 1/2 | 9 | 9.09 | 1.54 |

Timing is descriptive local execution, not a matched statistical speed claim. All extra arms exclude the reused original SCL512 discovery (previously recorded 3.065 s), and exclude extraction. BP graph building adds 0.03–0.10 s; permutation plans add 0.46 s. Ordinary wide-list timing is measured again inside each BP comparison. The ten-order arm builds 110 cell/order plans and executes 760 SCL calls with 81,646,496 recursive LLR entries. BP50/native200/alternate200 execute 18,746,700/74,986,800/103,760,400 edge-message updates plus 228 SCL128 calls each. Raw records include every pool, per-order word list, graph/checkpoint status, full-pass runtime and encoded-word counts. More legal words and a stable retained-group rank do not establish missing-mass coverage.

**Exact timing obstruction.** Before affine-cell conditioning, every CRC equation is in the row span of H=[C-transpose I], where [I C] generates the b+c unfrozen input code. A completed equation needs its whole support in the processed coordinates. Consequently no ordering can expose a CRC equation before the minimum nonzero dual-check weight. Exhaustive integer Gray-code enumeration and independent dense multiplication agree on all 255/65,535/65,535 nonzero checks for b=6/87/88. Minimum check weights are 2/30/30. The tested axis orders expose their first CRC-only checks at 6–7/84–88/84–89 unfrozen inputs. Additional cell equations and soft information from future constraints are separate; the bound does not prohibit either. This census is exponential in c, not in b, and is limited explicitly to c<=16.

**Exploratory observers.** After the initial BP50 failure, an oracle-labelled true-child audit finds 9/8 physical-guide reliable-basis disagreements for the two actual words. For the missing word native BP50/100/200 changes that count to 13/24/21; convergence of message changes is not correct-word discovery. A separate pilot conditions on the top two receiver-generated one-copy seeds in each orientation and runs SCL128 for the other copy. It still misses the difficult word even when the seed happens to be its correct companion. These selected-context observers do not define a receiver or tune a reported held-out result. Their JSON records are retained in the initial large BP folder.

**Decision.** Park these specified BP/permutation schedules on this failure. The next reference is a time-bounded integral optimization of the exact local code objective, with incumbent feasibility, objective/dual bounds and timeouts exposed. It is not a scalable receiver claim. Keep the independent B14 outside-continuation failures active; a better single-cell solver does not settle joint-state retention.

Artifacts: `results/polar_cell_bp_2026-11-05_{small,large,native_long,balanced_reverse_long}/`, the prospective `polar_cell_bp_2026-11-05_long_design.json`, and `results/polar_cell_permuted_2026-11-05_{small,large}/`. The large permutation folder holds the dual census and its final source snapshot. All panels have completion markers and source/input hashes. The final verification record, `results/polar_constraint_discovery_2026-11-05_verification/verification.json`, includes 34 focused passing tests, report builds and visual checks; `observers.py` replays the labelled observers exactly. Reproduce panels in fresh destinations:

```bash
uv run python jobs/037_polar_tractable/diagnose_cell_bp.py --source results/polar_cell_beam_2026-11-05_density_large --lists results/polar_cell_likelihood_2026-11-05_large --out results/polar_cell_bp_NEW --large
uv run python jobs/037_polar_tractable/diagnose_cell_bp.py --source results/polar_cell_beam_2026-11-05_density_large --lists results/polar_cell_likelihood_2026-11-05_large --out results/polar_cell_bp_long_NEW --large --iterations 200 --graph-variant balanced_reverse
uv run python jobs/037_polar_tractable/diagnose_cell_permuted.py --source results/polar_cell_beam_2026-11-05_density_large --lists results/polar_cell_likelihood_2026-11-05_large --out results/polar_cell_permuted_NEW --large
```

For the small panels replace density_large/likelihood_large with density_small/likelihood_small and omit --large. `crc_timing_audit(PolarCode(b,n,c))` and `input_plan` in the permutation driver reproduce the finite dual census and first-check profiles. BP/CRC message exchange and dynamic-frozen permutation decoding have established prior art, cited in Entry AO; this work establishes no generic novelty claim.

## Joint parity search and pre-CRC discovery failures: 4 November

**Question.** Can the implicit joint multiset beam exploit the fixed encoder's algebra to recover DEC-14's search cheaply, and where does the large-payload version fail? These diagnostics start from the unpeeled observation and retain the existing joint guide. No SIC initialization, transmitted pattern or payload is supplied to a measured search. They do not establish a complete B100 decoder or a population PUPE result. [Report 9 Entry AE](reports/09_polar_bayesian_approximations.tex) gives the derivations; [search/relaxation diagnostic](../jobs/037_polar_tractable/diagnose_joint_prefix.py) and [CRC diagnostic](../jobs/037_polar_tractable/diagnose_crc_constraints.py) own the implementations.

**Algebra.** The guide's character upper bound permits independently preferred signs, although the code constrains them jointly. If fixing a raw payload bit creates neither a constant character nor a collision between projected characters, both child bounds equal the parent bound for every observation. The original b87/CRC16/Nc512 generator has ten such initial splits; first grouping is at depth 11, then at 28, 51 and 72. The b88 generator first groups at depth 12. Adaptive parity splitting instead fixes a selected character q.v and exactly eliminates one variable. Choosing the strongest coefficient gives an immediate penalty of at least twice its magnitude on the disagreeing branch. The cells still partition all messages, restore repeated-word count penalties at leaves and use the same final physical multiset weights. This changes search coordinates, not the guide or the encoder.

**Fixed small panel.** Four archived B14/K26 original-balanced IID frames, width32: seed3202/4dB frames0,2 and seed3203/4,10dB frame0. Input hashes and output actions match archived DEC-14. A separate validation compares all 104 intermediate top-32 rankings and scores between coordinate rules. All agree. Exactness here concerns the specified guide in exact arithmetic; float64 tests are not an interval certificate or a full posterior guarantee.

| Frame (seed, dB, index) | Raw-bit nodes | Parity nodes | Raw/parity seconds | Missed copies, both |
|---|---:|---:|---:|---:|
| 3202, 4, 0 | 242,052 | 164,526 | 3.717 / 3.137 | 0 |
| 3202, 4, 2 | 431,929 | 283,745 | 6.252 / 5.064 | 18 |
| 3203, 4, 0 | 361,541 | 238,370 | 5.287 / 4.233 | 1 |
| 3203, 10, 0 | 179,160 | 122,678 | 2.664 / 2.207 | 0 |

Total node removals decrease 33.37%; measured time decreases 18.30%. Timing is local, single-threaded, with both rules in the same process and other local work possible; it is not a controlled hardware benchmark. The hard frame's 18 errors persist because continuation/pruning is unchanged. The maximum live coefficient-key counts across frames are 391,790 raw and 331,431 parity; these counts exclude Python object overhead and are not RSS.

**Large first-extension probes.** A separate synthetic balanced bank, seed4501, frames0–1: B100/K100/b87/Nc512/CRC16/P8192/n30000, physical Eb/N0=.5dB, IID, known K/noise, width32. Each raw/parity search is capped at 4,000 popped nodes and four million live coefficient keys. All four searches reach the node cap with zero leaves, in 1.22–1.48 seconds. This is an unresolved query, never a decoder output. Root coefficients occupy 32 MiB per parent; the base placement/amplitude arrays occupy another 64 MiB. With 32 parents the current simultaneous root arrays alone would be 1 GiB, before heaps and other arrays. Raw and parity peak live key counts are 1,048,576 and at most 1,931,498 here. Adaptive coordinates do not by themselves settle tractability.

**Exploratory bound follow-up on those same observations.** A violated parity check forces loss at least twice its smallest coefficient magnitude. Summing this penalty over disjoint violated checks is a valid upper-bound tightening; greedy packing is not optimal. Pair-XOR enumeration finds all three length-three and 381 length-four dependencies among the 511 nonconstant generator rows. Their rank is 192, versus the full dependency dimension424. All characters are covered, but many independent constraints are absent. Against a valid top-32 threshold supplied by SCL128 plus order-one/budget32 basis candidates on the top105 weighted-bound patterns, the tightened bound leaves all8192 roots unresolved on both frames. Bound construction takes6.65/6.72s in this simple implementation; candidate discovery/scoring takes2.16/2.18s. These measured costs include all-pattern coefficient work, not an oracle pattern shortcut.

The supplied pools have3,379/3,378 IDs and19/18 true words, all from SCL. Their best32 retain all those true words. Separately evaluating truth shows71/74 additional true IDs outside these pools score above the supplied32nd threshold. This is a discovery gap relative to the supplied pool, **not** a claim that those IDs belong to the unknown global top32.

A second fixed follow-up uses the full sparse polar butterfly and CRC XOR-chain relaxation, with1,654 variables,6,268 inequalities and18,804 nonzeros; construction takes.006s. Integral feasible points encode exactly the original code. Select the top four independent-sign-bound patterns plus the highest-score supplied-word pattern, if different: four/five roots across the two frames. All nine LPs solve to numerical optimality, take.128–.265s each, remain fractional in1,207–1,264 variables, and have bounds1.473–1.576 versus supplied thresholds.883/.868. None rules out its root. This is the local XOR polytope, **not** the exact codeword convex hull; neither adaptive cuts nor the LP family is ruled out. Sparse polar LPs and stronger adaptive cuts are established prior art. [Taranalli and Siegel](https://arxiv.org/abs/1403.7851)

**A cheap CRC change exposes an earlier failure.** In this encoder's SC order all payload bits precede all appended CRC bits. Force each CRC bit to its already-known linear payload function instead of branching freely and filtering at the end. This is dynamic freezing, an established method. The constrained list contains every native CRC survivor at the same width but cannot restore a payload pruned before the last payload decision. [Trifonov and Miloslavskaya](https://arxiv.org/abs/1307.2352)

On the same105 patterns at list128, native SCL returns19/18 IDs, all true. Dynamic CRC returns13,440 valid IDs per frame, with exactly the same19/18 true words and the same true-word count in its best32. The screens cover77/86 true copies; **58/68 covered true copies are already absent before CRC processing**, while23/14 have unqueried patterns. Discovery plus physical candidate scoring takes1.32/1.34s native versus3.32/3.55s constrained. The latter includes re-encoding its much larger pool. Always-valid outputs cannot use CRC as an acceptance/detection test. No encoder, production decoder or historical control is changed.

**Decision.** Retain the coordinate improvement as an exact-guide implementation result. Do not broaden the tested short-check/LP or forced-CRC variants without a new reason: neither closes the large-payload gap. The next focused joint experiment should retain alternative **partial payloads** across a small group of hypothesized overlapping patterns, allowing physical inter-user evidence to influence pruning before full words are generated. Begin with the existing B14 first-loss cuts and then the covered-pattern B100 failures. Include receiver-generated wrong-pattern hypotheses; any supplied-pattern experiment is an oracle diagnostic. Compare against the same-width ordinary whole-word beam and an equally costed larger list, and charge all group choices, prefix states, continuations and contexts. Preserve the distinct continuation failure: perfect discovery under the old guide already leaves the B14 hard frame at18 misses. This is a next discriminator, not a selected scalable construction or a novelty claim.

A concrete state for that next test is an occupancy vector over a disjoint partition of affine message cells. Its IID prior is K! times the product of p_C^m_C/m_C!, where p_C is the exact cell volume fraction. Splitting an occupied fixed-pattern cell by an independent parity gives m+1 branches with binomial prior probabilities, and resolves the aggregate parity sign 2t−m without identifying individual messages. The observation weight remains the expectation of the **full sum likelihood**, retaining cross-user terms. Report 9 derives this connection to its existing Entries I/P; a three-user finite check includes repeats. Computing that expectation, searching unknown pattern counts and retaining enough branches are still unresolved costs. Most active patterns here have occupancy one, so symmetry alone is not a scaling explanation.

Artifacts: `results/polar_joint_prefix_2026-11-04/` holds prospective designs, exploratory follow-up freezes, all source versions, JSONL records, structural profiles, summary and104-depth validation. The original two drivers failed to serialize a NumPy boolean before writing any row; `design_initial.json` and the original source are retained. Casting that flag to Python bool fixed output only; each panel was rerun once. No incomplete or failed row is counted as completed evidence. Nine focused tests verify affine partitions/reconstruction, exhaustive multiset ranking with repeats, cap reporting, short-check bounds, raw-prefix plateaus, sparse factor encoding, constrained-SCL likelihoods/list containment, and exact affine-occupancy split weights with repeats. Reproduce in a fresh directory:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
out=results/polar_joint_prefix_NEW
job=jobs/037_polar_tractable
uv run python -m unittest tests.polar_joint_prefix_test
uv run python "$job/diagnose_joint_prefix.py" --out "$out" --study small
uv run python "$job/diagnose_joint_prefix.py" --out "$out" --study large --seed 4501 --frames 2 --nodes 4000
uv run python "$job/diagnose_joint_prefix.py" --out "$out" --study constraints --seed 4501 --frames 2
uv run python "$job/diagnose_joint_prefix.py" --out "$out" --study factor_lp --seed 4501 --frames 2
uv run python "$job/diagnose_crc_constraints.py" --out "$out" --seed 4501 --frames 2
```

## B100 cancellation rollback and wider polar lists

We tested whether revisiting a doubtful SIC cancellation can discover a transmitted word that is absent from a search on the terminal residual. The primary comparison uses 128 fresh frames on eight independent synthetic placement banks (4101–4108), 16 frames per bank. The physical model has B100, K100, P8192, b87, Nc512, CRC16, n30000, unit column energy, KL balancing and real Gaussian noise at physical Eb/N0 = 0.5 dB. The IID count loss and known K/noise contract apply throughout. The decoder never receives the active patterns, messages or labels. The source-audited starting receiver uses a top-(remaining+5) pattern screen, parallel CRC-SCL128/SIC and a 30-round cap. One earlier B100 frame independently reproduces the native observation hash, round additions, matched copies and 667 polar calls. The published-method reference uses a different energy construction. [Ozates, Kazemi and Duman](https://doi.org/10.1109/LWC.2024.3359270)

**Fixed comparison.** For terminal residual r, removing an accepted unit word u increases the squared residual by $1+2\langle r,\phi_u\rangle$. Rank accepted words by increasing removal cost. Probe 16 patterns on each of four residuals, releasing neither word, either of the two weakest, or both. Compare with searching 64 distinct patterns at SCL128 on the unchanged residual, 16 at SCL512, and a timed SCL512 search using the shorter and longer whole-call prefixes around rollback's measured discovery time. The timed prefix can vary when reproduced. Conditional on the proposed word IDs, every arm uses the same readout. Two weak accepts are provisional. For residual count h ≤ 6 and at least h distinct candidates, enumerate all size-h multisets over up to ten generated words, including repeated words, and allocate posterior count tails using the total multiplicity factorial. Otherwise preserve the native decisions and append only positive physical count-weight increments within the output budget. The distinct-candidate trigger is a conservative receiver policy. It does not change the IID source. The search also includes native valid alternatives, queried trusted words, and a trusted repeat when its single-copy insertion improves the count weight. Ten words and six residual copies permit at most 5,005 states. The completed finite readout is conditional on the supplied states. [Receiver](../jobs/037_polar_tractable/rollback_rescue.py) · [Paired and oracle audit](../jobs/037_polar_tractable/audit_rollback.py)

**Confirmatory comparison.** An interim look at 26 frames from banks 4101–4102 motivated a stronger control. Freeze four equal-work SCL512 receivers, each making four eight-pattern searches, with all frames processed even if the native output fills K. Static search keeps the residual fixed. Progressive search feeds each batch's count action into the next residual. After a stalled batch, the rollback versions can add back one or two accepted waveforms. One uses a fixed correlation cutoff of minus three nominal residual-noise standard deviations and one always releases the weakest eligible words. The cutoff is a proposal heuristic. Each arm skips patterns it has already queried at the same effective count state. At K100 the four full pattern scans visit 16,777,216 pattern-coordinate entries per frame. All calls use the same local CRC16/polar-512 information set. The procedural geometry stores 8192 × 512 indices and the same number of amplitudes. There is no full-message alphabet in this path. These fixed budgets can be costed at the tested dimensions without implying that the same accuracy transfers to arbitrary loads or codes. The primary contrast is gated rollback versus progressive continuation. Use 64 previously uninspected frames on banks 4105–4108 and 64 additional frames on four new banks 4301–4304. The 64 reused observations overlap the primary panel. Rotate the arm order within each bank. A separate plain hard-SIC control on the four new banks keeps its accepted words, adds the first CRC-valid new word per tested pattern and stops when it fills K, under the same 32-call ceiling. [Four matched receivers](../jobs/037_polar_tractable/rollback_progressive.py) · [Hard-decision control](../jobs/037_polar_tractable/rollback_hard_control.py)

**Independent replication.** The confirmation selected the simpler policy that releases weak cancellations after a stall without applying the three-standard-deviation cutoff. Freeze that policy and the progressive control on 16 new banks (4401–4416), 16 frames per bank. Both always make 32 SCL512 calls, including on filled native outputs. The source, sample size, whole-call budget, selection criterion and stopping rule were frozen before inspecting these 256 observations. This is a separate selection-aware replication. The same count-tail rule on each generated pool and the same search budgets apply. [Replication driver](../jobs/037_polar_tractable/replicate_rollback.py)

**What the multiset readout contributes.** On the original eight-bank progressive panel, keep the discovered states and replace posterior-tail allocation with the highest-weight complete multiset. Check every batch, since a different intermediate decision can change later discoveries. When any batch differs, rerun the full alternative along its own residual trajectory. The partial, additive action is identical in both arms. This ablation distinguishes the value of generating competing count explanations from the value of marginalizing over those retained explanations. [Readout audit](../jobs/037_polar_tractable/rollback_readout_audit.py)

**Oracle interpretation.** Write the terminal residual as noise plus the signal of unmatched true copies minus the signal of false cancelled copies. For each missed word, reveal its pattern and run the same CRC-SCL128 list on the actual residual, all false cancellations undone, all other missing users removed, or both corrections. Using the same physical variance for all four isolates changes in the waveform. Ordinary SIC and rescue use their declared interference variance. These supplied-pattern, supplied-word tests diagnose the decoder and give it information unavailable to every measured receiver. A separate control holds the queried patterns and branch variance fixed while reverting each rollback residual. For a set C of all full IDs seen by an arm, the sum of true counts outside C is an exact per-frame lower bound on misses for actions supported there. Truth enters only these diagnostics and the final loss.

**Decision rule and uncertainty.** The agent-selected, predeclared material improvement is half a copy per 100 users per frame (0.5 percentage point absolute count-PUPE) versus a comparable unchanged-residual receiver. For a paired contrast, compute each bank's mean difference and report a two-sided 95% Student t interval across bank means. These are approximate intervals with few independent banks. Frame-level wins, ties, losses, separate transfer panels and candidate-coverage bounds are available in the summaries. Timing is local wall time in the same processes with numerical libraries single-threaded and other local workers running. Total receiver time includes native SIC. These times exclude the shared geometry construction, frame generation, artifact I/O and oracle-only diagnostics. Geometry construction is amortized across frames and was not timed separately; this is receiver execution time after the bank is available. The placement and amplitude arrays alone occupy 64 MiB at these dimensions, with additional working arrays and polar-list memory.

### Measured outcomes

Each entry is missed transmitted copies under the known-K count loss. Pairs of arms in a column share exactly the same observations. The transfer columns use four banks and eight frames per bank.

| One-pass receiver after native SIC | K100, 0.5 dB, 12,800 copies | K50, 0.5 dB, 1,600 copies | K100, 0 dB, 3,200 copies |
|---|---:|---:|---:|
| Native CRC-SCL128/SIC | 686 | 32 | 2,317 |
| 64 unchanged-residual SCL128 calls | 634 | 29 | 2,317 |
| 64 SCL128 calls across four rollback branches | 571 | 25 | 2,305 |
| 16 unchanged-residual SCL512 calls | 565 | 20 | 2,273 |
| SCL512 within rollback's discovery time | **548** | **20** | **2,258** |
| SCL512 with the next whole call | 547 | 20 | 2,257 |

At the main condition, rollback exposes 115 previously unseen correct copies and five new false IDs. The 64-call unchanged arm exposes 49 and 13. Holding patterns and branch variance fixed while reverting the residual removes 83 correct IDs from coverage and introduces zero correct IDs exclusive to the counterfactual. Physical waveform changes therefore explain part of the gain. The wider time-matched search exposes 135 previously unseen correct copies. Even perfect selection from rollback's complete ID pool would miss 566, exceeding the wider receiver's actual 548. The rollback advantage over wide search is −0.180 percentage points (paired 95% bank interval −0.404 to +0.045). Mean incremental times are 1.19 and 1.17 seconds, respectively, on top of 8.31 seconds for the common native stage. The timed wider arm made 3,165 extra calls across the panel against rollback's 8,192. Raw call counts across different list widths measure different work.

Of the 686 K100 misses, with their patterns supplied SCL128 finds 76 on the actual residual, 192 after undoing all false cancellations, 428 after removing the other missing true users while retaining false cancellations, and 532 on their isolated waveforms plus actual noise. Of 123 false native words, 91 rank among the two weakest cancellations on their respective frames. At 0 dB the corresponding four hit counts are 65/80/2,075/2,099 out of 2,317. Much earlier discovery is needed on those high-residual-load frames. At K50 the four counts are 3/5/9/10 out of 32. The isolated list512 finds 20/32. These figures apply to the selected receiver and noise realizations.

| Four batches of eight SCL512 calls at K100, 0.5 dB | Misses / 12,800 | False output copies | New correct IDs | Mean extra seconds |
|---|---:|---:|---:|---:|
| Static widened search | 492 | 153 | 141 | 1.547 |
| Progressive residual | 453 | 141 | 181 | 1.546 |
| Progressive plus thresholded rollback on stall | 415 | 122 | 220 | 1.543 |
| Progressive plus rollback on stall | **399** | **110** | **238** | **1.545** |

Native SIC missed 638 copies on this panel. Every listed arm uses 4,096 additional calls in total, and the native stage takes a mean 9.66 seconds. Progressive cancellation saves 39 copies against a static search. Thresholded rollback saves another 38, or 0.297 pp (95% interval 0.183–0.411). Dropping the three-sigma condition while keeping the stall condition saves 54, or 0.422 pp (0.246–0.598), against progressive search. It improves 49 frames, ties 71 and worsens eight. Its list contains 78 true IDs absent from progressive search and loses 21 true IDs present there. In the 92 frames with at least one wrong native cancellation it saves 59 copies. In the 36 frames with all native cancellations correct it loses five. This split uses truth after decoding. The prospective replication below tests the selected policy.

**Count readout.** Replacing retained-law count-tail allocation with the highest-weight complete multiset gives the same decisions in all 512 batches and all 128 final outputs. In the 267 enumerated batches the largest retained state has probability at least 0.763, which puts each of its selected copy tails above one half and each unselected tail below one half. The other 245 batches use the common partial action. This is finite-list evidence for choosing among alternative count explanations. It supplies no evidence that full posterior-tail computation improves this implementation's PUPE. Separately, on the 64 new-bank frames simple hard-commit widened SIC misses 272 copies versus native 361. Applying multiset readout only after the hard trajectory saves one further copy. Progressive search with thresholded rollback misses 243. Hard commit uses 1,253 additional calls and 1.00 mean extra seconds, against 2,048 calls for each full progressive arm. These two costs should accompany any accuracy comparison.


**Independent replication of rollback on stall.** On 256 new K100 frames, native SIC missed 1,239 of 25,600 copies. Progressive SCL512 missed 837 (3.270%) and the same receiver with rollback on stall missed 757 (2.957%). The paired difference is 80 copies or 0.3125 pp (95% bank interval 0.213–0.412). It improves 73 frames, ties 174 and worsens 9, with positive differences on 16 of 16 banks. The upper endpoint is below the 0.5 pp threshold selected by the agent before the experiment. Both arms make 8,192 additional SCL512 calls and the same number of bank scans. Mean extra wall time is 1.521/1.525 seconds and total receiver time is 11.619/11.623 seconds for progressive/rollback. Their false-output counts are 281/246. Rollback was exercised on 214 of 256 frames and supplied 105 true IDs absent from progressive search, while losing 22 IDs that progressive search found.

The replication split by native cancellation correctness uses oracle labels after decoding. On the 157 frames with at least one false native cancellation, the progressive/rollback totals are 695/617 misses. On the 99 other frames they are 142/140. These conditional totals are descriptive and cannot be used as a deployment trigger. The oracle miss floors using every generated full ID are 826/743. Consequently, only 14 of the 757 remaining rollback misses can possibly be repaired by changing the count decision on these same IDs. This bound allows an oracle to select from every generated ID, including candidates discarded by the ten-word shortlist; a richer readout cannot remove the discovery deficit. [Per-bank contrasts, timing and outputs](../results/polar_rollback_B100_2026-11-03/summary.json) · [Paired effect plot](../results/polar_rollback_B100_2026-11-03/paired_rollback_effects.png)

**Research decision.** Retain the frozen wide-list progressive receiver with rollback on stalled batches for the B100/K100 balanced benchmark. The single-pass four-branch SCL128 receiver loses the matched-time comparison. The replicated gain is below the predeclared 0.5 pp threshold, so it supports a modest receiver refinement rather than the larger improvement sought. Park further posterior-tail or fixed-pool multiset optimization for this receiver at this operating point: the readout ablation and candidate-coverage bound leave little measured headroom. This decision does not exclude a different discovery mechanism or establish an impossibility theorem. The K50 and 0 dB transfer panels test the earlier one-pass receiver; the selected progressive rollback policy has only been measured at K100/0.5 dB. A publication comparison needs matched energy, physical noise, native receiver settings and work across an Eb/N0 grid. Adaptive CRC-aided polar-list search itself has established single-user prior art. [Li, Shen and Tse](https://arxiv.org/abs/1208.3091)

**Post-hoc candidate-stage audit, 4 November.** Among the 743 transmitted copies absent from every generated ID in the independent rollback panel, 394 have no query of their true placement pattern during the extra 32-call rescue stage, while 349 have that pattern queried without producing their true payload. The query-count histogram for these unavailable copies is 0:394, 1:30, 2:18, 3:175, 4:126. The pattern prefix is the leading 13 bits of each 100-bit label. Native-stage pattern queries were not saved, so the 394 must not be described as never queried anywhere in the receiver. These are retrospective truth-labelled diagnostics, with no new decoding run or tuning. The summarizer now verifies and records the split. It motivates separate pattern-screen and payload/residual diagnostics; it does not prove that querying an omitted pattern on its current residual will recover the word.

**Prior-art positioning, 4 November.** Progressive residual feedback is already part of the ODMA receiver above. Adaptive polar list widening is established in [Li, Shen and Tse](https://arxiv.org/abs/1208.3091); revisiting pruned polar paths is established in [SCL-flip / shifted pruning](https://doi.org/10.3390/e24091210). Reliability-triggered alternative cancellation hypotheses and likelihood selection have precedents in [multi-feedback SIC](https://arxiv.org/abs/1302.5955) and [its recursive extension](https://arxiv.org/abs/1509.00645), in identified-user MIMO symbol detection. Those are different models and proposal objects, but prevent a broad novelty claim for revisiting unreliable cancellation decisions. This implementation changes the outer multiuser residual search and uses an unchanged SCL kernel. Its bounded waveform rollback and conditional count decision may support a specific receiver contribution; novelty of that exact combination has not been established by this targeted search. A stronger paper contribution needs an encoder-specific discovery mechanism or a robust matched accuracy/work advantage.

**Reproduce the panels.** The results, design freezes, source copies, input hashes, per-frame actions and oracle records are in `results/polar_rollback_B100_2026-11-03/`. Run from the repository root with a fresh output directory. The fixed-call arms are deterministic for this implementation. The clock-based arm uses the measured runtime on its host.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
out=results/polar_rollback_NEW
job=jobs/037_polar_tractable
mkdir "$out"
for s in {4101..4108} {4301..4304}; do uv run python "$job/rollback_frames.py" --out "$out" --seed "$s"; done
for s in {4101..4108}; do uv run python "$job/audit_rollback.py" --out "$out" --seed "$s"; done
for s in {4105..4108} {4301..4304}; do uv run python "$job/rollback_progressive.py" --out "$out" --seed "$s"; done
for s in {4105..4108} {4301..4304}; do uv run python "$job/rollback_readout_audit.py" --out "$out" --seed "$s"; done
for s in {4401..4416}; do uv run python "$job/replicate_rollback.py" --out "$out" --seed "$s"; done
for s in {4301..4304}; do uv run python "$job/rollback_hard_control.py" --out "$out" --seed "$s"; done
for s in {4201..4204}; do
    uv run python "$job/rollback_sensitivity.py" --out "$out" --seed "$s" --k 50 --db 0.5
    uv run python "$job/rollback_sensitivity.py" --out "$out" --seed "$s" --k 100 --db 0
done
uv run python "$job/summarize_rollback.py" --out "$out"
uv run python -m unittest tests.polar_rollback_test tests.polar_tractable_execution_test tests.pupe_metrics_test
```

The full receiver entry points replayed the saved one-pass and gated-progressive outputs on two physical B100 frames. The selected ungated-on-stall entry point additionally reproduced the input hash, complete count output and all four batch traces on replication frame 4401/0. An independent ordered-IID enumeration checks the restricted count action against maximum expected matching utility, including repeated trusted words. The short-output check preserves native copies and recovers a positive-weight repeat. Generated outputs remain local. No PBS submission is needed to reproduce these panels.


## Joint count refitting and B100 candidate discovery

The [refit diagnostic](../jobs/037_polar_tractable/diagnose_count_refit.py) asks whether the words a beam visits can explain the observation better when fitted together. The [B100 diagnostic](../jobs/037_polar_tractable/probe_count_candidates.py) asks whether two procedural front ends supply the words such a refit would need. Both use known K, IID full messages, the real GMAC and original CRC/polar signatures with balanced energies.

**B14 refit.** Fix the receiver's cached word IDs C and its reported count action. Build only their sparse columns. Starting from that action, take 128 accelerated projected least-squares steps on the nonnegative simplex of total mass K. Project once to integer counts of total K. From the beam action and the rounded proposal separately, take the best improving one-copy exchange within C, stopping at a local optimum or 2K exchanges. Return the endpoint with larger physical IID count weight, with ties resolved in favour of the beam-started walk. For a count vector a, its log weight up to a common constant is

\[
-\|y-\Phi_C a\|^2/(2\sigma^2)-\sum_w\log(a_w!).
\]

Every proposed move represents a complete multiset. The fractional solution supplies an initialization and has no posterior-mean interpretation. The physical rescore compares two supplied endpoints. It gives no global MAP or count-PUPE guarantee. Continuous joint fitting on a candidate set has established precedents in sparse inverse problems, and this repository already has a known-K integer projection and NNOMP. [Boyd, Schiebinger and Recht](https://arxiv.org/abs/1507.01562)

**Paired validation.** B14/K26, P256, b6, Nc32, n256, CRC8. Frames 12–19 of each of the three historical encoder seeds were specified before running the two-start test. They are separate from the 16-frame discovery and 48-frame screening panels. The codebooks and campaign aggregates were already known. Each SNR below has 24 frames, or 624 transmitted copies. The four archived reference receivers were paired by observation hash.

| Missed copies | 4 dB | 10 dB |
|---|---:|---:|
| D2 | 284 | 82 |
| Energy-aware ODMA adaptation | 479 | 352 |
| DEC-32 | 173 | 0 |
| DEC-14, explicit reference | 43 | 1 |
| DEC-26, basis beam width 32 | 182 | 9 |
| Same cache, exchanges from beam action alone | 163 | 2 |
| Same cache, rounded fractional fit alone | 149 | 5 |
| Same cache, both starts with exchanges and physical selection | **81** | **0** |
| Oracle copies missing from the width-32 cache | 20 | 0 |
| Basis beam width 1 with the same two-start refit | 379 | 250 |
| Oracle copies missing from the width-1 cache | 292 | 185 |

At 4 dB the paired seed totals change from 43/81/58 to 24/38/19. Sixteen frames improve and eight tie. At 10 dB five improve and nineteen tie. The width-32 initializer still costs 801 residual contexts and 205,056 pattern scores per frame. Median list sizes are 4,513 and 4,730 at the two SNRs. The additional local fit takes median .062/.061 seconds. At 4 dB it tests a median 1.07 million exchange entries across both starts. The sparse column matrix costs 1.29–2.52 MB in this cell, plus cached Gram columns, the gain table and the search's own cache. In a separate same-process replay all 48 width-32 decisions and caches reproduced. Width one uses 26 contexts. Its median discovery-plus-refit time is .053/.052 seconds, against .701/.703 for width-32 discovery alone on the same local replay. These timings are descriptive. The cheaper list loses too many words. The width-32 refit's extra work still needs a controlled budget comparison.

On the earlier character-screen panel the two-start method gives 84/1 misses versus 143/21. On the selected 18-miss ranked failure its chosen action still misses 18. That refit starts from the *reported action*, which differs by four copies from the first retained configuration used by the tagged-barrier experiment. The latter is the strict one-slot likelihood optimum. The 183-word cache excludes seven true copies altogether.

**B100 discovery.** Four fresh IID observations at each of K50/P4096/b88 and K100/P8192/b87, one synthetic placement seed 3201 per bank, Nc512, CRC16, n30000, unit word energy, physical Eb/N0 = 0.5 dB. The diagnostic uses the local generator and KL-balanced energies. The comparison is internal to this physical setup. The published ODMA receiver supplies the pattern-ranking, CRC-SCL and SIC design. [Ozates, Kazemi and Duman](https://doi.org/10.1109/LWC.2024.3359270)

| Transmitted copies covered | K50, 200 copies | K100, 400 copies |
|---|---:|---:|
| True pattern in the first K+5 pattern screen | 189 | 319 |
| First-pass basis mode and every single flip | 0 | 0 |
| Same basis list with oracle true patterns | 0 | 0 |
| First-pass CRC-SCL128, actual screen | 131 | 62 |
| First-pass CRC-SCL128, oracle true patterns | 134 | 68 |
| Balanced native-style parallel SIC, final matched copies | 197 | 390 |
| Every CRC-valid word seen along that SIC path, oracle coverage | 197 | 390 |
| Every surviving path's payload re-encoded with its proper CRC, oracle coverage | 197 | 390 |

The first-pass screen and inner lists share the same observation and Gaussian interference variance. The all-single-flip test includes all 88 or 89 candidates per supplied pattern, covering the configured 32-candidate list. The SIC replay caps at 30 rounds, selects the first CRC-valid word per tested pattern and subtracts them in parallel. Its monitoring pass runs the identical information-bit tree with the CRC filter exposed, checks the legal subset against native SCL, and re-encodes each distinct surviving payload to form a legal full word. The shadow lists have no influence on cancellation. Across K100's four frames this costs 2,597 SCL queries and 327,678 additional candidate scores. Even the full per-frame unions of 49,871–67,302 unique IDs have zero extra correct copies. For any output supported in C, the copies outside C are an exact lower bound on realized missed copies. This oracle bound rules out improving the *observed* native matching score by reranking these frozen lists. It leaves open other search trajectories and other observations.

**Terminal oracle.** With the final residual and the true pattern supplied, CRC-SCL128 recovers 0/3 of the K50 misses and 1/10 of the K100 misses. With the true pattern and the exact noise plus the target word alone, recovery is 0/3 and 7/10. This second oracle both removes all other true messages and undoes any false cancellations. At K50 every missed pattern ranks first in its terminal residual. At K100 one miss ranks 14th and is decodable without any interference correction if its pattern is supplied. Three of the ten misses fall outside the top (remaining+5) terminal screen, counting a hypothetical extra screen on the frame that filled its output. The 7/10 is a diagnostic of the existing SCL rule with privileged information. It does not give an achievable repair rate. The three single-user failures at K50 motivate a separate equal-budget polar-list control on a larger panel.

**Reproduction.** Use new output directory names for each command. The local result directories with the same stems ending in `2026-11-03` contain the actual manifests, source snapshots and per-frame outputs.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
uv run python jobs/037_polar_tractable/diagnose_count_refit.py --out results/polar_count_refit_NEW
uv run python jobs/037_polar_tractable/diagnose_count_refit.py --polish --out results/polar_count_refit_polish_NEW
uv run python jobs/037_polar_tractable/diagnose_count_refit.py --thin --out results/polar_count_refit_thin_NEW
uv run python jobs/037_polar_tractable/probe_count_candidates.py --out results/polar_count_candidates_B100_NEW
uv run python jobs/037_polar_tractable/probe_count_candidates.py --terminal --out results/polar_count_terminal_B100_NEW
```

Independent checks compared all 49,152 regenerated B14 columns with the three archived matrices, and compared the proposed one-swap step with explicit legal moves in 40 small repeated-count controls. No campaign decoder or PBS default was modified.

## Shared exact-reference fixtures

| Label | Fixed construction and source/observation contract |
|---|---|
| Tiny polar | B4=Bp2+Bc2, P4/V4/M16, Nc8/CRC4/n12, placement 3217, deterministic balanced energies. K3, IID and distinct. Exact count states: 816 IID / 560 distinct. |
| Tiny paired panel | Tiny polar; sigma²=.05,.3,1; observation seeds 0,1,2,3 with RNG 9100+seed. Truth and standardized noise are paired across variances: 24 observations. |
| Research banks | B12/B14, Bc6/V64/Nc32/CRC8/n256, P64/P256, seeds 3201–3203. Structural certificates/censuses only in the exact study; no full-bank exact posterior. |

Coverage alone does not establish balance feasibility: the prescribed solver must converge. No silent
support repair, fallback energies or decoder-dependent bank selection is permitted.

## Sum geometry, repair and affine inference: Reports 7–11

The [sum-geometry check](../tests/polar_sum_geometry_checks.py) follows the six-bit first-alias finding.
It is a finite mathematical/geometry audit, with no production decoder changes or PUPE simulations.

```bash
uv run python -m tests.polar_sum_geometry_checks \
  --output results/polar_sum_geometry_2026-10-29/checks.json
```

The output is generated and ignored by git. The script asserts the following independently of the
older Report-7 test; integer equalities/cover checks are distinct from floating distance checks.

| Question | Certificate / observation | Limit |
|---|---|---|
| What causes the first aliases? | Full 766,480-multiset K4 census equals the actual affine-class members: 392 pairs + 12 four-member classes; 52/651 planes deficient, 58 missing character flats, 464 pairwise equalities. | Complete only for this six-bit fixture and K4; K3 separately exhausts 45,760 states. |
| Is the threshold universal? | A four-bit, ten-row linear sign code has 136 unique pairs but a triple alias. CRC0 has 32 complementary pair aliases. No quadratic-complete character basis exists in the selected CRC8 generator. | General linear-code counterexample, not a second polar-family theorem. |
| How many new characters are needed? | All 1,623,160 six-subsets hit at most 55/58 flats; seven-row witness 8/13/19/52/60/61/63 hits all. Best three-row coverage is 40/58, achieved by 8/20/61. | Preserving old distinct rows avoids new aliases; deleting them needs another census. Cover discovery is exponential. |
| What does the three-row replacement change? | 144 ambiguous pairs/288 multisets remain; minimum Hamming distance stays 12. Known-pattern K2 minimum squared distances improve from 1/.801428 to 1.5/1.271657, uniform/balanced. | Same B12/seed3201/pattern0 placements and energies; receiver compatibility and full-system PUPE untested. |
| Does balance improve every noisy comparison? | All 2,162,160 K2 comparisons on that reference pattern: 982,704 distances increase, 1,179,456 decrease; minimum 1 → .801428. Direct Gaussian and grouped-character likelihoods agree. | A conditional counterexample, not a bank-wide distance or risk ranking. |
| Can overlap change the conclusion? | A distinct-support four-pattern rectangle aliases under uniform balance; another balanced allocation separates it. | Same-pattern positive-energy kernel invariance does not extend to mixed patterns. |
| Can inference keep identity without a full alphabet? | Affine-orbit signal equality, exact tails, slot-selection/factorial balance and a 100-bit nullspace control; sparse-Walsh bin identity with repeated counts and noise variance. | Local operations only; no discovery/mixing or complete scalable decoder guarantee. |
| When may near aliases be merged? | Twenty finite Gaussian groups check the conditional likelihood-range/TV bound. | Group discovery, radius certificate, group evidence and global count allocation remain separate costs. |

The character-distance identity's maximum discrepancy is below 8e-15. Runtime is a local diagnostic
cost, recorded in the JSON (about six seconds in the initial run), not a decoder timing claim. The
full pair-distance calculation materializes a 2080-by-2080 array; the four-user census materializes
all 766,480 states. Report 7 owns exact classification/source frequency, Report 8 owns distances and
modified signatures, and Report 9 Entries K and AD give near-alias error and the local operation and costs.

## External-synthesis controls: screen, MH and payload generator gate

The one-line variant register in [CURRENT_STATE](CURRENT_STATE.md#variant-status-register--update-with-every-research-handover)
owns current decisions. The [tractability log](logs/POLAR_TRACTABILITY_LOG.md) records corrections to the
external synthesis; Reports 8/11 own the validated generator, screen and MH algebra.

```bash
uv run python -m unittest tests.polar_tractable_test
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run python jobs/037_polar_tractable/diagnose_beam.py --frames 2 --out jobs/037_polar_tractable/results_diagnostic_gemini_new
```

Verified evidence is in `jobs/037_polar_tractable/results_diagnostic_gemini_2026-10-30_v2/results.json`.
This is an isolated diagnostic using frozen common runtime, not another DEC identifier/HPC array.
Four declared physical frames: first two B14/seed3201/K26 at 4 and 10dB. Four raw/character-screen,
pattern8/16 and width32/64 controls are compared; the raw8/W32 arm replays all four original beam decisions. The explicit best-parent
oracle costs K*M word scores and an n*M matrix per beam run; its information never guides the receiver.
Mean two-frame PUPE at 4dB is 46.15/36.54/19.23/36.54%; at 10dB 25/1.92/1.92/0%. No population ranking
follows. Two additional original/excluded-self SCL-chain comparisons at 10dB yield zero changes in all
four executions, unchanged 50%/0% PUPE, despite eliminating 115/118 self proposals. Original and excluded
kernels are exact-invariant; finite exploration is unproved. Internal proposal draws and all repeated
contexts are included, with no unmeasured speed claim.

The same artifact records full nonzero-difference pair-rank checks for CRC8 fixtures
(b,Nc)=(6,32),(8,32),(8,64),(12,64), with 0/2/0/3 bad differences. All generators have full rank;
the last has 64 distinct rows and the directly verified alias {0,256}<->{512,768}. No payload alphabet
is materialized for this census, but visiting 2^b-1 differences remains exponential. Generator row count,
CRC, same-pattern assumptions, witnesses and script/runtime hashes are saved. Native SCL/production
sources and Job038 hashes are unchanged. Generated artifacts remain ignored.

## Exact guide discovery versus retained count information: 1 November

[Report 9 Entry AE](reports/09_polar_bayesian_approximations.tex) gives the prefix bound and stopping argument; the archived former Report 11 records the exact
continuation comparison, count-law handling and computational limits. The [tractability log](logs/POLAR_TRACTABILITY_LOG.md)
owns interpretation; [CURRENT_STATE](CURRENT_STATE.md) owns the variant decisions. All new code remains
in the existing isolated diagnostic and its existing test file. Campaign runtime is unchanged.

```bash
uv run python -m unittest tests.polar_tractable_test
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run python jobs/037_polar_tractable/diagnose_beam.py --study discovery --frames 4 --out jobs/037_polar_tractable/results_discovery_new
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run python jobs/037_polar_tractable/diagnose_beam.py --study retention --out jobs/037_polar_tractable/results_discovery_new
```

Results: `jobs/037_polar_tractable/results_discovery_2026-11-01/matched/` contains the predeclared
manifest, 48 receiver records, completion marker, source snapshot, input/source hashes and retention
audit. Seeds3202/3203, frames0–3, B14/K26, 4/10dB: **16 physical frames**, separate from the pilot.
All use the fixed balanced b6/CRC8/Nc32/n256/P256 bank, IID full messages, known K/noise and count-PUPE.
No payload, rate, power, placement or occupied-resource change. The raw arm reproduces all 16 DEC-26
count outputs; adaptive prefix ranking reproduces all 16 DEC-14 outputs. It preserves the full count
prior and final posterior tails on the retained beam, but does not certify omitted mass or full tails.

| Receiver | Missed copies / 208, 4dB | Missed copies / 208, 10dB |
|---|---:|---:|
| Raw8/W32 (DEC-26) | 48 | 5 |
| Character8/W32 | 23 | 3 |
| Adaptive ranked/W32 = DEC-14 | 21 | 0 |
| Archived paired D2 | 93 | 14 |
| Archived paired energy-aware ODMA adaptation | 154 | 103 |

The 208 copies are grouped in eight frames from two encoder seeds; do not treat them as independent
Bernoulli observations or claim population significance. Local seconds/frame are .88/1.00 raw,
.90/1.03 character, 5.48/2.65 ranked at 4/10dB, with competing local work and no controlled comparison
to archived timings. Ranked means: 301134/154272 prefix pops, 1749/1869 payload leaves, plus 205056
pattern roots; explicit DEC-14 would score 13123584 children. Peak queue size is 17427–29578 nodes;
root coefficient arrays are 1900544 bytes plus dictionaries, labels and waveform cache. This reduces
explicit leaf evaluations, not proven total complexity. A zero-residual test exhausts the alphabet.

`retention.json` supplies the discriminator: four failed ranked runs omit a known complete state whose
count weight exceeds the entire beam by log ratios 27.386/75.690/22.517/15.973. The witness is truth
used only after decoding. It bounds retained posterior mass above, not count regret. Three one-copy
errors admit a single improving replacement under a full-M diagnostic. The 18-copy failure is a strict
one-slot likelihood optimum, with best alternative log gain -6.1164 and mean exact-Gibbs escape
probability .0002438. All 23409 truth-directed pair repairs lose; best gain -24.718. Full-M local
optimization costs 851968–1277952 word scores/frame and an n*M matrix; pair checks are explicitly oracle.
`width_control.json` records a post-hoc `ranked_run(..., width=64)` replay of seed3202/4dB/frame2:
still 18 errors, with its full work trace and source/input hashes. No general width impossibility follows.
Tests independently enumerate restricted bounds, repeated-count child rankings, complete count tails
and a generic physical single-slot barrier. See Report 9 Entries AE, AF and AG for the formulas.

The first audit during this work verified 1,136,806 records with 45 Job037 rows complete. New results
arrived during the investigation: that snapshot at `results_audit_2026-11-01` is **superseded** by
`results_analysis_2026-11-01` (1,234,688 records; all 60 Job037 rows complete). The latter analyzer and
runtime hashes were checked again. Job038 also now has all 54 summaries; the separate returned-results
entry owns its analysis. SSH closed before a live scheduler query, so local completion and live state
remain distinct. Shared runtime and Job038 sources match the pre-work snapshot. One pre-existing
test mismatch remains: Job037's tracked PBS range is `1-60%4`, while its test requires `1-60`.
Neither scheduling artifact nor assertion was changed. No jobs, families or broad sweeps were added.
Verification: 68 focused regression tests pass, with ten diagnostic tests repeated after the final
metadata edit. Reports 10/11 compile and their changed pages pass visual inspection; all 57 frozen
runtime/Job038 source hashes remain unchanged. The tractability log records the unrelated PBS test
mismatch separately.

## Tagged hard-frame exit discriminator: 3 November

Report9 now separates the marginal acceptance gain into opposing component flows, defines the
representations of a fixed full-count explanation, and derives exit, witness-mass and confined-readout
bounds. The archived former Report 11 records the exact local-flow test on the saved B14/K26/seed3202/4dB/frame2 failure.

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run python -m unittest tests.polar_tagged_barrier_checks
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run python -m tests.polar_tagged_barrier_checks --out results/polar_tagged_barrier_NEW
```

Completed artifact: ignored `results/polar_tagged_barrier_2026-11-03_v3/{manifest.json,results.json,diagnostic_source.py}`.
Source SHA256 `13c791109a332352cdd325e0dc5ae086a53542e55a8ae6c8dddc0047d782daac`; all ten source/input
hashes and the adjacent snapshot verify. The first directory retains a failed distinct-truth witness
guard (this IID frame contains a repeated word); v2 is the completed flow audit, and v3 adds the
confined count-action check and explicit exit-time lower bounds. Both completed flow results agree.

Freeze C as all183 cached words and the anchor as the first retained complete state of the archived
ranked-W32 receiver, with no truth augmentation or new optimization. Candidate construction is charged:
801 contexts,431929 prefix-node removals,1525 payload leaves,8.41s archived local receiver time.
The same full-support proposal in both corrected kernels chooses a uniform nuisance slot and a word
from.9 uniform C +.1 uniform full alphabet. All M16384 replacements are evaluated around every one
of26 omissions. This oracle diagnostic enumerates974438400 candidate factors and10648950 directed
nonself edges, with a23986176-byte dense Gram matrix plus working arrays; it took20.37s locally.
It is not the proposed B100 implementation or a decoder runtime comparison.

Conditional on the anchor's nuisance representations, refreshed/marginal internal rotation probabilities
are2.546e-11/.00492362; exit probabilities are1.18551e-6/2.41578e-6. Total nonself movement rises4155-fold,
but exits only2.038-fold;99.975% of additional movement is internal rotation. At every state the exact
tag completion assigns the anchor at least.997325 probability. Hence every confined exact count-tail
readout returns the same18-miss action. At least.498659 outside sample weight is necessary to escape
the sufficient majority condition, not sufficient for improvement. The largest marginal row exit
gives a41486-proposal lower bound on first-exit time from any state in the set.

Truth is used only for diagnostic labels and a disjoint count-weight witness, including its repeat
factorial. The resulting set-mass upper bound is5.56690e-34 and the marginal lazy-gap upper bound is
1.20789e-6. These are float64 evaluations of exact inequalities, not interval certificates.
Five tests compare against independent ordered-state matrices, verify asymmetric-proposal flow
cancellation, preserve the triangle trap, check repeated-count weights and confirm confined readout.
All49 tests pass with the contrast/posterior/exact-inference/PUPE suites. No receiver/default or encoder
changes, finite-chain performance claim, broad campaign or cluster action. The next gate is constructing
coordinated changes of count explanation with charged discovery/reverse densities and useful exits per work.

## Shared tagged-user law and exact count correction: 2 November

Report 9 Entry AI derives the shared tagged-user law, reciprocal-count correction, exact
conditional count tails, missing-all-candidates regret bound and matched marginal/refreshed MH
ordering. The archived former Report 11 records the finite discriminator. Every nuisance user keeps the full alphabet.
No production decoder, initialization rule or campaign default is changed.

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run python -m unittest tests.polar_decision_contrast_checks
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run python -m tests.polar_decision_contrast_checks --study tagged --output results/polar_tagged_comparisons_NEW/checks.json
```

Completed artifact: ignored `results/polar_tagged_comparisons_2026-11-02/checks_v2.json`, with adjacent
`checks_v2.py` snapshot and fixture/source/dependency hashes. Source SHA256
`fb2275711f06cf81bfd198bcea8a2ca64fd08a721bcd4fbcde17cbc2989fc06b`.
The first `checks.json` is retained as the initial uncorrected-law audit. The midpoint study remains
available through `--study midpoint` (default), and its earlier snapshots remain unchanged.

Ten added tests (17 in the module) check original mean ratios, the incorrect all-users-in-C shortcut,
raw tagged count size bias, reciprocal-count correction for K1/2/3, exact conditional count tails,
the all-miss regret allowance, detailed balance and off-diagonal domination with symmetric/asymmetric
proposals, sparse physical scores including the common residual factor, and a surviving three-user
barrier. These are exhaustive finite-model checks, not MCMC convergence inferred from trace plots.

The paired audit reuses four B4/K3 IID truth/noise draws (seeds9100–9103) at variances .05/.3/1,
with the original tiny balanced P4/b2/CRC4/Nc8/n12/placement3217 fixture. Each observation uses the
full 16-word candidate set and the fixed eight even IDs: 24 cases with 256 ordered nuisance states
each. Both raw and corrected targets use exact 256x256 kernels. A proposal replaces one uniform
nuisance slot by a uniform full-alphabet word. All candidate sets are fixed without truth selection.

| Candidate count | Variance | Corrected refreshed move probability | Corrected marginal move probability | Lazy-gap ratio range |
|---|---:|---:|---:|---:|
|16 |.05 |.015054 |.077023 |1.84–5447.84 |
|16 |.30 |.214053 |.269542 |1.17–1.57 |
|16 |1.00 |.489300 |.510239 |1.02–1.04 |
|8 |.05 |.008823 |.019061 |1.22–1.84 |
|8 |.30 |.210383 |.243465 |1.07–1.14 |
|8 |1.00 |.493956 |.510188 |1.0002–1.02 |

Move probabilities average four exact stationary values and exclude self-proposals. Marginal MH
evaluates all candidate factors at a proposed state; its matched refreshed comparator evaluates the
chosen tag there. The gap ratios are per proposal, not complete-receiver speedups. Mean identities
agree within5.6e-16 and corrected tails within6.7e-16. Even-ID posterior all-miss probabilities range
from below1e-6 to.140155, so this set is not universally safe. Thinning acceptance ranges .333422–.999644
for eight candidates and equals1/3 for the full alphabet. Count correction can instead enter the MH
target directly, avoiding thinning. No exact independent sampler is provided by these identities.

The six-word two-triangle AWGN control at K3/y0 has two zero-sum triples with no direct one-slot
nuisance transition between their six-state components. Marginal lazy gaps at variances .3/.1/.03/.01
are .08652/.06551/.003788/5.0633e-7; at .01 the cut upper bound is1.0127e-6. The refreshed gap at the
lowest variance is below2e-12 numerical resolution, not negative. This proves that marginalization
does not guarantee fast mixing. Symmetric tied optimal decisions mean it is not itself a PUPE failure
certificate. The archived former Report 11 connects this limitation to the earlier higher-order hard-frame barrier.

Supplied-state target cost is O(|C|Nc), plus changed-word encoding/proposal and sparse residual updates;
readout costs O(K+|C|) sparse tail increments/sample. Initializing and sampling the law, finding C,
controlling all-miss probability and counting useful transitions remain the research problem. The
next gate is a frozen receiver-generated C on the existing hard frame, with charged proposals. The
finite matrix audit is neither an end-to-end receiver nor evidence of B100 recovery.

## Decision-contrast algebra and exact checks: 2 November

Report 9 Entry AH derives the log-score-oscillation/exchange regret bound, shortlist discovery term,
midpoint odd-part identity, and weighted-moment/path/range error controls. The archived former Report 11 records the
finite discriminator. These extend the algebra-first direction; no decoder runtime or defaults change.

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run python -m unittest tests.polar_decision_contrast_checks
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run python -m tests.polar_decision_contrast_checks --output results/polar_decision_contrasts_NEW/checks.json
```

Completed ignored artifact: `results/polar_decision_contrasts_2026-11-02/checks_v2.json`, with adjacent
`checks_v2.py` source snapshot. It retains the earlier `checks.json` audit and adds separate boundary,
range-only and character-bound counters plus dependency hashes. No prior result is overwritten.
Source SHA256 `29d5845e1e523532d23463313096214375bec1beed40f5854748bfa34943133f`;
waveform SHA256 `4dc90fe0a34afb609851865c9aa8e82906ac31a75196c990034bc2db7aacf966`.
The JSON stores the fixture/implementation/lockfile hashes, actual RNG seeds and truth draws.

Seven tests independently check exact count means against normalized continuations, midpoint/path
identities and remainders, symmetric non-Gaussian cancellation, a physical same-mean/covariance
counterexample, normalizer-free exchange regret, count/shortlist terms and character support bounds.
The audit uses the existing tiny balanced polar fixture B4/P4/b2/CRC4/Nc8/n12, placement3217, K3,
known variance and uniform IID messages. Four truth/noise draws (seeds9100–9103) are paired across
three noise variances: 12 observations, not 12 independent trials. Each pairwise midpoint law is
computed exactly from all136 h2 count states with multinomial source weights.

| Noise variance | Reversed comparisons /480 | Reversed top-three boundary /156 | Certified signs /480 | Character range signs /480 | Maximum log error |
|---|---:|---:|---:|---:|---:|
| .05 |29 |8 |159 |0 |11.0078 |
| .30 |1 |1 |407 |2 |.316237 |
| 1.00 |0 |0 |479 |294 |.010658 |

Reversals drop the odd remainder while retaining exact conditioned means. Certified signs use the
minimum of the exact-law weighted cubic bound and exact support-span bound; their boundary counts
are48/137/156. Exact ranges alone certify0/2/296, and character ranges certify0/2/294; every version
still uses an oracle midpoint mean. All1,440 identities/bounds and all certified signs agree with
direct endpoint enumeration in float64. This is not a directed-rounding certificate or PUPE estimate.

Each observation pays120 midpoint posterior queries over136 states,16 continuation scores and two
endpoint sums per pair for validation. The generic eight-unit-vector control has the same conditioned
mean/covariance but opposite log contrasts ±.288793. No inference of scalability follows: exact
conditioning, candidate discovery, pair-dependent query reuse and odd-law control remain missing.
At fixed unit energy/EbN0, the conservative range bound can worsen as B^3. The next task is a shared
conditional comparison provider with an explicit error/cost account, not a new receiver family.

## Large-alphabet simplifications and inner partitions: 2 November

Report 9 Entry M owns the large-alphabet exact-mean decision allowance, including nonuniform IID
sources; Entry N owns the distinct-tilt correction and slot-permutation counterexample; Entry Q owns
full-cover character partition bounds. The archived former Report 11 records this focused computational discriminator.
No payload, source, power or receiver-knowledge change is made in the current benchmark. B100 collision
numbers are source-law calculations, not recovery experiments or a reopened encoder search.

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run python jobs/037_polar_tractable/diagnose_beam.py --study partition_collision --out jobs/037_polar_tractable/results_partition_collision_NEW
```

Completed artifacts: ignored `results_partition_collision_2026-11-02/` has a pre-run manifest,
immutable diagnostic source, three `queries.jsonl` records and completion summary. Input hashes include
the archived encoder/physical observation and the earlier hard-cut/tilted panels; start/end runtime,
script and input guards pass. Selection uses the saved268-candidate panel: best tilted-Gaussian
compatible, best incompatible, and most diffuse one-user tilt. These are oracle-selected inspected
queries, not a held-out panel or complete receiver. B14/K26/b6/Nc32/CRC8/n256/P256 original balanced,
IID source, known K/noise, unit energy and count loss remain the reference contract.

| Selected h16 residual | Tilted effective words | Any repeated word | Character nodes, log width 1/16 | Nodes, log width .1/16 |
|---|---:|---:|---:|---:|
| Best compatible |152.47 |.534616 |9,582 |12,168 |
| Best incompatible |188.07 |.464673 |9,758 |12,356 |
| Most diffuse |251.65 |.377048 |9,624 |12,008 |

The uniform h16 full-word repeat probability is .00729976; reference-law repeats are not posterior
collision estimates. Each fitted tilt still uses37–44 explicit M partition evaluations and dense
moments. Exact repeat probability uses262,144 positive recurrence updates/query and O(h) extra memory
after the M probabilities. The character partition operation itself does not enumerate payload words
or store an nM dictionary: all patterns remain covered, and independent-key cells integrate exactly.
All six floating-point intervals contain the explicit sum and meet the requested widths. Tight runs
still have4,342–4,622 exact terminal cells and1,684–1,790 unresolved cells. Peak frontier2,640–2,697,
with16,232–16,288 coefficient keys, excludes retained roots, scalar exact totals, Python metadata and
model storage. Local .046–.071 seconds is not a scaling comparison. The supplied fit/check dictionary
separately uses32MiB plus fit arrays. Costs and worst-case exponential cell growth are in Report 9.

The requested widths bound only uncertainty in h*log(psi), not moment/covariance/determinant or outer
likelihood error. Park plain per-query refinement as primary; retain the checked operation and exact
independent-block contraction. Basis-only generator checks give28 nonzero grouped rows/rank6 in the
fixture, and511/rank87 or88 in the local larger generators: distinct rows do not imply independent
characters. No larger-payload decoder is run. New independent tests cover the positive nonuniform
repeat recurrence, distinct-tilt normalization, known-set dependence counterexample, exact100-key
independent contraction, full-cover bounds and unresolved caps. Campaign/runtime/job files are untouched.

## Algebra-first continuation and residual conditioning: 2 November

This follow-up parks pooling as the main construction. Report 9 Entry F owns the positive discrete/
Gaussian continuation hierarchy, exact convolution defects and signed source-mixture response; Entry Q
owns the sparse character-cumulant calculation. Its existing Entry N owns the exponential change of
measure. The archived former Report 11 records the conditional-rank tests and complete fixed-root-tilt control.

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run python jobs/037_polar_tractable/diagnose_beam.py --study continuation --out jobs/037_polar_tractable/results_continuation_new
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run python jobs/037_polar_tractable/diagnose_beam.py --study continuation_response --out jobs/037_polar_tractable/results_continuation_new
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run python jobs/037_polar_tractable/diagnose_beam.py --study tilted_cut --out jobs/037_polar_tractable/results_continuation_new
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run python jobs/037_polar_tractable/diagnose_beam.py --study tilted_full_cut --out jobs/037_polar_tractable/results_continuation_new
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run python jobs/037_polar_tractable/diagnose_beam.py --study root_tilt --out jobs/037_polar_tractable/results_root_tilt_new
```

The completed cut audits are under `results_continuation_2026-11-02_checked/`: four `frames.jsonl`
records, `response.json`, initial49 `tilted.jsonl` queries, all268 `tilted_full.jsonl` queries and their
manifests, source snapshots, completion markers and comparison aggregates. The original unsuffixed
directory preserves a failed first attempt (NumPy integer JSON serialization; no completed frame),
not another result. The fixed-root complete receiver is `results_root_tilt_2026-11-02/` with16 records.
No old experiment artifact is overwritten. All use original balanced B14/K26/b6/Nc32/CRC8/n256/P256,
unit word energy, IID source, known K/noise and unchanged rate/resources/count loss.

The four cuts replay original DEC-14 up to first truth-prefix loss, then freeze its32 parents. Query
the top256 isotropic children plus every compatible child of those parents; truth injects diagnostic
candidates and labels, so these are explicitly oracle-labelled inference checks, not receiver runs.

| Seed/frame, 4dB | Depth / future users | Candidates | Best compatible rank: isotropic / covariance / one discrete |
|---|---:|---:|---:|
| 3202/1 | 9 / 17 | 269 | 86 / 63 / 55 |
| 3202/2 | 10 / 16 | 268 | 40 / 37 / 37 |
| 3203/0 | 13 / 13 | 297 | 36 / 25 / 19 |
| 3203/3 | 7 / 19 | 289 | 34 / 44 / 25 |

The last arm integrates one full future word exactly and uses exact-prior-covariance Gaussian closure
for the others. Its hard-cut best-compatible margin below the 32nd incompatible score is -.121666;
adding missing competitors cannot fix that ranking. A positive panel rank does not certify full-alphabet
ranking. Each panel pays 4.39–4.87M explicit future-word scores plus 3.16–6.31M replay child scores,
a 32MiB supplied dictionary and 4MiB partition batch, plus other arrays. Report 9 gives full costs.
The first-order source-mixture response is nonpositive on 0/269, 71/268, 113/297 and 54/289 candidates;
no clipping or signed-posterior receiver is introduced. Sparse character cumulants agree with direct
full-alphabet checks within 9e-19, but neither cumulants nor these rank tests measure count recovery.

Per-query exponential tilting initially retains all17 compatible children against32 selected
competitors. On the subsequent full saved268-candidate panel it keeps14 (Gaussian) or15 (one-discrete)
in the top32, both ranking a compatible state first; margins over the 32nd incompatible state are
4.62072/4.94153. It uses 10,630 explicit partition evaluations and dense covariance/closure work,
40.48 local seconds total; 268/268 optimizations succeed, max gradient infinity norm1.49e-6.
The exact Jensen/tilt log bounds remain 545–548 apart, providing no rank certificate. Cost is
O(R[LnM+n²M+n³]) for R queries and L evaluations per fit, plus dictionary construction, with
O(nM+n²+M) working arrays per streamed query. No procedural or full-message result is claimed.

The complete fixed-root control fits one tilt at (K,y), reuses its moments and change-of-measure
factors throughout W32, and reads physical count tails at the end. On the same16 inspected frames
it misses19/0 out of208 copies at4/10dB (DEC-14 21/0; prior covariance19/0). The hard frame improves
18->11 and loses its last compatible prefix at depth11 rather than10, but other frames worsen.
All10dB frames, including the repeated-message case, are recovered. Setup needs48–59 / 98–134 full
partition evaluations at4/10dB, dense tilted moments, and the beam still scores13,123,584 explicit
children/frame. Local means .527/.654 seconds are not a controlled historical speed comparison.
This is a reference control, not evidence for a new default. Residual-specific conditioning with
economical reuse remains the active question; the register states the scoped closures/parking.

## Separate screening and pooled explanations: 2 November

The archived former Report 11 records the physical posterior conditioned on the unique union of raw/character beams and its
computational accounting. This extends the existing diagnostic; campaign decoders/sources are unchanged.

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run python jobs/037_polar_tractable/diagnose_beam.py --study screen_validation --out jobs/037_polar_tractable/results_screen_validation_new
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run python jobs/037_polar_tractable/diagnose_beam.py --study pool --out jobs/037_polar_tractable/results_pool_new
```

The pool command intentionally reads the archived `results_screen_validation_2026-11-02/frames.jsonl`;
its input hash and component replay checks preserve the specific matched panel. A different panel needs
an explicit input change and its own provenance. Both output directories must be new. The actual runs
are `results_screen_validation_2026-11-02/` (48 records) and `results_pool_2026-11-02/` (96 records),
each with a pre-run manifest, source snapshot, per-frame decisions/work and completion summary.
The latter's `comparison.json` records input hashes and paired aggregates.

Fixed original balanced B14/K26/b6/Nc32/CRC8/n256/P256, unit word energy, IID messages, known K/noise
and multiplicity loss are unchanged. Frames4–11 for seeds3201–3203 give 24 observations and 624 copies
per SNR, separate from the earlier diagnostic frames but using already-known codebook seeds. Screening
was predeclared; pooling was chosen after observing complementary screening failures on this panel.

| Complete receiver | Missed copies / 624 at 4dB | At 10dB |
|---|---:|---:|
| Raw8/W32 / archived DEC-26 | 190 | 24 |
| Character8/W32 | 143 | 21 |
| Raw8/W64 | 163 | 13 |
| Unique-state pooled raw+character W32 | 126 | 3 |
| Archived DEC-32 | 186 | 15 |
| Archived explicit DEC-14 | 43 | 0 |
| Archived D2 | 266 | 83 |
| Archived native ODMA adaptation | 431 | 341 |

All archived controls match observation hashes; all 96 pooled component decisions replay their raw
or character references. Pooling uses the exact physical IID weight, including count factorials, once
per unique complete multiset, then allocates count tails. It is not support-list pooling, an arbitrary
mixture, a truth-selected component or a certified full posterior. Character screening worsens seed3201
at 4dB (31->35 errors) and seed3202 at 10dB (3->20); pooling gives 21/48/57 and 1/2/0 across the three
seeds. It exceeds the better component's realized error on two 4dB frames. Its descriptive raw-to-DEC14
gap closure is 43.5%/87.5%; this post-hoc panel supplies no population ranking or scaling guarantee.

Pool/wide use 1602/1593 contexts, 410112/407808 pattern evaluations and 12816/12744 basis builds.
The raw64 first depth supplies only 56 candidates, so work is nearly, not exactly, matched. The union
has 33–64 states and a 106496–301056-byte new waveform cache; component caches use 6199296–11915264
bytes, excluding other arrays/object overhead. Sequential searches need the larger component cache,
not both caches simultaneously; both searches' computation and repeated encoding are charged. Local
mean seconds at 4/10dB are 1.401/1.483 pooled and 1.242/1.282 wide. This is no speedup claim. No full
M dictionary is loaded by these new receivers, but repeated all-pattern work remains. Character W64
is untested; this does not establish the best budget allocation. Later user steering parks pooling
as the main construction while preserving this reference evidence; no broad sweep is scheduled.

## Decision information and covariance control: 1 November

Encoder decision: the user selected `polar_repair3_balanced` for this fixture and closed broad encoder
searches. Decoder comparisons continue on `polar_reference_balanced`. Larger-payload and full-setup
published-receiver comparisons are deferred; completed Job038 evidence is unchanged.

Report 9 owns the excess-copy/averaged mean-risk corollary, count-tail distance bound and the
exact-covariance guide. The archived former Report 11 records the explicit implementation and controls.
These are targeted controls on the **same inspected 16 frames**, not independent validation.

```bash
uv run python -m unittest tests.polar_tractable_test
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run python jobs/037_polar_tractable/diagnose_beam.py --study covariance --out jobs/037_polar_tractable/results_covariance_new
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run python jobs/037_polar_tractable/diagnose_beam.py --study decisions --out jobs/037_polar_tractable/results_covariance_new
```

`results_covariance_2026-11-01/` contains the pre-run manifest, 16 receiver records, completion marker,
covariance-run source snapshot, and `decisions.json` with a separate audit source snapshot. Input hashes
match the previous panel. All use original balanced B14/K26, b6/Nc32/CRC8/n256/P256, IID full messages,
known K/noise, unit power, unchanged rate/resources, and count-PUPE. No truth enters receiver scoring.

| Complete decision | Missed copies / 208 at 4dB | At 10dB |
|---|---:|---:|
| Original isotropic beam / DEC-14 | 21 | 0 |
| Exact prior-covariance beam, W32 | 19 | 0 |
| Unit-count output from isotropic beam means | 21 | 1 |
| Unit-count output from covariance beam means | 19 | 1 |
| One-pass prior-Gaussian first-moment ranking | 121 | 104 |

Covariance reduces the hard frame 18->15 but worsens another 1->2; the hard truth-compatible prefix
still disappears at depth10. Each mean/tail pair differs only on the actual repeated-message frame
seed3202/10dB/frame2, where unit-count output loses one copy. No full-posterior or population claim
follows. Park covariance-only repair as primary and close the tested one-pass prior-Gaussian mean
control. Accurate data-conditioned marginals remain open; this does not adopt a support-only decoder.

The covariance receiver explicitly scans M: 13,123,584 child scores, one covariance eigendecomposition,
one full dictionary rotation and 26 quadratic tables per frame. Three n*M arrays use 33,554,432 bytes
each, the score array peaks at 4,194,304 bytes, and covariance/rotation use 1,048,576 bytes, plus other
arrays and object overhead. Local mean seconds/frame .422/.404 are not a controlled comparison or
scaling result. The separate Gaussian-mean control pays O(n^3+n^2*M) dense work and an M-word ranking.
The post-hoc retained-mean readout does not solve any new interference inference. The archived former Report 11 gives
complete asymptotic accounting and why a procedural covariance search was not implemented.

The algebra tests include exact covariance with zero/repeated characters, independent quadratic
child enumeration, exhaustive tiny posterior tails, the averaged-risk identity, a physical pointwise
counterexample and disjoint joint laws with identical decision tails. All new code stays in the existing
diagnostic/test files; campaign sources, source guards and previous result snapshots remain unchanged.

## Common-D2 encoder comparison: Job038

[Manifest](../jobs/038_polar_signatures/manifest.jsonl), [runner](../jobs/038_polar_signatures/run_row.py),
[signature construction](../jobs/038_polar_signatures/experiment.py),
[archived controls](../jobs/038_polar_signatures/comparators.py), [merger](../jobs/038_polar_signatures/merge.py).
**30 October extension:** the primary comparison now uses **D2 for every encoder**, including the archived
learned dense/sparse and learned-energy controls. It supersedes the earlier 24-row, two-receiver plan.
Shared Job035–037 runtime sources and their compatibility contracts are unchanged.

| Encoder ID | Construction / training | Resources |
|---|---|---|
| `polar_reference_uniform` | Original CRC/polar characters, uniform energy; frozen encoder | 32 occupied coordinates |
| `polar_reference_balanced` | Original characters, deterministic KL-balanced energies | Same 32 positions |
| `polar_repair3_uniform` | Replace duplicate rows 17/21/30 by character keys 8/20/61 | Same positions and uniform energies |
| `polar_repair3_balanced` | Same repair, archived reference balanced energies | Same positions and energies |
| `dense_fixed`, `dense_joint` | Job032 fixed Gaussian / jointly learned dense encoder and D2 | 256 occupied coordinates |
| `sparse_fixed`, `sparse_joint` | Job032 fixed / jointly learned sparse encoder and D2 | 32 occupied coordinates |
| `polar_energy_joint` | Job034 learned positive symbol energies and D2 | Original characters and 32 positions |

These are stable experiment labels, not new framework families. Reference/repair contrasts isolate the
payload signature. Dense comparisons match channel length, B, K, power and D2, but **not occupied-support
size**; report that resource advantage for sparse constructions. CRC and placement are not optimized.
The seven-parity extension uses 39 symbols and remains outside this matched-resource comparison.
Native CRC/SCL is incompatible with the repair; no custom decoder is added. Existing DEC-26 remains
available via the one-frame `--probe`, outside the primary common-D2 ranking.

All nine arms use n256, B12/B14 (six payload bits), known K/noise, real AWGN with
`sigma²=1/(2 B 10^(EbN0/10))`, IID full messages and multiset count-PUPE. D2 has eight layers/16 learned
scalars and an explicit M-axis. Training remains distinct-message, K7/15/22/26, uniform SNR in [-4,10],
200-epoch cap, patience10, 100 batches of8, 16 validation batches, lr .002. Historical joint arms also
optimized encoder parameters at lr .001: this is a comparison of trained systems under a common receiver
architecture/protocol, not equal total optimization work or an optimal-decoder encoder ranking.
Twelve original D2 calibrations and thirty historical encoder+D2 checkpoints are reused; only the twelve
repaired calibrations are new. Report setup, original training and inference costs separately.

The five archived families are **reevaluated**, not merged from old IID membership metrics. Their stored
float32 matrices are promoted and explicitly column-normalized in float64 to satisfy the current strict
unit-power contract. The original error must be below 1e-5; actual rescaling and checkpoint/summary hashes
are recorded. D2 parameters are reused and its physical Gram statistics recomputed. This precision-level
projection is declared, not an exact historical replay. Learned-energy columns are first materialized
using their original float32 computation. Original archives remain untouched.

**54 rows = 2 B × 3 seeds × 9 encoders**, at K7/26, Eb/N0 4/10 dB, 128 frames/cell:
**27,648 D2-frame evaluations**. Rows 1–24 are the four polar arms; rows 25–54 reevaluate archived controls.
Truth and standardized noise are exactly paired across arms; observations differ with the encoder.
The merger requires all nine arms for selected B/seeds and reports seed-paired differences against
balanced, learned-energy, fixed dense and learned dense. These old seeds are exploratory, not held-out.
No broad grid or extra encoder search is justified before this comparison.

The structured arms additionally retain 3,072 separate **oracle** pair diagnostics (first 32 frames/cell):
outside users and the first two slots' patterns are revealed, all 64² ordered payload pairs are scored
with physical likelihood, and count tails allocate two copies. Same/mixed-pattern strata remain separate.
This omits other pattern assignments; O(nV²) time and O(V²+nV) memory include normalization. It is not a
complete receiver or a full-system Bayes result. Dense controls have no corresponding pattern oracle.

```bash
uv run python -m unittest tests.polar_signature_job_test tests.polar_energy_geometry_test tests.polar_mapping_test
uv run python jobs/038_polar_signatures/build_manifest.py
uv run python jobs/038_polar_signatures/run_row.py --index 4 --smoke --out-root jobs/038_polar_signatures/results_local_smoke_new
uv run python jobs/038_polar_signatures/run_row.py --index 26 --smoke --out-root jobs/038_polar_signatures/results_local_smoke_new
```

Production remains an **unsubmitted** HPC campaign. Submit from a stable checkout containing these changes,
with completed Job032/034/035 archives available. Do not update the checkout used by active Job037 runs.
Paths can point to existing archives in another checkout:

```bash
module load miniforge/3
uv sync --frozen
qsub -v "POLAR_REFERENCE_RESULTS=/absolute/path/to/035/results_all_decoders,POLAR_EXPLICIT_RESULTS=/absolute/path/to/032/results/comparison,POLAR_MAPPING_RESULTS=/absolute/path/to/034/results" jobs/038_polar_signatures/038_polar_signatures.sh
```

If the default local-relative archive paths exist, plain `qsub jobs/038_polar_signatures/038_polar_signatures.sh`
is sufficient. The script requests two CPUs, 16GB, 24h per row; **no concurrency cap**, no GPU. Scheduler/site
limits determine concurrency; all 54 simultaneous requests would total 108 CPUs/864GB. Archived rows do no
training. Historical reference calibrations suggest about 7 job-hours for twelve new calibrations, with
substantial convergence/hardware uncertainty; reevaluation is much cheaper. The 24h value is a per-row
limit, not a campaign runtime forecast. Matching completed outputs are skipped; preserve partial outputs
and use a new output root for deliberate retries. Generated outputs remain ignored.

```bash
uv run python jobs/038_polar_signatures/merge.py --out jobs/038_polar_signatures/results_analysis
```

Use `--B 12 --seeds 3201` only for a complete nine-arm smaller cohort. The four-arm interaction and all-nine
D2 figures are separate. Local validation checks physical repair, exact factor geometry, native-SCL rejection,
independent pair posteriors, source pairing, archived normalization/checkpoint contract, manifest completeness
and submission settings. The existing 20 focused tests pass. The first learned-dense smoke exposed the
stricter unit-power tolerance; explicit recorded normalization fixes that real precision mismatch.

**Completed locally, 30 October:** all 42 reusable control rows (seven encoders × two B × three seeds)
now have 512 frames each in `jobs/038_polar_signatures/results_signatures/`: **21,504 evaluations**.
`validation.json` records independent power, physical-observation, count-metric and truth/noise pairing
checks; all 12 historical reference replays preserve their count decisions. Largest archived column
rescaling is 4.915e-7. These are new current-metric control measurements, not repair performance.
The nine-arm B12/seed3201 smoke also exercises construction, pairing, merger and plots; its repaired
training is one epoch and its results must not be ranked. Evidence is under
`results_nine_arm_smoke_2026-10-30/`. The 20 focused tests and Reports 8/10/11 compilation pass.

**Remaining HPC work:** twelve repair calibrations/evaluations. If keeping the local archived controls,
submit only the structured portion after transferring this code to a stable HPC checkout:

```bash
qsub -J 1-24 jobs/038_polar_signatures/038_polar_signatures.sh
```

This includes twelve inexpensive reference replays; rows 25–54 need not be submitted again. Supply the
reference-archive environment path above if it is in another checkout. Alternatively copy completed
`results_signatures/` to HPC and submit the full script: matching rows skip, leaving only the twelve
repairs. Never overwrite incompatible/partial outputs; original archives remain untouched. No HPC
submission has been made here. Pull result directories, rather than old source files, back into this
updated local checkout before the all-nine merger.

**Decision rule:** retain the reference unless the repair has a useful paired gain at matched resources.
A win over balanced does not imply a win over learned dense; inspect each contrast and codebook seed.
Confirm a promising result on held-out seeds and the full load/SNR grid. If no gain appears, record the
failed inference from conditional distance to system performance and close this finite repair trial.

## Tractability algebra checks: historical Report 11

[Archived former Report 11](archive/polar_reference/11_tractable_polar_decoding_full_2026-11-03.tex) and
[small independent checks](../tests/polar_tractability_checks.py). These are finite identity checks,
not a new decoder benchmark. They verify independent-parity normalization/envelopes, rejection correction,
mixture detailed balance, conditional list-mass bounds, SCL path-metric constants and sparse count decisions.
A dependent-parity triangle in the actual Bc6/Nc32/CRC8 generator demonstrates exponentially poor acceptance
for a realizable family of conditional scores; it does not estimate typical acceptance or PUPE.

The [refinement checks](../tests/polar_tractability_refinement.py) verify explored-set
envelope repair, direct complement sampling, reliable-basis flip tails and failure/repair controls.
The [residual-reuse checks](../tests/polar_tractability_reuse.py) verify transferred conditional
coverage and correction on 40 tiny balanced polar context pairs. These test algebra and conditional kernels,
not practical discovery, mixing or payload scaling at fixed PUPE.

The [pair checks](../tests/polar_tractability_pairs.py) verify the physical/XOR likelihood identity and
its code-consistency factor on 20 tiny same-pattern fixtures, four-symbol local kernels and pair-MH
detailed balance on 64 ordered states. A guide-ranking reversal shows why independent sign
marginalization is only an approximation. Larger generator rank samples are structural controls,
not exhaustive identifiability certificates or noisy recovery evidence. The separate implementation checks
below now test a joint SCL decoder.

The [structural checks](../tests/polar_tractability_structural_checks.py) cover mixed-pattern parity conditioning:
12 three-user physical fixtures, four covers and 512 tuples per fixture, a same-pattern duplicate control,
normalized envelope correction and a failed greedy rank-selection example. Maximum identity discrepancy is
5.33e-15. A B12/seed3201 census over 2,016 distinct pattern pairs gives 31,941 one-sided sectors versus
1,093,347 two-sided table entries. These count representations; sector construction and acceptance still cost work.

```bash
uv run python -m tests.polar_tractability_checks
uv run python -m tests.polar_tractability_refinement
uv run python -m tests.polar_tractability_reuse
uv run python -m tests.polar_tractability_pairs
uv run python -m tests.polar_tractability_structural_checks
```

## Procedural decoder implementations: DEC-25–34

[Research log and declared variants](logs/POLAR_TRACTABILITY_LOG.md),
[procedural decoder code](../framework/polar_tractable.py),
[joint/XOR pair proposals](../framework/polar_pair_proposals.py).
DEC-25/26 are SCL/basis multiset beams; DEC-27/28/29 use independent/repaired/cached parity MH;
DEC-30/31 add joint/XOR same-pattern pair moves; DEC-32 uses SCL-list MH.
DEC-33 uses an exchangeable parity-product/beam importance proposal, with a global envelope and an
expected excess-PUPE bound. DEC-34 unions SCL and basis candidates before beam pruning.
All are IID-only and nonlearned. Their procedural interface returns sparse full-message count dictionaries;
the shared benchmark uses a dense output adapter and still constructs its explicit small-B encoder.
The new mixed-pattern parity-cover algebra is not yet one of these implementations.

**Validation, 29 October:** 66 focused tests pass, including 25 new tests covering normalized proposals,
exact repaired/complement draw laws, physical scores, single/cached/pair detailed balance, exhaustive tiny
REF endpoints, count readout and procedural/dense agreement. B100/P4/b98/N128/CRC16/n256 execution checks
run all eight variants at K1/2 without an alphabet array; this is not a multiuser B100 performance result.

**Local smoke evidence:** `results/tractable_smoke_2026-10-29/` stores 3,456 paired B4 evaluations
(32 frames/cell, K1/2/4, -4/4/10 dB), REF/D2/ODMA controls, both bound overlays and posterior-regret diagnostics.
`results/tractable_combined_B12_2026-10-29/` merges the mini and stress runs: 240 evaluations, four frames/cell,
K2/7/22, 4/10 dB, DEC14/ODMA controls. All records retain physical inputs, outputs, timings and hashes.
At K22/4 dB DEC26 matches DEC14 at PUPE .01136, versus DEC25 .52273; the tiny budget and four-frame
sample cannot establish a ranking. Empty CRC-valid discovery lists and weak SCL initialization are exposed
by the diagnostics. The log records each budget, the full table and the needed matched-initializer control.
The new algorithms improve with SNR in these checks; they are not uniformly competitive at the hard load.
Those initial runs predate the matched-initializer study below.

```bash
uv run python -m unittest tests.polar_tractable_test tests.polar_tractable_execution_test tests.polar_tractable_harness_test tests.polar_pair_proposals_test tests.polar_tractable_importance_test tests.polar_tractable_jobs_test
uv run python -m tests.polar_decoder_benchmark --profile smoke --decoders REF DEC-25 DEC-26 DEC-27 DEC-28 DEC-29 DEC-30 DEC-31 DEC-32 ODMA --loads 1 2 --frames 16 --ebn0 -4 4 --no-bounds --out-dir results/tractable_local_smoke
```

Use a fresh output directory. Saved `config.json` files reproduce the recorded budgets through `--config`;
the procedural B100 fixture is in `tests/polar_tractable_execution_test.py` because the common explicit
benchmark deliberately rejects B>20. Generated results and plots remain outside git.

**Matched CPU campaign:** [Job037](../jobs/037_polar_tractable/README.md) queues DEC-25–34 in 60 uncapped
jobs on exactly the balanced Job-035/036 physical grid, with audited historical D2/ODMA and selected
explicit-decoder reuse. The chains share width-32 basis initialization. No new HPC jobs have been submitted.
`results/tractable_matched_smoke_2026-10-29/` contains 1,872 paired B4 evaluations with REF/DEC14/ODMA,
both coding bounds and exact conditional-risk diagnostics. `results/tractable_historical_reuse_2026-10-29/`
verifies the real B12/seed3201 D2/ODMA/DEC14/DEC24 records merge with unchanged inputs and budgets.
Cost probes at B12/B14, K26/4dB use the actual Job037 budgets; their single-frame timings are planning
estimates, not PUPE evidence. Detailed commands, uncertainties and next gates are in the job README and log.
The current suite passes **81 tests**. `results/tractable_matched_B12_2026-10-29/` contains 96 paired
K22 evaluations at 4/10dB, four frames/cell and Job037 budgets. At 4dB DEC25 misses one copy; the other
nine tractable variants and DEC14 miss none. The chains start at zero-error configurations and usually
stay there, so this is not a correction/mixing success claim. `results/tractable_importance_bound_smoke_2026-10-29/`
reruns REF/DEC33 after tightening the K1 bound; all 144 DEC33 decisions/input hashes are unchanged.
Its K1 expected-regret bounds average about 0.48–0.50; all tested multiuser bounds remain 1 (vacuous).

## Returned decoder audit: 30 October 2026

```bash
uv run python jobs/037_polar_tractable/audit_results.py --out jobs/037_polar_tractable/results_analysis_NEW_DATE
# Replot an existing snapshot without rereading all frames:
uv run python jobs/037_polar_tractable/audit_results.py --plot-only --out jobs/037_polar_tractable/results_analysis_2026-10-30_verified
```

The retained local snapshot is `jobs/037_polar_tractable/results_analysis_2026-10-30_verified/`:
`audit.json`, `inventory.json`, `cells.json`, `aggregates.json`, `contrasts.json`, `log_failures.json`
and decoder-selection/cost PNGs. These are generated and ignored. The audit recomputes1,130,406 frame
metrics, checks inputs and provenance, and separates complete matched cohorts from uncertified cells.
The analysis script hash identifies the audit implementation; later plot-only additions do not change
that recorded provenance. Detailed decisions and limitations are in the existing
[tractability log](logs/POLAR_TRACTABILITY_LOG.md#30-october-returned-result-audit-pruning-decisions-and-common-d2-encoder-test).

Job036:36 complete,27 partial,one source-guard failure,17 absent from the original81 rows.
Job037:42 complete,18 partial of60. All 42 chosen balanced035 controls are complete, using certified
DEC-05 retries where available. These counts describe local artifacts, not scheduler status. Refresh
returned files before treating the missing036 results as unrun or resubmitting anything.

The replicated result is the explicit multiset beam14's B14 gain over D2: K26 at4/10dB gives
6.030/.341% versus40.400/8.569% count-PUPE. Procedural26 gives31.510/4.778%; single-slot correction32
improves that to30.198/3.135%. SCL-only discovery25 is weak; cached29, common-product IS DEC-33 and union34
have not earned further broad sweeps at the tested budgets. The33/34 closure evidence is B12-complete;
B14 remains incomplete. Pair31 is inferior to single32 in the highlighted hard cells.27/28 at B14 and
30 remain open. Old035/036 examples below are historical snapshots, not the latest coverage or ranking.

The next test is joint-state retention and conditional correction at matched cost, with14 and26→32
as the two retained references. No additional decoder array was created or submitted in this pass.
Existing running jobs should finish; no automatic cancellation or blanket resubmission is authorized
by these analysis decisions. Missing-copy and positive-tail capacity diagnostics localize information
loss but are not posterior-error certificates or causal proofs of the specific pruning failure.

## Combination campaign: 036 (historical setup)

This section records the original design and 26 October snapshot. The [1 November audit](#returned-jobs-036038-1-november-2026) supersedes its completion status.

[Commands, decoder matrix and posterior accounting](../jobs/036_polar_combinations/README.md);
[combination implementation](../framework/polar_decoder_combinations.py);
[numerical checks](../tests/polar_decoder_combinations_test.py);
[job/reuse checks](../tests/polar_combination_jobs_test.py).

DEC-14–24 cover multiset beam search, guide/product/beam proposal mixtures, terminal single-message
Gibbs and guided pair Metropolis, and a two-proposal-by-three-refinement SMC grid. All are nonlearned,
IID-only and explicit-alphabet. Budgets and physical correction are recorded in the common harness.
The fixed balanced B12/14 setup, seeds 3201–3203, K/SNR grids and 256 paired frames/cell match Job035.
The original manifest has 81 rows after splitting heavy B14 IS loads and 540,672 new evaluations,
at two CPUs/16 GB each, with no concurrency cap. The reduced 24 October plan retains 34 rows/237,568
evaluations. D2/ODMA are reused; three missing B14 DEC-05 controls are being retried separately. Controls are
joined only after pinned source, model, configuration, matrix, observation and seed-coverage checks;
original per-run provenance remains in the aggregate. This is exploratory reuse, not a fresh-seed test.

26 October snapshot: **19 complete, four partial** Job036 rows, with 147,456 complete and 12,288
provisional evaluations. All DEC-14–24 have B12 seed3201; DEC-14–17 also have seed3202, DEC-14 seed3203,
and DEC-14 its first B14 seed3201. B14 DEC-15/16 seed3201 K7/15 also completed. The audit verifies
524,288 input/count/PUPE records and
unchanged historical hashes. No Job036 tracebacks or missing selected inputs. Current-source revisions
743e81c/c19c377 have identical experiment hashes and pass the historical shared-definition audit.
B12 beam K26/4 dB PUPE .003105 versus D2 .025190 on three seeds. B14 beam gives .061298 versus
D2 .403996 and SMC .268930 on one seed. Two-seed B12 DEC-17 gives .002028 versus beam .003080,
but costs about 43 times more; pair-refined SMC is promising on one seed, not yet a replicated gain.
New partial B14/K26/4 dB DEC-16 gives .059645 versus beam .061298, at about 81 times the recorded cost;
its paired frame interval includes zero. No B14 terminal-refinement result is returned. Full current
paired tables, provenance inventory and decision boundaries:
`jobs/036_polar_combinations/results_combinations/analysis_2026-10-26/observations.md`.
The 25 October analysis retains the unchanged completed B12 comparisons and four plots.

Verification: 77 regression tests, 8,064 tiny paired smoke evaluations including REF, and production-size
CPU timing probes. The tiny smoke decreases with SNR for every new variant; it validates mechanics,
while returned HPC evidence establishes the measured comparisons above. Generated smoke outputs live under
`jobs/036_polar_combinations/results_local_*`; generated reports/plots are not versioned.

## Original decoder implementation harness: 035

26 October snapshot: **160/180 completed children, 76/90 complete bundles**. Their summary/frame hashes
match the previously audited 1,310,720 records. Fourteen children finished evaluation but failed the final
source-change guard (rows35,50,52,56,58,65,66,67,71,73,80,82,86,88); six are absent locally.
Preserve failed-source data separately. Three targeted balanced B14 DEC-05 retries are partial, with
6,656/6,912/6,912 frames and exact count/PUPE reproduction of the matching failed originals so far. No retry
is yet certified complete. Current main supports mapping filtering and a fresh retry root; the audited
Job036 merger accepts these only after completion with matching current source hashes.
Balanced B14 SMC has all three seeds: K26/4 and 10 dB PUPE .26237/.01838 versus D2 .40400/.08569.
B12 balanced guided IS also has all three seeds: K26/4 dB .00601 versus D2 .02519, and it retains the
lowest observed high-SNR errors among those original controls. The 26 October audit/results are above;
the preceding completed-run analysis remains in `jobs/035_polar_decoders/results_all_decoders/analysis_2026-10-22_update/`.

[Commands and contract](../jobs/035_polar_decoders/README.md);
[driver](../tests/polar_decoder_benchmark.py); [implementation](../benchmarks/polar_decoders.py);
[decoder bank](../framework/polar_decoders.py); [regression checks](../tests/polar_decoder_bank_test.py).

REF (exact count posterior), all thirteen Report-10 families, D2 and native/adapted ODMA are executable.
These are explicit-alphabet finite variants with recorded budgets, not all possible combinations.
DEC-02/03/10/11/13 are IID-only. DEC-08/10/12 restrict candidates and report support uncertainty;
signed intervals, chain mixing and sampling concentration may remain uncertified at the chosen budgets.
Matched frames, multiset PUPE, count outputs, seed/config/source fingerprints, physical noise,
uncertainty and setup/training/inference time are recorded centrally. The old no-implementation
constraint is superseded by the user's request.

The smoke contract is B4/n12/Bp2/Nc8/CRC4, placement3217, balanced or uniform energies,
K1/2/3/4, Eb/N0=-4/4, 128 frames/cell. D2 has eight layers with a shortened 30-epoch cap;
all new algebraic receivers have zero learned parameters. Tiny REF enables posterior-tail and conditional
regret measurements after decoding. These panels validate operation and reveal approximation behavior,
not performance at the research bank or the paper's native operating point.

The two displayed coding references are the existing p_t+q_1 achievability upper bound and the restored
historical genie/list-Fano lower bound, whose list-miss lower bound also lower-bounds multiset PUPE.
Neither is the optimal error of the fixed encoder. The same-encoder exact Bayes reference is more specific.

The complete 90-job CPU array uses B12/14, balanced/uniform mappings, seeds3201–3203, all thirteen
new families and D2/ODMA. Each job runs both mappings and all four loads sequentially;
D2 still trains once per encoder/seed. Four concurrent jobs at two CPUs each limit the array to eight
CPUs; the same 1,474,560 evaluation workload is preserved. Nothing is queued. All practical receivers
completed local timing probes at B12/14 K7/26;
the expensive independent-guide and field paths justify CPU HPC for the full grid. REF's combinatorial
cap rejects research-load enumeration before allocation. The job README and experiment records own current
smoke evidence, timings, limitations and commands.

## Exact foundations

Report references below use section titles, which remain meaningful if pagination changes. Helpers live in
tests/ because they are finite mathematical references, not production receivers.

| ID / question and corresponding Report 7 algebra | Executable checks / helper | Contract and retained conclusion |
|---|---|---|
| E1 — What posterior and decision are correct? Common posterior, optimal decision and conditional polar interface | [polar_posterior_test.py](../tests/polar_posterior_test.py), [pupe_metrics_test.py](../tests/pupe_metrics_test.py) | Tiny exact count/slot equivalence, factorial priors, count-tail Bayes action and polar conditional evidence. Some additional legacy checks lie outside the current exact-report scope. Selected-code pair certificate is separate. |
| E2 — Can the finite exact decoder be completed? “Complete the exact residual-likelihood decoder”; inside/outside prefixes; polar algebra | [polar_exact_inference_test.py](../tests/polar_exact_inference_test.py) | Both sources, unknown patterns, every count law and minimum-PUPE action agree with exhaustive inference. Equal-signal identities retained; aggregate-XOR shortcut fails. |
| E3 — Are other exact representations equivalent? Fourier, joint elimination and connected-group sections | [polar_alternative_inference_test.py](../tests/polar_alternative_inference_test.py) | Smaller finite fixtures verify marked Fourier sums, omitted-mode bounds, elimination orders and all connected orders. Low-order signed failure is retained. |
| E4 — What information may be forgotten? Sufficient states, completion geometry, connected bounds and identifiability | [polar_exact_reductions_test.py](../tests/polar_exact_reductions_test.py) | Exact research-bank span and selected-code alias certificates; finite support/error bounds. Three-user same-pattern injectivity ends at four users. Conditional noiseless risks are not full-system floors. |
| E5 — Do reductions construct smaller exact calculations? Compatible schedules, mixed-state lower bounds and decision contrasts | [polar_exact_computation.py](../tests/polar_exact_computation.py), [checks](../tests/polar_exact_computation_test.py) | All 24 tiny pattern orders; 24-observation panel × 6 bound/certificate variants = 144 searches. Research-bank private-coordinate certificate gives >=2^48 distinguishable rows at the specified cut. |
| E6 — Can bounds/operators reuse work? Overlap parity, XOR convolution, support reuse, adverse prior masses and rooted trees | [polar_exact_reuse.py](../tests/polar_exact_reuse.py), [checks](../tests/polar_exact_reuse_test.py) | Six-bank pair census; 120 paired search comparisons; exact K2 counts and weighted tree identities. Maps/setup and event/frontier work are charged separately. |
| E7 — What happens at the first cycle? “Three users: close the triangle exactly” | [polar_three_user.py](../tests/polar_three_user.py), [checks](../tests/polar_three_user_test.py) | Complete K3 counts on 24 observations; marked joint-parity checks; restricted 56-triple census per B12 bank. Edge deletion is a counterfactual diagnostic. K4 trace shortcut fails. |
| E8 — Which exact observations combine? “Exact reference changes, invariants and decision contrasts” | [polar_synthesis_test.py](../tests/polar_synthesis_test.py) | Finite exact recentering/cross-ratios, reweighting contrasts, alias conditionals and slot symmetry. Quantitative approximation-error resources now belong to Report 9. No new checks or panel. |
| E9 — Does energy balancing explain the chosen construction? Report 8 | [benchmarks/polar_energy_geometry.py](../benchmarks/polar_energy_geometry.py), [checks](../tests/polar_energy_geometry_test.py) | Exact moments/defect decomposition, balancing and failure conditions. Read-only returned-checkpoint audit; no new PUPE/training result. |

Retained numerical conclusions from E5–E7:

| Calculation | Measured result and limit |
|---|---|
| E5 dual/contrast, evaluated count hypotheses | IID means 3.22/23.62/43.11%; distinct .98/22.46/51.03%, in increasing sigma² order. Thousands of support scores are additional; no runtime speedup is established. |
| E6 eight cached directions + adverse-prior contrasts | 128 root message scores on M16; evaluated-hypothesis group means 11.47–61.47%. Suffix/box/event/frontier work remains. |
| E5/E6 two-block connected certificates | 0/24 polar observations certified, even after improved tree weighting. A separate constructed high-noise K4 example certifies at order two. |
| E6 pair representation | 6.83–7.24x fewer intersecting-pair table entries than symmetry-reduced dense tables; maps/setup additional. B12->B14 parity entries grow about 16–17x. |
| E7 K3 full count laws | Maximum absolute reference discrepancy 1.56e-15; equal Bayes gain. M pair applications remain. |

Reproduce finite audits separately; these commands can be substantially more expensive than their unit checks:

```sh
uv run python -m tests.polar_exact_computation --output /tmp/polar-exact-computation.json
uv run python -m tests.polar_exact_reuse --output /tmp/polar-exact-reuse.json
uv run python -m tests.polar_three_user --output /tmp/polar-three-user.json
uv run python -m benchmarks.polar_energy_geometry
```

The 14 October scaling audit additionally checked scalar-reverse count readout, cheaper Fourier markers,
inverse connected assembly and shared C2/C3 extraction on a five-word fixture, both sources and K<=3.
Those were one-off algebra cross-checks, not separate permanent experiment drivers or optimized implementations.
Their cost consequences are retained in Report 7.

## Parked approximation scripts

These pre-reset scripts are preserved for possible later systematic work. They are not active experiments,
accepted assumptions or a validated approximation bank. The previous A1–A3 numerical comparisons and
combined test-run narrative have been removed. Current assumptions/derivations belong to
[Report 9](reports/09_polar_bayesian_approximations.pdf).

| Existing driver / checks | Historical setup and aim |
|---|---|
| [polar_approximation_audit.py](../tests/polar_approximation_audit.py), [checks](../tests/polar_approximation_audit_test.py) | B4/P4/V4/Nc8/CRC4/n12/K3, placement3217, both sources, sigma²=.05/.3/1, seeds0–3. Separate proposal restriction from conditional forest/sampling error on 24 observations. |
| [polar_revisable_sampling.py](../tests/polar_revisable_sampling.py), [checks](../tests/polar_revisable_sampling_test.py) | B6/P4/V16/Nc16/CRC4/n24/K3, placements3218/3219, both sources, sigma²=.05/.3, seeds0/1. Revisable full-space proposal/sampling study on 16 observations. |
| [polar_branch_audit.py](../tests/polar_branch_audit.py), [checks](../tests/polar_branch_audit_test.py) | B4/M16, placements3217/3219, K3/K4, both sources, sigma²=.05/.3/1, seeds0/1. Explicit-alphabet inference comparison on 48 observations. |
| [polar_assumptions_test.py](../tests/polar_assumptions_test.py) | Finite algebra helpers for former approximation formulations; retained without adopting their assumptions. |

The larger-payload bank rejected placement3217 for uncovered resource13; the B4 two-bank study rejected
placement3218 for incomplete coverage. These historical setup qualifications remain; no support repair is implied.
No command in this section is a request to rerun these studies during the algebra-only stage.

## Matched performance context: jobs 032–034

Recorded audits: 032/033 on 6 October, 034 on 9 October, geometry follow-up on 10 October. These results
motivated the fixed-polar decoder study; their training/native-receiver work is separate from E1–E9/A1–A3.

| Bank | Recorded completion | Purpose / principal conclusion |
|---|---|---|
| [032](../jobs/032_published_baselines/README.md) | 161/174 main rows; D4 11/24 | Native published-method adaptations versus explicit D0–D4; all other main groups complete. Incomplete D4 excluded from aggregate claims. |
| [033](../jobs/033_matched_d2/README.md) | 66/66; all 42 references reused | D2 on unchanged published codebooks; most native ODMA versus dense/D2 loss is receiver-side. |
| [034](../jobs/034_polar_mapping/README.md) | 12/12; all 36 controls present | Learned polar energies approach dense/D2; shared mixer worsens these runs and is retired. Checkpoint/energy audits passed. |

Shared production contract: real Gaussian MAC, B12/14/n256, K7/15/22/26, Eb/N0=-4:2:10 dB,
three seeds and 256 frames/cell/seed. Train distinct; evaluate distinct/IID separately. Known K/noise/codebook,
eight D2 layers, 200-epoch cap, patience 10 and best-checkpoint restoration. Fixed means encoder frozen,
decoder trained. Preserve exact-unit versus nominal/message-dependent energy conventions.

| Full-grid distinct mean PUPE | B12 | B14 |
|---|---:|---:|
| Fixed dense / D2 | .17290 | .28526 |
| Fixed polar / D2 | .18346 | .29620 |
| Learned polar energies / D2 | .17116 | .28776 |
| Shared mixer / D2, retired | .18735 | .30270 |

B14/K26/10 dB: native polar .55874; same polar/D2 .13712; learned energies/D2 .10617; dense/D2 .09831.
Close means are not formal equivalence. Balanced energies have fresh smaller-grid diagnostics rather than
matched full-grid PUPE evidence. Frame defect alone cannot rank performance: balanced/learned B14 defects
.00657/.00840 are below dense .01562, despite dense's lower measured PUPE. Report 8 retains that derivation.

D3/D4 use 1,024 non-oracle candidates obtained by scanning the full alphabet. Proposal misses count; refinement
cannot recover omitted words. Dynamic-CS native results remain unvalidated and excluded. Small-B ODMA/CCS
adaptations are not paper-scale reproductions. ODMA cap30 fixes premature SIC truncation; cap60 agrees in its
recorded native control. Bounds retain their conventions: achievability is an error upper bound, converse a
necessary-condition lower bound; neither certifies encoder/decoder optimality.

Local generated audits, when present: [033 review](../jobs/033_matched_d2/results/analysis/review_2026-10-06/REPORT.md)
and [034 review](../jobs/034_polar_mapping/results/analysis/review_2026-10-09/REPORT.md).
The deleted supervisor-meeting snapshot is no longer a navigation dependency.

## Earlier research retained for reproduction

| Jobs | Recorded completion | Retained conclusion / scope |
|---|---|---|
| 001–020 | See Results 03/04 | Original ODMA/global recovery, oracle controls and early CCS; contracts differ from 032. |
| 021–022 | 20/20 + 60/60 | Explicit factorized encoders/D0/D1; unequal budgets. Implicit multiplication leaves M-sized state. |
| 023–026 | 16/26, 8/8, 6/6, 6/6 | Sectioned execution and L1 equivalence pass; L>1 association/load failures remain. Missing 023 causes unrecoverable; do not resubmit unchanged. |
| [027](../jobs/027_sparse_density_frontier/README.md) | 72/72 | Sparse-density frontier; repaired dense endpoint has changed RNG consumption. |
| [028](../jobs/028_hash_skeleton_B14/README.md) / [029](../jobs/029_joint_encoder_decoder_B14/README.md) | 36/36 / 20/20 | Selected hash competitive; joint comparison also changes budget. Small-B offline selection does not scale automatically. |
| [030](../jobs/030_prototype_amplitude_frontier_B14/README.md) | 64/64 | Whole-vector sharing degrades; no longer the preferred compression route. |
| [031](../jobs/031_coordinate_amplitude_frontier_B14/README.md) | 72/72 | Coordinate J8 approaches unrestricted parent; later matched D2 comparison is in 033. Historical 120-epoch/patience5/noise conventions differ. |

[Results 03](../results/03_results.md), [Results 04](../results/04_results.md), Reports 1–6 and preserved manifests
retain detailed historical evidence, oracle assumptions and failures. None establishes complete B100 decoding.


## Returned Jobs 036–038: 1 November 2026

The [current handover](CURRENT_STATE.md#variant-status-register--update-with-every-research-handover)
and [tractability log](logs/POLAR_TRACTABILITY_LOG.md) summarize the latest decisions and caveats.
All generated results remain ignored. No jobs were submitted in this analysis.

```bash
uv run python jobs/037_polar_tractable/audit_results.py --out jobs/037_polar_tractable/results_analysis_NEW_DATE
uv run python jobs/038_polar_signatures/merge.py --out jobs/038_polar_signatures/results_analysis_NEW_DATE
```

The 1 November decoder audit checked 1,234,688 frame records: Job036 has 57 certified complete,
four source-guard failures, three uncertified partial and 17 absent original rows; Job037 has 60/60
complete. Its `results_analysis_2026-11-01/` contains inventory, per-cell statistics, paired seed
contrasts, log failures and `B14_K26_completed_families.png`. Only complete certified rows enter
comparisons. Missing local files do not establish live HPC state.

Job038 has 54/54 complete rows, 27,648 paired IID D2 frames. The merger's
`results_analysis_2026-11-01/summary.json` covers nine encoder arms and both 2x2 and common-D2
contrasts. `independent_full_audit.json` records independent reconstructed-signal, matrix, unit-power,
paired input and frame-PUPE checks for every row; `independent_repair_audit.json` adds calibration
diagnostics for the twelve new arms. `paired_encoder_contrasts.png` shows the three-seed t intervals.
All hard outputs have count at most one; B12/K26 has an observed 0.4307% collision floor. Four-arm
repair effects are encouraging but inconclusive against the balanced reference/fixed dense.


## Higher-order intersections and source frequency: 5 November

**Question.** Which higher-order encoder geometry should guide a CRC/constraint redesign, and how often does its exact ambiguity arise under the source? Report 8 Section 6 extends the weighted support-intersection identity: an alternating r-dimensional payload cube compares two groups of 2^(r-1) words and has squared distance 4^r times the energy in the intersection of the r encoded difference supports. This is the existing affine-coset character identity in another basis, not a novelty claim or a characterization of every count contrast.

**Verification.** `tests.polar_sum_geometry_checks --higher-order-only` checks 108 identities for r=2/3/4 across b6/CRC8/Nc32 and b87,b88/CRC16/Nc512, with random independent directions, translations and positive energies. All direct symbol contrasts and distances agree. A three-bit linear toy using character rows1–6 has36/120 distinct pair/triple sums; its330 four-message multisets have329 sums, with the single alias {0,3,5,6} versus {1,2,4,7}. It is a counterexample, not a proposed replacement encoder.

**Source audit.** The expected number of j-user subsets sharing one pattern is choose(K,j)/P^(j-1); it bounds the probability of any occupancy-j pattern. An independent exhaustive five-user/three-pattern calculation verifies this formula for j=2/3/4. At B100/K100/P8192 the expectations are0.604248,0.00240952,7.13267e-6. These are transmitted-source events, not error probabilities or bounds on false competing hypotheses. Distinct patterns still overlap physically.

Report 7's pair-rank criterion gives exactly 2^(b-rank(L0(d))-1) unordered representations of each nonzero-difference noiseless pair sum. Exhausting64 differences at b6 gives no ambiguous pair; sampling4096 uniform differences separately at b87 and b88 also finds none. The latter are finite samples, not universal uniqueness, near-distance evidence or decoder performance. They are compatible with the existing exact large-parent alias certificate. The final check, including the coset controls below, took 2.87s locally; this is structural-audit time, not receiver time.

**Concrete proposed encoder arm.** Include the placement prefix in the existing CRC while keeping the same polar input mask. Linearity makes this a known pattern-dependent sign mask of the original code. It preserves every within-pattern sum distance and energy-balancing constraint, changes cross-pattern correlations, and allows native CRC-SCL after an LLR sign adjustment. It does not improve terminal-check timing or remove within-pattern aliases. CRC masking is established machinery; its usefulness for these unknown-pattern URA competitors remains a hypothesis. The targeted audit checks 512 exhaustive small inputs, 64 random b87/prefix13 inputs, their original-channel leaf metrics and 128 four-copy sum-distance identities. No performance experiment or production change is claimed.

**Decision.** Maintain the original balanced decoder benchmark. A future CRC/constraint arm should separately target early prefix discrimination and the noisy joint contrasts actually involved in decoder failures, including mixed patterns; retain equal payload, resources, energy and charged work. Repairing a rare exact same-pattern witness alone is insufficient evidence for such a change. No complete receiver experiment was run here.

Artifacts: `results/polar_higher_order_2026-11-05/geometry.json`, `crc_regression.json`, source snapshot and verification record. Reproduce:

```bash
uv run python -m tests.polar_sum_geometry_checks --higher-order-only --output results/polar_higher_order_NEW/geometry.json
uv run python -m tests.polar_sum_geometry_checks --crc-geometry-only --output results/polar_higher_order_NEW/crc_regression.json
```

## CRC support intersections and check timing: 4 November

Requested targeted follow-up to Report 8; the reference encoder and all production receivers remain unchanged. Report 8 Section 6 derives the weighted quartet identity, the equivalence between same-pattern pair uniqueness and a binary intersecting code, and a fixed-parent obstruction for any sixteen linear checks. The coding notion is classical; no new-code or PUPE claim is made.

```bash
uv run python -m tests.polar_sum_geometry_checks --crc-geometry-only --output results/polar_crc_geometry_2026-11-04/checks.json
```

The generated directory contains `checks.json`, the stdout copy, source snapshots and `sha256.json`. At `(b,Nc,CRC)=(6,32,8),(87,512,16),(88,512,16)`, the even/odd parent shortened dimensions are respectively `5/5`, `42/42`, `42/42`; after the current CRC they are `0/0`, `26/27`, `26/27`. All coordinate-bit partitions were also checked. Independent dense GF(2) elimination agrees with integer-bitmask ranks; nullspace vectors are re-encoded by the actual encoder. The b87 disjoint-word witness uses zero-based payload supports `[7,12,22]` and `[5,6,7,8,9,10,12,13]`; the b88 witness uses `[8,13,23]` and `[6,7,8,9,10,11,13,14]`. For either witness a,b, the two pairs `{0,a xor b}` and `{a,b}` have identical signs summed coordinatewise.

Ninety-six translated weighted-quartet checks have maximum distance-identity error zero in this run. Thirteen exhaustive small pair censuses, including both intersecting and nonintersecting codes, agree with the criterion. Systematic prefix-check nullities are zero through all b payload decisions and then increase one per CRC bit. Runtime is 0.52 seconds locally, excluding imports; this is structural verification rather than decoder timing. No large payload alphabet, physical placement bank or observation was enumerated. The dimension bound is polynomial for a supplied split, not a polynomial census of all sum ambiguities.

The 42-dimensional parent subcodes imply that any 16 linear outer checks, including CRC/input-permutation alternatives within the fixed mask, leave at least 26 dimensions on each disjoint side. This is a worst-case same-pattern obstruction, not a source-averaged error floor. It does not preclude a CRC redesign improving early path survival or noisy decoding. A different parent mask/dynamic-frozen construction must be assessed separately. The full 5G NR chain remains outside this local encoder contract. No receiver campaign or HPC job was started.

Verification: the structural entry point passes, and all 14 existing joint-prefix/energy-geometry unit checks pass. Report 8 compiles to 12 pages with no undefined references/citations, TeX errors or overfull boxes; the added Section 6 on pages 8–10 was rendered and visually checked. `verification.json` records the final PDF hash.

## Grouped occupancy beam and likelihood failure: 5 November

This follows the active grouped joint-search goal. `diagnose_cell_beam.py` is an unregistered complete diagnostic under the ordinary `run(scenario, **params) -> (counts, meta)` contract. It keeps counts in a common disjoint partition of pattern subsets and affine payload cells, branches over every allocation when splitting a cell, and preserves the exact IID binomial/factorial source law. Conditional cell moments come from quotient characters without enumerating payloads. Its ordinary score replaces the unresolved sum by a diagonal Gaussian. At complete singleton refinement, it independently re-encodes the multisets and performs physical-likelihood count-tail readout. A cap returns empty counts with `complete=false`, not invented payloads.

Recorded commands (use a fresh output path for replay; each directory preserves its executed source snapshot and prospective design):

```bash
uv run python jobs/037_polar_tractable/diagnose_cell_beam.py --out results/polar_cell_beam_2026-11-05_small
uv run python jobs/037_polar_tractable/diagnose_cell_beam.py --large --out results/polar_cell_beam_2026-11-05_large
uv run python jobs/037_polar_tractable/diagnose_cell_controls.py --source results/polar_cell_beam_2026-11-05_small --out results/polar_cell_beam_2026-11-05_controls
uv run python jobs/037_polar_tractable/diagnose_cell_beam.py --priority density --out results/polar_cell_beam_2026-11-05_density_small
uv run python jobs/037_polar_tractable/diagnose_cell_beam.py --priority density --large --out results/polar_cell_beam_2026-11-05_density_large
uv run python -m unittest tests.polar_cell_beam_test tests.polar_joint_prefix_test tests.polar_energy_geometry_test
```

All runs use W32, original balanced waveforms, IID messages, adaptive parity splits and observation-based L1 pattern ordering. `balanced` divides a pattern cell into equal halves; `isolate` separates its highest-ranked pattern from the remainder. The initial priority is expected occupancy times log cell size; the separately declared density follow-up uses expected occupancy divided by cell size. The latter was selected after seeing the initial failure, so it is exploratory. The small panel has four archived B14/K26 cases, in order `(3202,4dB,0)`, `(3202,4dB,2)`, `(3202,10dB,2)`, `(3203,4dB,0)`, with b6/CRC8/Nc32/n256/P256. Each small run completes within the 2,000-refinement cap.

| Receiver/control | Missed copies on the four frames, each out of 26 |
| --- | --- |
| Archived DEC-14 | 0, 18, 0, 1 |
| Initial grouped, balanced | 22, 25, 23, 23 |
| Initial grouped, isolate | 22, 24, 25, 24 |
| Initial grouped, supplied pattern occupancies | 0, 3, 1, 1 |
| Density grouped, balanced | 16, 18, 22, 17 |
| Density grouped, isolate | 10, 22, 18, 16 |
| Density grouped, supplied pattern occupancies | 1, 0, 0, 0 |
| Whole-word beam, supplied pattern occupancies | 0, 0, 0, 0 |

Supplied occupancies are an oracle in both controls. The whole-word reference enumerates all 64 payloads for each supplied pattern and uses the same diagonal remaining-pattern continuation. It evaluates 51,264 word extensions per frame. Its zero errors prevent interpreting the favourable oracle grouped rows as a grouping advantage. These four selected frames are failure diagnostics, not a population estimate or matched-total-work campaign.

The initial balanced beam first loses the true joint allocation at steps `4,3,4,4`, all during pattern refinement; the correct allocation was generated and then pruned, with no true copy outside the active partition. On those identical child sets (334,441,300,299 children), diagonal true-child ranks are `125,84,189,92`; full-covariance ranks are `110,66,188,101`. All exceed 32. Dense covariance costs about 0.09–0.13 seconds per local cut at n256 and is not a B100 implementation. The parent-minus-summed-child Gaussian log-weight discrepancies on the true parent are approximately `[-.035,.258,.103,.333]` diagonal and `[.087,.287,.067,.176]` full. Small discrepancies do not bound shared approximation error. Density-isolate postpones first loss to steps `27,90,53,93`, with payload refinement responsible on the first three frames. Thus the scheduling change alters the bottleneck, but does not repair the receiver.

The B100 probes reuse synthetic balanced bank4501/frame0 at K100/0.5dB, b87/CRC16/Nc512/P8192/n30000. Initial balanced/isolate runs hit cap64 after zero payload splits; first truth-allocation loss occurs at pattern steps3/54. Density balanced/isolate runs hit cap256 after respectively 242/255 payload splits; first loss is at pattern step3 / payload step11. All four return `complete=false`, and their result rows deliberately contain `misses:null`. The different caps prohibit a matched-work gain claim. Loss of the exact true joint allocation does not by itself establish that every useful word or low-loss alternative has been lost.

| B100 probe | Refinement cap | State scores | Pattern-symbol moment visits | Seconds including observer |
| --- | ---: | ---: | ---: | ---: |
| Initial balanced | 64 | 28,835 | 15,075,328 | 9.196 |
| Initial isolate | 64 | 137,920 | 271,597,568 | 58.063 |
| Density balanced | 256 | 23,922 | 12,830,720 | 7.869 |
| Density isolate | 256 | 4,156 | 8,649,728 | 1.241 |

Each state score touches n coordinates. The truth observer costs respectively .129/.103/.445/.206 seconds and has no return path into receiver decisions. The estimated B100 state arrays use 29.3 MiB; live-cell moments and model geometry are extra, and these estimates are not process RSS. The initial small balanced/isolate runs take approximately .39–.41 / 2.41–2.57 seconds excluding the observer. The implementation recomputes both children from their pattern subsets, so repeated isolate splitting can incur O(P² Nc) moment visits; complement raw-moment reuse is a possible optimization, not an inference correction.

Report 9 Entry AM records two independently checked limitations: matching even full conditional covariance need not preserve the exact likelihood mixture under a split; and exact group-mass ranking alone need not retain the most probable descendant. The latter uses an actual b2/CRC4/Nc8 one-pattern encoder with posterior `(.399,.001,.3,.3)`: a width-one group beam keeps the .6-mass pair and loses the .399 word in the .4-mass pair. This is an existence counterexample, not a typical-noise claim. Eight new finite tests also verify cell moments, repeated-message source masses, unpruned posterior/count-tail agreement under both priorities, and explicit cap/oracle handling. Together with the existing checks, all 22 tests pass.

Decision: park this Gaussian scoring rule as a primary decoder, retain the grouped state and moment identities, and test a code-aware within-cell likelihood on frozen payload-loss cuts before another complete receiver. Compare descendant bounds separately from group mass. No encoder change, new DEC ID, HPC submission, useful B100 receiver or novel generic grouping/SCL claim follows. The source snapshots and completion records preserve all 28 receiver runs and four matched-child controls; final report/test verification is in `results/polar_cell_beam_2026-11-05_verification/verification.json`.

## Affine-cell likelihoods and inner discovery failures: 5 November

This executes the preceding frozen-cut gate. `diagnose_cell_likelihood.py` extracts the identical unpruned children at the density-isolate beam's first payload loss: B14 seed3202 `(4dB,frame0,step27)`, `(4dB,frame2,step90)`, `(10dB,frame2,step53)` and B100 bank4501/frame0/step11. The fourth small case first loses a pattern allocation and is outside this specific payload-cut comparison. Source waveforms and observations are hash checked. Focus is the pattern being split, selected without truth; the ordinary query never receives the true patterns or messages. The saved observer identifies the unique true joint child only for evaluation. These are exploratory selected cuts, not a held-out receiver panel.

The new local providers remove one/two focus-copy moment contributions, retain the other users' diagonal Gaussian, and integrate legal discrete copies. They use affine/CRC-constrained SCL, the existing four-symbol polar kernel, or XOR-first difference/conditional search. Cell sizes, not list lengths, normalize their positive likelihood sums. A common source law selects one/two focus copies uniformly with the appropriate occupancy weights. All pruned SC-prefix cylinder probabilities are counted to bound omitted legal mass under the original channel-bit law. The XOR variant projects both affine cells onto a difference cell, then restricts the first-copy cell conditional on each difference; every difference has an equal-sized affine fiber. Outer omitted mass and inner prefix bounds give a valid pair-mass interval. The XOR discovery guide still omits the conditional code partition. No change to the encoder, production SCL, or registered receiver catalogue is made.

Recorded commands, using fresh output directories for replay:

```bash
uv run python jobs/037_polar_tractable/diagnose_cell_likelihood.py --source results/polar_cell_beam_2026-11-05_density_small --out results/polar_cell_likelihood_2026-11-05_small --widths 8 32 128
uv run python jobs/037_polar_tractable/diagnose_cell_likelihood.py --source results/polar_cell_beam_2026-11-05_density_large --out results/polar_cell_likelihood_2026-11-05_large --large --widths 32 128 512
uv run python jobs/037_polar_tractable/diagnose_cell_likelihood.py --source results/polar_cell_beam_2026-11-05_density_small --out results/polar_cell_likelihood_2026-11-05_pair_small --order 2 --widths 32 128
uv run python jobs/037_polar_tractable/diagnose_cell_likelihood.py --source results/polar_cell_beam_2026-11-05_density_large --out results/polar_cell_likelihood_2026-11-05_pair_large --large --order 2 --widths 32 128
uv run python jobs/037_polar_tractable/diagnose_cell_likelihood.py --source results/polar_cell_beam_2026-11-05_density_small --out results/polar_cell_likelihood_2026-11-05_xor_small --order 2 --pair-rule xor --widths 8 32
uv run python jobs/037_polar_tractable/diagnose_cell_likelihood.py --source results/polar_cell_beam_2026-11-05_density_large --out results/polar_cell_likelihood_2026-11-05_xor_large --large --order 2 --pair-rule xor --widths 8 32
uv run python jobs/037_polar_tractable/diagnose_cell_partition.py --source results/polar_cell_beam_2026-11-05_density_large --lists results/polar_cell_likelihood_2026-11-05_large --out results/polar_cell_partition_2026-11-05_large
uv run python -m unittest tests.polar_cell_likelihood_test tests.polar_cell_beam_test tests.polar_joint_prefix_test tests.polar_energy_geometry_test
```

Each list-query directory preserves its prospective design, executed source/test snapshot, `cuts.jsonl` and completion marker. Pair and XOR stages were selected after seeing preceding results and use the same cuts. Rerunning historical snapshots requires the recorded source version; later additions leave the initial one-copy calculation unchanged but are not silently claimed byte-identical.

| B14 cut, in the order above | Generated children | Gaussian true-child rank | Exact one-copy rank | Exact two-copy rank |
| --- | ---: | ---: | ---: | ---: |
| 4dB frame0 | 52 | 33 | 28 | 25 |
| 4dB frame2 | 42 | 36 | 35 | 35 |
| 10dB frame2 | 47 | 38 | 36 | 36 |

One-copy list32/128 calculations equal the explicit finite reference on these cuts. Joint pair128 and XOR32-by32 also reproduce the exact two-copy ranks. Only the first cut is rescued within W32. Thus the other two failures cannot be attributed to missing inner-list mass for these exact local sums; outside-user continuation and the limited coupled group remain separate. No improvement in full-receiver PUPE follows from the rescued cut.

The B100 cut has44 children; its correct allocation ranks34 under the original Gaussian. The selected pattern4264 actually contains two users, in cells8/22 with84/77 free payload bits, while the remainder cell contains98 users. This truth is used only to describe the diagnostic. The ordinary query scores every supplied child. Results are:

| B100 local provider | Widths | Lower-score true-child ranks | Seconds for all children |
| --- | --- | --- | --- |
| One discrete copy | 32,128,512 | 2,9,9 | .865,1.344,3.065 |
| Two copies, four-symbol | 32,128 | 9,13 | 3.888,6.197 |
| Two copies, XOR-first | 8-by8,32-by32 | 24,22 | 3.114,12.998 |

Every tested B100 interval permits true-child ranks1–44. Lower-score retention is therefore provisional. The one-copy width128/512 lists contain one of the two true words in the true child, but not the other. Neither joint nor XOR pair lists contain the transmitted pair; XOR-first misses its difference before conditional first-copy discovery. Width labels do not imply matched work: XOR32 performs up to32 inner SCL32 queries and returns up to1024 ordered pairs per pair query.

**Exact missing-term witnesses.** Independently encode the true word/pair and evaluate its probability under precisely the same local surrogate. At the true child, the missing cell22 word's log contribution minus the log of the *entire* width512 one-copy list is27.687894; it individually outweighs all512 retained leaves. For the joint width128 pair list the corresponding log ratio is122.029280; for XOR32-by32 it is128.644726, with the true difference absent. These are strict lower bounds on the missing mass relative to the recorded list, without Monte Carlo or an assertion that truth is the global mode. They use an oracle witness, not an oracle-aided decoder. The `truth_witnesses` function in `diagnose_cell_partition.py` reproduces the records; the three large-query folders preserve `truth_witnesses.json` and `truth_witness_source.py`.

**Independent complement estimates.** The sequential proposal samples every free input with its ordinary SC probability and forces the affine/CRC inputs. Its channel-probability/proposal ratio is the product of forced-bit probabilities, bounded by one. The exact listed mass plus an independent importance estimate of unlisted words is therefore unbiased before taking logs. Four fixed-seed replicates use1024 draws in each of76 query contexts and each return rank9. Nevertheless median omitted-weight ESS is1.013/1.187/1.028/1.116;65–73 of76 contexts have ESS at most2. Each replicate costs6.71–6.84 seconds and398,458,880 recursive LLR entries, excluding extraction. These estimates cannot certify the ranking or justify replacing group evidence by the listed mass. The stable rank does not establish precision. The importance stage and all seeds were declared before its run.

**Algebra and decision.** Report9 Entry AN records the normalized queries, disjoint-prefix bounds, affine difference/fiber identity and complement estimator. Report10 describes these as local controls rather than complete receivers. The primitive is valid, but narrow inner lists severely miss high-weight completions on this B100 case. Next test whether whole-code constraint messages can guide inner discovery before prefix pruning, retaining the original physical weights for returned leaves. Do not equate such proposal guidance with an exact partition calculation. The two small exact-local failures separately require a better outside continuation or larger coupled group. The active grouped-search goal remains unresolved.

Verification: eight new finite tests cover exact affine lists/metrics/mass intervals, normalization, joint sums with repeats, XOR projection and fiber counts, sequential proposal mass and complement identities. Together with the prior tests, all30 pass. Final source/result/report hashes, build status and rendered-page checks are recorded in `results/polar_cell_likelihood_2026-11-05_verification/verification.json`. No HPC submission or new complete decoder is claimed.


## Fresh B100 bounded-interference opportunity assessment — 6 November (prospective)

The new active research goal begins with seeds4601–4608, frames0–3, fixed B100/K100/.5dB balanced encoder, IID source and count-PUPE. Native SIC and the frozen progressive/ungated four-by-eight SCL512 controls share each physical observation. No new receiver is claimed. From the ungated action, at most eight missed distinct IDs per frame receive six explicitly oracle-pattern conditional queries: unchanged, one/two truth-labelled corrections, one/two observable weak releases, and all-error correction. The same list width and final effective variance are held fixed. Missing-word corrections and false-cancellation restoration are signed complete waveforms with explicit copy counts. Correction order is overlap energy for the oracle and physical residual correlation for weak release. Unknown-pattern difficulty, absent candidate IDs and receiver readout remain separate. The tractability log owns the detailed prospective rationale and falsification gates.

Artifacts and frozen source/provenance: `results/polar_bounded_opportunity_B100_2026-11-06/`. The declaration will precede outcome execution. Record full receiver time (including native), initialization, all queries/scans, observer work and storage, plus input hashes and all candidate/output identities. This32-frame pilot cannot establish a full decoder gain or population transfer. Completed outcomes and subsequent gates are recorded below.


**Completed pilot.** All32 frames completed under the frozen design. Native SIC, progressive SCL512 and ungated rollback miss246/189/181 of3200 copies (7.688%/5.906%/5.656%). Mean receiver times including the full native front end are7.312/8.484/8.481s; amortizing bank construction over its four frames gives7.571/8.743/8.740s. The two continuation controls each add1024 SCL512 calls to17547 shared SCL128 calls and each totals479 full-bank scans. The observed pilot differs substantially from the earlier256-frame mean: two frames contribute145 of the181 rollback misses. Do not infer a population deterioration from this small bank.

The rollback bank leaves178 true copies unavailable, so only3 misses can possibly be repaired by selecting from that bank. The diagnostic examined52 missed IDs,49 unavailable;129 copies were left unexamined by the prospective eight-target/frame cap. Of the49 unavailable IDs, unchanged/oracle1/oracle2/weak1/weak2/all-other-error-correction queries return14/24/24/14/16/39. Oracle1 gains10 and loses0 relative to unchanged; oracle2 gains11 and loses1. Seven oracle1 gains require another unavailable message; only three can be obtained by undoing available false cancellations. Eight gains involve a same-pattern correction. Weak2 gains3 and loses1. Of49 unavailable examined IDs,34 rank in the final screen's top32, while26 had no true-pattern query in the prior rescue stage. All six diagnostic arms receive the true target pattern; list inclusion is not a count-PUPE improvement.

The observer uses312 SCL512 calls,32 scans and12.440s total. Eight bank constructions total8.286s. Actual in-process study time is330.684s, sharing native computation while executing both continuations and all observers. The conservative external process-lifetime bound, including imports and completion-observation delay, is355.299s. Peak process RSS is609779712 bytes; the two stored geometry arrays use67108864 bytes. These are local timings, not a hardware-normalized benchmark. No receiver time omits its native initializer.

**Selected joint-primitive capability control.** The declared three contexts are4601/frame0/pattern4418,4601/frame2/pattern6137 and4607/frame0/pattern451, selected because one oracle correction exposes a second unavailable same-pattern message. Existing four-symbol joint SCL128 finds both complete messages on two of three actual residuals; ordinary SCL512 finds neither on all three. Oracle isolation of the pair leaves the same two successes and one failure. Joint calls take.167–.179s versus.034–.039s for the ordinary control. Six joint and six single calls plus reconstruction cost3.538s in process,5.392s including startup; new geometry costs2.002s and peak RSS is700694528 bytes. These are selected supplied-pattern controls, not population success rates or a new decoder. The existing ten pair-kernel finite tests pass. The useful result is that simultaneous discovery can work on some actual B100 residuals at a small absolute per-context cost; the failed isolated pair preserves a genuine limitation of this primitive.

**Next gate, frozen before implementation:** `receiver_gate_design.json`. From each ungated action, rank patterns without truth. Compare top-four-pattern joint128 plus ordinary512 queries with24 ordinary512 queries, restoring accepted copies of the queried pattern in both arms. Use the same candidate/count readout and charge all work. The24-call comparator is calibrated from the above per-call timings, not guaranteed equal runtime; actual total times decide comparability. Gate continuation on strictly fewer development count misses, no more than15% higher mean total receiver time and useful IDs contributed by joint queries. If it passes, freeze code before64 fresh full frames at banks4701–4708/frames0–7. No broader decoder claim, width sweep or fresh outcome is implicit.

Reproduction from the repository root (thread variables fixed to1 as in the frozen design):

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 uv run python results/polar_bounded_opportunity_B100_2026-11-06/assessment.py check
# For a new run, copy the frozen tree into a separate workspace/results location; output files open exclusively.
uv run python results/polar_bounded_opportunity_B100_2026-11-06/assessment.py freeze
uv run python results/polar_bounded_opportunity_B100_2026-11-06/assessment.py run --seed 4601
# Repeat run for4602 through4608, then:
uv run python results/polar_bounded_opportunity_B100_2026-11-06/summarize.py
uv run python results/polar_bounded_opportunity_B100_2026-11-06/capability.py
uv run python results/polar_bounded_opportunity_B100_2026-11-06/verify.py
uv run python -m unittest tests.polar_pair_proposals_test
```

The original frozen declaration and result files are immutable. Replaying an occupied output folder is deliberately refused. Source snapshots, input/result hashes, per-frame actions and full conditional lists are retained together. Reports9/10 already describe the joint primitive in EntryZ/DEC30's component definition; no new algebra, DEC ID or report edit is needed for this pilot.


**Completed observation-only gate: failed the declared matched-control criterion.** The first implementation's baseline-readout consistency assertion caught a fresh/native candidate interface error; its incomplete output and frozen source remain at the root of the artifact directory and are not used for conclusions. The correction reconstructs `final_found` from rescue `new_ids`, reproduces all32 original actions, and preserves native accepted-word repetition rules. The prospective amendment adds ordinary24 search on the unchanged residual alongside the restored-pattern control, preventing restoration from handicapping the comparator. The fixed joint receiver itself remains top4 patterns, one joint128 plus one ordinary512 query each, with the same count readout. Repaired source, declarations, all32 completed rows and summaries are under `receiver_repaired/`.

| Receiver on the32 development frames | Missed copies /3200 | Optimistic bank miss floor | Mean total seconds, including native and rollback |
| --- | ---: | ---: | ---: |
| Original rollback |181|178|8.481|
| Joint discovery continuation |175|172|9.313|
|24 ordinary lists, restored-pattern contexts |171|165|9.331|
|24 ordinary lists, unchanged residual |171|166|9.330|

The joint arm adds128 joint128 calls and128 ordinary512 calls; each ordinary comparator adds768 ordinary512 calls. All arms add32 pattern scans and the same32 candidate/count readouts. Bank setup is common and separately charged; amortizing the original setup adds.259s/frame to every total. Replaying both ordinary controls and the joint arm costs90.095s in process and91.997s including startup, plus the already-charged original receiver runs; reconstruction of eight banks costs8.180s within this replay total. Peak RSS is552960000 bytes. One cannot add only the continuation time and present it as the full receiver cost.

Four correct complete IDs occur in joint proposals but in neither ordinary continuation bank. The identical count readout retains their value: a diagnostic union of all three constructed banks gives167 misses, versus171 for either ordinary arm. This union incurred all three discovery costs and has no matched-cost gain claim. Thus useful simultaneous discovery survives the readout, but this fixed allocation trades away more ordinary discovery than it gains. That is a scoped workload-allocation failure, not proof that pair discovery or the broader decoder objective is impossible. The scheduled64-frame fresh validation is **not triggered**. No width, order or nearby budget sweep is selected.

A separate exact diagnostic identifies why late cancellation repairs cannot cover all remaining errors. Bank4606/frame2's native trajectory accepts31 correct messages and zero false messages, then stalls; it leaves69 misses, and rollback still leaves65. Native only adds words, so every cancellation on that trajectory was correct. The other deep-stall frame has two false native cancellations and80 rollback misses. Together these two frames contribute145/181 original rollback misses. This finite observation motivates a different next question: can information from still-undecoded users support discovery before complete-word CRC acceptance? It does not validate any soft multiuser algorithm or estimate the prevalence of this regime.

Verification includes six independent finite residual/copy checks, ten existing pair-kernel tests, three existing rollback tests, all32 original count-action reproductions, all96 completed-arm count/bank/trace audits, an end-to-end joint receiver replay on4601/frame2, and an18-query exact conditional replay on4601/frame0. Dense/sparse residual agreement is within6.94e-17. The receiver audit also evaluates the common bank without new discovery calls; it costs20.226s, separately from receiver timings. Hashes and reproduction metadata are in the two `verification.json` files. No test of a64-frame transfer panel is claimed.

Additional reproduction commands (use a fresh copied workspace/output tree; the recorded files open exclusively):

```bash
uv run python results/polar_bounded_opportunity_B100_2026-11-06/receiver_gate.py freeze
uv run python results/polar_bounded_opportunity_B100_2026-11-06/receiver_gate.py evaluate
uv run python -m unittest tests.polar_pair_proposals_test tests.polar_rollback_test
```

The assessment is a completed research checkpoint, not completion of the active decoder goal. Before another implementation, derive and price a mechanism addressing a correct-but-stalled cancellation trajectory, including unknown patterns, legal code support, normalization/approximation, complete-message readout and all repeated-context work. The same frozen encoder remains mandatory.


**Stalled-frame causal controls, completed.** The two prospectively selected deep stalls4601/frame3 and4606/frame2 retain83/69 missing native copies, with2/0 false cancellations. The terminal screens cover67/55 missing copies. Querying all supplied true patterns at the fixed residual gives2/4 true copies atSCL128 and12/10 at512; oracle word isolation gives80/69 and83/69. Restoring all false cancellations gives5/4 and9/10. These static controls establish interference sensitivity, not that a new payload decoder is necessary. Unique work is386 calls at each width; native replay13.537s, geometry1.944s, in-process33.525s, external34.711s, peak RSS476725248 bytes.

On4606/frame2 only, supply the entire remaining pattern multiset, including its repeated pattern. At unchanged SCL128, global Gaussian interference returns4 true words, exact known-support mean/variance Gaussian messages21, and exact initial physical-resource mixture messages22. The last calculation is exact per resource under independent uniform source symbols, including constants; its product still omits interferers' cross-coordinate code dependence. Its112179 mixture entries cost.068s, support construction.006s, and each68-query arm about.85s. Full execution11.027s in process/13.002s external, including native7.358s and geometry1.001s; peak476299264 bytes. This is chiefly an oracle location-information gain, not a calibrated pattern posterior or evidence that exact mixtures dominate.

The subsequent oracle-pattern hard-SIC control changes the causal conclusion. With only remaining pattern counts supplied, it accepts the first CRC-valid SCL128 word per pending pattern, no truth filtering, observed ordering, parallel cancellation, and ordinary global interference variance. It recovers all69 remaining copies, leaving zero misses and zero false copies. Accepted counts per round are4,4,6,8,9,7,9,13,8,1. Its391 calls and10 scans cost5.064s continuation; full replay including native and geometry13.428s in process/15.319s external, peak447840256 bytes. Thus unknown-pattern query selection can be enough to unlock this particular large stall; soft feedback is not shown necessary. These are reused conditional diagnostics and do not estimate prevalence or population gains.

Sources, prospective declarations, complete query lists and costs are together under `results/polar_bounded_opportunity_B100_2026-11-06/stall_diagnostic/`. `audit.py` verifies all152 target rows,772 unique queries,68 support contexts, frozen hashes, finite exact legal-source sums (maximum error2.23e-16), and deterministic391-query cascade replay. It independently checks copy budgets, first-valid decisions and remaining-pattern accounting. The audit's first attempt compared an unordered count map as an ordered list; semantic map comparison corrects that audit-only issue. Completed audit7.107s, peak495697920 bytes, separately charged. No diagnostic source or outcome was changed.

Reproduction uses a fresh copied output tree because result files are exclusive:

```bash
uv run python results/polar_bounded_opportunity_B100_2026-11-06/stall_diagnostic/run.py freeze
uv run python results/polar_bounded_opportunity_B100_2026-11-06/stall_diagnostic/run.py run
uv run python results/polar_bounded_opportunity_B100_2026-11-06/stall_diagnostic/support.py
uv run python results/polar_bounded_opportunity_B100_2026-11-06/stall_diagnostic/cascade.py
uv run python results/polar_bounded_opportunity_B100_2026-11-06/stall_diagnostic/audit.py
```

The next gate is joint occupancy-guided query selection, not another SCL width or pair-allocation sweep. Its source-moment, cost and falsification contract is declared in the tractability log before implementation. No positive full-system result is claimed.


**Joint occupancy projection: local rank gain, complete receiver gate failed.** `stall_diagnostic/activity.py` masks physical resources touched by a constant code output, then fits nonnegative pattern counts of totalR by least squares to squared-residual source moments. The exact IID source identity includes multiplicities; applying it to a data-selected SIC residual is a surrogate, not a posterior identity. No payload bits or parity values are fixed. Both selected large projections converge with convex objective-gap certificates in24/26 iterations and.218/.233s; matrix setup costs.024s each and about49.85MB. Fitted rankings admit0/3 static decodable seeds on the two stalls, versus0/2 for the same masked marginal-energy guide and0/0 for the original absolute screen. This passed the frozen rank-only gate. An independent physical scatter audit verifies the fitted objective, feasible counts and dual gap without reusing the sparse matrix builder; finite legal-source enumeration and a separate constrained optimizer also pass.

The frozen complete continuation starts from native SIC, uses SCL128/global interference variance and parallel first-valid cancellations, then a common multiplicity-capable restricted count action. Joint queries topR+5 fitted occupancies; energy and original absolute-residual controls getR+25 queries to price fitting work. Fixed total caps are512/768/768 calls and30 rounds, with no width sweep. Native initialization and every fit/scan/matrix/readout are charged. The initial eight-frame run was stopped after source review caught a native-anchored readout that could retain at most ten new IDs in a deep stall. Its source, results and85.717s external cost remain in `activity_receiver/`, excluded from efficacy conclusions. `activity_receiver_amendment.json` freezes the same correction for every arm: readout starts from its completed SIC action, while accepted repeat eligibility retains the established residual gate. Search and gate criteria stay unchanged. `activity_receiver_repaired/` contains the completed frozen run.

| Receiver on32 development frames | Missed copies /3200 | Optimistic bank miss floor | Mean total seconds, including native |
| --- | ---: | ---: | ---: |
| Joint occupancy ranking |192|190|7.585|
| Marginal-energy ranking with extra ordinary queries |167|165|7.941|
| Absolute-residual ranking with extra ordinary queries |236|234|7.536|
| Archived SCL512 rollback reference |181|178|8.481 (archived timing)|

The three new arms share a fresh native replay (227.333s total), so their timings are paired. The archived rollback number retains its earlier timing and is not a simultaneously rerun timing comparator. Common geometry reconstruction7.865s adds.246s/frame when amortized over four frames per bank. Standalone geometry for an uncached frame must instead be charged in full. New continuation calls total827/1943/990, with38/51/31 scans. Joint matrix construction totals.568s and repeated fitting/ranking3.433s; energy matrix setup.558s and ranking.445s; absolute ranking.292s. Common-form readout costs.428/.433/.418s. Full actual study291.740s in process/293.218s external, peak468746240 bytes; this shares native work while executing all three continuations. Failed/aborted research work remains additional, not hidden in receiver timings.

Joint has0 frame wins,26 ties and6 losses against energy; it contributes zero correct IDs absent from both ordinary banks. Pre-readout and final misses are identical for all three arms, and only2 joint misses are possible to repair from its own generated bank. On the correct deep stall, joint/energy/absolute leave25/11/69 misses, with joint and energy exhausting their512/768 call caps. The cheap energy control's aggregate advantage over archived rollback is dominated by this frame: it wins3 frames, ties9 and loses20. Away from that one frame it misses156 copies versus116 for rollback. Therefore neither the local three-versus-two seed gain nor the energy aggregate is fresh population validation. The joint development gate fails; seeds4801–4808 remain unused. Do not increase fit iterations, change adjacent ranking heuristics or raise the call cap as an automatic next step.

The audit verifies all96 arm traces/count actions/bank floors and full source hashes; the24 traces shared with the partial run reproduce exactly. A standalone `run(scenario, mode="joint")` replay of4606/frame2 agrees, and finite readout checks retain sixteen complete discoveries plus a genuine repeated full message. Full audit29.739s, peak441401344 bytes, recorded separately. A paid-bank union with the completed joint action as trusted anchor leaves172 misses; this is a restricted readout diagnostic, not an optimum over that union or a matched-cost receiver. Reproduction (fresh copied output tree for outcome commands):

```bash
uv run python results/polar_bounded_opportunity_B100_2026-11-06/stall_diagnostic/activity.py freeze
uv run python results/polar_bounded_opportunity_B100_2026-11-06/stall_diagnostic/activity.py run
uv run python results/polar_bounded_opportunity_B100_2026-11-06/stall_diagnostic/activity_receiver.py freeze
uv run python results/polar_bounded_opportunity_B100_2026-11-06/stall_diagnostic/activity_receiver.py development
uv run python results/polar_bounded_opportunity_B100_2026-11-06/stall_diagnostic/activity_receiver_audit.py
# The fresh command is gated by the frozen development result and is not authorized by this failed gate.
```

**Scope of progress.** This is a supported rejection of point-occupancy ranking at the declared allocation, not impossibility of joint inference. The source identity, cheap convex fit and oracle pattern-cascade diagnostic survive. Unknown-pattern uncertainty used to form properly conditioned interference messages remains a distinct open question; no normalized construction or receiver for it is selected. The original full joint-parity objective remains unmet, and the new multiuser-aware goal stays active rather than being completed by these local gates.


**Exterior-conditioned interference queries — conditional gain, allocation gate failed.** Report9 AI now records the exact tagged-pattern mean identity: remaining means require a pattern-count covariance correction. Two positive count laws with the same unconditional means give different tagged interference. For the explicit uniform-legal-payload approximation, removing all resources which can carry a constant code symbol makes conditional source variance linear in those tagged means. This is not an exact posterior or a justification for ignoring code dependence in the resulting product-Gaussian likelihood.

`stall_diagnostic/cavity.py` removes a queried pattern's entire support from its activity-estimation observations, fitsR-1 nuisance counts by the unchanged certified simplex moment projection, and uses the resulting target-coordinate variances for SCL128. Cold initialization ensures target observations do not enter that fit. All8192 nuisance patterns remain eligible, including another copy of the queried pattern; fractional counts are moment estimates rather than posterior weights. Full words remain subject to the unchanged CRC/polar encoder. On the same supplied68-pattern bank of4606/frame2 (69 missing copies), the frozen results are:

| Conditional query | True copies returned | Code-query seconds |
| --- | ---: | ---: |
| Masked global Gaussian, SCL128 |4|.896|
| Exterior-fitted Gaussian, SCL128 |14|.886 plus fitting|
| Masked oracle-support Gaussian, SCL128 |20|.876|
| Unmasked global Gaussian, SCL128 |4|.874|
| Unmasked oracle-support Gaussian, SCL128 |21|.872|
| Unmasked global Gaussian, SCL512 |10|2.295|

Exterior gains10 without losing a masked-global true word; it has5 true IDs absent from ordinary512 and loses1 to that control. Source-variance MAE against known-support moments drops from.001654 to.000996. Those are evaluation-only source moments, not posterior calibration. Between1 and10 code coordinates are masked per queried pattern. Direct construction/fitting/decoding costs17.253s, including15.281s optimization, and fails the declared4x-ordinary512 cost screen despite recovering more than half the available oracle gain. Full study32.101s in process/34.217s external includes native replay7.521s, geometry1.094s and408 code calls, peak375996416 bytes. Sources, lists, counts and declarations are `cavity*` files in the existing results directory.

`cavity_batch.py` computes the same independently initialized masked quadratic problems through shared sparse products, in frozen batches of8. Per-column line searches, simplex projections and objective-gap stopping stay unchanged. All68 complete-message lists reproduce exactly; fitted counts differ by at most1.12e-15. Total query work falls to7.829s, including.025s matrix construction,.006s squared-operator preparation and.875s code queries; same-process ordinary512 queries cost2.295s. Actual new execution11.204s in process/13.119s external, peak425476096 bytes. Native initialization is reused and its7.521s remains charged to a standalone path; geometry costs1.033s. This passes the permissive computational screen, not a matched-cost receiver gate. The source and finite/full-dimensional moment audits verify correct tagging, legal full-message repeats, erased-observation invariance, independent columns and all68 objective-gap certificates. Serial/batch audits add3.631/2.616s, separately charged.

The subsequent observation-only selection gate uses the same native residual but supplies no true patterns: eight are ranked by the already frozen masked marginal-energy guide. Controls query24 ordinary512 patterns ranked by that energy guide or by the original absolute-residual guide. This approximately3.4x query allocation prices the measured per-context cost. All use the same native anchor and restricted count action, with whole-bank discovery audited separately.

| Observation-only continuation | New correct IDs | Remaining misses /100 | Full native + continuation seconds |
| --- | ---: | ---: | ---: |
| Eight exterior-conditioned SCL128 queries |2|67|8.286|
|24 ordinary SCL512 queries, energy ranking |4|65|8.232|
|24 ordinary SCL512 queries, absolute ranking |3|66|8.251|

One correct complete ID is exclusive to the exterior arm and is retained, but total recovery is worse at matched cost. Every arm's readout equals its bank miss floor, so this failure is discovery/allocation rather than readout. The frozen selection gate fails; no cascade, full32-frame receiver gate or fresh validation is triggered. Do not expand the eight-query allocation or change its ranker automatically. Actual selection study11.066s in process/13.739s external, geometry.980s, peak500088832 bytes. A separate3.634s audit reproduces all three continuations,56 selected query lists, actions, count budgets and source hashes. The `run(scenario,mode=...)` wrapper contains no truth inputs, but this one selected frame cannot establish population accuracy.

Reproduction uses a fresh copied output tree for the exclusive-write outcome commands. Preserve and regenerate the recorded verification objects before dependent freezes; the audit commands/checks are part of the gate:

```bash
uv run python results/polar_bounded_opportunity_B100_2026-11-06/stall_diagnostic/cavity.py freeze
uv run python results/polar_bounded_opportunity_B100_2026-11-06/stall_diagnostic/cavity.py run
uv run python results/polar_bounded_opportunity_B100_2026-11-06/stall_diagnostic/cavity_audit.py
uv run python results/polar_bounded_opportunity_B100_2026-11-06/stall_diagnostic/cavity_batch.py freeze
uv run python results/polar_bounded_opportunity_B100_2026-11-06/stall_diagnostic/cavity_batch.py run
# Recheck every stored batch count vector using the independent physical-gradient audit recorded in cavity_batch_verification.json.
uv run python results/polar_bounded_opportunity_B100_2026-11-06/stall_diagnostic/cavity_selection.py
```

Report9 extends existing AI only; no new entry or DEC ID. Its139-page PDF rebuild has zero box warnings or undefined references, and pages75–77/139 were visually inspected. Build/source/PDF hashes are in `cavity_pdf_build/verification.json`. The conditional operations and batching survive; the matched-cost allocation fails. Further work needs a distinct reduction in the cost of constructing weighted, correctly conditioned activity information, not another ranking or width sweep.


**7 November: normalized exterior count law — construction gate failed.** `stall_diagnostic/cavity_count.py` tests one prospectively frozen alternative to repeated occupancy fits. On the same exterior observations, it replaces the Fisher matrix of an auxiliary Gaussian variance likelihood by its diagonal. Positive per-pattern weights, the exact IID factorial prior and a fixed-total coefficient produce a normalized integer-count law. All multiplicities0..h enter before bounded numerical tail omission; the queried pattern's zero exterior column leaves its factorial factor unchanged. This preserves total-count dependence but omits specific overlap interactions and payload/code dependence. It is a conditional component, not a common exact posterior or complete receiver. No pattern rankings, list widths or query budgets are swept.

On exactly the previous68 supplied patterns from4606/frame2, require at least14 new correct complete IDs, at least one absent from ordinary512, and total conditional work no greater than the ordinary512 queries measured in the same process. Results:

| Conditional construction | New correct IDs | Exclusive to ordinary512 | Construction + code seconds |
| --- | ---: | ---: | ---: |
| Fisher-diagonal normalized counts, SCL128 |13|4|3.663|
| Ordinary unmasked SCL512 |10|—|2.379|
| Earlier exterior projection, supplied-bank reference |14|5|7.829 (archived batched timing)|

The count law fails both the14-ID retention requirement and cost threshold. Its.058s shared setup and2.707s per-query construction include2.647s normalizing count laws; code calls cost.898s. The coefficient tree performs892611468 products across68 queries. Two sparse row structures use99.799MB, and stored tree/factor arrays peak at3.014/5.177MB per query. Exterior feature corrections touch4851004 sparse entries in total. Numerical degrees7–9 yield evaluated omitted conditional mass bounds <=8.53e-12. They do not redefine the source or cap repeated patterns. Count means sum to68 with maximum discrepancy5.69e-14.

Native initialization is reused, with7.521s explicitly charged to each standalone path, plus new geometry1.113s. Including these gives12.297/11.013s for count/ordinary conditional paths. These remain conditional totals for supplied patterns; unknown-pattern selection and final count readout were not run. Actual study7.316s in process/8.582s external, peak external568033280 bytes; outcome serialization/provenance belongs to study cost. Frozen declarations/source snapshots, every list and mean vector, original input hashes and external costs are `cavity_count*` files beside the existing cavity artifacts.

Finite checks independently enumerate20 count vectors and4096 legal source tuples, test true truncation and non-power-of-two coefficient trees, and verify prior, repeated-message, zero-total and tilt identities. A physical finite example exposes the discarded interaction: exact payload-marginalized log cross-ratio1.24533, full Fisher.462963, unary-factor lawzero. This establishes an approximation obstruction, not a causal attribution for every large miss. The initial local constructor-interface error was corrected before the freeze and any large outcomes.

`cavity_count_audit.py` uses direct physical features and full-degree positive prefix/suffix convolution for all68 laws, independent of the production coefficient tree and tail omission. It verifies all complete-message lists, source/input hashes and costs; maximum mean/variance/normalizer differences are5.37e-13/1.36e-15/6.76e-15. Audit9.518s, peak591478784 bytes, separately charged. No subsequent observation-only allocation or fresh frame panel is triggered. Park these potentials and their direct implementation without adjacent-score or numerical-budget variants. The retained normalizer and finite interaction witness do not satisfy the full decoder objective.

Reproduction (outcome commands need a fresh copied output tree because declarations/results are exclusive):

```bash
uv run python results/polar_bounded_opportunity_B100_2026-11-06/stall_diagnostic/cavity_count.py check
uv run python results/polar_bounded_opportunity_B100_2026-11-06/stall_diagnostic/cavity_count.py freeze
uv run python results/polar_bounded_opportunity_B100_2026-11-06/stall_diagnostic/cavity_count.py run
uv run python results/polar_bounded_opportunity_B100_2026-11-06/stall_diagnostic/cavity_count_audit.py
```


**7 November: requirement audit and scoped negative assessment.** The active objective expressly permits a well-supported negative boundary if a proposed mechanism fails. This branch is supported by complete observation-only receiver gates, not inferred from the last conditional query alone. `results/polar_bounded_opportunity_B100_2026-11-06/phase_audit.py` rechecks the39 original source hashes, original artifact hashes, corrected source/declaration guards, observations, candidate banks, timing sums and288 recorded count actions. It derives the negative gate decisions from raw rows; earlier independent physical/query/full-wrapper audits remain applicable because their sources and inputs are unchanged. The audit takes.062s and creates `phase_assessment.json`. Its initial read treated the recorded unexamined `(word,copies)` list as a scalar; summing its copy counts corrected that audit-only interface mistake, without changing any experiment or result.

| Objective requirement | Authoritative evidence and outcome |
| --- | --- |
| Begin with frozen fresh B100 opportunity assessment | `design.json`, eight `frames_*.jsonl`, original `verification.json`:32 frames/3200 copies, declared before outcomes. This bank subsequently becomes development data. |
| Preserve encoder, physical model, IID source and known K/noise |39 frozen source/dependency hashes remain unchanged; fixed B100/K100/.5dB/b87/CRC16/Nc512/P8192/n30000 balanced fixture. |
| Matched SCL/SIC controls and complete costs | Original native/progressive/rollback arms; corrected joint and activity gates; native initialization plus each arm's construction, scans, code calls and readout. Geometry, startup, memory and observer/audit costs are recorded separately. |
| Distinguish oracle headroom from decisions using observations | Eight-target correction cap, supplied-pattern static/support/cascade diagnostics are explicit. Complete receiver `run` paths receive no truth; source inspection and query/action audits verify this separation. |
| Implement and test a bounded multiuser mechanism | Joint four-symbol continuation is a complete unknown-pattern receiver:175 misses versus171/171 at matched total time. Its prospective development gate fails. |
| Separate discovery, retention and readout | Joint bank floors172/165/166; four exclusive true IDs; same paid-bank readout167 with all discovery costs incurred. Activity floors190/165/234 versus192/167/236 final misses. Discovery remains the main deficit. |
| Test the distinct conditional construction before integration | Exterior allocation2 versus4/3 new IDs fails; normalized counts13 versus10 at3.663/2.379s fails. Positive finite algebra and conditional gains are retained with their limitations. |
| Fresh transfer/full-system gain before a positive claim | Neither prospective development gate passes, so the64-frame fresh panels are not triggered. No transfer or positive scalable-decoder claim is made. Later selected queries are not independent population validation. |
| Deliver the allowed negative boundary with reproducibility | Frozen sources, failed and amended runs, raw records, independent audits, costs and reproduction commands preserved. Report9 owns algebra; Report10 now describes the complete continuations and separates conditional components. |

**Supported conclusion.** At this operating point and these frozen allocations, simultaneous same-pattern discovery, point-occupancy ranking and the tested conditioned interference constructions do not earn a useful cost/accuracy advantage over their matched ordinary controls. There is genuine conditional headroom: the oracle-pattern cascade recovers all69 remaining messages in one selected stall, and joint/conditioned queries supply correct IDs absent from ordinary banks. This is why the result cannot be stated as encoder infeasibility or impossibility of scalable multiuser decoding. The negative boundary concerns the tested construction and allocation mechanisms. The positive decoder objective remains unachieved.

No new receiver is selected by the closure review. Reusing short-check bounds, moment scores or adjacent count potentials would repeat parked mechanisms without a new justification. Full code-to-activity/interference feedback is a distinct future question, but neither the identified-user polar SoIC literature nor the pilot/MIMO ODMA literature validates its activity weights, multiplicity handling or repeated all-pattern cost for this fixture. A new phase would first need a precise affordable code-evidence provider and a bounded observation-only falsifier; it should not begin with another sweep. This review runs no new receiver and claims no additional empirical gain.

Recompute the phase audit in a fresh copied output tree, preserving existing result files:

```bash
uv run python results/polar_bounded_opportunity_B100_2026-11-06/phase_audit.py
```
