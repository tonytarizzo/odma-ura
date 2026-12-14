# Native discovery before rollback

## What the likelihood compares

On a target resource, condition on a surrogate nuisance law with mean $m$ and variance $v$. A deterministic positive symbol contributes $a(y-m)/v-a^2/(2v)$ to the log likelihood ratio for adding a waveform. An unknown target sign contributes $\log\cosh(a(y-m)/v)-a^2/(2v)$ after folding about $m$. The latter identity follows by summing the two Gaussian densities at $y-m$ and its reflection. Each folded coordinate has the same law for either transmitted sign. Its conditional product therefore retains all magnitude information under independent Gaussian nuisances even if the target signs satisfy dependent CRC/polar equations. The signed SCL query still uses the complete actual code. Each returned candidate identifies both placement and payload. [Earlier held-resource model and controls](../041_polar_search/fold_results.md)

The common denominator contains the **same** $h-1$-user nuisance as the numerator and no target waveform. Fixed-load conditioning on absence of the placement would instead redistribute an additional user. The comparison supplies a tag-conditioned activity score. It is an approximation to placement selection under the IID source. The eight-fold update fits the known mean occupancy. Different placement scores can share chips, and first-pass nuisance estimates indirectly reuse observations. The resulting statistic serves as a relative ranking.

For a target placement $p$, let $S$ contain the distinct placements accepted so far in the current queue and let $D=S\cup\{p\}$. On a resource in physical fold $g$, the surrogate probability assigned to another transmitter's placement $q$ is

$$
\rho_q=\begin{cases}
  1/P,& q\in D,\\
  (1-|D|/P)\,\pi_{qg}/\sum_{u\notin D}\pi_{ug},& q\notin D.
\end{cases}
$$

Let $a_{iq}$ be the known chip amplitude on a resource occupied by $q$, with value zero elsewhere. Its sign has mean $d_{iq}=1$ on a deterministic positive code chip and zero on each nonconstant payload character. The per-transmitter mean is $m_i=\sum_q\rho_q a_{iq}d_{iq}$ and second moment $s_i=\sum_q\rho_q a_{iq}^2$. At remaining count $h$, the SCL input for a target amplitude $a$ is $2a[r_i-(h-1)m_i]/[\sigma^2+(h-1)(s_i-m_i^2)]$. The receiver stores the weighted sums over still-soft placements and unweighted sums for $S$. Accepting a new placement changes just its 512 incidences and eight fold normalizers. A repeated placement changes the remaining count again with no second removal from the stored sums. These are the exact marginal moments of the stated surrogate. The Gaussian demapper drops the other dependencies. The final count fit continues to permit repeated messages.

## Development mechanism

Each row uses the same twelve physical frames (7101–7112), 105 placements per frame, width 128 and ordinary CRC acceptance. Separate rows of this table do not increase the independent sample size.

| Native first round | Correct first choices | False first choices | SCL calls |
|---|---:|---:|---:|
| DEC-36, magnitude queue, held chip LLR | 278 | 1 | 1260 |
| Scalar folded queue, same held LLR | 287 | 1 | 1260 |
| Tagged folded queue, same held LLR | 308 | 2 | 1260 |
| Magnitude queue, one updated occupancy estimate | 296 | 5 | 1260 |
| Tagged folded queue and updated occupancy | 327 | 4 | 1260 |
| Magnitude queue, immediate SIC, stale initial nuisance moments and load | 369 | 3 | 1260 |
| Magnitude queue, immediate SIC, sparse nuisance update | 397 | 1 | 1260 |

The tagged queue contained 1041 true distinct placements across the twelve frames, against 945 under the original magnitude queue and 959 with a scalar folded score. The serial arm held the original queue fixed and moved the observation during its search. Its sparse conditioning gained 28 correct choices over immediate subtraction with stale powers, winning nine frames and reducing false choices by two. The online update resets the remaining prior of each discovered placement to $1/P$ and redistributes its previous soft mass across still-uncertain placements. It keeps repeated placements legal and requires one sparse update per accepted waveform. Enumeration of 72 tagged LLRs covers a repeated accepted placement, full restriction, and one- and two-nuisance sign mixtures. The original first choices were reproduced in order on all twelve frames.

The separately frozen joint gate compared both improvements on the same queue budget. The conditional queue with updated occupancies and sparse immediate SIC found 471 correct first choices and zero false on the same 1260 calls. It beat the stronger component on all twelve frames (74 extra in total). The maximum per-frame difference was 13 additional correct choices. These first-round counts came from separate local runs under different concurrent workloads.

## Complete development at 0.5 dB

The sixteen other historical frames (7113–7128) are a common cold development population. Each row uses its own native cancellations, rollback bank, strict count-growth fit, two raw SCL4096 queries when eligible, and multiplicity-aware support completion. The original DEC-36 single-magnitude finish is a separate output from each same prefix.

| Front end | Native misses / false | Paid native calls | Single magnitude misses / false | Two raw misses / false | All-in seconds, two raw |
|---|---:|---:|---:|---:|---:|
| DEC-36 | 36 / 10 | 6032 | 14 / 6 | 8 / 4 | 234.7 |
| Tagged folded queue and updated occupancy | 36 / 7 | 5348 | 8 / 3 | 7 / 3 | 247.7 |
| Original queue and sparse serial nuisance update | 45 / 6 | 4730 | 9 / 4 | 6 / 3 | 235.6 |
| Tagged folded queue, updated occupancy and sparse serial SIC | 35 / 3 | 3886 | 9 / 3 | 6 / 2 | 235.4 |

With two raw searches, folded scheduling improved a single frame and stopped at its two-frame gate. Sparse serial SIC improved 7123 and 7124 by one copy each, tied all fourteen others and passed its accuracy gate. Its native first round gained discoveries, yet its native-only final miss count increased. The count-growth and wide-search tail changed the ordering. The joint construction gave identical per-frame miss counts to the serial arm and missed its incremental gate. The measured complete wall times agreed within a second for these two arms. The geometry-inclusive wall times reflect local concurrent workers. The original observation digest, native accepted IDs/rounds/calls, continuation calls and complete magnitude output reproduced on all sixteen against the earlier DEC-36 archives. The four-copy repeated-message and shared-placement fixture (`209` twice, `210` on the same placement and `1258`) recovered the four copies under both individual front ends, each exercising a high-load round.

### Updating the other placements after each cancellation

Holding the serial magnitude queue fixed, the [live update](native_live/README.md) recalculates every remaining placement's folded soft activity evidence on the signed residual. A reverse incidence lookup visits resources touched by the accepted waveform or the queried placement. Exact finite comparisons covered 82 score, normalized-weight and tagged-LLR checks. The twelve first queues visited 90.84 million incidences for their SCL inputs plus 29.34 million for their accepted waveforms. They produced 407 true/0 false against sparse serial 397/1, at 57.24 versus 29.59 seconds including 13.03 seconds for reverse indexing. The +10 correct gain missed the predeclared requirement of +12. The fresh complete test for this implementation was not triggered.

Across the 1600 truth IDs, the native stages both decoded 1547, held alone decoded 17, serial alone decoded eight, and both missed 28. The two final marginal recoveries on 7123 and 7124 were missing from the held prefix bank and were found in the serial native stage. The following serial tail recovered all seventeen IDs found only by held at the native stage. There were six frames with repeated placements and no repeated complete messages. The independent [readback](native_live/readback.py) reconstructed the Gaussian observations at both development endpoints and checked all 192 native/magnitude/two-raw complete count records, plus the archive pairings. The frame-bootstrap interval for the development miss-rate reduction was [0, 0.003125] and the two-sided sign test among discordant frames was 0.5.

### Deferring a doubtful CRC choice

On those same sixteen full sparse-serial trajectories, [the combined absent-placement and same-placement alternative statistic](native_live/reliability_design.md) flagged one of 1115 correct high-load word choices and only one of five false high-load choices. A sixth native false choice was accepted at low load. All sixteen ordinary native word sets and SCL costs matched. The joint flag missed the predeclared requirement of at least half those early errors on at least two frames, so no deferred-cancellation receiver was advanced.

### Signed local component evidence

The 319-dimensional product of the actual weight-three/four check components was applied at the first native admission step, using the same per-candidate nuisance means and variances as the conditional folded queue. It ranked all 8192 placements, keeping the same updated occupancy demapper and serial cancellations. The aligned queue admitted 1054 active placements across the twelve 105-slot lists and yielded 496 true/0 false first choices. The folded control had 1041 active and 471/0. Permuting nonconstant check coordinates gave 1023 active and 457/1. All three paid 1260 SCL calls. Full first-queue times were 43.35, 35.09 and 43.36 s respectively in counterbalanced order. The aligned arm won seven frames against folded and nine against rotated. This establishes a selected routing effect under the heterogeneous nuisance model. The four prior scalar-variance derivative-supercode contexts in Report 9 used a different projection, demapper and parallel receiver. [Report 9](../../docs/reports/09_polar_bayesian_approximations.tex) · [Matched designs](native_live/projected_design.md) · [Implementation](native_live/projected.py)

The sixteen complete 0.5 dB projected-sign receivers missed 7 copies with 3 false, against 6/2 for folded serial and 6/3 for the original-queue serial. All common frames tied in missed count except 7119, where projection lost one to both. Native-only misses were 32, 35 and 45 respectively. The signed projection used 3806 native lists and 232.7 geometry-inclusive seconds, compared with 3886/235.4 for folded serial. The complete gate failed despite the repeatable first-stage gain. [Complete receiver](native_live/projected_receiver.py)

### What can be computed more cheaply?

Sharing the first-pass chip fields between the independent fold update and the local signed partition gave identical ordered queues and query LLRs on the twelve first rounds. Frozen original and fused routing/occupancy times were 22.63 and 17.95 s for the same 98,304 placement scores, including constructions. A separate arithmetic/geometric-mean upper bound kept the same top 105 in real arithmetic and numerical tests, but its 97,489 evaluated corrections and 22.09 s missed the gate against dense fusion. The smallest observed slack between bound and dense score was 15.22. The result supports sharing fields in this particular inference kernel, with no new full-receiver speed claim. [Bound and checks](native_live/screen_design.md)

An earlier refresh based on the live remaining count ($j\ge h_{\rm entry}-d_j+5$) cut 4730 native calls to 4271 in the sixteen-frame serial development replay. Geometry-inclusive time fell from 232.50 to 213.71 s. One extra missed and one extra false copy made it 7/4 against 6/3, so both the accuracy and efficiency gates failed. The initial replay verifier compared an in-memory list of pairs with JSON arrays. Its first attempt stopped before writing a frame. The rerun compares their integer count maps, retains the stopped receipt, and verifies every old native word set, call count and complete action. [Schedule and gate](native_live/shorten_design.md)

## Sparse serial confirmation at 0.5 dB

The two independent 32-frame cohorts 988065–988096 and 988097–988128 each used the ordinary magnitude queue and the same two_raw tail. Missed copies were 30→30 and 25→24 for held and serial. False counts were 13→11 and 14→9. The paired wins/ties/losses were 5/22/5 and 4/26/2. The pooled one-copy change in 6400 is −1 after removing the best frame. A cohort-stratified 30,000-resample interval for the miss-rate reduction was [−0.00156, 0.001875]. The accuracy confirmation failed.

Native work fell from 11,735 to 8968 and from 12,210 to 9319 lists. Geometry-inclusive complete time fell from 540.6 to 478.7 s and from 721.3 to 644.3 s. Native-only missed copies improved 203→166 pooled, while the final tail left 55→54. Both independent blocks met the numerical thresholds of the separate efficiency rule, though the earlier development all-in time failed that rule. These are repeated measurements of fewer calls and lower elapsed time under interleaved local workloads. The passing development accuracy hypothesis did not reproduce in both fresh cohorts. [Paired population readback](native_live/pooled.py)

## Independent energy comparison

A separate 0.25 dB screen used the same sixteen latent geometries, messages and standard noises as 0.5 dB, with only the thermal variance changed. Each front end used the same two_raw finish.

| Front end | Native misses / false | Paid native calls | Complete misses / false | All-in time (s) |
|---|---:|---:|---:|---:|
| DEC-36 | 220 / 20 | 10,221 | 123 / 14 | 394.0 |
| Tagged folded queue and updated occupancy | 160 / 15 | 8997 | 40 / 16 | 405.9 |
| Original queue and sparse serial nuisance update | 154 / 14 | 8305 | 46 / 15 | 344.5 |
| Tagged folded queue, updated occupancy and sparse serial SIC | 135 / 9 | 7018 | 28 / 11 | 344.8 |

The combined intervention won seven, tied seven and lost two frames against the held baseline. Two frames accounted for 64 and 26 of the 95 saved copies, leaving 31 saved after deleting the largest. The native stage saved 85. Its final missing-bank floor before the wide terminal stage fell from 142 to 44. The prespecified lower-energy winner advanced on the 48 fresh disjoint geometries in 989201–989224 and 989301–989324. At this operating point zero of the sixteen ordinary-queue serial native runs ended at a high-load stall. The proposed conditional sign-projection rescue stopped at the availability check.

Against the constituent folded-only and serial-only arms, the combined development action saved 12 and 18 copies respectively. It won five frames against each, lost two versus folded and none versus serial. The first difficult trajectory (7127) illustrates why the complete receiver matters: native misses were 73→31→23→20 in table order, followed by 70→13→12→6 after two raw searches. On 7128 the four native actions missed 37→5→36→30 and their final actions missed 31→4→14→5. Earlier native successes can start different downstream trajectories. On 7128 the folded-only arm recovered one additional final copy.

The secondary candidate is the registered `DEC-38` with `terminal_policy="two_raw"`. Its programmatic implementation is [polar_conditional_serial.py](../../framework/polar_conditional_serial.py). It has a normal `prefix(scenario)` and `run(scenario)` with the tested two-raw endpoint. The finite update, sparse recurrence, repeated-message fixture and four cold original-encoder replays are stored by the release check. The complete count maps, accepted IDs and actual continuation calls agree on the two hard historical frames. [Release verification](native_live/public_check.py)



The conditional scheduling and local projection addenda recorded their whole-receiver criteria before their respective dev arms ran. Phase-specific source and design snapshots are preserved with the corresponding results.

### Matched 0.25 dB confirmation

Both independent 24-frame cohorts passed their predeclared complete gates for `DEC-38` with `terminal_policy="two_raw"` against the held front end with the same two_raw finish. Each frame used fresh geometry, 100 independently drawn complete messages, and an independent thermal-noise realization. A and B respectively contained 2400 transmitted copies.

| Population and front end | Complete misses / false | Native misses / false | Paid native SCL128 | All-in seconds |
|---|---:|---:|---:|---:|
| A, DEC-36 front end | 300 / 45 | 535 / 28 | 15,585 | 1088.3 |
| A, conditional-serial | 112 / 27 | 268 / 16 | 10,539 | 879.8 |
| B, DEC-36 front end | 242 / 25 | 400 / 20 | 15,349 | 1045.5 |
| B, conditional-serial | 106 / 18 | 244 / 15 | 9967 | 832.6 |

Count-PUPE fell from 542/4800 (11.29%) to 218/4800 (4.54%) and false copies fell from 70 to 45. The paired wins/ties/losses were 12/9/3 and 10/12/2. Saved copies after removing each cohort's best frame were 124 and 59, and after removing the best frame pooled were 247. The worst single-frame regression was six. A stratified 30,000-resample frame bootstrap put the absolute reduction at 2.00–12.48 percentage points (95% percentile interval). The exact two-sided discordant-frame sign test gave $p=0.00151$. The corresponding interval for the new count-PUPE was 2.52–7.46%. The point estimate and interval describe a fixed energy, with large frame-to-frame variation. They do not give the energy required to reach 5% PUPE.

The full receiver paid for geometry once per arm. Native/continuation SCL128 calls respectively fell from 30,934/10,326 to 20,506/6963. Both arms spent 1536 SCL512 rollback calls and 90 terminal SCL4096 calls. High-load native rounds fell from 306 to 185. Two activity fits per new high-load round therefore meant 370 total, compared with 306 for held. Complete wall fell 19.8% under the interleaved local workload. Native trajectories with 50 or more missed copies fell from seven to one. The corresponding final counts were five and one. [Cohort and paired readback](native_live/pooled.py) · [Per-width ledger](native_live/work.py)

### Which native component accounts for the lower-energy gain?

A four-arm comparison retained the same 48 complete observations and two_raw terminal policy. The two additional arms isolate tagged ranking plus renewed occupancy, and sparse serial SIC on the original queue. The first two columns give complete missed copies on the two 24-frame cohorts. The list columns count all native and continuation width-128 calls.

| Front end | A misses | B misses | Pooled false | Native lists | Continuation lists |
|---|---:|---:|---:|---:|---:|
| Held magnitude queue, original fits | 300 | 242 | 70 | 30,934 | 10,326 |
| Tagged ranking and renewed occupancy | 98 | 124 | 56 | 28,115 | 7942 |
| Sparse serial SIC on magnitude queue | 263 | 227 | 57 | 24,622 | 10,048 |
| Tagged ranking, renewed occupancy and sparse serial SIC | 112 | 106 | 45 | 20,506 | 6963 |

Against held magnitude, tagged ranking and renewed occupancy alone saved 320 copies in aggregate. The complete construction saved 324. Its paired 95% frame-bootstrap interval was 1.92–12.38 percentage points saved. The full construction saved 272 vs serial alone (1.58–10.79 points). Adding serial to the tagged queue saved four overall across 13 wins and 11 losses, with 14 additional misses on cohort A and 18 fewer on B. Removing its best frame left nine additional misses, and the paired interval spanned −0.65 to +0.92 points. The predeclared repeated incremental-accuracy gate failed. The signed additive interaction was −48 copies with interval −5.69 to +3.29 points, also below its gate. This component test reuses the two-arm confirmation observations.

On the tagged queue, serial SIC reduced false copies from 56 to 45, native list work by 27.1% and continuation lists by 12.3%. All-in local wall fell from 1827.0 to 1712.3 s. The full construction recovered 20 true copies absent from both individual outputs, six already present among native accepts and 15 in the preterminal bank. The two individual outputs together contained 43 true copies missed by the full construction. These truth-aided intersections describe different discovery trajectories. [Four-arm design](native_live/interaction_design.md) · [Frame reduction](native_live/interaction.py) · [Paired intervals and per-width work](../../results/dec42_study/native/waterfall_interaction.json)

### Original and paper-style controls on the same observations

| Complete receiver at 0.25 dB | Missed / 4800 | Count-PUPE | False copies | All-in seconds |
|---|---:|---:|---:|---:|
| Scalar polar/SIC, balanced published-style implementation | 2146 | 44.71% | 56 | 2131.1 |
| Original catalogue DEC-35 default | 1721 | 35.85% | 35 | 2947.0 |
| DEC-36, original terminal magnitude | 580 | 12.08% | 67 | 2060.7 |
| DEC-36 front end with two_raw | 542 | 11.29% | 70 | 2133.8 |
| DEC-38 with two_raw | 218 | 4.54% | 45 | 1712.3 |

DEC-38 saved 1503 copies against original DEC-35 (42 frames won, four lost, two tied) and 1928 against scalar polar/SIC (47 won, one tie). The 95% paired frame-bootstrap intervals for the absolute PUPE differences were 22.81–39.94 and 31.38–49.02 percentage points. Original DEC-35 emitted ten fewer false copies than DEC-38. All 48 physical observations and count actions were reconciled. Separate first/last native replays matched in each cohort. The published-style control uses the balanced waveform and scalar channel in this study. The local timing columns charge geometry to every arm and are sensitive to concurrent workloads. [Frozen control protocol](native_live/waterfall_controls.md) · [All paired decisions and intervals](../../results/dec42_study/native/waterfall_controls_pooled.json)

### Cost of the conditional occupancy update

Both occupancy passes require the sum in each of eight disjoint physical-resource folds. A weighted histogram with key $(p,g)$ accumulates these folds in one incidence pass per block of placements. Separate resource-index histograms accumulate the nuisance means and powers. These are the same real-arithmetic sums, with a different floating addition order. On the twelve first rounds the original and grouped constructions took 28.01 and 20.82 s (9.22 and 6.91 process CPU seconds), and grouping was faster on eleven. All 98,304 placement scores and 50.3 million tagged LLRs were compared. Top queues agreed exactly and maximum chip-LLR difference was $9.42\times10^{-14}$.

The separate sixteen-frame 0.25 dB complete study gave identical native IDs, legal bank, cancellation residual digest, full bank, fitted counts, final output and paid list counts on every frame. Whole geometry-inclusive wall fell 504.95→467.62 s (7.39%), with 7.08% median paired saving. Receiver process CPU excluding the common geometry fell 213.76→200.34 s (6.28%). The original DEC-38 release remains the source of the independent performance comparison. The grouped implementation demonstrated compatibility on these tested inputs. [Derivation and acceptance rules](native_live/grouped_design.md) · [Whole comparison](../../results/dec42_study/native/grouped_receiver/summary.json)

### Existing repetition-node kernel in the count-repair stages

On the 48-frame confirmation, rollback and continuation still paid for 1536 width-512 and 6963 width-128 lists using the ordinary recursive polar code. The previously verified all-stage DEC-35 repetition option provides a direct computational transfer. Eight distinct B100 development frames, four each at 0.25 and 0.5 dB, compared ordinary and repetition/rate-zero rollback and continuation in the same process with alternating order. Each arm was charged the entire common native discovery and geometry. The eight terminal width-4096 traces retained their original provider.

All 256 rollback inputs and 936 continuation inputs were byte-identical across each pair, and every ordered returned CRC-valid list, final count map, bank and fitted count action matched. Both arms charged 2482 common native SCL calls. The numeric returned metrics differed on 38 paid lists, maximum absolute difference $3.41\times10^{-13}$. Both finished with six missed and six false copies. Tail CPU fell 36.59→24.18 s (33.9%) and geometry-inclusive whole CPU fell 94.79→82.37 s (13.10%). The median paired whole-CPU reduction was 12.93%. Whole wall fell 127.79→110.43 s. The whole-CPU totals improved at each energy (53.73→46.97 at 0.25 dB, 41.06→35.40 at 0.5 dB). These measurements concern the registered two_raw algorithm on the tested inputs. [Fixed gate](native_live/repetition_design.md) · [Paid-input and CPU results](../../results/dec42_study/native/repetition_tail/summary.json)

### Cold readback of both cost reductions

Six fresh 0.25 dB frames compared the original two_raw implementation with grouped native reductions and repetition SCL in rollback and continuation. Both arms rebuilt the cold receiver, with alternating order and geometry charged once to each. All 2253 native, 192 rollback and 852 continuation searches returned the same ordered legal payloads. The ten wide terminal traces, banks, cancellation trajectories and complete decisions agreed. The maximum native LLR difference was $6.84\times10^{-14}$ and the largest returned metric difference at any stage was $4.55\times10^{-13}$. Every rollback and continuation input was byte-identical. Both implementations missed 27 copies and returned six false copies.

Whole CPU fell from 80.48 to 66.52 s (17.35%), with six paired wins and median saving 16.04%. Whole wall fell from 106.70 to 91.41 s (14.33%). These are cost and tested-input compatibility results. The earlier 48-frame miss totals used the original ungrouped native and ordinary rollback/continuation providers. [Cold test and advancement criteria](native_live/combined_cost_design.md) · [All width and timing totals](../../results/dec42_study/native/combined_cost/summary.json)

### Available repetition-tail execution

The public callable `framework.polar_conditional_repetition.run(scenario, terminal_policy=...)` reuses the original tagged serial native, the four batches of eight rollback searches and the count-growth continuation. Both latter stages take the existing repetition SCL constructor explicitly. The default is `scan_rate`, and `two_raw` selects the fixed two-search finish. This option uses the original native fold reductions. The combined grouped-plus-repetition timing above belongs to the research implementation.

Independent complete catalogue comparisons on fresh geometries 988007 (0.25 dB) and 988008 (0.5 dB) agreed on all accepted IDs, banks, intermediate fits, terminal queries and final counts for both terminal policies. The repeated full message and shared placement fixture recovered counts `{209: 2, 210: 1, 1258: 1}` under both implementations and both endings. At a constructed physical likelihood difference of $-1.46\times10^{-14}$ between two distinct payloads on one placement, repetition rollback discovered different CRC-valid words, producing a different bank under both endings. The two final count actions still agreed. The opposite perturbation at $+1.43\times10^{-14}$ had equal banks and actions. Floating accumulation can alter pruning near ties. [Public callable](../../framework/polar_conditional_repetition.py) · [Near-tie, repeated and fresh readback](native_live/fast_entry.py)

## Reproduction

The frozen physical-pair records and bootstrap summaries are under `results/dec42_study/native/`. [0.5 dB sparse serial confirmation](../../results/dec42_study/native/online_pooled.json) · [0.25 dB development selection](../../results/dec42_study/native/waterfall/decision.json) · [0.25 dB independent confirmation](../../results/dec42_study/native/waterfall_pooled.json) · [Released source and finite checks](../../results/dec42_study/native/public/freeze.json)


Use `uv run python jobs/042_polar_combinations/native_trial.py <new-output>` for the folded first-queue study. The serial and combined first-queue and finite controls are `native_serial_trial.py` and `native_combined_trial.py` in the same directory. The `native_live` scripts contain the later controlled mechanisms and their individual gates. For complete native comparisons, `native_panel.py freeze PANEL FIRST LAST ARMS [--db E]` records the seed list, energy, arms and digests. `native_live/frozen.py PANEL` collects the panel using its declared source inventory. `native_panel.py reduce` uses the same arguments as `freeze`. `native_live/readback.py PANEL FIRST LAST ARMS --physical` independently recounts errors and regenerates the actual channel at the two endpoints. Fresh runs require an unused output panel name. Each paired arm is charged its cold observation-driven prefix and its own terminal work.

The frozen exploratory helper `native_complete.py` advertises two unused historic CLI choices, `both_online` and `both_stale`. These never represented the tested combination and are not supported release settings. Use `native_panel.py ... combined` for the experiment and `framework.polar_conditional_serial.run` for the ordinary decoder entry. The frozen helper has its original source digest `68346853…`.
