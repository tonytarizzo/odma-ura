# Study 042 — soft polar evidence inside the scalar receiver

The motivating paper controls, source-code verification and physical contracts are recorded with the direct comparisons. [Paper comparison](paper_comparison.md)

## CRC-aware omitted mass on an ordinary SCL tree

Report 9 AN supplies the physical prefactor and rigorous bounds on unlisted legal mass. AO gives the late-CRC timing obstruction. On a pruned polar prefix one can nevertheless multiply its mass by the exact *uniform* legal-suffix fraction. It is the usual static-frozen fraction times 2⁻¹⁶ on any payload prefix, zero past a violated CRC check, or times 2⁻ᵗ with t remaining CRC bits on a compatible prefix. The likelihood over suffixes is generally tilted by the observed samples. The frozen test used that approximation to rank two wide rescue queries, and separately to estimate the confidence of a CRC-valid word against both no activity and other legal words. The underlying width-128 and width-512 searches stay ordinary. [Prospective design and advancement criteria](paper_confidence_design.md)

| Two SCL512 probes after the historical native receiver | Missed copies / 1,600 | False copies | Extra narrow / wide calls | Charged time |
|---|---:|---:|---:|---:|
| Native magnitude order | 192 | 17 | 0 / 32 | 170.62 s |
| Independent-sign likelihood | 192 | 17 | 0 / 32 | 170.63 s |
| Static-frozen SO-SCL tail with common CRC fraction | 189 | 17 | 267 / 32 | 176.47 s |
| CRC-compatible SO-SCL tail | 189 | 17 | 267 / 32 | 176.47 s |

These 16 previously observed stalled contexts come from eight geometries. Before the extra queries their native receiver missed 204 copies. The CRC-aware and static estimates chose exactly the same pair in all 16 frames. Against native magnitude they gained three copies across four winning frames and one losing frame, with positive net gains in two geometries. Among 267 narrow calls, the median absolute change in log omitted-word probability from adding CRC compatibility was 0.000034 and the maximum was 0.0055. The two SO variants use the same combined tracing routine and are charged the same 5.84 s of conditional scoring. Standalone totals add observed replay costs to archived native costs and one measured geometry per arm, combining costs from different run dates. [Implementation and trial](paper_confidence_trial.py)

There is an exact cancellation in the comparison of the two estimators. Every subtree pruned before the first appended CRC bit receives the identical 2⁻¹⁶ factor in both. Only subtrees pruned after a CRC bit has been proposed can change the estimate. Since the two scores have the same no-activity and listed-competitor terms, their difference in log odds of omitted mass equals their difference in log estimated omitted mass. On the 263 queries with two nonsaturated probabilities the median absolute log-mass difference was 0.00015 and the maximum 0.139. Four comparisons saturated in the saved logs. This explains which pruned cylinders *could* change the ranking and how much their net correction moved the recorded scores.

On the native trajectories, 17 out of 1,413 admitted CRC-valid words were false. Hard-word versus no-activity odds, the static-frozen confidence estimate and the CRC-aware estimate each rejected the same two false words and the same three correct words at the predetermined half-probability cutoff. Among the 17 false words the median CRC-aware estimated probability was about 0.92. These are descriptive decisions on unchanged trajectories. Neither frozen advancement gate passed. The 991xxx reserve was left unused. The two estimates share a small scheduling gain on these selected contexts. Their identical decisions leave the incidence and benefit of the CRC-specific correction in the broader population unresolved. [CRC confidence operation](paper_confidence.py)

All 72 finite cases verified enumerated compatible suffix fractions, listed masses and conditional upper bounds to 1.12 × 10⁻¹⁶. With the entire legal codebook retained, packet probability agreed with direct Gaussian waveform comparison to 1.56 × 10⁻¹⁵. A bounded-list example still has an 11.04-nat discrepancy between true and estimated log total mass. Exact suffix *counts* alone cannot justify calibration under observations. All 1,413 admitted IDs, 267 stalled inputs and 16 source/residual fingerprints were checked against the old trajectories. [Finite checks](paper_confidence_checks.py)

## Predicting other users' signs in the first native batch

Under an independent-chip likelihood with field H_j=LLR_j/2, the ratio of the full likelihood to its leave-j-out version at a legal word with chip x_j is proportional to exp(H_j x_j). De-tilting the two possible signs gives the identity below for the exact posterior chip mean m_j. If B is the activity Bayes factor and e_j=a_j²/(2v_j), the same de-tilt gives the corresponding leave-j-out Bayes factor.

$$
m_{-j}=\frac{m_j\cosh H_j-\sinh H_j}{\cosh H_j-m_j\sinh H_j},
\qquad
B_{-j}=B\,e^{e_j}(\cosh H_j-m_j\sinh H_j).
$$

All 16 coordinates of an enumerated CRC/polar code gave the same means and Bayes factors as separately deleting each observation. The trial transfers only the mean identity to an approximate pre-CRC SO-SCL output. The placement probabilities still come from DEC-36's held resource folds. The signed estimates can depend indirectly on the sample through the other approximate demapper inputs. Extrinsic information exchange has established precedents in IDMA, polar GMAC decoding and SO-SCL. The experiment concerns which information can enter this particular unknown-placement receiver. [Finite checks](paper_soft_checks.py) · [Ping et al.](https://scholars.cityu.edu.hk/en/publications/interleave-division-multiple-access/) · [Ebada et al.](https://arxiv.org/abs/2012.01075) · [Yuan et al.](https://arxiv.org/abs/2412.03623)

On the existing 12 first queues (7101–7112), use one SO-SCL64 pass across the 105 magnitude-selected placements. The APP arm predicts the nuisance BPSK signs with the posterior means. The extrinsic arm removes the direct held LLR before making that prediction. Both retain the independent copy at probability 1/P on the tagged placement, the original second moment, the full nonscreened background, and the ordinary width-128 CRC-list hard readout. Enumeration of 12 tagged coordinates under a three-user law with repeats verified the sparse tagged moments and LLRs, together with 20 direct-factor cancellations. All unsigned first-batch totals matched the archived control per frame. [Frozen design](paper_signed_design.md) · [Implementation](paper_signed.py)

| First native batch, same 1,260 target placements | True first choices | False first choices | More / fewer true than unsigned, frames | Tagged nuisance MSE | Charged time |
|---|---:|---:|---:|---:|---:|
| Original held/unsigned, SCL128 | 278 | 1 | — | 0.003359 | 81.45 s |
| Pre-CRC APP signs then SCL128 | 320 | 5 | 10 / 1 | 0.001942 | 102.94 s |
| Direct chip factor removed then SCL128 | 344 | 6 | 12 / 0 | 0.002911 | 104.98 s |

The extrinsic construction gained 66 true first choices in total and 55 after removing its strongest frame. It beat APP in nine frames and lost in three. APP reduced nuisance mean squared error further on the 489,472 tagged chip occurrences but returned fewer correct packets. The direct-factor-removed and APP rules introduced five and four extra false admissions, exceeding the frozen limit of three. Neither advanced as a hard-cancellation rule. Relative to unsigned first choices the stronger arm contributed 72 true IDs exclusive to the early batch. Among the 21 true IDs absent from the historical final ordinary count-growth banks on those twelve cases, only one was in that early signed set. The restricted candidate-bank union measures oracle opportunity on reused contexts.

## Ordering live serial queries

The subsequent construction uses CRC flags only as a prospective ordering of the existing first queue. Every hard cancellation is decided by a new ordinary width-128 search on the live serial residual. The prescreen never inserts a complete ID into the bank. A paid unsigned CRC pre-order tests whether the code-informed signed input adds anything beyond putting previously easy-to-decode placements first. [Full-receiver design](paper_order_design.md) · [Implementation](paper_order.py)

| Complete receiver on 16 historical development frames / 1,600 copies | True / false first hits | Final misses | False copies | Live native calls | Extra prescreen calls, widths 64 / 128 | Charged seconds |
|---|---:|---:|---:|---:|---:|---:|
| Serial native, original magnitude order | 493 / 2 | 6 | 3 | 4,730 | 0 / 0 | 410.34 |
| Unsigned CRC pre-order | 656 / 3 | 7 | 3 | 4,207 | 1,680 / 1,680 | 506.87 |
| Extrinsic signed CRC pre-order | 658 / 1 | 6 | 2 | 4,054 | 1,680 / 1,680 | 501.53 |

Unsigned ordering promoted 346 placements, of which 15 gave no live first-round hit. Signed ordering promoted 449, of which 55 gave no such hit. The signed order gained 165 true first hits over ordinary serial and two over the paid unsigned control. The signed and ordinary receivers ultimately missed exactly the same *number* of copies on every frame. The signed order gained a single final copy over unsigned on one frame. Charging a half-width unit for each width-64 query gives 4,730, 6,727 and 6,574 equivalent native width-128 queries. Complete elapsed time increased by 22% over ordinary serial. Neither the accuracy nor the cost gate passed. The 991xxx confirmation remained unused. The independent readback matched all 16 archived observation digests and ordinary native call/round sequences and rescored all 48 final count actions.

## Which coded signs can a discarded SCL prefix supply?

In the ordinary static-frozen length-512 polar tree, input 511 has an all-ones generator row. Before that bit is chosen, every transmitted coordinate can still take either sign. For the CRC-legal generator, a prefix assigning the first d physical payload bits fixes a waveform coordinate exactly when its generator column is zero on all remaining payload bits. The construction therefore replaces the omitted-mass channel-sign approximation only on the coordinates which that particular compatible prefix already determines. [Operation and prospective gate](paper_confidence_design.md#coded-signs-determined-inside-discarded-prefixes)

| Assigned payload bits d | 0 | 32 | 64 | 72 | 82 | 83 | 84 | 85 | 86 | 87 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed coded signs out of 512 | 1 | 4 | 8 | 16 | 16 | 96 | 192 | 192 | 256 | 512 |

For one nonconstant chip, let W be the normalized estimated mass of discarded compatible prefixes that fix its sign, and t its direct-channel sign mean. Replacing those prefixes' current t by any possible combination of signs can change the complete mean only within [−W(1+t), W(1−t)]. Applying the monotone direct-factor removal to both endpoints gives a bound in recipient-extrinsic sign units. This enclosure is exact for the declared group masses. The masses themselves still use uniform legal-suffix fractions. Independent enumeration of every raw polar prefix and its legal completions verified the masks, estimated means and weight of fixed coordinates on 72 tiny trees to 1.46 × 10⁻¹⁵. [Implementation and finite check](paper_prefix_sign.py)

The 1,260 existing first-queue queries from 7101–7112 gave mean estimated omitted mass 0.80760. Just 0.00138 of total mass lay in removed prefixes with at least 83 payload bits assigned. Averaged over chips and placements, discarded prefixes fixing a nonconstant sign carried 0.00532 of total mass. The mean upper bound on any recipient-extrinsic correction was **0.00807**, with frame means 0.00587–0.01033. Only 4.59% of chip occurrences could move by 0.02. None of twelve frames met the prespecified 0.05 mean-movement and 10% coordinate criteria. Reconstructing the signs of these specific discarded subtrees on the large frames did not advance. An alternative that estimates *undetermined* chip biases under the tilted suffix likelihood would have to derive and test a different computation.

The final dropped children of the *pre-CRC* tree offer a separate exact simplification. Each is already a full codeword and can contribute its actual sign instead of the incoming channel mean, with unchanged normalized evidence and no extra interior paths. Opposite values of input 511 produce antipodal waveforms. For signs x the two orientations' likelihood ratio is exp(Σ L_j x_j). All 75 enumerated tiny trees verified the corrected signed means, original and new omitted mass, and unchanged total mass to 1.34 × 10⁻¹⁵. On the same 1,260 queries the mean omitted mass was 0.78102, yet only **6.66 × 10⁻¹¹⁴** of total mass lay in the dropped terminal children. Their direct numerical sign-shift enclosures rounded to zero on all twelve frames. A subtraction-free bound uses the maximum de-tilt derivative exp(|L_j|). The largest observed |L_j| was 6.425 and the resulting mean upper bound was 2.71 × 10⁻¹¹¹, with every individual change bounded by 2.65 × 10⁻¹⁰⁸. No historical hard-decoding or fresh receiver trial followed. [Frozen terminal test](paper_signed_design.md#terminal-siblings-on-the-pre-crc-tree) · [Implementation](paper_terminal_sign.py)

## Pooling right-branch signs by their left partial sum

Report 9 Q groups equal character columns after restricting the remaining free variables. Once a path has completed the root transform's left half, each chip j and j+256 has a known relative sign e. Under the pair likelihood alone, the right sign mean is tanh((eL_j+L_{j+256})/2) and the left mean is e times that value. The sign relation is exact inside the cylinder. Using only those two observations discards the remaining polar constraints and evidence on other pairs when estimating this conditional mean. The ordinary SO-SCL path weights and static-frozen omitted-mass approximation still use all input LLRs. [Report 9, Entry Q](../../docs/reports/09_polar_bayesian_approximations.pdf) · [Frozen test](paper_signed_design.md#root-pair-information-in-earlier-omitted-subtrees)

Each removed right-subtree path identifies the ancestor that supplied its left partial sum. Aggregate the existing omitted masses into at most 64 such buckets, then evaluate the paired signs once per ancestor. Left-subtree removals retain the direct-channel fill, and retained complete leaves keep their measured signs and weights. On 75 finite trees, independent enumeration of every raw prefix verified the bucket masses, all sign means and unchanged total evidence to 8.89 × 10⁻¹⁶. In 1,260 held first-queue queries on 7101–7112, right-subtree buckets carried 0.70812 of total estimated mass, against total omitted mass 0.78102. The *actual* change in recipient-extrinsic sign averaged 0.15854 and 84.08% of nonconstant chip occurrences moved by at least 0.02. All 12 frames passed the opportunity gate. Ordinary and grouped SO64 used 13.90 and 14.34 seconds on those same queries. [Pair construction](paper_pair_sign.py)

The pair update uses the standard polar transform and incoming chip likelihoods. This gives it a possible role in other receivers that consume polar coded-bit soft outputs. Yuan, Duffy and Médard tested the underlying published SO-SCL rule in product and generalized LDPC decoding. Shen, Wu and Zhang used blockwise soft information to choose paths for pruning. Here the search tree and blockwise evidence stay fixed and only the bitwise contribution from already-removed subtrees changes. These comparisons locate the experiment in existing work. Performance outside this scalar receiver and a broader novelty assessment remain open. [Yuan et al.](https://arxiv.org/abs/2412.03623) · [Shen et al.](https://arxiv.org/abs/2606.13214)

The following complete test uses new full-user soft-control cases from the existing 984xxx receiver panels. Both receivers use the posterior sign means in the synchronous scalar paper data stage, including the usual subtraction of the tagged packet's own contribution at the receiving resource. The recipient-extrinsic transformation above was used only to measure initial opportunity. The complete comparison charges both five-pass receivers, then measures what their distinct observed IDs can add to the complete DEC-39 output through the physical count refit. [Prospective decoder controls](paper_signed_design.md#complete-receiver-gate-for-the-root-pair-soft-output) · [Complete receiver entry point](paper_pair_receiver.py)

| Complete receiver on the disjoint 16-frame subset | Correct after one pass | Correct after five | Final misses / 1,600 | Final false copies | Charged seconds |
|---|---:|---:|---:|---:|---:|
| Scalar fixed-pattern SO-SCL, direct-channel fill | 51 | 88 | 1,512 | 0 | 116.02 |
| Scalar fixed-pattern SO-SCL, root-pair fill | 49 | 107 | 1,493 | 0 | 120.82 |
| DEC-39 | — | — | 9 | 5 | 384.67 |
| DEC-39 with direct-fill SO proposals | — | — | 9 | 5 | 467.87 |
| DEC-39 with paired-fill SO proposals | — | — | 9 | 5 | 472.67 |

Both standalone receivers used identical observation-selected placements and 8,000 width-64 queries. The pair update gained 13 then six correct complete IDs in the two eight-frame groups, winning on ten frames and losing on none. Removing the strongest frame left 14 of 19 saved copies. The one-pass hard count initially fell by two. After five passes, 86 IDs were shared, 21 appeared only under the pair update and two only under the ordinary update. Every final ID from either approach already belonged to DEC-39. Both physical augmentation rules therefore returned the same complete action. The standalone soft-receiver gate passed at 1.041 times the original cost. The DEC-39 contribution gate failed. On a separate two-user finite example both standalone receivers recovered the true packets, and the augmentation accepted a supplied missing packet while rejecting a false one. A cold complete run reproduced the archived DEC-39 plus pair output on the first test seed. The full-user scalar benchmark still misses most transmissions.

| Independent confirmation, 16 new geometries / 1,600 copies | Correct after one pass | Correct after five | Final misses | False copies | Charged seconds |
|---|---:|---:|---:|---:|---:|
| Scalar SO-SCL, direct-channel fill | 46 | 86 | 1,514 | 0 | 85.15 |
| Scalar SO-SCL, root-pair fill | 46 | 97 | 1,503 | 0 | 90.14 |

On the 1127001–1127016 confirmation seeds, the unchanged grouped receiver gained five then six copies in the two halves, with ten frame wins, five ties and one loss. Nine of the eleven gains remained after excluding the best frame. It used the same 8,000 width-64 calls and 1.059 times the complete time. The direction repeated, but eleven saved copies fell short of the frozen minimum of twelve. The fresh advancement gate therefore failed. The complete-receiver evidence supports this specific soft moment as a promising component. Across the development cases it added no packet to the strong DEC-39 receiver. The three distinct cohorts are the original paper table, the separate root-pair development and these new independent cases. [Fresh confirmation protocol](paper_signed_design.md#independent-confirmation-of-the-unchanged-standalone-component)

## Reproduction

The confidence trial uses the 4101–4108 archived native traces. The signed first-batch trial checks the ordinary held outputs against the 7101–7112 historical receipts. The serial-order trial constructs its 7113–7128 observations from the seeds and rotates the three complete receivers. From the repository root, run

```sh
out=results/dec42_study/papers
uv run python jobs/042_polar_combinations/paper_confidence_checks.py
uv run python jobs/042_polar_combinations/paper_confidence_trial.py --out "$out/confidence"
uv run python jobs/042_polar_combinations/paper_confidence_trial.py --out "$out/confidence" --summarize
uv run python jobs/042_polar_combinations/paper_signed.py --out "$out/signed" --check
uv run python jobs/042_polar_combinations/paper_signed.py --out "$out/signed"
uv run python jobs/042_polar_combinations/paper_signed.py --out "$out/signed" --summarize
uv run python jobs/042_polar_combinations/paper_order.py --out "$out/order" --check
uv run python jobs/042_polar_combinations/paper_order.py --out "$out/order" --panel dev
uv run python jobs/042_polar_combinations/paper_order.py --out "$out/order" --panel dev --summarize
uv run python jobs/042_polar_combinations/paper_order.py --out "$out/order" --verify-reference results/dec42_study/native/development
uv run python jobs/042_polar_combinations/paper_prefix_sign.py --out "$out/prefix_sign" --check
uv run python jobs/042_polar_combinations/paper_prefix_sign.py --out "$out/prefix_sign"
uv run python jobs/042_polar_combinations/paper_prefix_sign.py --out "$out/prefix_sign" --summarize
uv run python jobs/042_polar_combinations/paper_terminal_sign.py --out "$out/terminal_sign" --check
uv run python jobs/042_polar_combinations/paper_terminal_sign.py --out "$out/terminal_sign"
uv run python jobs/042_polar_combinations/paper_terminal_sign.py --out "$out/terminal_sign" --summarize
uv run python jobs/042_polar_combinations/paper_terminal_sign.py --out "$out/terminal_sign" --roundoff-check
uv run python jobs/042_polar_combinations/paper_pair_sign.py --out "$out/root_pair" --check
uv run python jobs/042_polar_combinations/paper_pair_sign.py --out "$out/root_pair"
uv run python jobs/042_polar_combinations/paper_pair_sign.py --out "$out/root_pair" --summarize
uv run python jobs/042_polar_combinations/paper_pair_receiver.py --out "$out/root_pair_receiver"
uv run python jobs/042_polar_combinations/paper_pair_receiver.py --out "$out/root_pair_receiver" --summarize
uv run python jobs/042_polar_combinations/paper_pair_receiver.py --out "$out/root_pair_receiver" --check
uv run python jobs/042_polar_combinations/paper_pair_receiver.py --out "$out/root_pair_receiver" --verify
uv run python jobs/042_polar_combinations/paper_pair_receiver.py --out "$out/root_pair_receiver" --fresh
uv run python jobs/042_polar_combinations/paper_pair_receiver.py --out "$out/root_pair_receiver" --fresh --summarize
```
