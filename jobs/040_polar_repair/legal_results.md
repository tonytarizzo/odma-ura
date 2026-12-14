# CRC-guided repair of terminal SCL paths

The last 16 of the 103 unfrozen decisions are systematic CRC bits. Expose the ordinary inner SCL128 leaves immediately before the CRC filter. For an invalid leaf d, any correction e leading to a legal packet must obey H e = H d. This is an exact check on the actual polar information coordinates. It suggests three ways to construct and compare complete payloads at the previously confirmed DEC-35 terminal query.

| Proposed correction | Calculation | Preserved information and limitation |
|---|---|---|
| Up to three wrong decisions | Look up the syndrome among all 182,208 weight-0–3 errors. The sorted index and offsets occupy 1,617,544 bytes. | Covers every CRC-consistent neighbor in that radius, even with payload changes. A wrong early polar decision can induce many more errors. [Design](legal_design.md) |
| One contiguous corrupt interval | The 16 CRC columns for any consecutive 16 information decisions form a basis. Solve each of the 88 interval systems, deduplicate and score each legal packet. | Covers arbitrarily many errors inside one such interval. A CRC generator of degree 16 with nonzero constant term cannot divide a shifted nonzero polynomial of degree below 16. The final interval exactly reproduces fixed-payload CRC re-encoding. [Design](legal_burst_design.md) |
| Prefix and suffix from different leaves | At each cut, hash original suffixes by the CRC syndrome of the zero-padded suffix. Join prefixes with matching syndromes. | Covers all two-fragment splices, including distant and repeated bit errors. Each suffix was originally evaluated under its own prefix. [Design](legal_splice_design.md) |

Rank the generated packets using all 512 local channel LLRs. The source-weighted contribution of one complete message to the likelihood ratio against residual noise is exp(L·s/2−||A||²/(2σ²)−100 log 2) for its candidate signs s, assuming the fitted K−1 copies are correct. This is the unit-energy Gaussian model with the original balanced amplitudes. The top repair enters only when this contribution exceeds one. Unthresholded candidate coverage is also measured, so an ineffective threshold can be distinguished from a missing candidate. The same existing count fit and terminal support completion act on the actual complete IDs. The narrow and wide controls retain all their ordinary CRC-valid outputs.

## Development result

Use all 128 archived B100/K100 frames 7101–7228. Forty-nine fit 99 copies before completion and trigger one largest-magnitude query. Those queries include 39 bank-missing true packets on the selected patterns. The selected pattern, observation, cancellation, ordinary lists and archived wide final actions were checked; truth identifies counterfactual opportunities after the search. All rows share the same historical observations. The table counts distinct generated words per query, summed across queries.

| Search at the chosen pattern | Generated repair words | True bank-missing words in repair pool | Final missed / false copies, all 128 frames | Query + candidate construction, seconds |
|---|---:|---:|---:|---:|
| Existing count-growth | — | — | 214 / 106 | — |
| Ordinary SCL128 | — | 0 | 214 / 106 | 0.682 |
| SCL128 + re-encoded old payload | 6,189 | 0 | 214 / 107 | 0.759 |
| SCL128 + up to three flips | 13,687 | 0 | 214 / 106 | 0.946 |
| SCL128 + CRC-inverted interval | 271,788 | 1 | 213 / 107 | 5.695 |
| SCL128 + two donor fragments | 156 beyond narrow | 0 | Unrun; stopped at oracle gate | 0.926 |
| Ordinary SCL4096 | — | — | 191 / 89 | 11.074 |
| Wide + radius-three or interval proposal | as above | 0 additional beyond wide | 191 / 89, both | both queries required |

The isolated wall times cover the 49 queries, including the whole one-time CRC lookup build where used. Geometry, all-pattern ranking and complete count fits are separately charged in the paired row artifacts. The radius, interval and wide arms spent 1.095/1.123/1.389 s on their respective post-search bank construction, refit and readout. These timings concern archived endpoints. No new complete-receiver speed comparison follows.

The closest raw leaf to each of the 39 missing messages differed in 6–45 of its 103 decisions. The interval repair recovered the word on seed 7120: one raw path contained all its errors within 11 consecutive decisions. On the other 38 target words the shortest such span ranged from 24 to 96. The interval policy put four new incorrect IDs into the bank across the panel. The original wide query also recovered the corrected true word. Neither correction met its frozen accuracy or cost-adjusted substitution criterion. The single-splice hash join produced 383 valid cut/prefix/suffix matches including repetitions. None of the 156 additional complete candidates was a missing target, before any score threshold. Generation, independently verified target representability, and downstream receipt are distinct here.

An independent donor-envelope test measured an upper bound for *arbitrarily many* splices from these same final leaves. On eight of the 39 missing targets at least one information bit was wrong on every leaf. The other 31 could be assembled with oracle target knowledge, using a minimum of 3–21 contiguous donor fragments (median 10). Only one target could be assembled from three fragments. A greedy longest matching prefix and an independent shortest-path calculation over every matching substring agreed. Allowing arbitrary fragments therefore opens conditional headroom for some targets. Identifying the boundaries and correct donors using the observation, enforcing the CRC, ranking full packets, and keeping reconstruction affordable remain necessary. [Oracle envelope calculation](legal_envelope.py)

A separate rank test considered arbitrary XOR combinations of the same 128 inner leaves. Let a be one raw leaf, D the binary span of all pairwise differences from a, and H the systematic CRC check. The set of potentially legal packets is empty if H a lies outside H D. Otherwise it is a coset of ker(H|D), with exactly 2^{rank(D)−rank(HD)} words. Binary reduction checks exact target containment without enumerating that set. The 49 difference spaces had dimensions 35–82, median 62. One legal section was empty. The other 48 had legal dimensions 20–66, median 45.5. None met the prospective limit of 4,096 complete-word scores; even the smallest nonempty space contains 1,048,576 legal words. Small exhaustive checks compared all affine-span and legal elements for 120 CRC8 path sets.

Sixteen missing packets in 16 distinct frames lie in their legal affine section. All sixteen were absent from narrow, eleven were found by wide, and five were absent from wide. For the five wide omissions, seeds 7130, 7132, 7169, 7193 and 7205 have legal dimensions 61, 45, 56, 49 and 45. The smallest of those sections therefore has over 35 trillion legal words. This is a structural distinction: linear combinations of rejected leaves can encode a true word outside the wide list, but explicit enumeration fails the cost gate on every eligible observation. No receiver selected any of these sixteen targets from the hull. [Rank and containment driver](legal_hull.py)

Each small CRC8 check compared the radius and interval algorithms against exhaustive legal neighbors for all 4,080 invalid patterns. The splice calculation matched direct pairwise construction and the target prefix/suffix coverage test on 50 finite fixtures. The likelihood ranking also matched 16 direct Gaussian computations. The earlier Report 9 local-syndrome search used reliable raw channel coordinates; the earlier legal-tail search enumerated a final 15-payload-dimensional suffix. Both use different candidate spaces. Existing single-user SCL-flip schemes can restart from a doubtful decision and explore fresh descendants. Our tests condition on completed leaves and measure the limit of the tested local repairs under unknown ODMA activity. [Published work on SCL-flip restarts](https://www.mdpi.com/1099-4300/27/3/309)

## Reproduction

The required historical data are the Job 037 count-growth and terminal development traces. Specify fresh output directories. The control paths are frozen in the individual designs.

```bash
base=results/dec35_repair_study/legal
job=jobs/040_polar_repair
uv run python "$job/legal_repair.py" --out "$base/development"
uv run python "$job/legal_burst.py" --reference "$base/development" --out "$base/burst"
uv run python "$job/legal_splice.py" --reference "$base/development" --out "$base/splice"
uv run python "$job/legal_envelope.py" --reference "$base/development" --out "$base/envelope.json"
uv run python "$job/legal_hull.py" --reference "$base/development" --out "$base/hull.json"
```

## A bounded SCL search inside the hull

The 20–66 free dimensions preclude complete enumeration. They do permit another 128-path SCL search. Row-reduce the differences from the first raw leaf to form affine-span parity equations. Append the original CRC checks, then eliminate their columns starting from the *last* information decision. Each resulting pivot is an affine function of earlier bits. During a second pass, force each pivot on each path, charge its full physical polar path-metric increment, and allow both children on a free decision. A contradictory syndrome yields an empty section. The original CRC and polar encoder are preserved. This is the dynamic-frozen operation of Report 9 AN with constraints learned from the observed first pass. Future forced decisions are still relaxed until the beam reaches them. The size of this observation-dependent section cannot be used as a normalized prior. [Derivation and advancement criteria](legal_hull_scl_design.md) · [Bounded search](legal_hull_scl.py) · [Trifonov and Miloslavskaya, dynamic frozen symbols](https://arxiv.org/abs/1307.2352)

The CRC-only control runs the same second pass with the sixteen original CRC checks. Its first forced information input is 87 (zero-based). Across the 48 nonempty learned sections the first forced input is 0–9, with median zero. The hull pass branches over 484,768 children in total; the CRC-only control branches over 1,015,966 across 49 queries. Compressing the subsequent search into a legal section changes competition earlier than correcting the terminal CRC. Each policy tests the best full physical word under the same threshold, adds that proposal to the ordinary narrow bank, refits, and completes the counts. Unions with a wide query pay for both searches.

| Development endpoint | Missed / false copies, 128 frames | Bank-missing true packets in second list | Paid query time, 49 eligible frames |
|---|---:|---:|---:|
| Ordinary SCL128 | 214 / 106 | — | 0.637 s |
| Ordinary SCL256 | 211 / 104 | — | 0.977 s |
| SCL128 + CRC-only guided SCL128 | 214 / 107 | 0 | 1.516 s |
| SCL128 + hull-guided SCL128 | 208 / 102 | 6 | 1.406 s |
| Ordinary SCL4096 | 191 / 89 | — | 10.342 s |
| Wide plus CRC-only or hull proposal | 191 / 89, both | 0 beyond wide | both queries required |

The six hull discoveries were all accepted and retained. Against ordinary256, four frames improved and one regressed. Against CRC-only, six frames improved and none regressed. The paid 1.406 s includes 0.657 s to recover the raw inner paths, 0.074 s to infer rules, 0.580 s to search and 0.094 s to verify and score the complete legal words. Restricted-count refit and readout took a further 1.132 s for hull vs 1.054 s for ordinary256 and 1.313 s for ordinary4096; the shared terminal setup/ranking was 1.151 s. The wide augmentation failed its gate. The intermediate operating point passed. Tracing the live pruning decisions for the 16 representable true packets locates the ten omissions at information decisions 28–60. The five also missed by wide first fell to ranks 231, 179, 153, 135 and 129, respectively, at the fatal width-128 cut. The remaining problem for these five is retention inside the constrained search; changing the final candidate score leaves them unavailable. These dependent development frames select the policy for separate confirmation.

Exhaustive small CRC8 examples verified 120 complete constrained lists, including singleton and inconsistent sections. Ten unrestrained lists reproduced ordinary path order and scores. On actual B100 observations, converting the full 103-bit constraints to equivalent payload equations and running the prior Report 9 AN implementation reproduced seven ordered 128-entry lists and one empty section. The first development invocation encountered the base encoder's unsupported zero-row batch on the empty section. The implementation now returns that section's prescribed empty score vector directly. The restart retained the original panel and gate. [Trial driver](legal_hull_scl_trial.py) · [Experimental complete receiver](legal_hull_scl_receiver.py)

The 64-frame fresh design includes ordinary512 as a descriptive intermediate comparator. Ordinary256 and the matched CRC-only method retain their specified roles in the gate. [Fresh confirmation](legal_hull_scl_confirmation.md)

## Fresh complete comparison

The 64 prescribed fresh balanced frames (961001–961064) each used a cold count-growth prefix. Twenty-one fitted K−1 copies, including four with an incorrect fitted cancellation. Sixteen of the 21 actually queried patterns contained a missing true packet. Across all 6,400 users the returned actions were:

| Complete endpoint | Missed / false copies | Terminal SCL, construction and scoring (s) | Whole receiver including geometry (s) |
|---|---:|---:|---:|
| Count-growth | 81 / 48 | — | 581.965 |
| Ordinary128 terminal | 81 / 48 | 0.326 | 583.377 |
| Ordinary256 terminal | 80 / 47 | 0.491 | 583.577 |
| Ordinary512 terminal | 79 / 46 | 0.901 | 584.058 |
| CRC-only + ordinary128 | 81 / 48 | 0.776 | 583.848 |
| Learned hull + ordinary128 | 79 / 47 | 0.710 | 583.835 |
| Ordinary4096 terminal | 73 / 41 | 5.220 | 588.485 |
| Ordinary4096 + CRC-only from narrow | 73 / 41 | 5.996 | 589.261 |
| Ordinary4096 + learned hull from narrow | 72 / 40 | 5.930 | 589.261 |

Geometry cost 75.583 s and the complete common receiver cost a further 506.382 s. Each endpoint pays this common prefix once plus its own setup, search, refit and readout. Fresh frames ran in three local workers with single-threaded numerical libraries. Timings describe this implementation on these frames.

The hull-guided second pass found two true packets, both first-ranked and accepted. At seed 961002 the 26-dimensional legal section contains a packet missed by ordinary128, 256, 512 and 4096 on that same observed pattern. Its admission removed one false copy and one miss and returned the entire true multiset. At 961009 the 35-dimensional section recovered a packet also found by ordinary256, 512 and 4096. A separate cold replay of both complete normal entries on 961002 verified the observation digest, all returned IDs, original wide list (empty), repaired true word (rank one in the hull list) and final count actions. The selected pattern was 5069. The CRC-only pass recovered neither target. Across all frames, the hull and ordinary512 actions each won once against the other and tied on missed copies on 62. The combined wide-plus-hull action won one frame versus wide and tied 63. No complete message repeats occurred on this panel; count scoring permits them.

Neither prospective advancement gate passed. Against the priced ordinary256 alternative and as an addition to wide, removing the best frame leaves zero gain. The successful discovery beyond wide establishes that observation-derived affine constraints can guide a finite SCL beam to a useful packet that a much wider ordinary beam lost. This panel leaves the frequency and competitive value of that event unresolved. Stop the tested two-pass policy. Ordinary512 and the confirmed ordinary4096 terminal policy remain informative comparators. The audited first/last seeds each ran the standalone ordinary-wide and proposed complete receiver in addition to shared-prefix measurement. [Experimental receiver](legal_hull_scl_receiver.py) · [Fresh runner and analysis](legal_hull_scl_fresh.py)

To reproduce the fresh panel in three disjoint subsets:

```bash
job=jobs/040_polar_repair/legal_hull_scl_fresh.py
out=results/dec35_repair_study/legal/fresh
uv run python "$job" --prepare --out "$out"
for part in 0 1 2; do uv run python "$job" --worker "$part" --out "$out"; done
uv run python "$job" --reduce --out "$out"
```
