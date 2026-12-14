# Recovering legal packets from a failed terminal list

The 128 balanced B100 development frames (seeds 7101–7228) contain 49 terminal calls with one user left unfitted. The receiver chooses the largest residual-magnitude placement, so only 39 missing true packets are on the placement it queries. The complete DEC-35 output with a width-4096 terminal list has 191 missed and 89 false copies. The three experiments below reuse these frames. They give three comparisons on one panel.

| Terminal search | Newly discovered missing truths on the queried placement | Missed / false copies, all 128 frames | With ordinary4096 |
|---|---:|---:|---:|
| Ordinary512 | 6 | 208 / 101 | — |
| Ordinary4096 | 23 | 191 / 89 | — |
| Two-pass learned affine hull SCL | 6 | 208 / 102 | — |
| Direct physical parity basis, unrestricted / learned section | 0 / 0 | 214 / 107 and 214 / 106 | 191 / 89 for both |
| Disjoint sign-pair basis, unrestricted / learned section | 0 / 3 | 214 / 106 and 211 / 106 | 191 / 89 for both |
| CRC-legal sums of one, three or five ordinary survivors | 9 | **205 / 100** | **190 / 88** |

Actions retain complete packet identities and integer multiplicities. Each unaugmented alternative retains the native width-128 CRC-valid packets as well. Additional candidates can change both cancellations and terminal support completion. None of these terminal tests supplies the true placement or companions. Conditional reachability calculations use labels only for attribution.

## What the physical parity measurements retained

Restrict the original CRC-valid polar code to an affine payload section. Each chip is then a signed binary character of the free payload bits. Summing the corresponding signed channel LLRs for coincident characters preserves every physical word score in the section. Of the 39 missing packets at the selected placement, 16 belong to the affine section inferred from the 128 unfiltered SCL survivors. Five of those 16 are outside even the ordinary4096 list. Section membership supplies an upper bound on recovery.

A reliable independent basis plus 24 redundant coordinates and a degree-three error ball in each half emitted 5,299 distinct full-code and 780 learned-section candidate occurrences. Neither contained a missing packet. An alternative estimates each binary parity d from the direct field and all disjoint pairs of groups g and g⊕d, combining their boxplus values. For fixed d, this is an exact LLR for a coarsening of independent symmetric channel observations on a fixed section. Different d reuse chips. Selection of the section and placement also depends on the data. We use these scores only to propose packets and re-score the winners on the original waveform.

The median number of wrong bits in the selected section projection fell from nine to seven among the 16 representable targets. Five lay inside the two error balls, versus zero with direct fields. Three survived the fixed 131,072-join cap and all three improved the count action. None was new to ordinary4096. Twenty of 48 nonempty learned sections overflowed the cap, as did 45 of the 49 full-code calls. The learned pair query took 13.08 s in aggregate against 2.10 s for both passes of the hull SCL and 2.59 s for ordinary512 in the same run. This fixed redundancy, join rule and budget stopped. The finite checks cover 36 exhaustive small sections and 56 parity-channel identities. [Direct projection](alternative_design.md) · [Pair measurement](alternative_pairs_design.md)

## What a short sum of rejected SCL leaves recovers

For 103-bit unfiltered polar leaves u₁,…,u₁₂₈, an odd binary sum lies in their affine hull. Its 16-bit CRC syndrome is the XOR of its component syndromes. The five-leaf search matches each ordered triple i<j<k to pairs l<m with k<l and the same syndrome. It indexes 341,376 triples and 8,128 pairs in place of testing 264,566,400 candidate quintuples. The tables grow as L³ and L² for L retained leaves, and physical scoring also depends on the number of joins. As a cost illustration, independent uniform 16-bit syndromes would give 4,037 legal quintuples at L=128 versus 134,423 at L=256, already above the declared cap. Real SCL survivors are dependent, so the experiment measures this number directly. A matched syndrome proves CRC legality. It says nothing about the combined packet’s channel score. We discard sequences requiring more than five leaves, retain the single best positive full physical score at each queried placement, and refit the original complete-count action.

An independent oracle matched full 103-bit streams, without using CRC syndrome collisions. Among the 39 missing targets, seven had a three-leaf representation and two required five. Three were absent from the constrained-hull SCL proposal and one was absent from ordinary4096. All nine came through the blind physical score and the final count action. Across the 49 real queries there were 363 legal triples and 233,258 legal quintuples. Deduplication gave 130,604 complete candidate occurrences across the panel. Twenty-two passed the top-one threshold. No query hit the 131,072 per-query cap. Verification used 32 small exhaustive syndrome and reachability panels plus 54 cap and optimized-join comparisons.

The initial implementation recovered three net copies over each of ordinary512 and learned-hull SCL. Its total query time was 2.655 s for all 49 eligible calls, versus 2.642 s for ordinary512 and 2.310 s for the hull. Its one additional improvement over ordinary4096 fell below the two-frame promotion criterion. This establishes that unfiltered beam survivors contain useful complementary errors at B100. Sparse repair at these budgets has yet to demonstrate a repeatable performance gain against the wide terminal receiver. [Sparse-XOR design](alternative_sparse_design.md)

### Reusing a paid inner list

Polar encoding also makes the physical chip sequence of an odd sum the XOR of its encoded component strings. Encoding the raw list once and using 64 byte lookup tables reproduces every physical score up to floating-point summation, with direct rescoring for near ties. All 49 real admitted proposals, legal-combination counts, and final count actions matched the full-expansion implementation. Forty-four small panels verified the packed maximum and its ties against exhaustive scoring.

A separate forward-only cache retained the first paid raw beam of each continuation sweep with an exact byte key. Replaying all 128 development prefixes gave 22,155 identical logical queries, 17,210 actual inner-list calls, 187 captures, and 42 exact terminal hits out of 49. Every query, including cache-hit order and count refits, matched the reference chronology. The maximum retained raw-data footprint (LLR keys and raw/valid arrays, excluding Python object headers) was 57,909 bytes on one frame. Seven misses still paid for a fresh width-128 call. The packed search took 1.225 s without obtaining raw inputs. Including captures for *all* frames, misses, hits and a conservative extra 0.059 s allowance for Python dispatch/callbacks, the complete intermediate cost was 1.418 s against 1.939 s for the identically cached hull SCL and 3.674 s for ordinary512. Sparse therefore passed its 80% intermediate development gate at the same 205 / 100 output. The independent cache-only panel was left unused after closure of the broader search. These times do not establish a fresh speed/accuracy comparison. [Packed scoring and capture rule](alternative_sparse_cost_design.md)

## More than one outstanding placement

At a positive fitted-count deficit h, query the largest min(h+1,4) residual-magnitude placements before refitting once. Keep the incumbent primary 4096-list when h=1. In each sparse query combine only survivors of the *same* pattern. Its full-word threshold uses the raw cavity LLR variance σ²+(h−1)/n and the prior term log h−B log 2. Given h IID draws from N−m previously untracked words, the exact odds of one copy versus zero copies of a particular word are h/(N−m−1). The threshold uses h/N and a scalar residual approximation. Enumeration verified the source ratio on 80 finite count models. Cross-pattern competition and multiplicities return in the common count refit and support completion. [Multiple-placement design](alternative_multibank_design.md)

On the 128 development frames, 76 had h>0 and gave 193 calls. All 193 had identical LLR hashes somewhere in the original continuation. This is a possible saving. The following comparison charges a fresh raw128 call per placement. A source-labelled reachability screen found 20 missing packets beyond the incumbent bank in affordable 3/5-leaf sums, including 19 on additional placements across 15 frames, and 17 absent from the matched ordinary512 proposals. None of the 193 calls exceeded the join cap. The unfiltered leaf lists contained only one individual CRC-valid stream in all. Three-leaf joins produced 1,245 legal representations and five-leaf joins 894,157. The largest single query had 9,754 canonical legal combinations.

| Complete action on development | Missed / false | Missed from final bank | Added search and refit seconds, all 128 frames |
|---|---:|---:|---:|
| Incumbent single-placement 4096 | 191 / 89 | 191 | — |
| Same placements, ordinary128 | 191 / 89 | 191 | 4.50 |
| Same placements, ordinary512 | 185 / 87 | 185 | 11.70 |
| Same placements, sparse XOR | **174 / 94** | 173 | **8.97** |
| Same placements, ordinary512 plus sparse | 171 / 92 | 170 | 20.47 |
| Same placements, ordinary4096 | **157 / 76** | 155 | 54.22 |

Sparse admitted 61 proposals and saved 17 net copies versus the incumbent across 14 improving frames and zero regressions. Against the cost-matched ordinary512 it saved 11, with 12 improvements, two regressions and nine saved after dropping the largest gain. There were seven additional false copies relative to ordinary512. Using width4096 on every chosen placement recovered another 17 net copies over sparse for roughly six times its incremental search/refit cost. That difference is about 0.35 s per development frame on the local machine. Complete fresh timing measures the common backbone directly.

Sixteen of the 17 net gains versus the incumbent occurred on the 27 development frames with at least two users unfitted. On those frames sparse reduced misses from 151 to 135, and scanning every selected placement with width4096 reduced them to 119. Nine new sparse true IDs came from the first placement and eight from the second, along with one new primary-placement ID in the single-deficit group. One of those 18 additional bank IDs failed to survive the count decision. The 52 saturated endpoints retained their seven missed and seven false copies under all arms.

## Disjoint complete receivers

On 972065–972128, with 32 frames per consecutive cohort, ordinary4096 on every selected placement reduced misses in both cohorts against the incumbent, ordinary512 and sparse repair. This wider comparison was declared separately before viewing fresh outcomes. It uses a larger incremental terminal budget. The sparse construction's original promotion gate also limited false copies.

| Complete receiver | First 32 missed / false | Next 32 missed / false | All 64 missed / false | Whole seconds, common prefix | Terminal seconds |
|---|---:|---:|---:|---:|---:|
| Incumbent single-placement 4096 | 33 / 19 | 28 / 16 | 61 / 35 | 687.74 | 6.94 |
| Same placements, ordinary512 | 32 / 19 | 26 / 16 | 58 / 35 | 693.42 | 12.61 |
| Same placements, sparse XOR | 31 / 27 | 21 / 15 | 52 / 42 | 692.54 | 11.74 |
| Same placements, ordinary4096 | **21 / 18** | **20 / 13** | **41 / 31** | **712.18** | **31.37** |

Sparse saved six copies versus ordinary512 at lower incremental cost (3.81 versus 4.68 s for searches and additional refit). It added seven false copies. Eight additional false copies came from the first cohort. The fixed sparse admission rule therefore failed its gate. Algebraic reachability and discovery survived, but its gain in total missed copies did not translate into a consistent sufficient tradeoff on both metrics.

The strongest measured terminal option is the simpler ordinary4096 scan. It reduced count-PUPE from 61/6,400 = 0.953% to 41/6,400 = 0.641%. Thirteen frames improved, none worsened, and 17 net copies remained after dropping the best. The estimated mean savings were 0.313 copies/frame with a stratified paired-frame 95% bootstrap interval of [0.156, 0.500]. Scanning saved 17 net copies against ordinary512 and 11 against sparse. The common-accounting total rose by 3.55% versus the incumbent; the terminal stage cost 4.52 times as much. Cohort one took 347.95 versus 361.14 s, cohort two 339.79 versus 351.03 s. The paired decoder-only times start with a supplied scenario and exclude geometry, balancing and source/noise generation. They charge the same physical prefix to every arm. The paired harness rebuilds the terminal bank for refitting, while the existing single-query standalone entry reuses it. The plateau of terminal misses supported a different placement budget on DEC-35. The experiment does not compare this extension with a different native cancellation receiver or establish global complexity optimality.

All 384 returned count actions were checked against regenerated IID source tuples. Thirty-one of the 64 frames contained repeated placements; no complete message repeated. As a direct check of the paired experiment, real standalone decoders gave the same 32 outputs on the first eight fixed seeds. Those runs took 83.08 s for ordinary512, 86.86 s for sparse and 90.40 s for the wide scan. The output-equivalent incumbent took 78.80 s in that rotation; a separate replay of the existing single-query implementation took 105.75 s, of which 104.66 s was the prefix. Background contention across independently timed replays is appreciable at this scale.

Use the complete wider DEC-35 option from the repository root:

```python
from framework.polar_terminal_scan import run
counts, meta = run(scenario)
```

The framework entry was independently rerun on every one of the same 64 fresh observations. Its 86 queried placements, new full IDs and all 64 final count multisets exactly matched the wider trial arm. These standalone replays took 669.76 decoder-seconds in aggregate (28.25 terminal), with four independent cases running concurrently; timing comparisons above use shared-prefix accounting. The entry runs the complete registered count-growth backbone, then selects up to four candidate placements with its pre-completion residual. Every placement gets the standard unmodified CRC-aided polar SCL4096, and all returned IDs compete in a single count refit/completion. The option has no separate decoder number and has not been combined with DEC-36.

## Relation to earlier decoders

Tal and Vardy use CRC precoding to select a valid survivor in a polar list. Valembois and Fossorier use matching to accelerate reliability-based soft decoding, and prior CRC-aided belief-propagation list decoding uses the outer CRC for error correction. In the present construction each column of the small syndrome search comes from a different *complete, observation-selected inner survivor*. Low weight counts survivor indices, so five indices can alter many payload and physical bits. Short sums become a proposal set that can contain a packet absent from the original list. The algebra applies to a binary linear inner encoder, a linear outer check and any list decoder exposing its unfiltered output. The residual placement selection, amplitude/energy terms and multiuser count readout are specific to this ODMA receiver. Performance outside this experiment remains open. These sources establish prior techniques and leave priority for this particular composition unresolved. [Tal and Vardy](https://arxiv.org/abs/1206.0050) · [Box and match soft decoding](https://doi.org/10.1109/TIT.2004.826644) · [CRC-aided belief propagation list decoding](https://arxiv.org/abs/2001.05303)

## Reproduction

Use a new receipt directory for each command. From the repository root, set `PYTHONPATH=.:jobs/040_polar_repair:jobs/037_polar_tractable` and `OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1`. The `jobs/041_polar_search/` scripts below take the following arguments. Aggregate results appear in `summary.json` and the individual frame files contain the paired count outcomes. Raw experiment outputs are ignored by git.

| Script | Arguments |
|---|---|
| `alternative_development.py` | `--out "$root/direct"` |
| `alternative_pairs_development.py` | `--direct "$root/direct" --out "$root/pairs"` |
| `alternative_sparse.py` | `--out "$root/sparse_screen"` |
| `alternative_sparse_trial.py` | `--screen "$root/sparse_screen" --out "$root/sparse_trial"` |
| `alternative_sparse_packed_trial.py` | `--out "$root/packed"` (expansion reference under the repository's `results/dec35_search_study/alternative/sparse_trial/`) |
| `alternative_sparse_cache_trial.py` | `--out "$root/cache"` (full forward capture on all 128 frames) |
| `alternative_sparse_packed_trial.py` | `--out "$root/packed" --cache "$root/cache"` (combined accounting) |
| `alternative_multibank.py` | `--out "$root/multibank_screen"` |
| `alternative_multibank_trial.py` | `--screen "$root/multibank_screen" --out "$root/multibank_trial"` |

For the prospective 64-frame multibank trial, call `alternative_multibank_trial.py --out "$root/multibank_fresh" --start 972065 --stop 972129` and then `--out "$root/multibank_fresh" --summary` after all outputs exist. The study driver checks the original passing development receipt under the repository results root. Use `alternative_readback.py --out "$root/standalone"` and `--out "$root/standalone" --verify-incumbent` for the eight fixed direct comparison cases. The full paired audit is `alternative_readback.py --out "$root/standalone" --paired "$root/multibank_fresh"`. Repeat the lean framework entry on the same observations with `alternative_readback.py --out "$root/multibank_fresh" --verify-scan`.
