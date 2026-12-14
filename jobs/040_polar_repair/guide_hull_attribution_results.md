# Do individual unanimous SCL decisions explain the affine repair?

All six development recoveries depended on constraints involving more than one information coordinate. Fixing only the decisions shared by every initial SCL survivor changed the list contents on 24 of the 49 terminal queries. It yielded the same admitted candidate and the same final count actions as enforcing CRC alone on every frame.

| Second SCL128 support | Legal candidates returned | Missing true IDs in lists | Admitted true / new false | Misses / 12,800 | False copies |
|---|---:|---:|---:|---:|---:|
| CRC alone | 6,272 | 0 | 0 / 1 | 214 | 107 |
| Unanimous input bits and CRC | 6,272 | 0 | 0 / 1 | 214 | 107 |
| All affine relations and CRC | 6,144 | 6 | 6 / 3 | 208 | 102 |

The full affine hull saved one copy on each of 7120, 7125, 7147, 7165, 7179 and 7216; the coordinate restriction reproduced none of those recoveries. The other 43 eligible frames tied on missed-copy count. Forty of the 49 complete count actions agreed between coordinate and full. The remaining 79 development frames were ineligible for any terminal query. Ordered candidate lists from coordinate-only and full differed on all 49 queries. Since each SCL beam is bounded, a larger search support can still lose a word that the restricted search retains.

The 128 first-pass survivors were unanimous on 0–29 of the 103 stream bits (median 7). The full affine span added 13–55 linearly independent noncoordinate relations before applying CRC (median 32). With CRC included, the coordinate-only space had dimension 58–87 (median 80). The full space was empty once; on the other 48 frames its dimension was 20–66 (median 45.5). Those 48 spaces contained 13–54 further independent constraints relative to the coordinate-only section (median 32.5). Every resulting support differed. The measured second-pass times, including equations, SCL and physical scoring, were 1.060/1.016/0.909 s for CRC/coordinate/full over the 49 calls. The initial SCL, common prefix and final refit are excluded from those figures.

The ablation used the same observed residual, selected pattern, first-pass leaf set, terminal scoring threshold and unrestricted count readout as the earlier development experiment. All 49 per-query LLR hashes and physical fingerprints agreed. Cold replays reproduced 98 archived control pools, accepted IDs, scores and final count actions. Exact small-code checks covered 24 equal supports and 40 strict inclusions. These are reused development frames. The result attributes those six measured recoveries to the extra relations as a group. Their individual contributions and performance on the separate prospective trial are outside this diagnostic. [Frozen comparison](guide_hull_attribution_design.md) · [Driver and finite checks](guide_hull_attribution.py)
