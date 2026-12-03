# Job 044 — shortlist interference confirmation

## Paired calibration pilot

The [supplementary experiment](tin_control.md) compared two interpretations of Gaussian interference in the published receiver. The scalar reconstruction uses the remaining-load average power at every chip. The shortlist version counts the other detected placements overlapping each sample, with their public powers. Ranking, CRC-aided list decoding and batch cancellation are the same. Sixteen new K250 geometries ran all three receivers on identical reports and observations at 2.70 dB. There were 4,000 transmitted reports in total.

| Outcome | Scalar native | Shortlist native | DEC-38 transfer |
|---|---:|---:|---:|
| List misses (same as missed copies here) | 3,749 | 2,182 | 132 |
| List PUPE | 93.725% | 54.550% | 3.300% |
| False copies in the final output | 36 | 94 | 44 |
| First-round true / false accepts | 131 / 12 | 244 / 5 | 831 / 10 |
| Native width-128 SCL calls, total | 21,203 | 48,110 | 15,706 |
| Charged time per frame, mean / p95 (s) | 8.76 / 17.51 | 19.19 / 30.38 | 14.07 / 20.97 |

The shortlist version improved membership PUPE over scalar TIN in every frame. The saving was 39.175 percentage points (paired frame-bootstrap 95% interval 25.175–54.125 points), meeting the prespecified advancement criterion. DEC-38 also improved over the shortlist version in each frame; the saving was 51.25 points (36.275–64.925). The extra success in early native rounds triggered additional rounds and SCL calls. Both native implementations remained above the published 5% reference at this energy. This one-energy pilot does not identify the authors' variance implementation or the crossing of any receiver. [Original design](tin_control.md) · [Paper model](reference.md).

## Matched threshold comparison

Carry only the specified shortlist-power calculation onto the existing Job 044 confirmation grid. Use all 256 fresh geometries and reconstruct the same public placements, real observation, independent imaginary quadrature and packet labels at each energy. Each supplemental row must agree with the matching Job 044 source hashes. Record the complete output, cancellation rounds, SCL calls, charged timing, first-moment class counts and list/count metrics. Compare with the original complex scalar native and DEC-38 transfer using the original list/count crossing rule and 5,000 paired whole-frame bootstrap draws. The 16 pilot frames stay outside the energy comparison. An open crossing is reported at the observed edge. The primary analysis retains its original preregistered calibration and comparison gates.

`tin_threshold.py pilot SHARD` regenerates one pilot fixture, with 16 one-based pilot shards. `tin_threshold.py confirm SHARD` evaluates the supplemental arm alongside existing primary rows for one of 256 one-based confirmation shards. `tin_threshold.py merge` writes `results/dec44_matched/tin_confirm/analysis.json`. The local pilot totals and intervals are in `results/dec44_matched/tin_control/summary.json` with a raw complete-action row per geometry in the same directory.
