# First pattern search at 250 users

## Prospective design

Freeze 32 independent dictionary/source/noise seeds, 1145000 through 1145031, at 2.70 dB, 250 users, 100 IID bits and 30,000 complex samples. The primary readout is the fraction of the 250 transmitted copies whose prefix appears among the 255 highest complex-magnitude scores in the first round. Every dictionary entry competes. The scores use only the physical observation. Evaluate the selected indices against the source afterwards.

Run five transmitters in this order of comparison. Start from the original balanced 13-bit, 512-chip encoder, replace its amplitudes by equal chip magnitudes, increase the prefix to 14 bits, shorten the polar code to 256 chips, then introduce the three published packet powers. Use the corresponding 87- or 86-bit suffix and CRC16 at each step. Use the Job 043 geometry for the balanced encoder and the Job 044 geometry for the published waveform. Use the native independently uniform, sorted support generator for the intermediate encoders. Within a seed every arm has the same full messages and both noise quadratures. At fixed dictionary size and block length the support matrix matches exactly. Increasing the number of patterns retains the first half of the 512-chip dictionary, while the transmitted prefix takes the next message bit. Changing block length draws a fresh fixed-weight bank using the same seed. Rotate execution order across seeds for timing.

Record unique occupied prefixes, false shortlist entries, copy recall and recall stratified by the same three ranges of the leading 14 bits in every arm. Only the final arm attaches different powers to these ranges. Measure wall time for each geometry, physical frame and score/sort separately. As a check on the physical geometry count the fraction of transmitted chip copies that encounter no other transmission. Compare it with the independent random-dictionary expectation derived in [the reference](reference.md). Preserve shortlist indices and true prefixes per frame so the readouts can be recalculated.

Report adjacent differences in copy recall and 95% percentile intervals using 10,000 paired resamples of the 32 complete geometries. Include class-specific intervals for the power comparison. The decision for a directional first-search effect requires an interval on one side of zero. The intervals are pointwise. A hit supplies a pattern for subsequent decoding. The coded payload, false CRC accepts, SIC cascade, final list and required energy at 5% PUPE remain questions for the complete receiver comparison. Keep this diagnostic separate from the Job 044 scouts, confirmation and release.

## First-round return

All 32 frames completed on every transmitter. Each row represents 8,000 transmitted copies spread over those frames. Occupied and false prefixes are means per frame. Times are mean local wall times for one geometry, one frame and one blind score/sort respectively.

| Prefix / chips / powers | Copy recall | Change from row above, percentage points (95% interval) | Occupied prefixes | False entries among 255 | Geometry s | Frame ms | Search ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| 13 / 512 / balanced chips | 61.95% | — | 246.00 | 104.09 | 1.090 | 40.9 | 7.9 |
| 13 / 512 / equal | 61.64% | −0.31 [−0.54, −0.06] | 246.00 | 104.88 | 0.593 | 41.3 | 7.9 |
| 14 / 512 / equal | 52.71% | −8.92 [−10.19, −7.61] | 248.38 | 124.84 | 1.196 | 40.8 | 17.7 |
| 14 / 256 / equal | 77.15% | +24.44 [+23.35, +25.52] | 248.38 | 63.75 | 0.614 | 39.5 | 8.4 |
| 14 / 256 / three powers | 69.84% | −7.31 [−8.05, −6.55] | 248.38 | 81.97 | 0.610 | 39.6 | 8.2 |

With 512 chips, the extra prefix bit reduced collisions but increased the number of competing entries from 8,192 to 16,384. More inactive patterns then reached the shortlist. At 14 bits, shortening the code recovered 24.44 percentage points of recall. Each transmitted chip then carries twice the energy at fixed packet power. The measured fraction of chip copies free of other users rose from 1.39% to 11.82%, close to the independent predictions of 1.40% and 11.85%. The original 13-bit balanced and flat cases both measured 1.43% against a prediction of 1.42%.

| Same prefix range | Equal powers | Three powers | Paired change, percentage points (95% interval) |
|---|---:|---:|---:|
| Low, packet energy 0.64× | 76.80% | 38.79% | −38.00 [−39.82, −36.16] |
| Middle, 0.92× | 77.36% | 72.16% | −5.20 [−6.18, −4.24] |
| High, 1.44× | 77.29% | 97.97% | +20.69 [+19.14, +22.30] |

Power diversity moved almost every strongest-class prefix into the first list. Most weakest-class users remained outside it. If strong packets pass CRC, their cancellation can expose weaker packets on later rounds. This experiment measures the change in opportunities for those first cancellations. Subsequent recoveries require the full receiver. These sequential contrasts apply at the particular chips, split and powers held fixed in each comparison.

The readback regenerated every transmitted prefix from the source seed and recomputed all five arms' selected-copy counts, class hits, occupied prefixes and false entries from the saved shortlists. [Frame records and paired intervals](../../results/dec44_diagnostic/placement.json) · [Executable](placement_diagnostic.py)
