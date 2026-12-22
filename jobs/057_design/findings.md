# Job 057 · What to deploy and what transfers

**22 December 2026.** Keep the 056 eight-antenna designs. The improvement from 057 is understanding when each works, especially the price of guaranteeing room for 320 devices. The new power calculation is a useful way to generate candidates. Its predictions needed checking on the actual receiver.

[Overview][overview] · [10% arrays][arrays] · [2% arrays][strict] · [Transfer][transfer] · [Ablations][ablations] · [Raw tables and figures][folder] · [Model and protocol](campaign.md)

## The 3,200-use service

100 bits, independent block-Rayleigh channels, unit mean transmitted packet energy. Lower transmit $E_b/N_0$ is better. Each cell gives dB at **10% / 2%** mean combined error. Each frame contributes its missed fraction plus the false fraction of its output list, zero for an empty list. Our receiver estimates noise and activity from one frame. The local Özates pilot uses both true values and a fixed pilot energy share of 25% (30% at 50 antennas).

| Antennas | Choice for a 320-device service | Ours at 320 | Local pilot at 320 | Saving in dB |
|---:|---|---:|---:|---:|
| 4 | Half the placements at 0.45, half at 1.55 | 2.16 / 3.23 | Both missed through 16 | Open |
| 8 | Wide 18-bit at 10%, narrow 19-bit at 2% | −4.74 / −3.94 | −1.67 / 1.59 | 3.07 / 5.52 |
| 12 | Equal power, 056 receiver | −7.43 / −6.53 | −5.96 / −4.44 | 1.47 / 2.09 |
| 16 | Equal power, 056 receiver | −8.72 / −7.89 | −7.59 / −6.20 | 1.14 / 1.69 |
| 50 | Equal power, four scrambling options per placement, regularized fit | −13.13 / −12.50 | −12.43 / −11.75 | 0.70 / 0.75 |

At 12, 16 and 50 antennas every measured load favoured us at both targets. At four antennas the full-capacity table lost to the pilot through 150 devices, then won at 200. At 320 and 16 dB the pilot found 318.1 true prefixes on average but missed 98.54% of complete messages. At eight antennas and −3 dB the pilot found 317.5 prefixes and still missed 82%. The loss appears after pilot discovery.

### Eight antennas

| Active devices | Wide 18-bit | Narrow 19-bit | Local pilot | Published 10% ≈ |
|---:|---:|---:|---:|---:|
| 10 | −6.10 / −4.19 | −6.20 / −4.34 | −6.16 / −3.75 | — |
| 50 | −5.60 / −4.20 | −6.10 / −4.80 | −5.45 / −4.03 | — |
| 100 | −5.69 / −4.08 | −5.90 / −4.70 | −5.37 / −3.61 | −5.3 |
| 150 | −5.46 / −3.96 | −5.80 / −4.49 | −5.07 / −3.50 | −5.0 |
| 200 | −5.40 / −4.03 | −5.57 / −4.18 | −4.66 / −2.85 | −4.6 |
| 250 | −5.16 / −3.67 | −5.38 / −4.07 | −4.10 / −1.96 | −4.0 |
| 300 | −4.92 / −3.75 | −4.93 / −4.05 | −2.55 / 0.34 | −3.0 |
| 320 | −4.74 / −3.64 | −4.51 / −3.94 | −1.67 / 1.59 | — |

At 300 devices and 10%, the wide design saves **2.36 dB against the local pilot** and **about 1.92 dB against the figure**. There is no published 320-device comparison here. At 320 the savings over the local pilot remain 2.95–3.09 dB at 10% and 5.46–5.57 dB at 2% after omitting any one of the 32 public codebooks. The corresponding paired bootstrap ranges are 2.73–3.34 and 5.19–5.84 dB. These comparisons reuse earlier controls. The independent ablations below and [056](../056_feedback/README.md#confirmed-results) confirm the direction of the power trade-off.

**Decide once, before deployment.** Wide powers are approximately 0.771, 0.831, 0.966 and 1.330. Narrow halves the deviations from one. At 10% the narrow policy led at the first seven loads, essentially tying at 300. At 320 it cost 0.24 dB. At 2% it saved 0.15–0.62 dB at every load. If one transmitter must cover both targets, narrow is a reasonable compromise when the strict requirement matters. If the priority is the worst measured 10% point, use wide. The proposed 0.75 / 1.25 calculator split lost to wide on all eight load-curve point estimates at both targets. Its small 10% lead in the separate peak panel was inconclusive.

### Why the preferred power changes

On the **independent 24-frame panel** at 320 users, wide powers started 35.4 cancellations on average at −4.75 dB, versus 21.7 with equal power. The number of frames missing at least half the users fell from 17 to 2. At −4.10 dB both avoided such failures. The weakest placement third then missed 6.50% under wide powers versus 1.91% with equal power. The same placement labels were scored in both cases.

| Power table | 18-bit policy | 19-bit policy |
|---|---:|---:|
| Wide | −4.60 / −3.67 | −4.66 / −3.60 |
| Narrow | −4.41 / −4.04 | −4.44 / −3.98 |
| Equal | −4.36 / **−4.11** | Unmeasured |

Narrowing the spread saved 0.37–0.38 dB at 2% holding the check policy fixed. A longer check also changes the verification allowance and ordering. These experiments give little evidence for extra check bits alone. Equal power beat narrow 19-bit by 0.13 dB at 2% here (paired range 0.04–0.21). It deserves an independent multi-load check before replacement. [Class misses and stalls][power]

### Which receiver operations matter?

| Independent panel | Successive stages, required dB |
|---|---|
| Eight antennas, 320 devices, 10% | List-one SC 0.15 → list SIC −4.00 → one tentative fit −4.48 → three fits −4.53 → retry −4.57 → revisit −4.58 → final check −4.60 |
| Eight antennas, 320 devices, 2% | Plain list and fit alone exceeded −3.30 → retry −3.40 → revisit −3.64 → final check −3.67 |
| 50 antennas, 300 devices, 5% | SC −11.99 → list SIC −12.22 → direct screen −12.52 → fit −12.72 → retry −12.84 → revisit −12.86 → final check −12.98 → regularized fit −13.02 → shared placements −12.94 |

At eight antennas a provisional fit subtracts interference from packets still under consideration. Removing it alone cost **0.48 dB at 10%**. At −4.60 dB, combined error went from 10.03% to 50.15%. Removing revisit cost **0.26 dB at 2%**. Dropping retry cost 0.03 / 0.08 dB and dropping the last check cost 0.02 / 0.03 dB. These effects interact. At −4.60 dB the full wide receiver took 24.4 s versus 12.5 s for plain list SIC.

At 50 antennas, sharing changes the transmitter. It took 25.1 s versus 54.4 s for the unshared regularized fit at −12.95 dB, with a 0.07 dB penalty at 5% on the ablation panel. On the separate load curve, shared and unshared required −12.98 and −12.99 dB at 300, against −12.10 for the local pilot. Keep the unshared fit for an installed transmitter. [Stage curves][stages] · [Timings][cost]

## Does the design calculation transfer?

Change one of eight service inputs and test both 100 and 200 devices. The fixed control carries across the original 054 eight-antenna length, powers and 109 quiet sites, with the dimension-dependent gate. Compare all designs on the same messages, gains and noise. The 057 rows combine the planned powers, geometry and receiver, including sharing at 50 antennas. Only the four-antenna and 128-bit tables change between the two capacity commitments.

| Compared with fixed 054 | Lower energy at both targets | Mean saved at 10% / 2%, dB |
|---|---:|---:|
| Original 054 design rule | 12 of 16 | 0.10 / 0.17 |
| 057 calculation for service through 320 | 12 of 16 | 0.23 / 0.28 |
| 057 calculation for service through 200 | **16 of 16** | **0.67 / 0.81** |

At capacity 200 the paired lower endpoint was positive for 15 of 16 comparisons at each target. These are retrospective system comparisons. They do not isolate the calculator, establish an optimum, or test the 200-device transmitter at 320. The transmitter uses the promised ceiling even on quiet frames. [Matched savings][transfer] · [Values][transferdata]

* **Four antennas.** At 320 the previous 0.45 / 1.55 split saved 0.51 / 0.35 dB over the original powers at fixed receiver. The calculator's 0.425 / 1.575 saved another 0.11 dB at 10% with uncertain sign and lost 0.24 dB at 2%. Keep 0.45 / 1.55. For a ceiling of 200, the calculated 0.85 / 1.15 required −1.12 / 0.56 dB at 200. The older restricted table (3/16 at 0.675 and the rest at 1.075) needed −1.28 / 0.29 there but lost at 100. Both beat the transferred fixed control.
* **128 bits.** At 320, 0.60 / 1.40 instead of the original four levels moved −2.89 / −2.01 to −3.35 / −2.55 dB. The 10% saving is convincing (paired 0.23–1.01 dB). The 2% saving remains uncertain (−0.26 to 0.71 dB). At −3.55 dB combined error fell from 39.56% to 16.67%, with severe frames down from 12/24 to 3/24 despite slightly fewer first-pass acceptances. The eight-frame development result of 8.13% was optimistic. At 100 and 200 the split cost about 0.21 / 0.31–0.33 dB. At capacity 200 choose equal power, requiring −5.71 / −4.63 dB at 200.
* **Other changes.** With eight antennas and 320 devices, equal power required −5.18 / −4.03 dB for 64 bits, −5.50 / −4.43 for 4,000 uses and **−5.92** / −4.53 for 6,400. The bold value includes a local extension below −5.8. The matched pilot required −4.05 / −1.83, −4.06 / −1.44 and −5.06 / −3.20 respectively. [10%][service10] · [2%][service2]

The [finite-pass recursion](campaign.md#what-a-design-calculation-can-answer) is exact under its threshold model. Each extra unresolved packet adds a nonnegative interference charge, so the model's expected missed fraction increases weakly with load. In the receiver, search effort, false returns and residual fitting change with the observation. Use capacity to screen candidate tables, then verify both targets across loads. The observations do not support replacing the incumbent everywhere.

## One antenna, unit gain

100 bits, 30,000 real uses. The published reference is approximate 5% membership misses. On these 057 curves the additional requirement of at most 2% false fraction with 5% missed copies gave identical point estimates where both thresholds were bracketed. DEC-38 knows noise. The local Özates translation uses the true load and noise and changes its transmitter with load. The proposed joint receiver has one transmitter and estimates both quantities.

| Active | Published ≈ | Local Özates | DEC-38 +24 | Blind 052 | Blind joint 053 |
|---:|---:|---:|---:|---:|---:|
| 50 | 0.25 | 0.26 | 1.82 | 1.70 | 1.70 |
| 100 | 0.40 | 0.46 | 2.07 | 1.68 | 1.68 |
| 150 | 0.98 | 1.07 | 2.37 | 1.76 | 1.76 |
| 200 | 1.77 | 1.90 | 2.42 | 1.79 | 1.77 |
| 250 | 2.70 | 3.31 | 2.74 | 2.33 | 2.16 |
| 300 | 3.65 | 4.23 | 3.47 | 3.01 | 2.72 |
| 320 | — | — | 4.44 | 3.39 | 3.19 |

The publication leads through 150 users, ties at 200 and trails by about **0.54 / 0.93 dB at 250 / 300**. The savings against the local reconstruction are larger at 1.15 / 1.51 dB. Capping its output at the first $K$ labels left these thresholds unchanged. At 250 and 2.70 dB it still missed 31.42% on average. Keep the [unresolved reconstruction difference](../052_blind_noise/reference.md#unequal-power-gaussian-readback) explicit. The published code length steps from 512 to 256 here, and the supplied scripts are examples at other loads.

At 250, list-one SC required 6.86 dB, ordinary list SIC 3.37, soft peeling 2.46, primary and retry 2.33, reopening or sign-only feedback 2.25 and full payload feedback 2.16. Joint recovery saved 0.17 / 0.29 / 0.20 dB over 052 at 250 / 300 / 320. At 2.10 dB it fired on 6 of 24 frames and cut mean misses from 13.55% to 6.47%, with false fraction falling from 2.31% to 0.90%. At that point retry and joint took 45.5 and 53.9 s per frame. The largest reduction comes from list decoding and soft peeling, followed by recovery on difficult frames. [All 11 loads and transfers][gaussian]

## One antenna, independent Rayleigh fading

100 bits, 30,000 complex uses. At 10% combined, the pair receiver beat our Yan adaptation on all eight point estimates. The paired ranges still include ties at 10 and 50 devices. At 2%, comparisons are mixed. These are combined-error tests with parity resolving Yan's scrambling tie and true activity and noise supplied to Yan. Its publication uses misses only.

| Active | Initial list SIC | Revisit claimed masks | Also resolve hidden pairs | Also resume cancellation | Local Yan |
|---:|---:|---:|---:|---:|---:|
| 100 | 9.64 / 21.01 | 9.53 / 19.05 | 9.48 / 17.41 | 9.45 / 17.26 | 10.03 / 17.70 |
| 250 | 9.53 / 19.23 | 9.47 / 18.56 | 9.40 / 18.34 | 9.35 / 17.48 | 10.04 / 17.47 |
| 300 | 9.30 / 19.84 | 9.22 / 18.83 | 9.16 / 18.48 | 9.07 / 16.70 | 9.82 / 17.04 |
| 320 | 9.81 / 19.58 | 9.57 / 17.76 | 9.56 / 17.50 | 9.44 / 16.36 | 10.22 / 17.07 |

At 300, one further cancellation pass accounts for 1.78 dB of the 3.14 dB saving at 2%. At 17 dB the four stages missed 192, 169, 159 and 120 of 7,200 transmissions, with 14 false returns each. Against Yan the estimated 0.34 dB advantage at 300 remains uncertain. At 320 the paired saving was 0.71 dB (0.48–0.90). The local pilot missed the 10% target from 250 onward through 23 dB. [Scalar curves][scalar]

**Low-load exception.** At ten users the 057 receiver failed to reach 2% through 23 dB. At 23 dB all 11 misses had power gains below 0.072, and 23 of 24 frames exhausted the weighted verification allowance. Pair handling begins only after at least 64 acceptances. The failure originates earlier, while searching for the first few packets.

**Separate local diagnostic.** Visit at most the first 64 ranked candidates before recomputing the residual, then resume the original search. The screen, total allowance, transmitter and unknown-input contract are unchanged. At 18 dB error fell from 7.31% to 1.21% on the same 24 frames. On **48 fresh frames** the result was 8.01% to **2.03%**, misses 26 to 7 of 480, false returns 13 to 3 and exhausted frames 47 to zero. Across 24 codebooks, 18 improved and six tied. At 300 users and 17 dB on the original 24 frames, error moved from 1.86% to 1.82%. This is evidence for earlier cancellation. Establish the 2% crossing and check intermediate loads before changing the receiver. [Fresh check][fresh]

## Competing implementations and boundary checks

* **Li.** At 100 users, 10% error required −5.69 versus −3.35 dB at eight antennas and −9.38 versus −7.46 at 16. At 50 antennas and 200 devices the missing Li region is now bracketed at −10.99 / −10.63 / −10.04 dB for 10% / 5% / 2%, against −13.41 / −13.16 / −12.83 for shared. At 300 and +8 dB local Li detected only 47.6 true pilots on average and returned no correct messages. The eight-antenna 100-user 2% curve crosses, fails again and passes again. Treat that endpoint as unstable. Li uses known noise and estimates activity. These are [local transfer tests](../055_comparisons/README.md#what-is-comparable), with shortlist and output conventions still open.
* **Real-channel transfers.** Li failed to reach 5% misses through 12 dB. Yan required 1.00 / 1.06 dB at 10 / 50 users but 9.89 at 200 and missed the target at 250 and above. Both are adaptations outside the original fading tests.
* **Silence and one user.** No false outputs on either silence energy, over 32 GMAC, 64 scalar and 32 eight-antenna draws per energy. At one scalar user and 18 dB the receiver missed none but returned two extra labels across 64 frames. At one user and eight antennas at −3 dB wide missed one of 32, narrow missed none. These small checks cannot certify rare false-return rates.
* **Estimation.** At 250 users and 2.10 dB in GMAC, mean absolute activity error was 2.40 users and mean absolute relative noise error 3.49%. At 320 users and −4.70 dB on eight antennas, wide had 7.14 users and 2.84%. Output length is chosen from accepted messages. These data demonstrate operation without side information. Estimating the penalty of removing it requires the earlier matched known-input controls.

## Audit and reproduction

All 765 scheduled tasks passed, with exactly 1,502 JSON frame records covering 1,222 panel/frame pairs. The 27,808 direct evaluations yield 39,072 decisions including intermediate lists. Another 9,564 validated decisions share 298 of those frames, for **48,636 scored lists**. Timers on scheduled direct arms sum to about 102.4 receiver hours, excluding setup and some shared work. This is not scheduler accounting.

The [merge](campaign.md#run-on-pbs) checked release, seeds, banks, complete payloads against regenerated truth, saved error counts, timing and the exact measurement grid. It produced 3,140 energy points, 835 interpolated crossings, 166 targets missed at the last energy and eight met from the first energy. These counts include controls, sensitivity criteria and short grids. There was one nonmonotone target indicator. The merge uses the last transition to compliance. It never extrapolates.

Deltas use unrounded crossings. Paired ranges resample whole codebooks 2,000 times and retain open endpoints. Interpolation uncertainty is additional. Some outer panels have only eight frames on four codebooks. The leave-one-codebook-out check measures sensitivity to a single installation. Development, archived and fresh panels remain separate.

After the merge, run these from the repository root. All supplemental outputs stay under the release's analysis directory. The last two commands run only local checks and leave the PBS tables intact.

```bash
export PYTHONPATH=jobs/057_design OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --no-sync python jobs/057_design/readback/evidence.py
uv run --no-sync python jobs/057_design/readback/edges.py
uv run --no-sync python jobs/057_design/readback/scalar.py
```

[Local grid extensions][local] preserve the original draws and check the adjacent PBS outputs on the first draw. They place 6,400 uses at −5.92 dB for 10% and GMAC joint at 2.10 dB for 2% at 50 users. DEC-38 at ten needs 2.03 dB for misses alone and 2.19 with the false constraint. Its 2% combined crossings at 10, 25 and 50 are 3.14, 2.22 and 2.21 dB.

[Energy nodes][nodes] · [Thresholds][thresholds] · [Paired savings][pairs] · [Codebook sensitivity][banks] · [Incremental effects][increments]

[overview]: ../../results/dec57_design/cluster/161ac02c94c0e7226d17e58de7ca3291ac5407540f0ec03bcf91aea6406d2a9f/analysis/comparison.png
[arrays]: ../../results/dec57_design/cluster/161ac02c94c0e7226d17e58de7ca3291ac5407540f0ec03bcf91aea6406d2a9f/analysis/array10.png
[strict]: ../../results/dec57_design/cluster/161ac02c94c0e7226d17e58de7ca3291ac5407540f0ec03bcf91aea6406d2a9f/analysis/array2.png
[transfer]: ../../results/dec57_design/cluster/161ac02c94c0e7226d17e58de7ca3291ac5407540f0ec03bcf91aea6406d2a9f/analysis/transfer.png
[ablations]: ../../results/dec57_design/cluster/161ac02c94c0e7226d17e58de7ca3291ac5407540f0ec03bcf91aea6406d2a9f/analysis/ablation.png
[folder]: ../../results/dec57_design/cluster/161ac02c94c0e7226d17e58de7ca3291ac5407540f0ec03bcf91aea6406d2a9f/analysis/.
[power]: ../../results/dec57_design/cluster/161ac02c94c0e7226d17e58de7ca3291ac5407540f0ec03bcf91aea6406d2a9f/analysis/powers.png
[stages]: ../../results/dec57_design/cluster/161ac02c94c0e7226d17e58de7ca3291ac5407540f0ec03bcf91aea6406d2a9f/analysis/stages.png
[cost]: ../../results/dec57_design/cluster/161ac02c94c0e7226d17e58de7ca3291ac5407540f0ec03bcf91aea6406d2a9f/analysis/cost.png
[transferdata]: ../../results/dec57_design/cluster/161ac02c94c0e7226d17e58de7ca3291ac5407540f0ec03bcf91aea6406d2a9f/analysis/transfer.csv
[service10]: ../../results/dec57_design/cluster/161ac02c94c0e7226d17e58de7ca3291ac5407540f0ec03bcf91aea6406d2a9f/analysis/services10.png
[service2]: ../../results/dec57_design/cluster/161ac02c94c0e7226d17e58de7ca3291ac5407540f0ec03bcf91aea6406d2a9f/analysis/services2.png
[gaussian]: ../../results/dec57_design/cluster/161ac02c94c0e7226d17e58de7ca3291ac5407540f0ec03bcf91aea6406d2a9f/analysis/gaussian.png
[scalar]: ../../results/dec57_design/cluster/161ac02c94c0e7226d17e58de7ca3291ac5407540f0ec03bcf91aea6406d2a9f/analysis/scalar.png
[fresh]: ../../results/dec57_design/cluster/161ac02c94c0e7226d17e58de7ca3291ac5407540f0ec03bcf91aea6406d2a9f/analysis/local/s10fresh/nodes.csv
[local]: ../../results/dec57_design/cluster/161ac02c94c0e7226d17e58de7ca3291ac5407540f0ec03bcf91aea6406d2a9f/analysis/local
[nodes]: ../../results/dec57_design/cluster/161ac02c94c0e7226d17e58de7ca3291ac5407540f0ec03bcf91aea6406d2a9f/analysis/nodes.csv
[thresholds]: ../../results/dec57_design/cluster/161ac02c94c0e7226d17e58de7ca3291ac5407540f0ec03bcf91aea6406d2a9f/analysis/thresholds.csv
[pairs]: ../../results/dec57_design/cluster/161ac02c94c0e7226d17e58de7ca3291ac5407540f0ec03bcf91aea6406d2a9f/analysis/paired.csv
[banks]: ../../results/dec57_design/cluster/161ac02c94c0e7226d17e58de7ca3291ac5407540f0ec03bcf91aea6406d2a9f/analysis/sensitivity.csv
[increments]: ../../results/dec57_design/cluster/161ac02c94c0e7226d17e58de7ca3291ac5407540f0ec03bcf91aea6406d2a9f/analysis/increments.png
