# Job 058 · What can the receiver fix on its own?

**23 December 2026.** The receiver can recover from some bad starts using its own measurements. The transmitter still needs a power table suited to the promised capacity and reliability. It stays fixed across all loads, draws and noise levels within that service. Our receivers start each frame without the true activity, noise variance or channel gains.

[Receiver comparisons][overview] · [Power and reliability][power] · [Design transfer][transfer] · [Local derivations](adaptive.md) · [057 controls](../057_design/findings.md)

## Eight antennas and independent Rayleigh fading

100 bits in 3,200 complex uses, 320 devices, 32 paired frames on 32 public codebooks. Lower required transmit $E_b/N_0$ is better. Combined error averages the fraction of messages missed plus the fraction of returned messages that are false, with zero false contribution for an empty list.

| Receiver and public powers | 10% error, dB | 2% error, dB |
|---|---:|---:|
| Local Özates pilot with true count and noise | −1.67 | +1.59 |
| Previous, wide 18-bit | −4.74 | −3.64 |
| Previous, narrow 19-bit | −4.51 | −3.94 |
| Previous, equal 18-bit | −4.46 | −4.11 |
| Adaptive, wide 18-bit | **−4.90** | −3.66 |
| Adaptive, equal 18-bit | −4.78 | **−4.17** |

**Choose four levels for peak load at 10%, equal energy for 2% or a single compromise.** Equal costs 0.12 dB at 10% and saves 0.51 dB at 2% against adaptive wide. The paired ranges for those differences are 0.03–0.28 and 0.38–0.62 dB. The 10% brackets overlap, so the exact margin depends on interpolation. Savings over the local pilot are 3.23 and 5.75 dB with the respective preferred powers. Omitting any one book gives 3.12–3.25 and 5.69–5.81 dB. At 300 the earlier wide receiver saved about 1.92 dB against the published estimate and 2.36 against the reconstruction. There is no published 320 point. [Sensitivity][sensitivity]

**Where adaptation helps.** With over 40 estimated packets left, at the start or after recovering fewer than 12% of the backlog, try two channel directions on up to 128 placements. Rank the two sets of 64 paths by energy explained in the original aligned samples. Check at most 32 distinct paths per placement in that pass. The [derivation](adaptive.md#independent-block-rayleigh-antennas) profiles out the unknown channel. These results combine the second direction, increased search and ordering. The check allowance stays fixed.

| Same energy, 320 devices | Combined error | Frames missing at least half | Mean seconds |
|---|---:|---:|---:|
| Four antennas, split, +2.00 dB | 12.31 → 6.39% | 2 → 0 of 24 | 28.8 → 41.5 |
| Eight, wide, −4.90 dB | 17.37 → 9.91% | 2 → 0 of 32 | 22.9 → 36.9 |
| Eight, equal, −4.65 dB | 15.55 → 5.74% | 5 → 1 of 32 | 32.9 → 33.3 |

At eight antennas adaptive search saved 0.16 dB wide and 0.32 equal at 10%, consistent with [separate local tests](adaptive.md#complete-receivers). At 2% the gains were 0.025 dB (interval includes zero) and 0.053. At −4.75 dB wide opened with 40.4 packets versus 27.3 at equal energy. At −3.60 dB it missed 3.03% of the weakest third versus 0.85% for the same messages at equal energy. Strong packets help the first cancellations. Weak packets determine how hard it is to finish. [Matched groups][groups]

**What transfers.** On the earlier receiver, equal beat wide through 250 at 10% and on all eight loads at 2%. Narrow 19-bit still won some lighter 2% points. A fresh 24-frame nonadaptive comparison at 320 favoured equal 18-bit over narrow 19-bit by 0.15 dB at 2%. At equal energy, moving to 19 bits saved only 0.026 dB (−0.13 to +0.15). Adaptive wide was measured at 320 only. Adaptive equal covered 100, 200 and 320. At 100 and 200 its changes stayed within 0.07 dB of the previous equal receiver.

## One antenna without fading

100 bits in 30,000 real uses. Required dB at 5% membership misses. Requiring at most 5% missed copies and 2% false fraction gave identical crossings and statuses on every 058 arm. The local paper implementation changes with load and knows the true activity and noise. Its capped lists at 50 and 100 gave the same results. Dashes indicate absent tests.

| Active | Published ≈ | Local Özates | 512 signs with review | With restart | 053 equal | 053 half | 053 full |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | — | — | 0.03 | — | 0.55 | — | 1.58 |
| 50 | 0.25 | 0.23 | 0.10 | 0.10 | 0.35 | — | 1.70 |
| 100 | 0.40 | 0.43 | 0.23 | 0.23 | 0.45 | 0.85 | 1.68 |
| 150 | 0.98 | 1.07 | 0.71 | 0.63 | 0.72 | 0.95 | 1.76 |
| 200 | 1.77 | 1.90 | 1.96 | 1.90 | 1.57 | 1.25 | 1.77 |
| 250 | 2.70 | 3.31 | — | — | 3.00 | 2.60 | 2.16 |
| 300 | 3.65 | 4.23 | — | — | — | — | 2.72 |
| 320 | — | — | — | — | >3.60 | — | 3.19 |

**Through 150.** Use 13 placement bits, 512 signs, CRC16 and equal energy. Eleven payload bits control the 2,048 products of aligned half-word signs. [Averaging over those patterns](adaptive.md#why-the-sign-pairs-help) predicts interference before a packet passes its check. Against the earlier compact search, feedback and review saved 0.08 / 0.13 / 0.45 dB at 50 / 100 / 150. The 12 versus 13 bit difference alone was inconclusive. Restart never fired at 50 or 100. With restart the savings over local Özates were **0.14 / 0.20 / 0.44 dB** (paired ranges 0.02–0.23, 0.16–0.24 and 0.34–0.54). The light tests used 32 new frames per load. Full 053 through 100 and the 300 row are earlier 057 results. No 058 Gaussian silence test returned a message on 32 frames at each of two noise levels.

**Where a restart works.** Retry only when estimated activity is at least 40 and the list length satisfies $L<0.7(\hat K-3)$. At 150 and 0.65 dB, three restarts on 16 frames lowered misses from 12.04% to 1.67% and raised mean time from 13.7 to 18.4 s. The crossing improved by 0.084 dB. A [separate 40-frame check](adaptive.md) gave 5.52% misses there and 1.33% at 0.70 dB. The lower point is marginal. At 200 and 1.77 dB severe failures fell from seven to three of 16. At 1.95 dB combined error after restart varied from 0.09% on these 16 frames to 7.76% on 28 other frames. The 44-frame average is 4.97%. Avoid a 2% claim here.

**Higher capacity.** The three 053 columns hold the 256-sign design and receiver fixed, changing the energies and the corresponding meter calibration. Half spread moves each energy halfway to one. It saved 0.52 dB against full and 0.65 against the local reconstruction at 200. At 250 full saved 0.44 against half, 0.59 against DEC-38 +24 and 1.15 against the local reconstruction. At 320 equal power missed 99.79% at 3.60 dB, full missed 0.81%. Use full 053 if 320 must be supported. Half spread is a candidate for a ceiling of 200 pending low-load and crossover checks. The receiver cannot change a transmitted table.

## Choosing a transmitter before deployment

[Revised calculation](README.md#why-the-fixed-design-could-win) against the transferred 054 reference, at 100 and 200 devices on each of eight services. Only the four-antenna and 128-bit proposals change. The other six rows reuse 057. The comparison precedes adaptive search. Wins count lower point estimates. [Measured differences][transferdata]

| Design ceiling | Wins at 10% | Wins at 2% | Wins at both | Mean saved at 10% / 2%, dB |
|---|---:|---:|---:|---:|
| 057 through 320 | 12/16 | 12/16 | 12/16 | 0.23 / 0.28 |
| 058 through 320 | 13/16 | 13/16 | 12/16 | 0.36 / 0.40 |
| 057 through 200 | 16/16 | 16/16 | 16/16 | 0.67 / 0.81 |
| 058 through 200 | 16/16 | 16/16 | 16/16 | 0.67 / 0.78 |

**Four antennas.** At 320, fixed 054 and its refit missed 10% even at +8 dB. The proposed asymmetric split saved 0.22 / 0.29 dB over 0.45 / 1.55 at 100 / 200 but cost 0.73 at 320. Retain 0.45 / 1.55 with adaptive search. At 320 that change improved 2.16 to 1.74 dB at 10% (saving 0.22–0.56) and 3.23 to 3.12 at 2% (uncertain). Through 200 keep 0.85 / 1.15 as a compromise. The alternative 0.625 spread helped at 200 for 10% but lost at 100 and at both 2% points.

**128 bits and eight antennas.** At 320 and 10%, keep 512 signs with 0.60 / 1.40 (−3.35 dB versus −2.89 for four levels and −2.18 for the new proposal). At 2% the split's initial 0.55 dB lead over four levels reversed on 32 fresh frames (−2.66 versus −2.74). The difference is unresolved. Both passed 10% at the lowest confirmation energy. Use equal power through 200.

Including fixed in the search protects the model score when fixed covers all required cases. A design that cannot serve 320 may still win at 100. Forecast error also matters. The new 128-bit choice lost 1.16 dB at 320 versus the retained split. Use the calculation to shortlist transmitters, then verify the peak and lower loads with the full receiver.

## One antenna with independent Rayleigh fading

**Refit after 64 ranked placements.** With 30,000 complex uses and the same check budget, the fresh ten-device panel reached 2% at 15.19 dB. The previous search missed through 23. On 64 frames at 18 dB, combined error fell from 5.73% to 1.83% (misses 4.38% to 1.25%, false returns 1.35% to 0.58%). Exhaustion fell from 61 frames to zero and time from 2.10 to 0.55 s. The 10% crossing moved from 9.38 to 9.13. The original ten-device panel also reached 2% with the change at 15.39 dB. At 50–320 users the largest 2% regression was 0.09 dB. Neither search returned a message on the silent frames. At one device and 18 dB the false fraction fell from 1.56% to zero.

## Verification

All 418 tasks, 1,214 frame records and 14,712 decisions passed release, grid, seed, codebook and regenerated score checks. There were 13,512 first passes, 688 comparisons reusing a first pass (91 restarts, 20 replacements) and 512 capped lists. Adding 9,950 archived controls gives 24,662 lists on 35 panels. Timers sum to 42.92 receiver hours after removing duplicated work. These exclude setup and scheduler overhead.

[Reproduce](README.md#confirmation) · [1,238 energy points][nodes] · [382 thresholds][thresholds] · [970 comparisons][paired]. Interpolate in dB between the last failed point and the next pass. Of the thresholds, 365 were bracketed, six already passed at the lowest energy and eleven remained unmet. There were no pass-to-fail reversals. Deltas use unrounded estimates. Paired 95% ranges resample whole public codebooks 2,000 times. They omit interpolation and design selection uncertainty. The supplemental pilot comparison reuses the same 32 books and messages. Its archive checks add no new frames.

[overview]: ../../results/dec58_capacity/cluster/91d9a65569fc71000b09bff729dce136ce53c9fec59b19c91a36b96102c7ee94/analysis/overview.png
[power]: ../../results/dec58_capacity/cluster/91d9a65569fc71000b09bff729dce136ce53c9fec59b19c91a36b96102c7ee94/analysis/power.png
[transfer]: ../../results/dec58_capacity/cluster/91d9a65569fc71000b09bff729dce136ce53c9fec59b19c91a36b96102c7ee94/analysis/transfer.png
[transferdata]: ../../results/dec58_capacity/cluster/91d9a65569fc71000b09bff729dce136ce53c9fec59b19c91a36b96102c7ee94/analysis/transfer.csv
[sensitivity]: ../../results/dec58_capacity/cluster/91d9a65569fc71000b09bff729dce136ce53c9fec59b19c91a36b96102c7ee94/analysis/sensitivity.csv
[groups]: ../../results/dec58_capacity/cluster/91d9a65569fc71000b09bff729dce136ce53c9fec59b19c91a36b96102c7ee94/analysis/power_groups.csv
[nodes]: ../../results/dec58_capacity/cluster/91d9a65569fc71000b09bff729dce136ce53c9fec59b19c91a36b96102c7ee94/analysis/nodes.csv
[thresholds]: ../../results/dec58_capacity/cluster/91d9a65569fc71000b09bff729dce136ce53c9fec59b19c91a36b96102c7ee94/analysis/thresholds.csv
[paired]: ../../results/dec58_capacity/cluster/91d9a65569fc71000b09bff729dce136ce53c9fec59b19c91a36b96102c7ee94/analysis/paired.csv
