# What the supplied MATLAB code can establish

## Unequal-power Gaussian readback

**22 December 2026.** The two privately supplied drivers belong to the Gaussian experiment. Neither is a saved run of the 250-user point. Keep the originals in the ignored `docs/archive/odma-polar-reference/` directory. The local [translation](groups.py) and [analysis](group_results.py) use the same public seeds, messages and standard noise as the previous 48-frame 250-user comparison. No native MATLAB run or identical random stream is claimed.

| Driver | Users / dB | Prefix / polar length | Powers relative to mean | Frames | Misses on one reused local bank |
|---|---:|---:|---|---:|---:|
| `odma1_2group.m` | 150 / 1.10 | 14 / 512 | 0.87, 1.13 | 24 | 13.11% |
| `odma1_3group.m` | 300 / 3.70 | 14 / 256 | 0.50, 0.92, 1.58 | 48 | 28.78% |

[Section IV, Table I and Figure 3](https://repository.bilkent.edu.tr/server/api/core/bitstreams/8f945603-60c8-4ac2-bbf3-ce194fce9025/content#page=3) specify **13** prefix bits at 150. Switching to 13 at 1.10 dB gave 2.56% misses on the same bank seed. With a fresh bank per frame the comparison was 8.81% vs 8.67% for 14 vs 13 bits. A few stalled frames can change the conclusion. Changing the prefix also changes the polar payload and mapping. Both sources specify 14 at 250 and 300.

**250 users.** Set the three-group driver to the commented Table I levels 0.64, 0.92, 1.44. Known activity and noise, real Gaussian observations, reliability order, CRC16, min-sum SCL128, immediate subtraction and the sum of still-active candidate powers on each chip. The two-group driver omits the own-amplitude factor in the numerator. The resulting common positive multiplier preserves min-sum decisions in exact arithmetic. All three scalar scripts share the same 1,024-entry reliability sequence, polar transform and active CRC16 code. The local basis encodings and 128 retained paths were checked against a separate direct translation at all three code dimensions.

| Shortlist, paired on 48 frames | Misses at 2.70 dB | At 2.90 | At 3.00 | 5% crossing |
|---|---:|---:|---:|---:|
| Earlier adaptation of `odma1.m`, 10 extra on pass one | 23.41% | 6.13% | 2.62% | 2.97 dB |
| 20 extra on pass one | 20.58% | 7.77% | 4.41% | — |
| 20 extra throughout | 35.83% | 16.13% | 10.31% | — |
| 20 throughout, exact three-group boundaries and powers | 35.70% | 16.03% | 10.31% | **3.11 dB** |

The middle rows preserve the earlier group boundaries and unit-mean normalization. They have identical first-pass counts on every draw. At 2.70 dB, retaining 20 extra candidates raised severe failures from 10 to 18 and false returns from 227 to 298. Extra candidates also contribute interference weights to other decodes. The schedule effect is measured, its precise pathway is unresolved. One reused bank under the three-group rules gave 31.13% misses at 2.70 dB.

**Scoring.** The scripts count 86-bit suffix matches at the default settings, log false alarms separately and stop at exactly K acceptances at a pass boundary, no progress or 50 passes. A pass can overshoot K. On the 250-user grid all suffix and full-message miss counts agreed. Restricting to the first K returns moved the crossing from 3.1138 to 3.1143 dB. The penalty relative to the earlier adaptation is 0.14 dB (paired 95% resampling range 0.07–0.23 on the sampled grids). Last linear crossings retain the occasional nonmonotone point.

**Conclusion.** The initial complex-magnitude reconstruction required 3.27 dB. The closest adaptation remains 2.97 dB. The three-group rules leave about 0.41 dB to the published estimate of 2.70 dB. The blind 052 control reached 2.19 dB with a variable list. Use the published point separately from both local implementations. To locate the residual, obtain a native 250-user trace at 2.70 dB with masks, messages, received vector, first shortlist, one LLR vector and per-pass acceptances.

[Curves](../../results/dec52_blind_noise/group_check/comparison.png) · [All local checks](../../results/dec52_blind_noise/group_check/points.csv) · [Earlier adaptation](../../results/dec52_blind_noise/gmac_check/crossing-250.csv)

```bash
d=jobs/052_blind_noise
uv run --no-sync python "$d/groups.py"
uv run --no-sync python "$d/groups.py" --arms first20 keep20 --db 270 290 300
uv run --no-sync python "$d/groups.py" --arms fixed --db 270
uv run --no-sync python "$d/groups.py" --k 150 --arms fixed --db 110
uv run --no-sync python "$d/groups.py" --k 150 --arms fixed13 groups groups13 --db 100 110
uv run --no-sync python "$d/groups.py" --k 300 --arms fixed --db 370
# Only needed if the earlier adaptation is absent
uv run --no-sync python "$d/groups.py" --arms adapt --db 270 280 290 295 300 305 310 320 330 350
uv run --no-sync python "$d/group_results.py"
```

## Earlier audit of the multi-antenna driver

**Historical comparison with [Figure 3](https://repository.bilkent.edu.tr/server/api/core/bitstreams/8f945603-60c8-4ac2-bbf3-ce194fce9025/content#page=4).** At 250 users the figure reads about 2.70 dB for 5% membership misses. Our local reconstruction on the 32 Job 051 frames reaches this target at 3.247 dB, or 3.300 dB when we also require at most 2% false returns. The [earlier 048 panel](../049_joint_design/README.md#partial-cx3-return-from-job-048) gave 3.236 and 3.275 dB respectively.

This read-only audit covers two local files in `docs/archive/odma-polar-reference`. SHA-256 prefixes are `a3e8dbae70a98f62` for `odma_mimo.m` and `f60aa163566238b2` for `polar_sequence.mat`. No run manifest or version identifies a published experiment. The 2018 timestamp belongs to the lookup table. Line numbers below refer to the script. No MATLAB code was executed.

## Which system is this?

Setting `M = 1` and `H = ones(Ka,1)` makes line 139 add unit-gain waveforms. The script uses flat block fading, with one coefficient per user and antenna and no delayed taps. A zero gain would erase the signal. This change leaves the rest of the simulation intact.

* **Power allocation.** Lines 28–47 and 117 give every report the same pilot and data powers. [Section IV and Table I](https://repository.bilkent.edu.tr/server/api/core/bitstreams/8f945603-60c8-4ac2-bbf3-ce194fce9025/content#page=3) assign power by pattern index for the Gaussian experiment. At 250 users there are three groups with relative powers 0.64, 0.92 and 1.44.
* **Removing pilots breaks detection.** With zero pilot power, the pilot matrix is zero. The correlations at line 161 and the fitted channels at line 194 are then zero. All decoder inputs at lines 209–214 vanish even if the physical channel is perfect. The [Gaussian detector in Eq. (5)](https://repository.bilkent.edu.tr/server/api/core/bitstreams/8f945603-60c8-4ac2-bbf3-ce194fce9025/content#page=2) ranks patterns by the sum of sample magnitudes on their data sites. Eq. (7) subtracts the reconstructed waveforms directly.

The configuration closely resembles [Özates, Kazemi and Duman's multiple-antenna study, Section IV](https://arxiv.org/pdf/2406.06284#page=4). At 400 users and 50 antennas that study specifies 600 active pilot symbols within 1,000 reserved uses. The script fills 1,200 reserved uses. Its single operating point also differs from the reported two-dimensional power search.

| Aspect | Archived implementation |
|---|---|
| Frame, lines 5–30, 50–141, 647–678 | 400 users, 50 antennas, 3,200 complex uses, IID Rayleigh gains constant over the frame. A 15-bit prefix picks a subsampled DFT column and one of 32,768 masks. The 85-bit suffix plus CRC16 gives 1,024 coded bits and 512 QPSK symbols on a sorted random subset of 2,000 data uses. One bank serves up to 20 blocks. |
| Energy, lines 19–47, 117, 136 | Unit-modulus pilots and QPSK before scaling. Common data power 0.0123234, pilot power 0.00201837. With complex noise variance 1 and each quadrature variance 1/2, total packet energy is 8.73161, or **−10.589 dB** per bit relative to noise. The −12 dB input covers data only. |
| Receiver, lines 21–24, 146–174, 190–238, 293–309 | True K determines four batches of 110 pilot candidates. Known noise regularizes pilot and cancellation fits. The decoder uses both quadratures after antenna combining, SCL128 and CRC16. It refits channels for the batch before subtraction. |
| Scoring and stopping, lines 258–326 | A CRC pass is compared against the transmitted **suffix alone**. The truth-match counter gates subtraction and stopping. Repeated hits can increment that counter even when the decoded-user flag is already set. All CRC passes enter the batch, including false ones. The score divides misses plus false hits by sent users. [The multiple-antenna paper, Eqs. 3–4](https://arxiv.org/pdf/2406.06284#page=2) divides false alarms by returned list size. These observations apply to this file only. |

Our `oz` arm uses 30,000 samples, unit gains, no pilots, 14 prefix bits and 256 BPSK chips. It uses true K and calibrated variance, ranks complex magnitudes, subtracts in batches and checks full messages. See [physical.py, lines 19–43](../044_polar_matched/physical.py#L19), [paired.py, lines 66–83](../048_interference/paired.py#L66), [tin_control.py, lines 27–63](../044_polar_matched/tin_control.py#L27) and [radio.py, lines 138–147](../046_unknown_load/radio.py#L138).

## Two testable coding differences

The two archived 1,024-entry reliability sequences agree exactly and filtering to indices below 512 reproduces the repository order. Lines 341–352, 371–386, 434–447 and 463–485 retain **reliability order** when assigning and extracting bits, with min-sum recursion and path penalties for hard-decision disagreements. [Our implementation, lines 82–128](../../baselines/polar.py#L82) sorts selected coordinates numerically and uses exact log-domain updates. A common positive LLR multiplier leaves ideal min-sum path order invariant. Per-chip interference weights can still matter.

**Reproducible 256-bit diagnostic.** Filter `baselines.polar._RELIABILITY` to zero-based indices below 256. Take the last 102 in table order and separately sort the same set. Append the remainder of MSB-first division by \(x^{16}+x^{12}+x^5+1\) to each of the 86 identity rows, with zero initial state, 16 appended zeros and no final XOR (lines 518–523, 556–569). Put the resulting 102 bits in the selected positions, freeze all others to zero and apply the row-vector polar transform without bit reversal. Binary elimination gives ranks 86 for each generator and 101 stacked, so the intersection has dimension **71**. Both retain the constant first sign. This is a hypothetical transfer of the ordering rule to the Gaussian code length.

The cheapest useful comparison crosses the two assignments with the two SCL rules on matched first-round draws. Regenerate transmitted codewords for each assignment and use the same assignment at extraction. Hold prefixes, suffixes, positions and noise fixed. A threshold claim still requires full cancellation curves. The later Gaussian scripts confirm both coding conventions.

## What changed on the Gaussian shortlist?

[Crossed first-round test](ordering.py) on 24 independent 250-user frames at 2.70 dB, seeds 5218101–124. Use 14 placement bits, the Job 045 powers, real symbols with the independent noise quadrature in the complex magnitude ranking, known K and noise, the top K+5 patterns and the same interference weights as Job 044. Each assignment regenerates the transmitted waveforms and extracts the decoded bits in its own order. Each SCL128 rule returns the cheapest CRC-valid payload if present. Direct channel costs checked every returned path. This transfers two rules from the separate script, without assuming its sort tie-breaking, channel model or truth-dependent stopping.

| Assignment and update | Reports with placement shortlisted | Correct full reports | False reports |
|---|---:|---:|---:|
| Sorted, exact | 4,165 | 387 | 16 |
| Sorted, min-sum | 4,165 | 384 | 15 |
| Reliability order, exact | 4,183 | 367 | 18 |
| Reliability order, min-sum | 4,183 | 365 | 14 |

The final row recovered 0.92 fewer reports per frame than the first, paired 95% interval −2.92 to +1.13. This shows no clear first-round benefit and cannot predict later cancellation or a dB difference. No change to the frozen paper control follows from this test.

## Full cancellation at the published operating point

On 16 December we tested both conventions together on all 32 Job 051 frames at 250 users and 2.70 dB, including repeated pattern detection, re-encoding and cancellation. The code uses the local Gaussian simulator and preserves its interference weights, true K, known variance, shortlist and stopping rule. The assignment changes at both ends. The archived reliability sequence, filtered to length 256, matches our table. We checked the transferred CRC and polar transform on all 86 payload basis vectors. The unmodified receiver reproduced the first archived output exactly.

| Local Gaussian implementation | Full messages missed out of 8,000 | Membership PUPE |
|---|---:|---:|
| Sorted information bits and exact log updates | 3,720 | 46.50% |
| Reliability order and min-sum | 4,026 | 50.33% |

These conventions together do not recover the published point. The paired change is +3.83 percentage points with a 95% interval from −5.93 to +13.89. This is one operating point and leaves the sign of the difference unresolved. We did not run the MATLAB driver or reproduce its tie-breaking. The experiment does not alter Job 053.

Reproduce with the 046 native kernel and the 048 controls for the Job 051 seeds using `uv run python jobs/052_blind_noise/ordering.py --sic --workers 4`. [Per-frame results](../../results/dec52_blind_noise/stability/ordering-sic.txt)
