# What the held-resource calculation measures

## DEC-36 on independent complete receivers

The frozen unknown-pattern receiver met its performance and cost gates on both fresh 48-frame panels. The strongest checkpoint for DEC-35 includes its native repetition implementation, rollback, count-growth continuation, support completion and final magnitude search. Original balanced B100, 87 payload bits, CRC16, $P=8192$, $N_c=512$, $n=30{,}000$, $K=100$, known noise and IID messages apply to every row. Each arm starts from the observation. Results include a new placement bank and new messages/noise for each frame. The 96 frames contained 45 with at least one shared placement and none with a repeated full message.

| Receiver | A misses / false | B misses / false | Pooled count-PUPE | Native SCL calls | Charged seconds |
|---|---:|---:|---:|---:|---:|
| DEC-35, terminal magnitude | 124 / 25 | 68 / 36 | 2.000% | 50,558 | 1,178.90 |
| Same repair, high-load ordinary256 | 125 / 47 | 68 / 45 | 2.010% | 41,945 | 1,356.74 |
| Full-observation soft weights | 59 / 25 | 51 / 17 | 1.146% | 34,219 | 1,255.72 |
| DEC-36 | 51 / 18 | 56 / 19 | 1.115% | 34,916 | 1,108.20 |

Against DEC-35, DEC-36 saved 85 copies and returned 24 fewer false copies at 6.0% lower wall time. Six frames improved in cohort A and ten in B. Pooled, 16 frames improved, seven regressed, and 73 tied. A single first-cohort stall (973030) accounts for 70 saved copies: ordinary DEC-35 missed 71 and DEC-36 missed one; the ordinary wide control missed 58. On the other 95 frames the totals were 121 versus 106. The largest loss against the incumbent was three copies. A paired, whole-frame percentile bootstrap with 20,000 resamples gives a 95% interval of 0.010 to 2.469 percentage points for the incumbent-minus-DEC-36 count-PUPE difference. The two-sided sign test on directions gives $p=.093$. Both statistics matter because the tail of the difference is long. A small energy-at-target gain cannot be inferred from this fixed point.

Against the wider conventional arm DEC-36 won 17 frames, lost seven, saved 86 copies, and retained a 29-copy gain after removing its best such frame. Across both panels every missed true copy of each of these three arms lay outside its own final bank. The changes affected discovery. The measured complete implementation uses the dense eight-fold allocation, includes shared geometry time once per standalone arm, and times all native, rollback, continuation and final queries. The full-observation soft arm ran as a separate cold comparison with the same physical frame hashes and common geometry charge. It won one cohort versus held weighting and lost the other (110 vs 107 pooled misses). This supports estimating physical-chip reliability from uncertain placements; it does not establish a reproducible benefit specific to fold exclusion.

```python
from framework.polar_catalogue import run
counts, meta = run("DEC-36", scenario)
```

Report 9 Entry BI derives the conditional covariance and the tagged nuisance moments. The catalogue delegates earlier decoder IDs to the frozen historical registry. The supported DEC-36 uses the streamed estimator below. On the first four frames of each cohort, its eight cold catalogue outputs and banks agreed with the frozen dense path. Ordinary versus streamed geometry-inclusive wall/CPU totals were 95.84/85.83 versus 90.32/82.25 s. Replays of the best and worst paired cases also matched. [Receiver](../../framework/polar_held_interference.py) · [Frozen gate](chip_receiver_design.md) · [Two-panel verification](../../results/dec35_search_study/held_audit.json) · [Activity-control verification](../../results/dec35_search_study/activity_audit.json)

## The likelihood and its limits

For one user in an independent symmetric Gaussian background, let a codeword choose signs $s_i$ with any dependence. For an observed magnitude and a known amplitude $a_i>0$, summing over the two received signs gives the likelihood ratio against pure Gaussian noise

$$
e^{-a_i^2/(2v)}\cosh(a_i y_i/v).
$$

This is the same for *every* possible transmitted sign. Consequently the joint ratio factors over the retained chip magnitudes even for a code with dependent signs. On a deterministic positive chip one can retain the sign of the observation, replacing the hyperbolic cosine by $e^{a_i y_i/v}$. Holding out an arbitrary set of resources just omits the corresponding terms. The independent-Gaussian background is the essential approximation in applying this coarsened likelihood to a physical multiuser residual. Converting the scores to activity weights, conditioning a tagged placement, and passing new LLRs to SCL reuse the same observation; their composition is a receiver surrogate.

Conditional on actual nuisance placements and independent uniform payloads, the B100 code also gives a simple second moment. If the linear encoder rows are $g_j$, the mean sign is zero when $g_j\ne0$, and $E[s_js_k]=1_{g_j=g_k}$. All 512 rows of this encoder are distinct, one zero. Within a known placement the nuisance covariance is therefore diagonal, with diagonal entry $a_j^2$ on each nonconstant chip and zero on the deterministic chip. Independent users add these variances even when two choose the same placement. Marginalizing the placements adds the covariance of their conditional means, supported by the possible locations of the deterministic chips. Pairwise uncorrelated signs can still have higher-order dependencies. The construction estimates which diagonal entries receive other users' power. Under uniform placement weights, balancing makes the second moment per resource nearly constant, $P^{-1}\sum_{q,j:p_{qj}=i}a_{qj}^2=1/n$ up to the balancing tolerance.

The deterministic tests enumerate 64 magnitude likelihoods on a dependent four-chip code, the nine two-user covariance matrices including repeated placements, and their total covariance. The tagged-weight checks separately enumerate 24 nuisance-chip likelihood ratios with unequal energies and a repeated placement allowed. The ordinary native replay reproduced the ordered accepted IDs, 477 queries, 101 bank IDs, nine rounds and residual bytes on 7113. [Algebra checks](fold_algebra.py) · [Tagged moments](chip_trial.py) · [Receiver verification](validate_receiver.py)

Chipwise Gaussian interference estimation has a direct precedent in IDMA. The original ODMA–polar receiver supplies sparse patterns, single-user CRC-SCL and interference cancellation. The operation tested here estimates overlap on initially unknown patterns from the physical magnitudes, shares the calculation across targets, and measures the consequences for complete multiset decoding. Li et al. also refine ODMA pattern detection with polar soft outputs in a multi-antenna system. That is a different information source and physical comparison. These connections delimit the contribution a paper could substantiate. [Ping et al., IDMA](https://scholars.cityu.edu.hk/en/publications/interleave-division-multiple-access/) · [Özates et al., ODMA–polar](https://doi.org/10.1109/LWC.2024.3359270) · [Li et al., soft-output ODMA](https://arxiv.org/abs/2608.28085)

## Which chip weight matters?

All rows below use the first native round of the same twelve historical geometries. Each arm has 105 unknown placements to decode per frame. True/false first choices count frame/IDs. The last two columns use the 488,516 nonconstant chips of transmitted users whose placement appeared in the selected set. For the diagnostic target variance, supply the actual other placements, remove only the tagged copy and average over their independent payloads. Its squared error has units of variance squared. The signed-bit log loss uses the transmitted coded signs and natural logarithms.

| First-round LLR | True first choices | False first choices | Variance MSE | Bit log loss |
|---|---:|---:|---:|---:|
| Scalar variance, L128 | 199 | 10 | $6.41\,10^{-6}$ | .57855 |
| Uniform tagged prior, L128 | 197 | 10 | | |
| Held means only, L128 | 198 | 10 | | |
| Held variances only, L128 | 285 | 2 | | |
| Held means and variances, L128 | 278 | 1 | $2.40\,10^{-6}$ | .57336 |
| Same means, variances rotated within each placement | 144 | 2 | $10.50\,10^{-6}$ | .58401 |
| Scalar variance, L256 | 229 | 12 | | |

The aligned estimator beat the rotated one on all 12 frames. Rearranging the same variance histogram reduced output more than doubling list width improved it. The variance-only arm made seven more correct choices and one more false than the frozen candidate; the complete experiment keeps the original held mean and variance. The observations behind these diagnostics repeat the development inputs. [Frozen attribution](fold_attribution.md) · [Driver](fold_attribution.py)

There are cheaper ways to locate interference. Treating the top 100 ordinary magnitude placements as active, while keeping the same tagged mean/variance formula, gave 269 correct and six false first choices. Soft placement scores computed once from *all* chips gave 285/4. The corresponding same-rotation times were 13.39 s, 14.52 s and 16.55 s for the hard, full-soft and held estimators. Thus accurate placement-dependent weighting helps first-pass SCL; the extra benefit from holding out eight physical groups failed the separate first-round specificity criterion. The full-soft rule was selected, before opening either full-receiver confirmation, for direct paired comparison on those same observations. [Controls and gate](activity_controls.md)

## Further tests on the same development inputs

The complete 0.5 dB development comparison (7113–7128) gave 15/12, 14/6 and 15/14 missed/false copies for ordinary, held and wide. Geometry-inclusive times were 202.91, 176.42 and 223.67 s. At the separately declared 0.4 dB point, twelve new development frames gave 24/17, 21/11 and 55/19, in 188.69, 136.86 and 186.25 s respectively. The held-versus-wide net saving of 34 fell to −1 after removing a single 35-copy frame. That secondary construction missed its advancement criterion. No 0.4 dB confirmation or energy-threshold claim follows. [Secondary design](waterfall_design.md)

The streaming implementation computes the per-placement score summaries in blocks and uses a second incidence pass for resource means and powers. All 49,152 candidate chip-LLR vectors (three geometries, two fitted loads per geometry, 8192 placements) and all weights and moment arrays matched the dense implementation bit for bit. Peak traced constructor allocation fell from 160.86 to 4.59 MiB; the six untraced setups took 2.16 versus 1.90 s. These figures exclude the common placement/amplitude bank and decoder memory. Cold normal-entry replays on 7113, 7120 and 7128 matched every accepted native ID, final bank and output and query totals from the frozen receiver. A repeated-message fixture recovered both copies of 209 and one of 1258. [Streaming design](fold_memory.md) · [Complete implementation](../../framework/polar_held_interference.py)

With eight folds and fifty scalar offset iterations fixed, setup takes $O(PN_c+P+n)$ work per high-load round; the constants include the eight fold reductions and both passes over the placement/chip incidences. The ordinary top-$h+5$ queue then needs $O(N_c)$ work per queried pattern for its chip LLRs, followed by the original list decoder. The implementation stores and scans all $P$ placement descriptions. At $P=8192$ it does not construct a $2^{87}$-entry payload dictionary. Increasing the number of placement bits still increases the scan exponentially in those bits.

* **Discrete collider.** Replace just the strongest potential other sign at each chip by an uncertain ternary atom, preserving the held Gaussian's mean and variance exactly. On 45 exact finite comparisons the direct three-atom convolution and the implementation agree. Across the twelve first rounds its 277 correct/3 false first choices compare with 278/1 for the Gaussian, and its measured 25.72 s exceeds the Gaussian's 23.05 s in the same rotation. Stop this replacement. [Declaration](mixture_design.md) · [Implementation](mixture.py)
* **Two complete paths.** On sixteen other development frames, pooling all IDs from ordinary and held paths then refitting counts reduced 15 ordinary and 14 held misses to eight. The union reached its own eight-copy missing-bank floor. Using ordinary128 and ordinary256 in the same construction gave nine misses, also reaching its bank floor. Against that paid control the held union won one frame, lost one and tied fourteen; its one-copy advantage did not survive dropping its best frame. Geometry-inclusive seconds were 357.45 for the held union, 404.65 for the conventional union and 202.91 for the standalone incumbent. The held union stopped before fresh testing. [Declaration](union_design.md) · [Driver](union_trial.py)
