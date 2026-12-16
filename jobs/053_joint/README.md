# 053 · Joint payload recovery on different placements

## Running Job 053 on PBS

This is the load comparison. It produces **required mean Eb/N0 versus active devices** for the three fixed designs, together with the local reconstruction at all six published loads. The earlier local experiments below are separate. The array already replays the 051 blind frames. Skip the standalone local replay if using this job.

Use the existing HPC checkout with the 048 and 051 results. If only this directory is new, copy it from the local repository root before submitting.

```bash
rsync -av --exclude '__pycache__/' jobs/053_joint/ at5424@login.cx3.hpc.ic.ac.uk:/rds/general/user/at5424/home/odma-ura/jobs/053_joint/
```

From the HPC repository root, use the wrapper. With Job 051 still in PBS, pass its single **ura051_post** job ID as the second argument. Scouting can start immediately. Confirmation depends on successful scouting and completion of the supplied job. With 051 finished, omit the ID. The wrapper checks for the matching archive files before it submits. Only `submit` and `extend` contact PBS.

```bash
bash jobs/053_joint/curves.sh plan
bash jobs/053_joint/curves.sh submit "$(qselect -u "$USER" -N ura051_post)"
```

Expect 22 scouting tasks, 80 confirmation tasks and one dependent analysis. All request one CPU, 8 GB and up to one hour. The nominal workload is 348 pilot and 3,328 fresh confirmation decodes plus conditional recovery. At an illustrative 10 seconds per fresh decode that is about 10.2 CPU-hours before setup, extra energy nodes and joint searches. A repeat with the same release rechecks completed blocks and skips their searches. Avoid overlapping submissions. Builds use private temporary directories. Sources must stay fixed until analysis finishes. `bash jobs/053_joint/curves.sh smoke` runs all four receivers on a small local example. `bundle` packages the source separately from the earlier results.

### What is actually measured?

| Active devices | Paired frames per node | DEC-38 +24 | 052 and 053 | Local paper receiver |
|---|---:|---|---|---|
| 10, 25 | 64 | New | New | — |
| 50, 100, 150, 200 | 32 | New | New | New |
| 225 | 32 | 048 | New | — |
| 250 | 32 | 048 | 051 and replay | 048 |
| 275 | 32 | New | New | — |
| 300 | 32 | New | 051 and replay | New |
| 320 | 32 | New | 051 and replay | — |

* The evaluator pairs 100-bit reports and standardized real noise across methods and energies. Geometry seeds match. Transmitters differ. Average packet energy is one under the uniform message source. The experiment uses 30,000 synchronized real signal coordinates with unit gain. At zero users use the separate silence test because the missed fraction is undefined.
* DEC-38 +24 uses the fixed 14-bit three-level waveform, known noise and estimated activity. The 052 control is `shelf.diverse.blind`. The 053 candidate is `method="target"`. Both see the same fixed four-level waveform, with unknown activity and noise. Only a 5% shortage opens the joint pass. Both outputs come from a single initial search including the 052 conditional retry. No extra receiver variants, collision checks or new silence sweeps.
* The local receiver uses true load, noise variance, an independent imaginary noise quadrature for the magnitude screen, the remaining count plus five placements and the [shortlist interference model](../044_polar_matched/tin_control.md). The prefix, polar length and powers follow [Ozates, Kazemi and Duman, Section IV and Table I](https://repository.bilkent.edu.tr/server/api/core/bitstreams/8f945603-60c8-4ac2-bbf3-ce194fce9025/content#page=3). Normalize once over the actual pattern bank. The six [digitized Fig. 3 points](../043_polar_balanced_load/figure_notes.md#published-scalar-comparison) remain separate. The authors' original Gaussian simulation and exact code mapping are unavailable.
* Reuse 3,168 Job 048 decisions from the last 32 scheduled 225-user frames and the same 32 reserved 250-user frames as 051. Reuse 480 original blind decisions from 051. Archived data are read-only and checked against the release, seed and grid. Each stored action is rescored against the original messages. The result files keep both actions. Times include setup and the measured incremental search, including rejected proposals. Cached times can span different hosts. Do not sum the shared 052 and 053 costs.
* Each new receiver family starts at three energies. Use eight separate pilot frames through 50 users and four above. If a threshold is outside the grid, widen once per open side. Use four to six independent confirmation energies spanning the final pilot brackets for both metrics and every output in that family. The selected energies are fixed before reading confirmation scores. The same frames are used across energies, with fresh seeds for confirmation. Archive grids stay unchanged.

### Reading the results

PBS logs go to `results/dec53_joint/cluster/logs`. Look in `results/dec53_joint/cluster/<first 16 release digits>/analysis/` for `required_ebn0_vs_load.pdf` and its PNG. To copy the results back and optionally rebuild the analysis locally, run

```bash
mkdir -p results/dec53_joint/cluster
rsync -avz --exclude 'logs/' at5424@login.cx3.hpc.ic.ac.uk:/rds/general/user/at5424/home/odma-ura/results/dec53_joint/cluster/ results/dec53_joint/cluster/
bash jobs/053_joint/curves.sh merge
```

The first panel uses 5% membership misses as in the publication. Blind receivers retain their variable output length, so membership alone can reward long lists. The second requires both 5% missed copies and 2% excess among returns, averaged per frame. `nodes.csv` also reports lengths, overlength frequency, severe failures and times. `thresholds.csv` includes a sensitivity bound for truncation to K outputs. For M missed and F excess copies the worst possible loss after truncation is at most $\min(K,\max(M,F))$. This does not give true K to a blind receiver. `published.csv` holds the six external points. `paired_savings.csv` uses positive dB for improvement over each reference. Whole-frame resampling shares 10,000 paired draws across methods and energies at each load.

Interpolate the last failing-to-passing transition. Bars show the measured bracket. A triangle indicates a bound and the CSV status identifies its direction. Open resamples stay in the uncertainty intervals. If an empirical threshold remains open, `bash jobs/053_joint/curves.sh extend` on HPC adds one energy per missing side for just those loads and families. This optional pass uses the original frames and writes a separate `extended/` comparison. Its grid was chosen after viewing the initial results. No submission occurs if all thresholds are bracketed. Keep any residual open bounds explicit.

## What changed

[Four-page note](../../output/pdf/odma-joint-recovery.pdf) · [LaTeX](report.tex) · [Receiver](joint53.py) · [Previous design](../052_blind_noise/stability.md)

Keep the transmitter and cold start fixed. When the receiver has returned far too few reports, reopen the questionable cancellations. Pass the probabilities of **whole candidate payloads** and an unresolved alternative through all overlapping shortlisted placements. This can expose messages which neither of the first two searches recovered. The default `belief` uses a conservative 25% shortage test. The follow-up `target` uses a 5% test. Both use the same score, search and final acceptance.

### Is the gain just from trying again?

These are means of per-frame fractions. Misses count unmatched copies per transmitted report. False counts are excess copies per returned report, zero for an empty output. Severe means at least half missed. Times combine bank setup, the original receiver and the incremental search on the same laptop, including unsuccessful work. The replay omits the tiny trigger check on skipped frames. Do not add sample sizes across the two paired banks.

| Recovery after 052 | 96 pairs of fresh and reused banks, miss / false | Severe / 192 | 64 lower-energy frames, miss / false | Severe / 64 | Mean / p95 s on 64 |
|---|---:|---:|---:|---:|---:|
| None | 4.08% / 0.78% | 5 | 9.71% / 1.95% | 5 | 22.25 / 74.02 |
| Reopen only | 2.39% / 0.37% | 1 | 5.26% / 0.79% | 3 | 23.43 / 78.61 |
| Pass signs only | 2.42% / 0.37% | 1 | 4.52% / 0.76% | 2 | 25.01 / 90.39 |
| Pass payloads too | 2.00% / 0.30% | 0 | 2.79% / 0.52% | 0 | 24.17 / 85.75 |
| Also intervene earlier | 1.46% / 0.16% | 0 | 2.43% / 0.41% | 0 | 24.29 / 85.75 |

The 25% rules acted on the same six of 192 and nine of 64 decisions. The 5% rule added four and one. On the paired banks mean time rose from 14.40 to 14.82 s for the main method and 15.01 s with the earlier trigger. These few changes concentrate the effect. Zero severe failures in these samples leaves the population risk uncertain.

On the nine difficult lower-energy frames, look **before** serial cancellation resumes. Out of 2,615 true reports, the sign-only exchange still missed 1,545 with 24 excess copies. Adding explicit payload probabilities left 485 missed with six excess. After serial cancellation and selection, the same nine had 469 versus 150 missed. The two graph variants request the same number of list and basis searches during the graph stage. The sign-only control also computes an extra message without the listed words. Subsequent work differs. These timings do not isolate the kernel speed.

With the earlier trigger, the ten changes added 1,363 true copies to the final answers and lost one. Of those recovered copies, 1,325 were absent from all earlier output lists. This counts new **returns**, since either earlier search could have discarded those words internally.

| Lower-energy frames, 16 per load | 052 miss / false | Joint at 25% | Joint at 5% |
|---|---:|---:|---:|
| 250 at 2.15 dB | 6.75% / 1.23% | 4.03% / 0.81% | 2.60% / 0.34% |
| 275 at 2.45 dB | 11.55% / 2.11% | 5.20% / 1.06% | 5.20% / 1.06% |
| 300 at 2.80 dB | 12.65% / 2.87% | 1.15% / 0.17% | 1.15% / 0.17% |
| 320 at 3.35 dB | 7.91% / 1.61% | 0.78% / 0.04% | 0.78% / 0.04% |

One 275-user frame still lost 132 reports, down from 169, and **increased** false returns from 10 to 16. On the 256 development trials the earlier rule left one severe failure. At 275 and 2.75 dB the main rule recovered the two persistent failures (142 and 173 misses to 3 and 7) on an older 32-frame comparison. Replacing the ordinary second path with the graph reduced mean time from 20.82 to 19.48 s on development but left four severe frames. It performed well on the new pairs (1.95% missed in 13.42 s). Keep both searches pending more evidence.

### Compatibility with the previous receiver

Neither trigger fires on the stored 192 sparse and idle decisions at 2.20 dB. On the 64 decisions at 10 and 20 dB, the raw count already excludes both triggers. The [strict collision check](../052_blind_noise/stability.md#coverage-by-research-direction) therefore still recovers 208 of 212 missed copies there. Applying that check separately after the 5% joint rule on the 64 lower-energy frames made 173 prefix probes and changed zero outputs, costing 0.08 s per frame on average. The energy comparison excludes that extra step.

### Energy at 250 users

The first comparison reuses 48 paired frames at every energy. Interpolate the last crossing of 5% missed and 2% false. Re-score complete outputs, preserving each seed across arms and energies. A positive saving uses 052 as its reference. These comparisons use the same fixed four-level transmitter except where marked.

| Method | Inputs beyond the frame and public model | Required dB | Saving vs 052 |
|---|---|---:|---:|
| Local paper reconstruction, different transmitter | Count and variance | 3.334 | −1.141 |
| DEC-38 +24, different transmitter | Variance | 2.653 | −0.460 |
| 049, different transmitter | Variance | 2.114 | +0.079 |
| 052 with conditional retry | None | 2.193 | — |
| Reopen alone, 25% | None | 2.177 | +0.016 |
| Joint, 25% | None | 2.135 | +0.058 |
| Reopen alone, 5% | None | 2.158 | +0.035 |
| Joint, 5% | None | 2.043 | +0.150 |

The main rule saved 0.518 dB [0.41, 0.64] against DEC-38 +24 but its 0.058 dB saving against 052 has a paired 95% interval of [−0.05, 0.20] including grid uncertainty. The earlier rule saved an apparent 0.610 dB over DEC-38 +24 and 0.071 dB over 049. Its 2.043 dB estimate comes from 6.55% misses at 2.00 dB and 4.74% at 2.05 dB. Leaving out each seed in turn gave 2.012–2.046 dB. This is an influence check only. Retrospective interpolation cannot establish population superiority. Our [paper baseline](../048_interference/README.md) differs from the authors' published 5% membership curve and their supplied fading code.

The extended eight-node grid starts at 1.95 dB, where the 5% trigger missed 9.79% and returned 1.42% false. Of 10,000 paired resamples, 98 left an endpoint open. Keeping these in the paired 95% grid intervals gives savings of **0.150 dB [0.00, 0.30] against 052**, 0.610 [0.47, 0.73] against DEC-38 +24 and 0.071 [−0.09, 0.34] against 049. The incremental comparison against 052 still touches zero. These intervals describe sampling and grid uncertainty on the reused panel, with no allowance for design selection.

At a **single** 2.10 dB point, the 5% rule triggered on 11/48 decisions on the old grid, reducing misses from 11.48% to 4.58%. On the **new** check it changed nine of 48 decisions. Misses fell from 8.67% to 3.88%, false from 1.43% to 0.58%, and severe failures from two to zero. Mean time rose from 15.42 to 17.64 s and p95 from 42.57 to 55.64 s. The 25% rule changed two and missed 7.23% with 1.44% false. This additional point checks transfer without independently measuring the full curve.

### Do the simpler controls also benefit from the earlier trigger?

Each column starts from the same 052 decisions, intervening on exactly the same frames. The 5% threshold compares length with a conservative **lower confidence limit** on activity. It does not use measured test error.

| With the 5% trigger | Paired banks, miss / false | Lower energies, miss / false | New 250 at 2.10 dB, miss / false | New 250, severe / 48 | New 250, mean / p95 s |
|---|---:|---:|---:|---:|---:|
| Reopen alone | 1.85% / 0.23% | 4.91% / 0.67% | 5.30% / 0.55% | 2 | 16.42 / 49.60 |
| Pass signs only | 1.88% / 0.23% | 4.17% / 0.65% | 5.44% / 0.67% | 2 | 17.73 / 58.16 |
| Pass payloads too | 1.46% / 0.16% | 2.43% / 0.41% | 3.88% / 0.58% | 0 | 17.64 / 55.64 |
| Two thresholds | 1.46% / 0.16% | 2.44% / 0.41% | 3.92% / 0.59% | 0 | 16.93 / 50.36 |

Two of the nine interventions in the new 250-user check explain 166 of the 171 fewer missed copies compared with reopening alone. One still missed 102 with 15 false returns. This suggested the retrospective `tiered` option. If the estimated shortage exceeds 25%, do joint recovery. Between 5% and 25% only reopen. Below that return 052 unchanged. Using the two **observable** nested triggers from the same initial answer gives a valid replay without looking at the labels to select an arm. It called the graph two times instead of nine in the new check. Its crossing on the common 2.00–2.45 dB grid is 2.043 dB too. Keep the full 5% rule as the candidate for confirmation. The simpler variant needs a new test.

## Experiment decisions

16 December, London time. This is a local follow-up to the [fixed blind receiver](../052_blind_noise/stability.md). The submitted 051 study stays frozen. The aim is to resolve stalls under synchronous unit gains, before introducing gain variation. The 15-bit placement bank, 85-bit payload, CRC16, four packet energies, mean packet energy one, 30,000 real observations, public activity ceiling 320 and unknown per-frame noise variance stay fixed. The receiver sees just the public model and one vector. Treat noise as constant within that frame. No training or previous frame, no oracle masks and no enforced output length.

* **00:32** Started paired controls on 96 new frames at 250/2.25, 275/2.50 and 320/3.50 (users / dB). Seeds 5360001–96 cycle through the three conditions. A fresh public bank for each frame is paired with one of four reusable installations 5360991–94, each serving eight frames per load. Share reports and the full noise vector. Keep the paired installations separate in any calculation of sample size.
* **00:34** Use the 256 archived 052 follow-up decisions as development. Investigate the seven for which a large estimated shortage persists after the second path. Examine truth-assisted two-word additions separately from what a receiver can discover.
* **00:43** Freeze the main test before inspecting errors on the 96 new seeds. Start with `shelf.diverse.blind`. Use the same shortage rule on its final output. When it fires, take both prior output lists as suggestions, update occupancy and payloads simultaneously for 16 sweeps (`belief`), then restart ordinary cancellation and review. Only accept a longer answer with larger profiled physical score and the original angular certificate. Compare to the same search with explicit payload suggestions omitted from outgoing messages (`control`). Both make identical numbers of graph list and basis queries. Charge all later rounds, which can differ. Explore measurement feedback (`meter`) separately on development. Do not optimize the transmitter to this study.
* For a retrospective energy check, start at 2.15, 2.20, 2.30 and 2.45 dB on the same 48 paired 250-user frames as 052. Extend down if required to bracket the last crossing. Count miss and false fraction must average at most 5% and 2%, respectively. Reconstruct missing alternate lists from the observation and require the saved 052 result exactly. This grid is exploratory. Job 051 did not evaluate 053.
* **00:47** Add a lower-energy stress check on 64 independently drawn frames. Use 16 each at 250/2.15, 275/2.45, 300/2.80 and 320/3.35. These are deliberately difficult single energies, with no interpolated dB interpretation. Seeds 5370001–64 cycle in this order with one bank each. Also check a cheap control which resumes from the high-confidence subset without running the joint graph (`release`). Keep the frozen 16-sweep receiver throughout.
* **00:57** Explore an earlier trigger after inspecting the paired banks and before inspecting the stress outcomes. Keep the original 052 retry. After it finishes change the 053 trigger alone from $L<0.75K_-$ to $L<0.95K_-$ (`target`). At **01:11** add the same trigger to the cheap control (`target-release`) for the energy comparison.
* **01:21** Check the two triggers and both cheap controls at 250 users and 2.10 dB on 48 independent seeds 5380001–48 with fresh banks. The earlier trigger appeared to pass here on the reused energy grid. Keep this to a single point, with no further tuning or interpolation from these trials.
* **01:24–01:30** Check sparse and high-SNR compatibility. Complete the joint energy grid at 1.95 dB after 1,694 of 10,000 paired resamples of the earlier intervention left the low end open at 2.00 dB. After inspecting the fresh 2.10 dB joint check, also run the same 5% gate for sign-only exchange and ordinary reopening on all new panels.
* **01:31** Compare the two-threshold rule using saved decisions after the new 250-user comparison. Treat it as a diagnostic on these observations.

## Why change the search?

A positive physical score for a true addition is different from the ability to discover it. Write $r$ for the physical residual, $R=\|r\|^2$, $L$ for the current output length and $u_i=\|r-x_i\|^2/R$. For distinct absent words the 052 profile score gives

$$
G_i=\log(L+1)-100\log 2-\tfrac n2\log u_i,\qquad
G_{ij}-G_i-G_j=\log\frac{L+2}{L+1}+\frac n2\log\frac{u_i u_j}{u_i+u_j-1+2 x_i^\top x_j/R}.
$$

This follows by expanding the squared norm once and taking the ratio of multinomial count priors. Only overlap contributes to the inner product. With flat chip amplitudes $a_i,a_j$ and $h$ shared data chips, $x_i^\top x_j\ge a_i a_j(\mathbf{1}_{\rm shared\ meter}-h)$. Replacing the inner product by this lower bound gives an upper bound on joint gain when its denominator is positive. A small inner product alone does not imply independent posteriors. Profiling the variance and changing the count prior also couple the decisions.

On seven development failures, **100 of the 101 excess reports** could be matched to a missing report on the same placement. Supply all missing words to a diagnostic at that fixed returned multiset. Of 1,282 missing words, 329 individually improve the score. For a substitution use $x_i=x_{\rm new}-x_{\rm old}$ and no size increment. Here every excess copy occurs once, so there is no multiplicity correction. There are 102 possible substitutions, including two cases with two valid alternatives. Only 27 improve individually.

| Two operations on distinct placements | Pairs | Both fail alone | Of those, win together |
|---|---:|---:|---:|
| Add two missing words | 130,807 | 84,232 | 1 |
| Add one and replace a wrong payload | 17,744 | 9,717 | 3 |
| Replace two wrong payloads | 725 | 395 | 2 |

The largest interaction for additions is 3.76 nats. These truth-assisted counts describe one step from a fixed answer. They do not predict an earlier search, repeated moves, or the separate 052 high-SNR collision test for two reports on the *same* placement.

## What happens before any new cancellation?

1. Keep single-copy reports whose log likelihood exceeds an active-placement alternative by more than $85\log 2+5$ in the 049 residual check. This uses the larger of the working thermal variance and residual mean square. Reopen the others. The margin is a heuristic.
2. Recalculate the ordinary 052 shortlist against the residual, include the placements of the remaining prior suggestions, and fit a Gaussian remainder for the rest of the bank. Each shortlisted placement may be absent or contribute one additional packet in this stage. The output remains a multiset.
3. For each site form the likelihood $Z$ of a Gaussian observation of the weighted sum of independent ternary variables. Combine equal amplitudes by multiplying $q_i(-1)+q_i(0)z+q_i(+1)z^2$. Within class $g$ of degree $d_g$ there are $2d_g+1$ count states. The derivative with respect to the unconstrained coordinate $q_i(s)$ is the likelihood conditional on $s$ with that edge omitted, including when its weight is zero. Reverse the products once to obtain all these likelihoods. With four levels the work per site is $O(\prod_g(2d_g+1)+\sum_g d_g^2)$, plus constant overhead. The implementation uses positive sums in log space.
4. In alternating rounds use CRC-aided SCL128 on every shortlisted placement and the 052 independent-basis search on at most the first 120, up to 100,000 error patterns per query. Accumulate distinct suggested words even if they fail the ordinary hard decision. For a list $C$ on one placement, assign each suggestion mass $2^{-85}$ and represent the rest by the 049 polar derivative distribution. Relative to independent fair signs, a complete sign vector $x$ earns $\sum_j[x_j h_j-\log\cosh h_j]$ at half-LLRs $h_j$. Subtract the contribution of the destination chip and use the derivative model with that chip omitted as well. This allows each suggested payload to change the evidence for every other overlapping placement. Update activity against blank using nominal odds equal to remaining count estimate divided by 32,768.
5. At the last sweep require wins against blank and against the sum of other payloads and unresolved mass, then take at most one new word per placement up to the public ceiling. Resume 052's quick pass, recheck cancellations and finish with its physical review. Retain the original output unless the new list is longer, improves the complete multiset score and passes the original silence veto.

The one-site operations are exact under the stated inputs. Shortlist selection, code remainder, external Gaussian fit, activity model and reuse of evidence around graph cycles are approximations. A list can depend on the very chip later omitted from its weights. This is not an exact posterior or a guarantee of better count PUPE. Iterating soft polar information has precedent in [Li et al.](https://arxiv.org/abs/2608.28085). For count factors see [Tarlow et al.](https://proceedings.mlr.press/r10/tarlow12a.html). The question tested here is whether specific whole payloads mixed with an unresolved polar distribution improve this blind receiver.

## When to act

Let $M$ be missed copies and $F$ be excess copies. For any output length $L$ we have $M=K-L+F$. Use the [one-sided lower count limit](../052_blind_noise/trim.py) $K_-$ from the original samples. For fixed $0< t<1$, the event $L<(1-t)K_-$ and $M\le tK$ implies $K_->K$. Under the unit-gain assumptions this has probability at most 0.0005 per frame, even after choosing the output using the same observations. The guarantee is about triggering on an adequate answer. It gives no guarantee that a change will help or that every bad answer triggers. With positive gains bounded by a known $h_{\max}\ge1$, the same argument would apply with $K_-/h_{\max}$ because the measured total is then $\sum_i h_i\le K h_{\max}$. This conservative bound does not restore the variance estimate, the graph model or the waveform score under fading.

## Reusing the eight measured counts

In the optional meter arm, a measurement after anchor subtraction in packet units is a noisy count. Moment-match off-list activity. For the shortlist use $\prod_i (1-p_i+p_i z)$ and weight count $j$ by the Gaussian density at the observed count minus $j$. As for the signed sites, reverse the recursion to get all leave-one-out likelihood ratios. These update the activity odds. This pass saved seven additional reports and one false return in aggregate on development. It both helped and hurt individual frames. No change to the main rule.

There is also a test which does not require independence of the inferred activities. For true and returned bin counts $K_g,L_g$, missed copies $M$ and a target $t$, every subset $S$ satisfies

$$
M-tK\ge (\mathbf{1}_S-t\mathbf{1})^\top K_{\rm bins}-\sum_{g\in S}L_g .
$$

For each contrast $c$, replace the first term on the right by $c^\top\widehat K_{\rm bins}-t_{d,1-\alpha_S}\|c/a\|\,\|Y_{\rm data}\|/\sqrt d$, with $d=29992$ and $a$ the meter amplitudes. The numerator error is Gaussian, independent of the data norm. The noncentral data norm dominates a central one as in 052. Split total risk 0.0005 equally between the full set and all 254 other nonempty sets combined. A positive lower bound for any set signals a failure. The simultaneous bound holds for a data-dependent output, with one target fixed. On 256 follow-up and 384 earlier energy decisions at targets 5% and 25%, this exposed **no extra failures** over a single total-count test using the entire risk. It lost one flag at 5%. No false flag was observed. The individual decisions reuse some random frames.

## Reproduction

Use the checkout root. The default online interface is `joint53.run(stable.Frame(model,y), method="belief")` with `model=stable.geometry(bank_seed,"shelf")`. Install the native SCL function once per process with `sweep.scl.install()`. The native build step and first module import are outside receiver timings. Use the same physical bank for transmission and reception. All transmitted energy and all 30,000 real samples count. The trial evaluator is the only caller of the transmitter. Only it knows the source seed, sent words, true load and variance.

```bash
j=jobs/053_joint
export PYTHONPATH="$j:jobs/052_blind_noise:jobs/051_stalls"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
uv run python jobs/046_unknown_load/fast_scl.py
uv run python jobs/051_stalls/convolution.py
uv run python jobs/052_blind_noise/basis.py
uv run python "$j/joint_sites.py"
uv run python "$j/test_joint.py"
```

Run measurements only once. Each writes exclusively under `results/dec53_joint`. The first loop creates all of its own inputs. The remaining checks also require the earlier 052 follow-up, margin, sparse, high-SNR and paired files plus the 048 controls. Pass `--report` on the replay and energy commands to recheck existing files without running the searches. The target arms reuse all eligible responses from the corresponding main arms and evaluate only additional triggers. The optional full check compares the assembled receiver against saved final and intermediate multisets on a normal case, a stall, extra triggers including a cheap retry and a silence check.

```bash
for panel in random fixed low high check; do
  uv run python "$j/panels53.py" "$panel"
  for method in belief control release target target-control target-release; do
    uv run python "$j/panels53.py" "$panel" --mode "$method"
  done
done
for method in belief control release meter target; do
  uv run python "$j/panels53.py" dev --mode "$method"
done
for panel in dev random fixed; do
  uv run python "$j/panels53.py" "$panel" --mode belief --primary
done
uv run python "$j/panels53.py" margin --mode belief
uv run python "$j/diagnostic.py"
uv run python "$j/diagnostic.py" --compatibility
for panel in banks stress check; do
  for method in belief release control target target-control target-release tiered; do
    uv run python "$j/panels53.py" "$panel" --mode "$method" --report
  done
done
for method in belief release target target-release; do
  grid=(200 205 210 215 220 230 245)
  if [[ "$method" != *release ]]; then grid=(195 "${grid[@]}"); fi
  uv run python "$j/energy53.py" --mode "$method" "${grid[@]}"
  uv run python "$j/energy53.py" --mode "$method" "${grid[@]}" --report
done
uv run python "$j/energy53.py" --mode tiered --report 200 205 210 215 220 230 245
ODMA_FULL=1 uv run python "$j/test_joint.py"
mkdir -p tmp/pdfs/joint53 output/pdf
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=tmp/pdfs/joint53 "$j/report.tex"
cp tmp/pdfs/joint53/report.pdf output/pdf/odma-joint-recovery.pdf
```

### Independent follow-up with Job 051

Leave the existing array alone. After all [051 records](../051_stalls/README.md#running-job-051-on-pbs) arrive, its blind rows already contain both lists. The following **local** replay checks the original release and reconstructs only potential trigger frames. It reads the prior records without submitting or modifying any jobs. A complete return is required. Use a single machine for time comparisons, as the old and replayed times would otherwise come from different hosts.

```bash
for method in belief target; do
  uv run python jobs/053_joint/panels53.py returned --mode "$method"
  uv run python jobs/053_joint/panels53.py returned --mode "$method" --report
done
```
