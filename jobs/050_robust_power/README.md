# Job 050 · Power allocation across loads

Fifth autonomous ODMA–polar study. Four hours from 10:31:16 UTC, 14 December 2026. [Physical contract](../../docs/explorations/unknown_load/README.md), [Job 049](../049_joint_design/README.md). Job 048 and its source manifest and output directory stay unchanged.

[Contribution map](contributions.tex) · [Full note](report.tex) · [Local map PDF](../../results/dec50_robust_power/research-map.pdf) · [Local report](../../results/dec50_robust_power/report.pdf)

## Findings

**Use the fixed allocation as a compromise for mixed traffic.** At equal mean energy the weak, middle and strong packet energies are 0.66158 / 0.91161 / 1.42687. The 250-user row of Özates, Kazemi and Duman is 0.64 / 0.92 / 1.44. It was an input to the design, along with Job 049. Encoding uses only public information and the device's message. In the ideal ordered-cancellation model the worst cost relative to tuning at every load and noise setting is 0.03287 dB for this objective. Giving every stage the same target leads to a different table (0.638 / 0.931 / 1.431). The paper specifies numerical choices. We have no evidence about the authors' precise optimization procedure.

| Comparison at 250 | Reference dB | Fixed dB | Estimated dB saved, paired 95% including grid |
|---|---:|---:|---:|
| Blind DEC-38 +24 | 2.637 | 2.125 | +0.512 [0.35, 0.85] |
| 048 | 2.426 | 2.125 | +0.301 [0.10, 0.65] |
| Paper 250 powers on same 15-bit bank | 2.204 | 2.125 | +0.079 [−0.10, 0.25] |
| 049 | 2.107 | 2.125 | −0.018 [−0.20, 0.15] |
| Local paper reconstruction, known count and 14 bits | 3.203 | 3.269 | −0.066 [−0.35, 0.15] |

The first four rows use 16 paired frames per node, the last uses 64 and scores membership alone. None measures a paired gain over the published paper. The fastest search and the smallest energy requirement differ. At the first passing node the fixed system costs 17.2 s mean / 29.8 s p95 locally compared with 11.2 / 15.0 for blind DEC-38 and 16.1 / 24.7 for 049. The nominal crossing did not change under 1–3% false risk at 5% missed. Use the tradeoff and severe-frame frequency as well.

**Stress and limits.** Earlier cancellation and finishing the weakest group favor different powers. The fixed table had the lowest mean misses of the three equal-group tables in both illustrative mixtures with 25% crowded frames. At 320 and 3.50 dB, median misses were 0.625% on both follow-up panels but means were 1.99% on fresh banks and 18.65% on one reused bank. Repeated frames on a single dictionary and new draws over dictionaries answer different questions. No current design reliably dominates across loads. The exact optimum in the ideal flat-chip contact model is a separate mathematical result. The full receiver tests show where it stops being predictive.

**A matched receiver check.** At 300 users and a nominal 3.70 dB, compare the paper's 250-user row with its 300-user row reduced to the same absolute peak (91.14% of the mean budget). In the local reconstruction with true count, membership misses fell from 94.27% to 59.06%. In the blind receiver with the same 14-bit real observations they rose from 0.85% to 13.52%. The paired difference in the savings is 47.88 percentage points [40.77, 54.73] on 16 frames. Only the reconstruction receives K and uses an independent imaginary noise component. The search and readout also change. This comparison describes a receiver interaction, with a different peak-to-mean ratio from the main designs.

## Cluster curves

**Superseded for submission.** Use the [focused 049–051 array](../051_stalls/README.md#running-job-051-on-pbs) once. Keep Job 048 running. The original 050 plan below is retained for interpreting existing submissions.

<details>
<summary>Historical full array and reproduction instructions</summary>

Use the separate Job 050 array from the checkout root on the cluster, once the new directory is present there. The first command only prints the plan. Run the second once to submit the array and dependent analysis. No direct `qsub` is needed.

```bash
bash jobs/050_robust_power/curves.sh plan
bash jobs/050_robust_power/curves.sh submit
```

The plan uses 464 array indices and one dependent merge. Each task requests one CPU, 8 GB and 12 hours. There is no concurrency cap. A task builds and checks its native kernel and reuses the same messages, public bank seed and standardized noise across energies and systems. The 51,408 outputs include at most 162 per task. Two pairs share their fitted parent in execution. Comparisons charge every system for that parent. The reservation is a wall-time limit. Actual runtime will depend on the node and convergence.

* At each of 225, 250, 275, 300 and 320 active devices, test 64 frames over 16 to 18 energies. Check neighbors 249 and 251, idle, 1, 2, 4, 10, 50, 100, 150 and 200 separately. All receivers are blind. Use 048 for the supplementary known-count paper and DEC-38 controls.
* The 14-bit references are DEC-38 +24 and 048. The 15-bit controls are the paper's 250-user powers with full review, 049 and 049 with the extra search budget alone. Add just two new tables, `unaware` (fixed against informed) and `exact` (the finite flat-chip optimum), each with and without review. At a common load and energy the paper-power and fixed-table full receivers isolate the change of powers.
* Results and scheduler logs stay under `results/dec50_robust_power/cluster`. The analysis produces `summary.txt`, `nodes.csv`, `curves.pdf` and `curves.png` in the printed release directory. Code and configuration must stay fixed through the array. The worker verifies the submitted release hash, skips verified completed outputs and rejects incomplete records. The analysis gives the original 5% miss and 2% false reference plus alternative targets, per-frame tails, activity error and timing. Treat these thresholds as guides. Run `bash jobs/050_robust_power/curves.sh merge` to recheck and merge a complete campaign locally.
* For a portable checkout, `bash jobs/050_robust_power/curves.sh bundle` creates `results/dec50_robust_power/cluster/curves.tar.gz`. Extract this into an empty directory on the cluster and run the same two commands there. The bundle includes only sources needed for the cluster run. The routine `smoke` command runs one sparse task and analysis locally without submission.

</details>

## Question and measurements

Can a device that knows only its report choose a power that still works when the number of contenders and noise vary? A device uses its first 15 message bits as a public table index. The same entry sets both support and power. Every message carries 85 additional bits on a CRC16 polar code. We use one transmitter profile over the entire operating range. An explicitly labeled counterfactual reveals load and noise before encoding, to measure the value of that information. The blind receiver retains the 048 interference calculation and the 049 extended review. The original DEC-38 +24 and 048 controls use 14 bits.

The calculations in [the report](report.tex) have different scopes.

* **Ideal ordered cancellation.** With the original proportions, one power table costs at worst 0.032872 dB relative to retuning it after observing both load and noise, for the specified target and interval. This is a minimax comparison of ideal stage ratios. The separate price of attaining the stronger of the old and 049 powers at every stage is 0.202054 dB. Allowing all three class sizes to change gives 0.192276 dB in the continuous relaxation and 0.192377 dB for the exact finite flat-chip bank. [Derivations](envelope.py), [integer certificate](integer_optimum.py), [chip construction](chip_bank.py).
* **A known-placement diagnostic.** At 250 users and 2.20 dB with the same 15-bit prefix, old powers give a first SCL128 hit on 14.94% of unique tags versus 11.88% for 049. With all interference removed the ordering reverses to 96.40% versus 98.55%. [Physical proof and Monte Carlo design](physical.tex). The common-code existence result allows exponential search.
* **Finite threshold model.** With powers in ratio 4:6:9 and perfect removal of eligible reports, different splits pass at 250/2.50 and 320/3.50, and no single split reaches 5% at both. The minimax split uses 11604 / 10696 / 10468 placements from weak to strong. The bound is numerical with an allowance for omitted probability. [Finite recursion](finite.py). The [other fitted model](optimize.py) overpredicts early progress at 320.
* **Blind decoding.** Operational results come from scored outputs of complete receiver runs. Missed copies and false copies among outputs are separate frame averages. Unknown activity, sparse and idle decisions and every list width are charged. Only this experiment can establish a receiver improvement.

## Reproduction

Use a checkout containing the earlier jobs and run from its root. Local scripts use the verified Job 046 compiled SCL from `results/dec46_unknown_load/fast_scl.so`. If absent on macOS, build and check it with `uv run python jobs/046_unknown_load/fast_scl.py`. PBS workers compile and check a private binary on the compute node.

```bash
job=jobs/050_robust_power
out=results/dec50_robust_power
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
uv run python "$job/test_power.py"
uv run python "$job/envelope.py"
uv run python "$job/integer_optimum.py"
uv run python "$job/chip_bank.py"
uv run python "$job/contact.py"
uv run python "$job/finite.py" --certify --controls
uv run python "$job/optimize.py"
uv run python "$job/physical_bound.py" --terminal
uv run python "$job/physical_bound.py" --scl-reversal --draws 2048 --seed 504259
uv run python "$job/physical_bound.py" --reversal --seed 504237
uv run python "$job/physical_bound.py" original new --scl 0 --seed 504217 --unconditional
```

Add `--fit` to the optimizer only with the saved 049 records. For the exploratory common-frame checks, `power_trials.py` accepts a panel stem, the profile names below and `--workers 5` to measure. With no worker count it audits an existing file. All local panel writers use exclusive file creation to avoid overwriting outcomes.

| Panel | Profiles in order |
|---|---|
| proportions | mass push ledge |
| fitted | steady rungs lattice |
| pools | equal one four |
| envelope | robust split mass2 |
| designs | integer minimax priority margin shaped |
| energy | regret ramp shoulder |

Run `uv run python "$job/diagnose.py" proportions fitted pools envelope designs energy` for true class errors using the old matched scores and the new records. Prefix group sizes vary, so the legacy 045 bins would be misleading. The two-contact and four-contact designs use changed placement banks. All share the transmitted messages and thermal noise.

The held-out schedules live in [campaign.py](campaign.py). Add `--workers 5` to each campaign command to measure on a local machine. The commands below without that option audit the recorded rows. These are substantial runs. For the full curves use PBS.

```bash
uv run python "$job/campaign.py" information unaware free push
uv run python "$job/campaign.py" lattice minimax
uv run python "$job/campaign.py" fresh minimax exact
uv run python "$job/campaign.py" curve minimax
uv run python "$job/campaign.py" fixed minimax
uv run python "$job/campaign.py" sparse minimax unaware
uv run python "$job/campaign.py" common common
uv run python "$job/campaign.py" curve unaware exact --extend minimax
uv run python "$job/campaign.py" fresh unaware --extend minimax exact
uv run python "$job/campaign.py" fixed unaware exact --extend minimax
uv run python "$job/campaign.py" sparse exact --extend minimax unaware
uv run python "$job/campaign.py" cross
uv run python "$job/figures.py" --common --curves
uv run python "$job/paper_swap.py" 250
uv run python "$job/paper_swap.py" 300
uv run python "$job/paper_swap.py" 300 --peak
uv run python "$job/paper_swap.py" --blind
uv run python "$job/paper_swap.py" --receiver
mkdir -p "$out/build"
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir="$out/build" "$job/report.tex"
cp "$out/build/report.pdf" "$out/report.pdf"
pdflatex -interaction=nonstopmode -halt-on-error -output-directory="$out/build" -jobname=research-map '\def\MapOnly{1}\input{jobs/050_robust_power/report.tex}'
cp "$out/build/research-map.pdf" "$out/research-map.pdf"
```

The `--extend` option adds new profiles to existing measurements and verifies the combined pairs. The `common` diagnostic reuses the `information` frames. The `cross` diagnostic adds DEC-38 on three 15-bit designs and replaces the optimized placement bank with random sites on the same power vector. It needs both `fresh` files. The 14-bit [power swap](paper_swap.py) gives its receiver the actual count. For the 250-user controls it expects the historical Job 049 `references.jsonl` generated by `analysis.reference()`. Run with `--measure` to produce new rows. The code first checks that one complete earlier action and all its list calls reproduce exactly. The 300-user panel is independent of those records. It includes the paper's 1.58 peak solely as a diagnostic. The optional `300 --peak` check reuses those rows and compares the high-peak table at 0.911385 of the mean packet budget. Its dB axis is the nominal unit-mean budget relative to noise, with the actual transmitted dB also recorded. The separate `--blind` experiment uses the same attenuated table at all six settings in the 15-bit information panel. Use `--receiver` for a paired comparison with the same 14-bit signals, load of 300, real observations and two common noise levels as the paper-style test. All use `--measure` for new data. The first blind frame also checks the equivalence of direct physical attenuation and normalizing the received samples. See [the authors' Table I](https://repository.bilkent.edu.tr/server/api/core/bitstreams/8f945603-60c8-4ac2-bbf3-ce194fce9025/content#page=3) and [Table 6.1 of the dissertation](https://repository.bilkent.edu.tr/server/api/core/bitstreams/335be00d-81cd-4e5e-98d5-156dba825a06/content#page=115).

## Decision ledger

**10:33. Question.** Can one fixed distribution on the public placements make cancellation start reliably at 275–320 users and finish reliably at 225–250, without penalizing low traffic? Test one-packet mean energy one over the public bank, maximum packet and chip energies at most the normalized 045 peaks. No renormalization on a realized frame. Uniform IID 100-bit messages, unit-gain synchronous scalar Gaussian sum, 30,000 real samples, 256 occupied sites per report including one fixed polar sign, no feedback. Known thermal variance, K unknown from 0 to 320. Keep labels, load, frame seed and active masks out of the operational decoder.

**Criteria.** Use the first persistent joint 5% missed copies, 2% false among outputs, 1% idle crossing. Keep the 0.30 dB goal at 250 relative to the strongest blind control, strictly positive paired 95% lower bound allowing the measurement grid, no more than 0.50 percentage points extra false risk, at most twice mean and p95 setup-inclusive costs, second load, extra-compute control and held-out repetition. Report separately any gains relative to fitted DEC-38 +24 and 048, plus fixed-energy stress and low-load results. A useful high-load repair can fall short of that goal. A separate mathematical result must be independently checked, operationally informative, supported by tightness or a construction and connected to prior art and B100 measurements.

**10:34. Development only.** Use 15 placement bits and the original Job 049 class-to-prefix convention. With fixed placements, identical payloads and noise, vary class proportions while keeping the strong energy at the 045 cap. In `mass`, assign about 5/12 to 0.69, 1/4 to the middle and 1/3 to the maximum, retaining both the strong population and a roughly 0.93 middle. In `push`, assign 24:18:22 at a weak energy of 0.66. In `ledge` split the same weak group into 8:16 at 0.61 and 0.69. Solve the middle for exact population mean. Predict better early progress than 049 at 300–320, at the risk of more missed weak reports at 250. Record actual actions with matched 048 and extended review on each of the 40 previously inspected frames of Job 049's power split, including severe failures. Count first-five acceptances, time and errors. Drop any clearly dominated choice. Use fresh evidence for any generalization claim.

**10:39. Progress versus tail design.** On the same development pairs as above test three proposals. A linear fit to the progress of 049 at multiple residual levels suggests `steady` (0.67, about 0.9214, the original peak) or `rungs` with an extra transition level at 0.81. Both preserve the strongest packets. A separate finite cancellation calculation suggests lattice powers in ratio 4:6:9 with a 3/8 weak population. Expect the last one to reduce high-load stalls but harm the 250-user result. Use the same decoder and comparisons. A proxy gain does not promote a design. Inspect the most promising candidates on independent frames.

**10:40. Where strong packets land.** Let d be the energy carried by the last 1,200 placements under the Job 049 powers (0.05054 of the mean). Try reserving some of the least crowded resources for just these strong initiators. Target an expected sum of interfering chip energies per rival, scaled by n, of 1−d for their first phase. Protect the middle and the other strong packets under ideal ordered peeling. Minimize the extra cost in the weak phase. The overlap identity below predicts a substantial price for prioritizing the entire strongest class, and a much lower one if the first 1,200 are divided into four successive groups of 300. Test one versus four on the common development pairs and use balanced uniform masks as control. Hold code, decoder, power classes and energy limits fixed. The order only defines the mask design. The receiver uses observation scores. Predict earlier acceptance at 300/320 at the risk of slower late progress at 250. No promotion on overlap reduction alone.

**10:45. Finite placement check.** In `contact.py` add explicit slack for integer incidence counts. In each pool order the larger rounding residues toward sites with smaller already assigned power. Check the overlap constraints on the actual 32,768-row bank. Compare uniform balanced placement (`equal`) with the one-group and four-group starts (`one`, `four`). The predicted excess overlap on the last weak stage is about 0.0447 and 0.0204 respectively against relaxed lower bounds 0.0444 and 0.0200. These are expected energy ratios under ideal class removal. The blind receiver never assumes that removal order.

**10:49. Robust stage target.** In the same public 15-bit class sizes as 045 doubled, maximize the worst fraction of the better of 045 and 049 at *each* ideal cancellation stage and each normalized noise in the interval between (320, 3.50) and (200, 1.80). Judge stages by packet energy divided by the sum of normalized noise and mean residual contact, including same-class rivals. Test the analytical solution `robust`, a 049 split with the same total strong energy but half of the top class at peak and the rest at about 1.32 (`split`), and a larger weak class with cap retained (`mass2`). Require real full decisions and compare the opposed 250 vs 320 endpoints. All remain development. The scalar endpoint model's own lattice minimax will be checked separately.

**10:57. Second screen.** The weighted squared contact cost has an exact integer solution. Checking all 15,876 tiny labeled banks up to within-class permutations (six choices per singleton, 21 per doubleton) and all B100 degrees independently confirms the bound. In `integer` use that pool-free balanced bank and the resulting finite powers. In `priority` protect a first group of 1,200 in four waves and put 4,000 prefixes at peak, leaving 6,922 at 1.38, 10,924 weak at .675 and the rest at the balancing power. `minimax` is the weighted scalar threshold model's best integer 4:6:9 split for 250 at 2.50 and 320 at 3.50. `margin` is the integer realization of a separately calibrated progress model's four-point solution. Screen the same old frames and later compare their own intended nodes. At 250, inspect errors by true class. `push` at 250 missed 18.69% weak, 4.85% middle, 0.50% strong, against 4.08%, 1.08%, 0.30% for 049. At 275 the ranking reverses. We need a split that does both.

**10:59. Chip-level extension.** Measure contact by both packets' chip energies. With about 2 of 256 chips per row reserved for balancing and adjacent transfers, the continuous relaxation is exactly realizable. In `shaped`, the peak times 256 is 1.42458 versus the limit 1.44003. The gain over optimum flat chips is just 0.00000568 in ratio, so expect no practically detectable average-contact improvement. The physical placement bank differs. Treat the measured contrast as joint design, not a chip ablation.

**11:05. Energy interpretation.** The 0.9819 fraction compares stage ratios. For a direct ideal energy calculation, reduce the noise on the challenger by a common factor f, keeping actual transmit energies fixed. Require all the original best-stage targets at every λ≥0.21003931. Set b=p t at the hardest λ, back-solve absolute energies then normalize by the sum of their masses. Check the energy at infinity, both references and finite contacts. Define `regret` as the resulting three powers, tested with random supports. Its ideal penalty is about 0.202 dB. This need not give a measured receiver crossing. Also test `ramp`, the geometric middle rising from about .793 to 1.014 between 21/64 weak and 22/64 peak placements. A 4,096-frame scalar screen favors it at 320 but predicts a 225-user penalty. The first-principles and curve-fit designs should both be judged on physical transmissions.

**11:07. Implementation check.** The existing receiver groups equal energies for reuse. Avoid a separate lookup over 30,000 sites per distinct ramp prefix by assigning the average across each of seven equal middle intervals. On shaped masks use the known pattern sums after testing every numerical sum to 1e−13, avoiding artificial groups from floating roundoff. Add `shoulder` with 10,496 weak prefixes at .663, 9,984 at peak and 12,288 in between. This reduces both extreme populations relative to the equal-thirds design. In contrast, increasing the weak population alone hurt finishing in many 250-user frames.

**11:17. Value of transmitter information.** To answer the load question, allow an ideal reference designer to choose the three powers after seeing λ. Keep class sizes fixed. Compare that reference with one table chosen to minimize the largest additional energy over λ in [0.21003931, 0.49801014]. With energy-weighted contacts the unavoidable price is 0.032872 dB. For the physical experiment run `unaware` and `oracle_K_db` with identical unshaped random banks. All informed choices are counterfactual, including any switch between 049 and a high-peak table. Also allow the class fractions to vary in the original absolute energy objective. The relaxed price falls from 0.202054 to 0.192276 dB. Realize `free` with the sorted integer construction. Test the analytical prediction on actual random access. No genie choice can become a deployable system here.

**11:17. Prospective information check.** Use ten independent frames at each of 200/1.80, 225/1.90, 250/2.20, 275/2.50, 300/3.00 and 320/3.50 (users/dB), interleaved from 5007001. Include the two historical 14-bit controls (fitted +24 and 048), older and 049 energies on 15 bits, `unaware` and `oracle_K_db`, plus `push` and `free`. Test the oracle against `unaware` with identical decoder, messages, noise and 15-bit placements. Include two additional *analytical only* policies in evaluation. One switches from 049 to `push` above 250, as if K were known at the transmitter. The other is the fixed `push` allocation, comparison against 049 intended to measure loss of that switch. No true K or schedule is sent to the blind receiver. Keep both parents and review, and inspect missed reports, false outputs, severe stalls and energy-based load estimation. No claim of precise equivalence from ten frames. Keep independent repeated bank and separate comparison frames for the final choice.

**11:29. Untuned confirmation.** On the 40 development frames the 4:6:9 minimax split came closest so far to the joint target across all four loads. Test that specific choice against independent labeled receiver outcomes including the old-powers version and 049. The separate lattice check uses 12 fresh 250-user frames at 2.50 dB. The `fresh` and `fixed` panels repeat the joint test on new draws and then one common public bank (5005999) with independent traffic and noise. Include `exact` on fresh draws to see whether a provable stage optimum survives actual blind decoding. The extra benefit over rounding in the ideal calculation is only 0.0000082 dB. These banks have different sites. Compare systems, do not attribute an observed difference solely to a one-row change. The local curve uses 16 new primary frames and both neighbors, including 1.80 dB as a direct 0.30 dB challenge to the historical 049 crossing, adapted 048, original powers with the same width, and 049 wide control. Keep the cluster for precise dB estimates.

**11:47. Paper comparison.** The user's question motivates a matched power-only check of Özates, Kazemi and Duman, Table I. Use the local 14-bit, true-count, SCL128 shortlist reconstruction with unchanged positions, message and both noise streams. Replay a complete old action before reusing the 64 historical 250-user controls at 2.70, 3.00, 3.15, 3.25, 3.35, 3.50 and 3.70 dB. Switch to the fixed equal-bin table, with the same population mean. Measure 5% membership misses first, false outputs separately. At K300, draw 16 new paired frames at 3.70, 4.20, 4.70, 5.20 dB and compare both tables plus the K300 row from Table I (0.50, 0.92, 1.58). Its peak exceeds our limit, so this is a sensitivity check only. Use the paired bootstrap and report open intervals. Figure 3 is a separate published marker.

**11:54. Independent power criterion.** At the user's suggestion I checked Table I and the dissertation (Chapter 6, Table 6.1). Both describe numerical selection. A separate equal-class, uniform-contact calculation uses just the 1.44 peak and the noise interval. Equalizing the common stage floor at every operating point and then minimizing the worst extra dB gives 0.63819 / 0.93104 / 1.43077. Dense linear programs and independent pointwise feasibility checks also cover caps of 1.38, 1.58 and 1.70. The all-cap case admits multiple optima. The original two-reference design has a different aim, protecting the weak tail of 049 while retaining the other two stages of the 250-user row. The tiny cost of missing load information depends on this choice.

**11:56. Operational check of the common-stage design.** Use the same 60 information frames for one additional 15-bit bank. Proportionally renormalize the fixed 0.63819 / 0.93104 / 1.43077 table over the rounded class sizes. Compare it to the paper 250 row and the informed-target row under identical blind decoding. These are additional diagnostics prompted by the paper comparison, outside the original prospective comparison. Look for fewer stalls under stress, with weaker performance than the informed-target row at lighter loads. Do not promote on a small difference.

**11:59. Paired blind curve extension.** To put the user's question on the same dB scale as the other results, also evaluate the one fixed table on the existing local curve schedule, same 16 draws at K250, neighbors and energy grid as the 4:6:9 design. Preserve the main panel, record the added actions separately and re-audit together. Report the paired difference against the original 250-user powers at 15 bits and against Job 049. This supplements the original design after seeing the information panel. Precision comes from the separate cluster job.

**12:20. Updated shortlist after fresh frames.** The pilot 4:6:9 table lost 5.05% at 250 and 8.98% at 320. With the exact site counts the corresponding losses were 2.43% and 2.89%, the latter with 2.38% false. No promotion. Before reading the full curves and fixed-bank outcomes, add the exact design on the curve and repeated-bank panels. Also measure it on the sparse panel to check compatibility. Add the fixed historical-target design on fresh and repeated-bank frames for a same-frame comparison. Retain the original schedules and report additions separately as follow-up. If 4:6:9 does not validate, give preference on PBS to the fixed historical-target table and exact bank under the same two-candidate budget.

**12:23. Reading the targets.** The user clarified during the running curve panel that 5% misses and 2% false are ballpark goals. Retain the earlier nominal crossings for comparison. Also show the error tradeoff at shared energies, the effect of 1%, 2% and 3% false at 5% misses, and 4% and 6% misses holding false at 2%. These sensitivity summaries are descriptive. Include the frequency of very bad frames and setup-inclusive cost when choosing the cluster candidates. A small exceedance alone is not grounds to drop a candidate.

**12:57. Where the power advantage comes from.** To isolate receiver and placement effects, reuse the 64 frames in the fresh panel, with the same 15 placement bits and the same messages and noise. Compare original, fixed and exact waveforms under fitted DEC-38 +24, then the full receiver. Replace only the exact bank's equalized site degrees with ordinary random placements while keeping its power vector, code and receiver. This is an attribution exercise on already examined frames. The expectation is that the weak-group benefit at 250 depends on whether the receiver already starts reliably. A change of sites need not help, despite the exact arithmetic optimum.

**13:06. Peak-energy sensitivity prompted by Table I.** With true K=300 and paper-style reconstruction the authors' own row dramatically beats reusing their 250 row. For an additional diagnostic give all three tables the same absolute mean and peak budgets in the normalized channel. Use exactly the same 16 frames at the same four nominal noise points, backed off by 10 log10(1.580048/1.440032) dB for the high-peak row. This is a public deterministic scaling, equivalent to amplifying noise at a unit-mean receiver. Keep the row's normalized peak-to-mean ratio visible. Only reuse the two original rows that already satisfy both absolute ceilings. This is a true-count diagnostic and cannot advance a main design.

**13:17. Does matching absolute peaks transfer to the blind receiver?** The reconstructed known-count receiver at K300 and 4.70 dB nominal misses 3.21% after backing off the K300 powers to 91.14% of the mean budget. Use this same table and attenuation at every one of the six settings of the 15-bit information panel. Compare to the 250-user row and the historical-target fixed row, on matched placements, noise and messages, without K. The public scale divides both signal and thermal standard deviation at the receiver. This supplemental test changes the peak-to-mean ratio. Expect better starts in the most crowded frames but weak-group losses after cancellation, especially at low energy. Keep it separate from the unit-mean designs.

**13:27. Cutoff-free interpretation.** For a descriptive decision about a public table, vary the chance of a crowded operating point from zero to one. Conditional on lighter traffic give equal weight to 225/1.90 and 250/2.20. For crowded traffic weight 275/2.50, 300/3.00 and 320/3.50 equally. Pool the information and fresh frames within each setting and evaluate the reused bank separately. Compare only the three common 15-bit, equal-fraction tables on unchanged banks with the same full receiver. Average frame miss fractions, false fractions and setup-inclusive time. These are five joint load/noise settings, with no assertion that K alone determines the results. No true traffic state is available to the transmitter. Measure the mean cost and maximum endpoint regret of the three deterministic choices over these possible mixtures. These assumptions are illustrative and use observed data.

**13:34. Receiver comparison at identical loads, signals and noise.** The reduced-scale table helps the reconstructed receiver at 300/4.70 but hurts the blind 15-bit receiver at 300/3.00 despite earlier progress. Those tests differ in energy and prefix. Isolate the receiver by handing the same 14-bit observations from the paper check to 048 with extended review and blind count. Compare paper 250 and attenuated paper 300 at 3.70 and 4.70, using the same 16 paired frames and the existing known-count actions. Only the reconstruction receives K and uses the independent imaginary noise in its detector. This is a follow-up at two energies with different receiver budgets.

**13:46. Matched checks and decision.** The 256 additional blind runs complete the 64-frame crossover. With the same 15-bit prefix at 250/2.20, replacing the 250-user powers by the fixed ones cut misses from 26.65% to 22.90% for adapted DEC-38 +24 and from 6.35% to 2.20% for the signed receiver with review. Holding the exact powers and group sizes fixed, changing random placements to the optimal site degrees saved 114 misses in 4,000 reports. The effect reversed at 320. Keep only the fixed and exact candidates for PBS. The 4:6:9 design remains a mathematical comparison.

The 64 matched 14-bit blind records show a reversal in power preference relative to the reconstruction. The first audit expected a field exported by the split execution only. Direct evaluation keeps the final action, calls, native decision, actual blind search budget and rounds. Check those fields with the actual energy and receiver name. A separate split replay at both energies for both tables reproduced the stored actions, calls, outcomes, native scores, rounds and budgets, including a case with 283 additional list calls.

**Stopping evidence.** The mathematical result qualifies under the predeclared alternative. A lower bound and an attaining bank give the exact price in the finite flat-chip model. The rational certificate leaves one split among 1,591 candidates after analytic exclusion, and reconstructing the full bank and measuring its contact matrix reproduces the price. Independent linear programs check the equal-stage comparison. The blind receiver measurements explain why these optima alone cannot choose a waveform. The empirical improvement over the strongest blind control remains unestablished. All ten tests, compilation, the standalone map and the full report passed local checks. Verified the extracted cluster bundle with a mock scheduler, the actual worker at index 355, restart, merge and plotting. The plan has 464 indices and 51,408 scored outputs. Job 048 stays unchanged. No submission.
