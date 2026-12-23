# Job 058 · Choosing once for a promised capacity

**[Verified results, 23 December 2026](findings.md).** All 418 tasks passed. Choose the transmitter by capacity and error target. The receiver can adapt using its own activity, noise and progress estimates. The design notes and [local trials](adaptive.md) below preceded confirmation.

## Why the fixed design could win

The old rule chose a polar length first and ranked powers **at capacity**. For 128 bits this excluded the original 256-sign design. At four antennas the 256-sign choices included the incumbent powers, but the optimization rewarded starting cancellation at 320. A design can win there while costing more energy at 100. A third issue is model accuracy. The finite-pass calculation approximates interference and the decodability of an isolated packet. It does not simulate the receiver's actual shortlists, refits or false outputs.

[The revised screen](design58.py) includes the transferred 054 design first, both candidate lengths where they differ, and asymmetric energy splits. The 10% screen keeps the 057 error budget of eight percentage points for misses including collisions and two for false returns. The 2% decision is measured separately. Let $E_{ds}$ be predicted required dB for design $d$ in case $s$ (a load up to capacity, interference factor and simulated population). For a fixed reference $f$, calculate

$$
D_d=\max_{s:E_{fs}<\infty}(E_{ds}-E_{fs}),\qquad R_d=\max_s(E_{ds}-\min_j E_{js}).
$$

Require finite predictions at every case. Among designs with $D_d\le 0$, minimize $R_d$. If none qualify, disclose the minimum possible loss and label the minimum-regret design a compromise. The reference itself passes whenever it covers the service. This guarantee applies to the scores fed to the rule. If every forecast is within $\epsilon$ dB of reality, the measured loss can still be as high as $D_d+2\epsilon$. Here $\epsilon$ is unknown. Verify with complete paired receiver runs before changing a transmitter.

| Installation, 3,200 complex uses | Through 200 | Through 320 |
|---|---|---|
| 100 bits, four antennas | Four levels, spread 0.625 | 9/16 weak at 0.50, rest at 1.643. No uniform winner in the model. |
| 128 bits, eight antennas | 512 signs, equal power | 512 signs, 11/16 at 0.75, rest at 1.55. Smallest margin against fixed only 0.024 dB. |
| 100 bits, eight antennas | Equal power | Retain the original wide powers for 10%. |

At four antennas and capacity 320, fixed fails some model cases. Every fully feasible choice in this menu loses at least 1.13 dB somewhere fixed succeeds. The minimum-regret choice loses up to 1.73 dB. These numbers are conditional on the menu, two 256-frame simulated populations, three interference factors and eight loads.

### Checks with the receiver

Combined error is mean missed fraction plus mean false fraction of the output. Six paired frames at 320 devices use six different public banks, indices 0, 2, …, 10 from 057. The refit column retains the fixed transmitter with the 056 receiver.

| Installation and transmit energy | Fixed 054 | Refit | Retained 057 choice | New screen |
|---|---:|---:|---:|---:|
| Four antennas at 3.0 dB | 96.25% | 95.21% | 2.45% | 2.03% |
| 128 bits at −2.7 dB | 73.65% | 70.89% | 2.50% | 27.06% |

The fixed waveform struggles to start. In the first row the refit opens with 9.8 packets on average against 32.7 with the retained split. The new 128-bit choice is a warning about forecast error. Keep 0.60 / 1.40 for that service until the fresh check. These are point diagnostics on development frames.

The same four light-load panels that exposed the losses in 057 give the following combined errors. The 200-device column uses the new 0.625 spread for four antennas and the already measured 512-sign equal powers for 128 bits.

| Installation | Active | dB | Fixed 054 | Refit | Through 200 | Through 320 |
|---|---:|---:|---:|---:|---:|---:|
| Four antennas | 100 | −1 | 5.89% | 5.13% | 4.25% | 18.47% |
| Four antennas | 200 | −1 | 9.07% | 8.19% | 7.57% | 32.42% |
| 128 bits | 100 | −5.3 | 9.00% | 9.00% | 2.8% | 8.38% |
| 128 bits | 200 | −5 | 9.35% | 9.15% | — | 10.41% |

Eight frames per row except ten in the last. The first fixed output multiset in each row matched the archived control. The equal-power grid skips −5 dB in the last row. Against the old restricted 0.85 / 1.15 split at −1 dB, the new four-antenna proposal actually lost at both loads (old errors 3.8% and 6.9%). Beating the fixed reference does not suffice to replace a better existing option.

## Single-antenna Gaussian channel

100 information bits, 30,000 real uses, mean transmitted packet energy one. [Local curves](../../results/dec58_capacity/light/comparison.png) use the 16 frames at each load from 057. The paper translation knows activity and noise, changes the prefix from 12 to 13 bits, and matches all 64 overlapping output lists. The candidate always uses 13 prefix bits, 512 polar signs, CRC16, list 128, equal power, and one shared positive sign for the two estimates.

| Users | Published ≈ | Local reconstruction | Original blind 053 | Blind candidate |
|---:|---:|---:|---:|---:|
| 50 | 0.25 | 0.26 | 1.70 | 0.19 |
| 100 | 0.40 | 0.47 | 1.68 | 0.33 |

These are interpolated dB at 5% membership misses. Requiring at most 5% missed copies and 2% false fraction gives the same crossings. The paper and candidate use the same seven energy points. The 100-user reconstruction moved from 0.46 to 0.47 with the new grid. Paired whole-bank intervals for savings over the reconstruction are −0.14 to 0.26 and 0.04 to 0.21 dB. They exclude grid uncertainty and selection effects. The published points are approximate. The fresh comparison is decisive for deployment.

* **Power alone.** On the first eight matched 057 frames, flattening 053 energies and recalibrating its eight meter coefficients reduced misses from 90 to 11 of 400 at 50 users and 0.60 dB, and from 228 to 5 of 800 at 100 and 0.75 dB. The latter original misses included 167 of 261 weak reports and none of 262 strong reports. False counts changed from 0 to 1 and 11 to 0.
* **Length and power.** A separate eight-frame control uses ordinary CRC-SIC, 13 prefix bits and the same nine meter slots. At 50 users and 0.50 dB, 256 versus 512 signs gave 12.25% versus 4.00% misses at equal power, and 41.25% versus 25.00% with wide powers. At 100 and 0.65 dB the pairs were 12.13% versus 3.88% and 50.75% versus 39.63%. Changing length also changes the occupied sites and energy per chip.
* **Receiver.** With equal chip amplitude $a$, approximate other traffic by Gaussian variance $z$. Averaging the two possible signs gives a placement score $S_p=\sum_{i\in p}\log\cosh(ay_i/z)$ up to common constants. Fit $q_p=\operatorname{sigmoid}(S_p-b)$ so probabilities sum to the estimated remaining count. Use $\sum_{p\ni i}q_pa^2$ excluding the candidate itself for interference. This approximation ignores code constraints during ranking. SCL checks payloads afterwards. Against magnitude ranking and hard interference on the same transmitter, misses at the two published energies changed from 4.50% to 4.38% and 4.63% to 3.25%.
* **Capacity risk.** At 150 and 0.98 dB, equal-power 053 missed 0.67% on eight frames. At 200 and 1.25 dB it missed 62.88% on four. Half spread missed 23.8% at 250 and 2.30 dB on four frames, dominated by one collapse. Never switch these public tables using the current frame's true load.

## Confirmation

The completed array requested one CPU, 8 GB and two hours per task. Reproduction needs no previous result directory on HPC. To repeat the array from the same checkout used for 057, send the updated files locally.

```bash
rsync -avR --exclude '__pycache__/' jobs/057_design/readback/scalar.py jobs/057_design/report57.py jobs/058_capacity/ \
  at5424@login.cx3.hpc.ic.ac.uk:/rds/general/user/at5424/home/odma-ura/
```

On HPC from the repository root run `bash jobs/058_capacity/curves.sh submit`. After completion, locally run

```bash
rsync -avP --exclude logs/ at5424@login.cx3.hpc.ic.ac.uk:/rds/general/user/at5424/home/odma-ura/results/dec58_capacity/cluster/ results/dec58_capacity/cluster/
bash jobs/058_capacity/curves.sh merge
uv run --no-sync python jobs/058_capacity/analysis58.py
uv run --no-sync python jobs/058_capacity/plots58.py
```

The local merge uses the validated archives through 057. The additional analysis needs the [057 transfer table](../057_design/findings.md#audit-and-reproduction) from `readback/evidence.py`. Outputs stay in the release's `analysis/` directory.

* **GMAC.** Fresh 10, 50 and 100, including the paper at 50 and 100, hard and soft ranking, and the 12-bit control. Reweight 053 through 250 and stress equal power at 320. Test the 512-sign design at 150 and in silence. Treat the two 320 points as stress checks.
* **Blind Gaussian feedback.** On the identical compact transmitter use sign-pair inference and final review at 0, 10, 50, 100, 150 and 200 devices. At 50–200 also record the conditional restart. It reuses the initial list and includes both attempts in its time. The two recorded times overlap.
* **Transfer.** Compare the new proposals, fixed and refit at 100, 200 and 320. The four-antenna restricted proposal is only for 100 and 200. Include the archived capped controls. Confirm the 128-bit split against the original 512-sign powers on fresh banks near 2%.
* **Eight antennas.** Test equal power across loads against the previous wide and narrow choices. Separate power from the 19-bit check policy at 320 on fresh banks.
* **Array feedback.** At 100, 200 and 320 compare selective widening to the original four-antenna split and eight-antenna equal power. Also check the eight-antenna wide table at 320. The first 312 task assignments are unchanged. The release fingerprint covers both added receivers.
* **One Rayleigh antenna.** Refit after the first 64 ranked masks, keeping the same total allowance. Check silence, one user and all standard loads, plus 64 fresh paired ten-user frames.

`plan` prints the release directory. `smoke` runs representative receivers and the merge locally. `audit` verifies the local control archives. `check` validates the new files only. `merge` additionally pairs 9,950 archived decisions by seed and public codebook. It writes nodes, thresholds and paired savings with whole-bank resampling to the release's analysis directory. Positive savings favour the candidate. Missing crossings remain open. Deployment requires a stable improvement at the service target without an unacceptable loss at lighter loads or in false returns.

## Local reproduction

```bash
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
job=jobs/058_capacity
out=results/dec58_capacity
mkdir -p "$out"
uv run --no-sync python -m unittest discover -s "$job"
uv run --no-sync python "$job/design58.py" > "$out/design.log"
for mode in curve author spread equal half knee array transfer; do
    uv run --no-sync python "$job/probes58.py" "$mode" > "$out/$mode.jsonl"
done
uv run --no-sync python "$job/light58.py"
```

The [adaptive study](adaptive.md) has a separate local driver. Run only the comparisons of interest. `opening` uses simulator truth for the diagnostic column. `replay` pairs with the archived 057 `steps8` outputs. `restart` and `stability` share 16 frames at 150 devices and 0.65 dB. Count those once.

```bash
mkdir -p "$out/reproduction"
for mode in light gaussian ablate reference restart stability midpoint matched alternate opening replay cost fresh transfer; do
    uv run --no-sync python "$job/pilot58.py" "$mode" > "$out/reproduction/$mode.jsonl"
done
```
