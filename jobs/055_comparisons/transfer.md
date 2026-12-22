# Job 055 · Transferring the receivers

[Schedule and frozen choices](study55.py) · [Paper checks](README.md) · [Scoring](report55.py) · [Figures](graphs55.py)

How much transmit energy does each installed design need for **10% and 2% combined error**? Measure both crossings from the same decisions. Keep an encoder fixed as traffic, noise and fading vary. A lower curve is better. Differences between local implementations do not establish that an author overfitted a published setup.

## Tests

| Question | Cases | Receivers |
|---|---|---|
| Complete page 7 | 100 bits, 3,200 complex uses, 8 antennas, 10/50/100/150/200/250/300/320 active | Local Özates, Li and ours. The fixed and calculated choices coincide. Keep the five published 10% markers. |
| Change one input | At 100 and 200 active, vary antennas 4/8/12/16/50, uses 3,200/4,000/6,400 or bits 64/100/128 | Local Özates, Li, fixed and calculated. Hold other inputs at page 7 values. |
| Compare all five | 1 Rayleigh antenna, 100 bits, 30,000 complex uses, 100/200/300 active | Add the parity-checked Yan adaptation. Score misses and false returns for all five. |
| Remove fading | 1 real unit-gain channel, 100 bits, 30,000 real uses, 10/100/300 active | Li transfer. Also compare the archived GMAC receiver and Yan at 300, at their shared energies. |

Within each case use common messages, channel gains and standardised noise draws across receivers and energies. Include pilot energy and all quiet positions in the budget. Each receiver keeps its declared side information. The 8–24 frames in the wider comparisons screen for large effects. The main array uses 12–32 frames per point. Many settings have been seen during development.

**Our fixed design** keeps 15 placement bits, 18 check bits, 256 signs, 109 quiet samples and the four page 7 powers. Both versions use the same dimension-dependent detection gate and receiver policy. At 50 antennas both allow 20 passes, otherwise 32 on arrays. A single antenna uses the 20-pass scalar detector without array refinement. Neither version sees the noise or load.

**Our calculated design** selects code length and powers with the [054 calculator](../054_fading/predict.py) at 10% and scales the quiet region with the frame. The 2% test measures stricter operation of this same design. The calculator's supported target range starts at 2.5%. Use `bash jobs/055_comparisons/curves.sh designs` locally to verify all ten precomputed choices. No calibration files are needed on PBS.

**Özates** uses the known count and noise. Transfer the 8-antenna pilot to the other sizes, retaining the original 50-antenna configuration there. The [payload extension](payload55.py) changes only the polar information set and bit packing at 64 and 128 bits. The one-antenna transfer uses the array pilot, distinct from the earlier single-antenna paper.

**Li** knows the noise. Keep the 200 pilot uses, 16 pilot bits, 16 placement bits, ten candidates and CRC-list output. Below 16 antennas use the damped scalar correction tested at eight. **Yan** knows count and noise and stays on the scalar channel. The published misses-only point remains a separate reproduction check. See [implementation choices](README.md#what-is-comparable).

For real unit gains, the Li transfer uses real Gaussian pilots, a Bernoulli activity denoiser and variance $N_0/2$. The magnitude score for pilot $i$ and placement $j$ is $|w_i|\sum_{t\in S_j}|y_t|$. Every nonzero scalar filter therefore selects the same ten placements. Even with perfect pilot discovery, the eligible fraction cannot exceed the fraction of transmitted words on these placements. Measure it directly, including repeated placements. This limitation concerns this scalar transfer.

## Results

[Eight antennas](../../results/dec55/transfer/page7.png) · [Design savings](../../results/dec55/transfer/savings.png) · [Single antenna](../../results/dec55/transfer/single.png) · [Thresholds](../../results/dec55/transfer/thresholds.csv) · [Paired differences](../../results/dec55/transfer/paired.csv)

**Eight antennas.** Required transmit $E_b/N_0$ in dB. Savings subtract 054 from the local fixed-split Özates reconstruction before rounding. Use the same decisions to score both targets. The published 10% point near −3 dB at 300 devices gives a separate approximate saving of 1.84 dB. There is no published 320-device point here.

| Active | 054 at 10% | Pilot at 10% | Saved | 054 at 2% | Pilot at 2% | Saved |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | −6.10 | −6.16 | −0.06 | −3.70 | −3.75 | −0.05 |
| 50 | −5.59 | −5.45 | 0.14 | −4.08 | −4.03 | 0.05 |
| 100 | −5.65 | −5.37 | 0.28 | −4.10 | −3.61 | 0.49 |
| 150 | −5.44 | −5.07 | 0.37 | −3.96 | −3.50 | 0.46 |
| 200 | −5.33 | −4.66 | 0.68 | −3.99 | −2.85 | 1.14 |
| 250 | −5.11 | −4.10 | 1.00 | −3.56 | −1.96 | 1.60 |
| 300 | −4.84 | −2.55 | 2.29 | −3.71 | 0.34 | 4.04 |
| 320 | −4.67 | −1.67 | 3.00 | −3.53 | 1.59 | 5.12 |

At 320 devices and −3 dB the pilot found 317.5 correct prefixes on average, yet lost at least half the messages on 31 of 32 frames. Its combined error was 89.25% against 1.16% for 054. At 0 dB it missed only 1.61% but false returns added 0.93 percentage points. Both cancellation and final list quality matter. Small differences at light load are unresolved.

**Local Li.** At 100 devices the calculated design saved 2.30 dB at eight antennas and 1.80 dB at 16 for 10% error. The eight-antenna Li curve moves above and below 2% between 1 and 10 dB. Its last interpolated crossing is fragile. At 150–320 users on eight antennas it never reached 10% through 12 dB. At 150 and 12 dB, it found almost all pilots but chose only 126 correct pairs. At 200 it found only 50 true pilots. The AMP update changes at 16 antennas, so differences across that boundary mix receiver and channel effects.

**Changing the service.** Across eight changes at 100 and 200 devices, the calculated design led in 12 of 16 cases at each target. Median savings over fixed were 0.47 dB at 10% and 0.58 dB at 2%. It beat the local pilot in 14 of 16 at each target. The worst gap to the best measured design favored fixed (1.06 and 0.99 dB) over calculated (2.32 and 2.44 dB). Small rankings are sensitive to frame counts and grid spacing.

At four antennas and 200 devices, −1 dB, widening the power spread raised correct first-pass decodes from 24 to 33 but raised final error from 9.07% to 37.75%. It missed 430 of 582 weakest packets against 85 with the fixed powers. At 128 bits, −4 dB, 38 of the 40 excess misses were in the weakest class. Both length and power change there. The calculator allows loads through 320, so check high-load behavior before replacing either choice.

**Single antenna.** On Rayleigh at 300 devices the calculated design required 9.46 dB against 10.00 for the parity-checked Yan adaptation at 10%, then 19.70 against 17.49 at 2%. The stricter crossing uses a coarse grid. At 18 dB their errors were 2.31% and 1.76%. Of 7,200 reports, 66 came in 33 pairs sharing our placement. Our scalar receiver can return at most one per prefix. It missed 34 of those reports and Yan missed four. This accounts for 30 of the 39 extra misses. [Matched loss counts](../../results/dec55/transfer/loss_groups.csv)

On the separate real unit-gain test at 300 users and 3 dB, the archived GMAC receiver reached 1.28% combined error. Li identified no true pilots. Even perfect discovery would leave only 10.7 messages eligible on average under its scalar shortlist.

## Data check

The download contained 308 of 314 files. Tasks 125–127, 129, 130 and 133 were absent, all at 50 antennas and 200 devices. All 7,104 received decisions passed validation. Local replay of the same release, seeds and public banks recovered 89 of the 96 absent decisions. The download stays untouched. The paired curves exclude both incomplete Li energies. They combine 7,176 complete-grid decisions, 588 local controls and 1,980 verified earlier decisions across 30 scenarios. Avoid runtime comparisons across machines.

The seven outstanding Li decisions produced 3,393–7,502 pilot candidates locally. The large memory requirement is consistent with the missing tasks, though the PBS logs were unavailable. Even if all seven frames were perfect, mean error would be at least 57.7% at −14 dB and 34.3% at −12 dB. All twelve frames at −10 dB give 1.83% on average. Linear interpolation puts the 10% crossing between −10.503 and −10.332 dB and the 2% crossing near −10.01 dB. These ranges only measure sensitivity to missing data. The calculated design reached −12.97 and −12.25 dB, the local pilot −12.72 and −12.12. The plots mark Li as already meeting both targets at its lowest fully observed energy.

```bash
uv run --no-sync python jobs/055_comparisons/recover55.py
```

Add `--replay` to regenerate missing local supplements. The [audit](../../results/dec55/transfer/audit.json) bounds both Li crossings by assigning every missing frame combined error between 0 and 2. The strict array check still requires all original files. Use the normal merge below if the full download becomes available.

## Running the array

From the laptop checkout root, with the previous Job 054 checkout already on the cluster, copy only this job.

```bash
rsync -av --exclude '__pycache__/' jobs/055_comparisons/ at5424@login.cx3.hpc.ic.ac.uk:/rds/general/user/at5424/home/odma-ura/jobs/055_comparisons/
```

From the HPC checkout root, using the same locked environment as 054, run

```bash
module load miniforge/3
bash jobs/055_comparisons/curves.sh plan
bash jobs/055_comparisons/curves.sh smoke
bash jobs/055_comparisons/curves.sh submit
```

Only `submit` calls PBS. One uncapped array of 314 single-core tasks computes 7,200 new decisions. Each task requests 4 GB and 45 minutes. The rough compute estimate is 24 core-hours. A dependent check re-scores the full reports and verifies the grid. Logs stay under `results/dec55/cluster/logs`. Keep the sources unchanged until retrieval. A repeat skips verified tasks.

After completion, from the laptop checkout root run

```bash
mkdir -p results/dec55/cluster
rsync -av --exclude 'logs/' at5424@login.cx3.hpc.ic.ac.uk:/rds/general/user/at5424/home/odma-ura/results/dec55/cluster/ results/dec55/cluster/
bash jobs/055_comparisons/curves.sh merge
```

The final merge runs locally. It joins the array with 1,980 verified decisions from 051, 054 and the local paper checks, plus the 42 local tasks for light traffic and unit gain. Use `curves.sh local` to regenerate the latter and `curves.sh audit` to recheck the laptop inputs. The cluster needs none of those earlier results.

## Reading the plots

- `page7.png` shows the two load curves. Published points appear only at the original target.
- `transfer10.png` and `transfer2.png` show required energy across antennas, frame length and payload. The corresponding `penalty` plots subtract the lowest bracketed threshold in each setting.
- `single.png`, `scalar.png` and `energy.png` show the scalar thresholds and selected error curves. `unit.png` separates pilot discovery from the common shortlist limit.
- `failures.png` shows the best sampled error, first-pass success and Li's pilot, shortlist and final pair counts. Inspect `nodes.csv` for false returns, empty outputs, zero starts and frames losing at least half their reports.
- `thresholds.csv` records last crossings and brackets. `paired.csv` gives the comparison arm's dB minus the reference's dB. Both resample whole frames 500 times. An interval is shown only if every draw brackets the target.

A missing crossing gets a status, never a fabricated dB. A high-energy failure after an earlier pass is marked as a reversal. Read the penalty plots alongside absolute energy and failures, since a method that frequently misses the target could otherwise appear competitive on its surviving cases.
