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

## Local results

[Light traffic](../../results/dec55/local/574c435127b501152d3d1a1024e3a9137ef2274507a10e0091eb73f317ab75a8/light.png) · [Unit gains](../../results/dec55/local/574c435127b501152d3d1a1024e3a9137ef2274507a10e0091eb73f317ab75a8/unit.png)

Required transmit energy in dB, 12 paired frames per point. At 10 devices the Li 10% crossing spans a wide −7 to −5 dB bracket. The small differences between our receiver and the local pilot remain unresolved.

| Active | Combined target | Local Özates | Local Li | Ours |
|---:|---:|---:|---:|---:|
| 10 | 10% | −6.16 | −5.21 | −6.10 |
| 10 | 2% | −3.75 | −3.47 | −3.70 |
| 50 | 10% | −5.45 | −4.33 | −5.59 |
| 50 | 2% | −4.03 | −2.36 | −4.08 |

At 3 dB on six real unit-gain frames per load the Li adaptation identified all ten pilots at K10 and retained all ten correct pairs. It selected and decoded one correctly per frame on average. At K100 and K300 pilot detection found no true pilots. Even perfect discovery would leave only 10 and 10.7 messages eligible on average. At K300 the paired GMAC receiver had 1.28% combined error. This is a channel transfer diagnostic, outside Li's original setting.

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
