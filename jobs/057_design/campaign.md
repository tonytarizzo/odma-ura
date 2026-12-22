# 057 · Finite-pass design and receiver comparison

[Job grid](grid57.py) · [Calculator](finite57.py) · [Ablations](receiver57.py) · [GMAC](gmac57.py) · [Readback](report57.py) · [Earlier local studies](README.md#results)

**[Verified results and follow-up checks](findings.md).** The 765-task run is complete. The instructions below reproduce the original campaign.

## Run on PBS

Use the checkout that ran 056. From the **local repository root**, copy the new experiment and the updated scalar reference. No results or calibration files need uploading.

```bash
rsync -avR --exclude '__pycache__/' jobs/052_blind_noise/groups.py jobs/057_design/ \
  at5424@login.cx3.hpc.ic.ac.uk:/rds/general/user/at5424/home/odma-ura/
```

From the **cluster repository root** run the wrapper once. Check the release printed by `plan` matches the laptop. Leave the sources unchanged until retrieval.

```bash
bash jobs/057_design/curves.sh plan
bash jobs/057_design/curves.sh submit
```

One uncapped array of 765 tasks, then one dependent check. Each task requests one core, 8 GB and two hours. The planning estimate is 116 CPU hours in total. Li's pilot count is particularly variable at 50 antennas. Verified frame files are reusable within a release. Logs go under `results/dec57_design/cluster/logs`.

Back on the **laptop**, the 054–056 archives supply 9,564 earlier decisions. `audit` checks these independently. After the array finishes, retrieve and merge the release.

```bash
bash jobs/057_design/curves.sh audit
rsync -avP --exclude logs/ at5424@login.cx3.hpc.ic.ac.uk:/rds/general/user/at5424/home/odma-ura/results/dec57_design/cluster/ results/dec57_design/cluster/
bash jobs/057_design/curves.sh merge
```

`merge` requires every scheduled result. It checks frame identity, output lists, scores, timing and paired grids. It writes `nodes.csv`, `thresholds.csv`, `paired.csv` and figures in PNG and PDF under the release's `analysis/`. Numerical savings are control minus candidate. Empty endpoints are open. Zero-load frames have a nonempty-list rate and no required energy.

## What a design calculation can answer

Fix bits, uses, independent Rayleigh antennas, service capacity and error target before deployment. Reuse [054's geometry selection](../054_fading/design.md). Compare the installed allocation, four-level spreads, equal-share two-level splits and the eight-antenna linear program where applicable. All use unit mean packet energy. The earlier [moment model](README.md#what-sets-the-power-spread) adds a normal-tail penalty partway through cancellation. The new calculation simulates the interference left by a finite population throughout all passes.

For packet $i$ draw mean channel power $G_i$ across $M$ antennas from a Gamma law of shape $M$ and mean one. Put $w_i=P_iG_i$, where $P_i$ follows the public energy table. Sample $Q_i$ from 128 calibrated quantiles of the isolated receiver including its detection gate. For $L$ polar signs, $D$ active complex uses and residual set $R$, the threshold model accepts $i$ on this pass when

$$
 N_0+\sum_{h\in R\setminus\{i\}} c_h \le s_i,\qquad
 s_i=\frac{2Mw_i}{LQ_i},\qquad c_i=\frac{\eta w_i}{D}.
$$

**Relationship 1. How many passes suffice?** Sort $t_i=s_i+c_i$ from weakest to strongest. A pass with $l$ packets remaining removes every $j$ with $N_0\le t_j-C_l$, where $C_l$ sums the first $l$ charges. Every residual is a prefix. Let $A_p(j)$ be the largest noise leaving fewer than $j$ unresolved packets after $p$ parallel passes. Then

$$
 A_1(j)=t_j-C_K,\qquad
 A_p(j)=\max_{j\le l\le K}\min\{A_{p-1}(l+1),t_j-C_l\},\qquad A_p(K+1)=+\infty.
$$

The two conditions say the previous passes leave at most $l$ packets and one further pass removes rank $j$ if still present. Conversely, choose the actual residual length, or $j$ if that packet has already left. As $l$ increases the first limit increases and the second decreases. Their crossing moves only forward with $j$. [One scan](ranks.cpp) per pass gives all thresholds in $O(K\log K+pK)$ time, including sorting. A threshold equal to the applied noise passes.

**Relationship 2. Which load sets the requirement?** Couple two systems by adding one transmitter. Every original packet that survived a pass in the smaller system also survives in the larger one. This holds inductively because charges are nonnegative. Exchangeability then makes the expected missed fraction nondecreasing with load. For a fixed table, controlling mean misses at the specified capacity controls all lighter loads **in this model**. A different table can still save substantial energy at lighter loads. The argument excludes changes in real detection, verification and cancellation errors.

**Decision.** Reserve 0.02 for false returns at the 10% and 5% targets, or 0.005 with the 19-bit policy at 2%. Check the [056 ensemble account](../056_feedback/reliability.py) and subtract the one-answer-per-placement loss as a conservative design allowance. At remaining miss budget $a$, use order statistic $1+\lfloor aS\rfloor$ among $S$ packet thresholds and convert positive noise to $-10\log_{10}(B N_0)$ dB. Minimize the largest excess over the best table on each of two 1,024-frame populations at $\eta=0.90,0.94,0.97$. Retain the incumbent within 0.03 dB. The menu, tie margin and interference range are design choices. Only the pass recursion is exact for each realization. No guarantee for the actual receiver or global optimum follows.

| Installed service | Calculator | Independent comparison |
|---|---|---|
| 4 antennas, 100 bits, 3,200 uses | 0.425 / 1.575 | Previous 0.45 / 1.55 and original powers |
| Same with capacity 200 | 0.85 / 1.15 | Previous restricted allocation |
| 8 antennas, 100 bits, 3,200 uses | 0.75 / 1.25 at 10%, narrow 19-bit at 2% | 056 wide and narrow, three-level replay |
| 8 antennas, 128 bits, 3,200 uses | 0.60 / 1.40, equal at capacity 200 | Original and 0.65 / 1.35 at 320 |
| 12, 16, 50 antennas, 64 bits or extended frames | Keep original equal powers | Pilot and Li transfers |

The 50-antenna design target is 5%. Other rows default to 10% and capacity 320. Each split assigns half the placement labels to each energy. All rows are evaluated at both 10% and 2%. No encoder observes actual activity. The one-antenna cases use separate fixed designs.

### Development checks

Combined error on matched **development frames** at 320 users. The 128-bit change helped around the start of cancellation and lost at higher energy. The four-antenna incumbent also beat a wider 0.40 / 1.60 split on both checks.

| Antennas / bits | Frames | Energy, dB | Reference | Finite-pass choice |
|---|---:|---|---|---|
| 4 / 100 | 8 | 2.00 / 3.50 | 0.45 split · 6.42 / 2.31% | 7.08 / 2.62% |
| 8 / 100 | 12 | −4.75 / −4.60 | 056 wide · 13.46 / 7.08% | 11.31 / 7.91% |
| 8 / 128 | 8 | −3.55 / −3.25 / −2.70 | 056 original · 38.82 / 35.58 / 1.80% | 8.13 / 4.85 / 2.70% |

```bash
d=jobs/057_design
uv run --no-sync python "$d/finite57.py" 100 3200 8 --capacity 320 --target .10
uv run --no-sync python "$d/finite57.py" --verify
uv run --no-sync python "$d/probe57.py" four anchor long
uv run --no-sync python "$d/probe57.py" --read
uv run --no-sync python -m unittest discover -s "$d"
bash "$d/curves.sh" smoke
```

## Reading the comparisons

The job schedules 27,808 direct energy evaluations and saves 39,072 output lists including intermediate stages. It varies transmit energy at fixed mean packet energy one via the noise variance. Hold messages, public seed, fading and standard noise common within each panel. Resample installations jointly, keeping repeated frames together. Use the last transition into compliance, linear interpolation and no extrapolation. Reversals, severe frames (at least half missed), bracket frequency and open bootstrap intervals remain visible. Outer slices with eight frames have limited precision. The archived eight-antenna load curve is retrospective. New ablations and the four-antenna and 128-bit peak panels use separate draws.

| Channel | Coverage | Comparison |
|---|---|---|
| Real GMAC, 30,000 uses | 10, 25, 50, 100, 150, 200, 225, 250, 275, 300, 320 | DEC-38 +24, 052, 053. [Özates scalar reconstruction](../052_blind_noise/reference.md) at six Table I loads. Li and Yan real transfers at the eight common loads. |
| One Rayleigh antenna, 30,000 uses | 10, 50, 100, 150, 200, 250, 300, 320 | Original scalar to pair cleanup, parity-checked Yan, pilot and Li transfers. |
| Independent Rayleigh, 3,200 uses | Same eight loads, 4, 8, 12, 16, 50 antennas | Receiver and installed power choices, pilot and Li, plus 5% at 50 antennas. |
| Eight antennas | 100, 200, 320 users | Change one input to 64 or 128 bits, 4,000 or 6,400 uses. |
| Boundary checks | Silence on all three main channels, one user on scalar and eight-antenna Rayleigh | False returns, output length and meter error. |

Use 100 bits unless labelled. GMAC reports 5% membership misses, a joint requirement of 5% missed copies and 2% false fraction, and combined-error targets. The scalar scripts are local translations with Table I prefix lengths, real noise, load-specific powers and shortlist schedules. Score complete messages and retain the first-$K$ sensitivity. Published markers use only matching criteria. DEC-38 knows noise. The Özates receivers and Yan use true load and noise. Li uses noise and estimates activity. All proposed receivers estimate both. Li and Yan adaptations on a new channel are transfer tests. Yan's published misses alone cannot be used as combined error. See [055](../055_comparisons/transfer.md) for the implementation choices.

### What each stage adds

* **GMAC, 250 devices.** List-one polar SC with shortlist interference treated as noise, ordinary list SIC, soft peeling, primary recovery, 052 retry, reopening, sign feedback and full 053 payload feedback. All use the same blind meter and transmitter. The stages after 052 are matched recovery variants.
* **One Rayleigh antenna.** Ordinary list SIC, revisit a claimed placement, check a pair on an unclaimed placement, then allow cleanup.
* **Eight antennas, 320 devices.** SC, list SIC, one tentative fit, three fits, retry, revisit and terminal verification. Also remove fitting, retry, revisit or the last pass individually. Cross wide and narrow powers with the 18- and 19-bit policies. Changing the policy also changes the check budget and ordering. Compare equal power and the new split. Track misses in the same two outer placement groups.
* **50 antennas, 300 devices.** SC, list SIC, direct screening, joint fit, retry, revisit, terminal verification, regularized cancellation and placement sharing. The last step changes the transmitter.

An intermediate list is reused only when the later stage leaves the prefix intact. Timings on derived lists can include later work. Compare direct calls on the same machine. Stage savings depend on order and can interact. An open comparison stays open even if a neighbouring energy looks promising.
