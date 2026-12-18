# How much should the pilot cost?

For the matched [published receiver](paper.py) see the [transition study](transition.md). This note concerns the earlier 30,000-use diagnostic.

Use the [pilot control](pilot.py) with **15% of packet energy and three soft updates** for a practical comparison with pilot-free reception. A stronger pilot improves discovery and channel estimates but takes energy from the payload. The updates reuse the data in the same frame. Neither approach is a replication of the [published curves or supplied MATLAB](literature.md).

## Receiver

All 30,000 complex uses are charged. Data occupy 256 positions among 24,976, followed by 4,000 sampled Fourier rows and 1,024 quiet positions. A 15-bit prefix selects both the positions and the Fourier column. Its energy is $f$, spread uniformly over the pilot. Each BPSK chip carries $(1-f)/256$. The total is exactly one per packet. At $f=0.15$, the data lose 0.71 dB and the largest chip has energy 0.0033203. The receiver records the quiet variance and energy estimate of the load. Neither determines output length.

1. Correlate the residual pilot with every unit-norm column using an FFT. Write $c$ for one correlation vector and $v_p,v_d$ for the residual mean squared magnitudes in pilot and data. Keep up to 512 peaks with $\|c\|^2/v_p$ above the $1-96/32768$ quantile of a unit-scale Gamma with shape $M$. This is a screening heuristic with estimated scale and residual interference.
2. Start from $g=(1-Mv_p/\|c\|^2)c/\sqrt f$. Set $a=\sqrt{(1-f)/256}$ and let $y_j$ be the antenna vector after undoing the public quarter-turn. Under independent equiprobable signs, Gaussian interference and a unit Gaussian channel prior, three expectation-maximization steps refine this estimate before the polar list. Use

$$
s_j=\tanh(2a\operatorname{Re}(g^Hy_j)/v_d),\qquad
g\leftarrow\frac{\sqrt f\,c/v_p+a\sum_j s_j y_j/v_d}{1+f/v_p+(1-f)/v_d}.
$$

A public sign cancels from $s_j y_j$. Apply it explicitly to the final LLR $4a\operatorname{Re}(g^Hy_j)/v_d$. These estimates reuse the target chip. They are approximate inputs for decoding. The pilot-only control skips the three updates.

3. Use the same one-list CRC16 rule as the pilot-free receiver. Fit all accepted channels jointly on pilots **and** data, cancel, rescreen and stop at no additions, 320 outputs or 12 passes. For columns $p,q$ the pilot Gram entry is the FFT of the row weights $f/4000$ at $(q-p)\bmod 32768$. This avoids building a dense bank. The extra cost of the hybrid is three passes over the shortlisted chips, with no extra polar search per challenge.

## Development

Eight matched Rayleigh frames per point, seeds 5404010–17, unrotated data, list 32, log evidence threshold 58. These are point comparisons. At 250 users and the four $(M,\mathrm{dB})$ pairs below, the mean missed fraction for pilot-only reception was 9.675%, 6.425%, 5.925%, 5.938% and 6.338% at pilot fractions 8%, 12%, 15%, 20% and 24%. **One missed packet in 8,000 separates the two best settings.** Keep 15% fixed in the next comparison.

| Users | Antennas | dB | Missed with pilot estimate | With soft updates | With supplied gains |
|---:|---:|---:|---:|---:|---:|
| 250 | 1 | 13 | 4.80% | 4.55% | 5.05% |
| 250 | 2 | 5 | 4.80% | 4.35% | 4.55% |
| 250 | 4 | 0 | 4.25% | 3.00% | 2.80% |
| 250 | 8 | −5 | 9.85% | 5.45% | 3.90% |
| 300 | 1 | 10 | 10.875% | 10.375% | 10.542% |

Across these 40 frames, the three columns at 15% returned 0, 2 and 2 false copies. The last column supplies the sum of true gains on each challenged occupied prefix for data demodulation. It leaves discovery and fitted cancellation rules unchanged. This diagnostic can change later shortlists and has no upper-bound interpretation.

Why avoid a very weak pilot? In an isolated Rayleigh test with known $N_0$, $\|c\|^2/N_0$ has law $\Gamma(M,1)$ under silence and $(1+f/N_0)\Gamma(M,1)$ under activity. At the cutoff above and $M=8$ at −5 dB, reducing $f$ from 15% to 8% raises the single-test miss probability from 1.50% to 14.34%. With full pilot-only cancellation, measured misses rose from 9.85% to 21.45%. The one-test calculation excludes interference, repeated searches and decoding.

## Independent check

On 16 fresh frames per point, keep $K=250$, $f=0.15$, CRC16 and list 32. Use public quarter-turns and signs throughout. Both pilot receivers now use the stricter $86\log 2+\log(12q/0.01)$ evidence threshold with $q$ the number of challenged masks before the output cap in that round. Compare **within** this table. The earlier pilot split was chosen on other frames with a different acceptance rule.

| Antennas, dB | Pilot only, miss | With updates, miss | Reduction, points [paired 95%] | Mean / p95 s before → after |
|---|---:|---:|---:|---:|
| 1, 13 | 6.025% | 5.825% | 0.20 [−0.33, 0.68] | 0.94 / 1.31 → 0.93 / 1.32 |
| 2, 5 | 6.60% | 5.60% | 1.00 [0.68, 1.33] | 0.87 / 1.06 → 0.88 / 1.09 |
| 4, 0 | 6.55% | **4.30%** | 2.25 [1.85, 2.63] | 0.88 / 1.13 → 0.84 / 1.13 |
| 8, −5 | 17.00% | **7.925%** | 9.08 [7.98, 10.20] | 0.96 / 1.21 → 0.87 / 1.09 |

Neither arm returned false copies or missed half of any frame. At eight antennas the mean number of polar calls fell from 805 to 645. Improving the channel estimates recovered 363 more reports but still left 317 missing. The comparison at one antenna is inconclusive. The operating points also change with antenna count, so these differences alone cannot isolate diversity. Times include the common bank setup for each arm, with the order alternated by seed. Paired percentile intervals resample 16 whole frames 10,000 times with NumPy seed 5404046. Rows share seeds.

## Reproduce

After building the list kernel as in [054](README.md), run from the repository root. The numerical check compares FFT synthesis, unit packet energy and the gain fit with explicit complex least squares including a repeated prefix.

```bash
PYTHONPATH=jobs/054_fading uv run python - <<'PY'
from collections import Counter
import pilot

pilot.check()
for seed in range(5404030,5404046):
    bank = pilot.geometry(seed, spread="rotate")
    for m, db in [(1,13),(2,5),(4,0),(8,-5)]:
        frame, labels, h, v = pilot.transmit(bank,seed,250,db,m)
        for hybrid in [seed%2,1-seed%2]:
            out, meta = pilot.run(frame, width=32, margin=None, hybrid=bool(hybrid))
            print(seed,m,hybrid,(Counter(labels)-out).total(),(out-Counter(labels)).total(),meta["calls"])
PY
```

For development use seeds 5404010–5404017, `spread="plain"`, `margin=58.` and the fractions and operating points above. For the gain diagnostic pass `oracle=pilot.oracle_csi(labels,h)` with `hybrid=False`. [Raw local results](../../results/dec54_fading/pilot/)
