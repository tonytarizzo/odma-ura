# 055 · Reconstructing recent ODMA receivers

[Transfer study and PBS commands](transfer.md) · [Supervisor briefing](../../output/pdf/odma-polar-supervisor-update.pdf)

The results below are local reconstructions. Page 5 checks them against the papers and page 7 compares Li at 16 and eight antennas. Job 055 extends these tests while keeping the 052 and 054 references frozen.

## Findings · 20 December 2026

[Local curves](../../results/dec55/comparison.png) · [Re-scored decisions](../../results/dec55/verified.txt) · [Reproduce](#reproduce)

Transmit $E_b/N_0$ in dB for 10% mean combined error. Lower is better. The paired differences below refer only to the stated implementations.

| Channel and load | Frames per point | Local comparison | Ours | Difference and paired frame interval |
|---|---:|---:|---:|---:|
| 16 antennas, K100 | 18 | Li −7.46 | 054 −9.26 | 1.80 [1.70, 1.90] |
| 8 antennas, K100 | 16 | Li transfer −3.35 | 054 −5.65 | 2.30 [2.09, 2.48] |
| One Rayleigh antenna, K300 | 24 | Yan adaptation 10.00 | 054 single 9.46 | 0.54 [0.38, 0.74] |

**Li fidelity.** On 18 separate confirmation frames per point, the selected CRC-list implementation gave 17.80%, 1.89% and 0.17% at −8, −6 and −4 dB. The digitized [published curve](https://arxiv.org/pdf/2608.28085#page=12) gives about 21.36%, 1.97% and 0.25%. The native configuration is close enough to give context, with an unresolved low-energy discrepancy. The three 50-antenna frames at −8.1 dB had zero errors. They cannot establish the paper's 0.1% target. No claim of beating the authors' implementation.

**What costs energy?** On the initial 18 frames at −8 dB, 99.61 of 100 pilots were identified on average. Only 88.61 correct pairs survived the ten-pattern shortlist. Of those, 87.11 reached the final mask. Accepting every hard decision gave 57.73% combined error, validating only hard decisions gave 28.83%, and selecting from the CRC list gave 18.13%. On six of these frames a fixed-mask soft receiver gave 32.0%, supplying the masks of detected pilots gave 27.3%, and supplying both masks and exact channels gave 7.0%. These last two are oracle diagnostics, measured with validated hard decisions.

**Eight-antenna transfer.** Undamped matrix AMP occasionally diverged on a few installations. Use the normalized trace of the Jacobian times the identity and a fixed step of 0.7 for both AMP updates. At −5.6 dB the selected Li transfer gave 40.50% and 054 gave 9.44%. The smaller checks at 50 devices (six frames, −5.9 dB) gave 30.0% and 10.70%. At 200 devices (four frames, −5.3 dB) the 200-use pilot identified only 32.25 users on average. Allocating 400 pilot uses within 3,200 raised this to 199, but only 83.75 true pairs survived shortlisting. This is a failure of that transfer. It is too small and too far from Li's design loads to estimate a high-load dB advantage.

**Yan fidelity.** The published 10% **miss** point is approximately 9.6 dB. Our adaptation reaches 9.95 dB for misses alone and our own receiver reaches 9.44 dB on the same 24 draws. At 9.6 dB the raw adaptation missed 10.85% with 6.09% false among returns. Requiring valid parity yielded 10.93% and 0.05%, respectively. The 10% combined crossing moves from 12.32 to 10.00 dB on that change alone. The difference from the published point is comparable with our measured advantage. The authors' false fraction cannot be inferred from the published curve.

**Unit-gain diagnostic.** On six paired frames at each of 2.8, 3.0 and 3.4 dB, the known-gain transfer never found a verified first packet. The blind 052 control gave 16.12%, 1.28% and 1.00% combined error. At 3 dB the isolated GF(64) decoder recovered 1,799 of 1,800 payloads. With all masks and signs revealed, the parallel detector still recovered zero payloads at the tenth iteration, with oscillations at earlier iterations. A different interference update is needed before this can serve as a GMAC benchmark.

## What is comparable?

| Study | Physical inputs | Information available to the receiver | Scoring |
|---|---|---|---|
| [Li et al., Figs. 5–6](https://arxiv.org/pdf/2608.28085#page=12) | 100 bits, 3,200 complex uses, 16 independent Rayleigh antennas, 100 devices | Known noise, estimated count and channels, 200 paid pilot uses | Miss + false |
| Li transfer | Same, eight antennas | Same. Use a damped AMP update for finite-array stability | Miss + false |
| [Yan et al., Table I and Fig. 6](https://doi.org/10.1109/TWC.2026.3722625) | 100 bits at 300 devices, 30,000 complex uses, one Rayleigh antenna | Known count and noise, estimated channel, no pilots | Published miss only, local lists also re-scored for false returns |
| Yan transfer | Same payload and load, 30,000 **real** uses, unit gain | Known count, noise and gain | Separate diagnostic |
| Our receivers | Match each row above, including all quiet sites in the duration | Neither load nor noise supplied. Known gain only for the real channel | Same full-word scoring on each paired panel |

The same frame index determines all 100 source bits, complex gains and standard normal draws on both sides. No rejection of collisions or weak gains. Public installations vary by seed. Within a frame, the same draws are used across energies. The transmit budget is mean packet energy divided by 100 and by complex noise power, with variance half that power on each real coordinate. There is no per-frame renormalization. Pilot and data symbols both cost energy. Each comparison permits the receiver to use its own physical signaling and its published side information.

Score complete 100-bit messages by membership. In each frame, divide misses by sent count and false reports by returned count (zero for an empty list), then average. The sum can reach 200%. A shorter list may improve the sum while losing a few correct messages. Linearly interpolate the last 10% crossing. Paired bootstrap intervals describe frame variation only. Grid spacing, unspecified author choices, code construction and calibration remain additional uncertainty.

## Li

[Encoder and decoder](li.py) · [Soft polar list](soft.py) · [Source paper](https://arxiv.org/abs/2608.28085)

* Split 16 pilot, 16 placement and 68 data bits. Normalize each independent complex Gaussian pilot direction to unit length for AMP, then transmit it at energy 200. A placement activates 256 of the 3,000 remaining samples. Interleave by pilot index and use the repository polar information set and CRC16. Use floor/ceiling column degrees because exact regularity is impossible at these dimensions.
* Use 30 MMV-AMP steps, a Bernoulli–Gaussian row denoiser, an initial activity prior estimated from pilot energy, and posterior odds above one. These choices resolve unspecified thresholds without supplying the true count. Repeated pilots are retained in transmission. The decoder can emit at most one message per detected pilot.
* Apply the Eq. 12 linear filter, then keep ten placements. The signed sum in Eqs. 13–14 retained **zero of 300** correct pilot–placement pairs at −8 dB on three frames. Taking absolute real projections before summing retained 261. Retain both in the control. A random BPSK sign has zero mean even on the correct mask.
* Run five parallel updates to rank ten placements, then five soft polar updates to re-rank the best five. Other users contribute their top placement. Cache the same peer messages for alternatives, removing the target's own contribution also on partial overlaps. This approximates rerunning the entire graph under every alternate mask. Use a further five soft passes on the chosen pattern, stopping early if every hard decision validates.
* The control uses the last approximation in Eq. 20 and the printed factor two in Eq. 27. The selected interpretation marginalizes **one common sign per symbol across all antennas** in the complex likelihood of Eq. 19. With residuals $z_m$, gains $h_m$ and complex variances $V_m$, set $d=\sum_m\Re(h_m^*z_m)/V_m$. The on/off evidence is $\log\cosh(2d)-\sum_m|h_m|^2/V_m$ and the sign LLR is $4d$. Tests enumerate the two likelihoods directly.
* SO-SCL64 uses the survivor and discarded-subtree masses. Its soft output matches the Job 042 reference. Keep every hard decision, valid hard decisions alone, and the first CRC-valid path in the final list as three separate outputs. The last policy was selected during reconstruction. The paper does not specify all these choices. Compare it on separate frame seeds before interpreting the difference.

## Yan

[Receiver](yan.py) · [Code construction](gf64.py) · [Check updates](gf64.cpp)

* At 300 devices use 13 placement bits, three independent scrambling bits and 84 data bits. Encode 14 GF(64) symbols into 42 using a (2,3)-regular graph with a systematic generator and independent nonzero edge labels. Map to 252 BPSK signs. The paper does not supply a parity matrix, numerical degree thresholds or outer iteration budget. The local graph is one instantiation.
* The Appendix B argument of the hyperbolic tangent agrees with Eq. 24. Reversing a scrambling sign reverses both the signed projection and the multiplier outside the tangent. Consequently **all eight channel estimates tie in the first pass** under the unbiased sign prior, even after six recursive steps. A magnitude-squared term printed after Eq. 27 would break this identity and disagrees with Eq. 24.
* The Algorithm 1 control uses the two branches of Eq. 16, degree thresholds at 3, 12 and 25 robust standard deviations above the median, one retained BP round per pass, the first tied index for a new user, both phase orientations initially and up to 12 passes. A second user on the same mask gets the next tied index. It recovered no complete messages on the six 9.6 dB frames. This diagnoses an unresolved initialization and feedback choice. It does not establish how the authors resolve ties.
* In the working **adaptation**, keep every tied polarity and both channel orientations through ten BP rounds. Prefer a syndrome-valid result, then the largest sum of absolute bit means. Use a 3.5-deviation entry threshold, refit the accepted gains jointly, then reconsider placements on the residual, including occupied ones. Stop at no further parity-valid decisions, known count or 12 passes. This spends additional decoding work and changes the feedback and collision handling. The verified list keeps valid messages only. The raw list also admits the last round's unresolved decisions up to the known count.
* For the real unit-gain transfer remove phase search and use real Gaussian sign evidence. Equal gains eliminate natural strong users that can start cancellation. The [oracle checks](oracle.py) separate isolated code performance from the iterative multiuser problem. No oracle result enters a comparison curve.

## Bounds check

[Andreev et al.](https://arxiv.org/pdf/2303.15395#page=5) and [Gao et al.](https://arxiv.org/pdf/2302.02048#page=2) give sufficient-energy calculations. At eight antennas and 300 users, numerical estimates were −2.44 dB for Gaussian projection, −2.79 dB for a local spherical extension, and −3.15 dB for the spherical Gao calculation. The measured 054 crossing was −4.84 dB. The theoretical model fixes list length and gives count and noise to the receiver. Five percent misses implies approximately ten percent combined error there. The empirical model allows variable length and unequal powers. Restricted optimization and Monte Carlo evaluation add uncertainty. A measurement below a sufficient energy does not refute the bound. [Local numerical checks](../../results/dec54_fading/projection/reproduce.txt) · [Gao settings](../../results/dec54_fading/gao/reproduce.txt) · [Parked ideas](../../docs/TODO.md#later)

## Reproduce

Run from the repository root. These are local panels, with zero-based, half-open frame ranges. The C++ kernels build in temporary directories. Set BLAS to one thread for the original local configuration. Results are cached under `results/dec55` by panel, receiver source digest, seed and energy. Keep the 054 and 051 source files and installations fixed for a paired comparison. `bench.run(frame, method="li")` and `bench.run(frame, method="yan")` return the selected counts and diagnostic metadata. The measurement script retains the alternative outputs from the same call.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
study=jobs/055_comparisons
uv run python "$study/test_compare.py"
uv run python "$study/bench.py" li16 0 18
uv run python "$study/bench.py" li16 30 48 --db -8 -6 -4
uv run python "$study/bench.py" li16 0 3 --control --db -8 -4
uv run python "$study/bench.py" li8 0 16
uv run python "$study/bench.py" li8low 0 6 --db -5.9 -4 -2
uv run python "$study/bench.py" li8high 0 4
uv run python "$study/bench.py" li8long 0 4 --db -5.3 0
uv run python "$study/bench.py" li50 0 3
uv run python "$study/bench.py" yan 0 6 --control --db 9.6
uv run python "$study/bench.py" yan 0 24
uv run python "$study/bench.py" real 0 6
uv run python "$study/oracle.py" real
uv run python "$study/oracle.py" li
uv run python "$study/readout.py"
uv run python "$study/plot.py"
```

The final two commands require the original local comparison files. The [paired reader](readout.py) checks regenerated full messages and archive identities. For the real control use 051 `shelf.diverse.blind` rows at seeds 5150001, 5150003, …, 5150011. For eight antennas use 054 `anchor/final` rows. For 16 antennas use 054 `sixteen/final` with frame and bank starting at 6001001 and 6003001. For one Rayleigh antenna use `bench54.stage("fine")[3]["rule"]` via `service54.run` with no array review, starting at 6011001 and 6013001. [Local figure](../../results/dec55/comparison.png)
