# How much can one frame say about the count?

**The original 30,000-use design reserved 1,024 quiet uses.** See the [subsequent end-to-end reservation study](transition.md#measuring-noise-versus-reserving-space). They consume 3.41% of the 30,000 uses and no energy. A receiver using every use for data can estimate both quantities under Rayleigh fading, but its count error grew sharply when only phase was random. These tests isolate the opening measurements. They do not measure recovery or the effect of denser overlap on the remaining 28,976 sites.

## What limits the energy meter?

Write $r_j=\|Y_{j,:}\|^2/M$ for the average power across $M$ receive antennas at site $j$, with complex noise power $\nu=N_0$. Use the last $q$ sites to measure $\hat\nu$ by averaging $r_j$. The raw load estimate is $T=\sum_{j=1}^d r_j-d\hat\nu$ with $d=30000-q$. The relative standard deviation of $\hat\nu$ is exactly $1/\sqrt{Mq}$ for independent complex Gaussian noise.

Take independent uniform reports with waveform $x$, mean energy one, $e_2=\mathbb E\|x\|^4$ and $A=\mathrm{tr}[(\mathbb E xx^*)^2]$. Let the channels be independent circular draws across users and antennas with unit mean power and $\beta=\mathbb E|h|^4$. Then

$$
\mathbb E T=K,\qquad
\mathrm{Var}(T)=K(e_2-1)+
\frac{(\beta-1)K e_2+K(K-1)A+2K\nu+(d+d^2/q)\nu^2}{M}.
$$

Condition on the transmitted words. Each branch contributes gain-power variance $(\beta-1)\sum_i\|x_i\|^4$, overlap variance $\sum_{i\ne j}|x_i^*x_j|^2$ and Gaussian terms $2\nu\sum_i\|x_i\|^2+d\nu^2$. Independent quiet noise adds $d^2\nu^2/q$. The conditional mean $\sum_i\|x_i\|^2$ fluctuates across frames and is shared across antennas. Averaging gives the formula, including prefix collisions and repeated reports.

* With equal powers Rayleigh fading has $\beta=2$. The meter has standard deviation at least $\sqrt{K/M}$ even with negligible noise. Random unit phase has $\beta=1$ and removes this term. Under the four-level table, $e_2=1.10431$ leaves standard deviation at least 5.11 at $K=250$ even for arbitrarily many antennas. This limit concerns this unweighted energy estimate.
* A positive real gain violates circularity. The mean becomes $K+K(K-1)|\mathbb E h|^2\|\mathbb E x\|^2$ because of the fixed chip. On the equal-power quiet bank below with $K=250$ and unit gains, the additive term is 1.092 for plain masks and 0.00785 with public random signs. Compute $\mathbb E x$ by averaging just the first chip of each mask in its assigned position. The other signs average to zero.

### Two different ambiguities

1. **Total energy alone.** Even for orthogonal equal-energy waveforms without noise, $MT$ has unit-scale Gamma law with shape $KM$ under Rayleigh fading. For equal prior odds on 250 vs 251 users the optimal test compares $MT$ with $[\Gamma(251M)/\Gamma(250M)]^{1/M}$. Its error is 48.74%, 48.22%, 47.48% and 46.44% for $M=1,2,4,8$. Using the samples themselves can do better.
2. **Exact duplicates.** Suppose a known word is sent once or twice through independent Rayleigh channels with equal prior odds. Even with all other contributions and noise removed, the observation only gives the channel sum. Its squared norm has Gamma shape $M$ with scale one or two. Equating densities gives threshold $2M\log 2$ and error $[Q(M,2M\log 2)+P(M,M\log 2)]/2$, with upper and lower regularized gamma functions $Q,P$. The same antenna counts give 37.50%, 31.96%, 24.93% and 16.68%. This full-observation ambiguity concerns identical reports. Shared prefixes with different payloads have distinct waveforms. For independent uniform 100-bit reports the probability of any exact duplicate through 320 users is at most $\binom{320}{2}2^{-100}$.

## Can the receiver dispense with quiet sites?

On the full $n=30000$ sites with equal energies and $L=256$ chips, let $c_j$ be the fraction of masks containing $j$. For iid Rayleigh fading the number $b_j$ of transmissions there is binomial $(K,c_j)$ and $M r_j/(\nu+b_j/L)$ has unit-scale Gamma law of shape $M$ conditional on $b_j$. The polar signs need no independence assumption for this marginal. Sites share channel vectors, so multiplying the marginal densities gives only a composite likelihood.

**An exact moment identity.** Distinct CRC-polar generator columns make different chip signs orthogonal under the uniform suffix, including the constant sign. Thus $A=\sum_j(c_j/L)^2$. Write $\bar r$ for the sample mean and $t=1/(Mn+1)$. Then

$$
n^2\mathbb E\left[\frac{\overline{r^2}}{1+1/M}-\frac{\bar r^2}{1+1/(Mn)}\right]
=K[n/L-nA-nt(1-A)]+K^2(nA-1)(1-t).
$$

The first term inside the brackets averages $(\nu+b_j/L)^2$ in expectation. For the second, use the data-only variance of $n\bar r$ from the energy calculation above. Both the noise and signal-noise terms cancel. The right side increases for this bank, so population moments identify $K$ and then $\nu$. Inverting a noisy realization need not be unbiased or even physical. At 250 users, one antenna and 14 dB it gave a negative noise estimate on 38 of 128 frames. The [check](moments.py) enumerates a small example with unequal site coverage and dependent signs.

**A one-dimensional fit.** Approximate the occupancy by Poisson with mean $\lambda=KL/n$. Fit the Gamma mixture on 256 logarithmic power bins under $\nu=\bar r-\lambda/L>0$, using bounded scalar optimization. This retains the low-power peak from empty sites and avoids the negative-variance problem. It approximates the occupancy law and neglects inter-site dependence. When power is constant and only phase is random the assumed Gamma mixture fails.

## Paired measurements

Each cell gives mean absolute raw count error and mean absolute relative noise error. All 128 frames per row are retained. The final row deliberately applies Rayleigh estimators to unit-modulus random phases.

| K, antennas, dB | Moment inversion | Mixture fit | 1,024 quiet |
|---|---:|---:|---:|
| 250, 1, 14 | 33.39 / 175.30% | 15.94 / 11.85% | 14.85 / 2.76% |
| 250, 2, 7 | 23.24 / 23.84% | 13.95 / 7.20% | 10.11 / 1.85% |
| 250, 4, 2 | 16.25 / 5.73% | 12.75 / 3.56% | 7.13 / 1.34% |
| 250, 8, −3 | 10.55 / 1.29% | 10.53 / 1.25% | 7.25 / 0.89% |
| 250, 1, 3 | 34.17 / 15.16% | 28.23 / 10.58% | 15.37 / 2.76% |
| 250, 2, 3 | 23.56 / 9.94% | 19.16 / 6.67% | 10.38 / 1.85% |
| 250, 4, 3 | 16.02 / 6.99% | 11.82 / 3.70% | 6.98 / 1.34% |
| 250, 8, 3 | 9.37 / 3.67% | 6.92 / 1.88% | 4.84 / 0.89% |
| 300, 1, 10 | 35.59 / 81.55% | 19.27 / 16.39% | 14.63 / 2.76% |
| 320, 4, 3 | 15.70 / 6.53% | 12.07 / 3.94% | 7.33 / 1.34% |
| 0, 1, 3 | 0.92 / 0.78% | 0.32 / 0.56% | 3.95 / 2.76% |
| 250, 1, 3, phase | 122.77 / 81.59% | 114.24 / 75.92% | 4.18 / 2.76% |

At 300 users and 10 dB the quiet sites reduced absolute count error by 4.64 [3.74, 5.59] and absolute relative noise error by 13.63 percentage points [11.71, 15.72] against the mixture. In silence the mixture did better. A count estimate alone should never force a nonempty output.

Run `uv run python jobs/054_fading/moments.py --summary` for the table and paired percentile 95% intervals from 10,000 frame resamples. Omit the flag for [per-frame CSV](../../results/dec54_fading/moments/confirmation.csv). Both plain, equal-power banks use seed 5419700, hence different masks over different numbers of sites. Within each row the messages, channel and noise draws match. The same 128 seeds 5419701–5419828 recur across rows. These draws were separate from initial estimator development and test a single fixed installation per waveform.
