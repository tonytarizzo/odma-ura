# Can the transmitter choose its packet energies analytically?

Use one public table over all loads. The receiver has no access to the operating load or fading draw. A deployment offers 32,768 equiprobable placement labels. The transmitter uses only the label in its message. A distribution means assigning fractions of those labels to different powers and normalizing the mean to one.

## From one packet to a population

Let $p$ be packet energy, $G$ its mean squared gain across $M$ antennas, $L$ the number of signs and $Q$ an independent decoding threshold sampled from the 128 quantiles of the isolated-mask experiment in [054](../054_fading/design.md). Write $G\sim\mathrm{Gamma}(M,\mathrm{rate}=M)$, $X=pG$, $D$ for nonquiet sites, and $\eta$ for a calibration multiplier. The surrogate reads a packet when $2MX/(LQ)$ exceeds noise plus interference. It assumes fixed thresholds across passes.

For a distribution $w$ on powers $p_j$, define the fraction and energy still unresolved at disturbance $z$. If $F_m$ is the unit-rate Gamma CDF and $x_j=zLQ/(2p_j)$ then

$$
 C_w(z)=\sum_jw_j E_Q F_M(x_j),\quad
 U_w(z)=\sum_jw_j p_j E_Q F_{M+1}(x_j).
$$

The second result follows by multiplying the Gamma density by the gain and integrating. Both curves are linear in the placement fractions. For $K$ devices, replace the other packets by their mean interference. Iterate $z\leftarrow N+\beta_K U_w(z)$ from $z=\infty$, with $\beta_K=\eta(K-1)/D$ and $N=N_0$ for unit packet energy. The iteration decreases to its largest fixed point. The large solution matters because cancellation starts with all interferers present.

## When does an extra power level help?

Let $s$ solve $C_w(s)=\epsilon$ for the desired miss rate and put $H(z)=z-\beta_K U_w(z)$. The limiting tolerable noise is $N_*=\min_{z\ge s}H(z)$. If the minimum occurs at $s$, the last weak packets set the energy requirement. An interior minimum is a different failure mode. The receiver cannot get past a larger population of undecoded packets even though the final few would tolerate the noise.

**Transition in load.** The cutoff $s$ is a global minimum exactly when $H(z)\ge H(s)$ for all $z>s$. Rearranging gives

$$
 K\le K_{\rm switch}=1+\frac{D}{\eta}
 \left[\sup_{z>s}\frac{U_w(z)-U_w(s)}{z-s}\right]^{-1}.
$$

This is a design calculation. No terminal needs $K$. At $\eta=0.97$, eight antennas and a 7.5% miss allowance, [sensitivity.py](sensitivity.py) gives switch loads of 287, 305 and 329 for equal, optimized three-level and installed four-level powers. With 1% misses they move to 337, 356 and 380. These are model predictions. In particular the first-pass calibration $\eta=0.876$ shifts the equal-power 7.5% switch to about 317.

**A local result.** Split each power $p$ equally into $p(1-h)$ and $p(1+h)$. Call the multiplier $J$. Mean power is unchanged. This assumes that both children can be installed and that the threshold law stays fixed. Scaling the threshold argument gives

$$
 C_h(z)=E[C_w(z/J)],\qquad H_h(z)=E[J H(z/J)].
$$

At a unique strict interior minimum $z_*$ with positive curvature, the optimized noise therefore changes by

$$
 N_*(h)-N_*(0)=\tfrac12 h^2 z_*^2 H''(z_*)+o(h^2)>0.
$$

Indeed the second derivative of $jH(z/j)$ at $j=1$ is $z^2 H''(z)$. The two linear terms cancel. The shift of the minimizer contributes no second-order term because $H'(z_*)=0$. A small mean-preserving split must help in this case, regardless of the original power table.

At a unique cutoff minimum with $H'(s)>0$, expand $C_h(s_h)=\epsilon$ as well. The coefficient of $h^2$ becomes

$$
 \tfrac12 s^2 H''(s)-H'(s)\left(s+\frac{s^2 C_w''(s)}{2 C_w'(s)}\right).
$$

It is negative in the equal-power eight-antenna examples below the switch. Moving the cutoff can outweigh the easier start. At a tie both constraints matter. These signs apply to small splits in the continuous model. Finite groups, a peak limit, a new threshold law or a finite number of passes can change the design decision.

**Numerical check.** At four, eight, sixteen and fifty antennas, recompute the minimum after a split of $h=0.001$. Across 80 combinations of table, array, miss budget and load, the switch criterion identified the active constraint in every case. The largest relative difference between the analytical coefficient and the finite difference was below $2\times10^{-5}$. This checks the model calculation only.

### Does the switch appear in a complete receiver?

[Controlled split experiment](../../results/dec56_feedback/split.png). Keep the new eight-antenna receiver and 18-bit check, changing only the energies from one to 0.85 and 1.15 in equal shares. Each entry reads equal power → split power. The model iterates to its largest fixed point at the listed noise. Scoring the receiver also charges false reports.

| Devices | dB | Frames | Predicted misses | Measured misses | Combined error | Severe frames |
|---|---:|---:|---:|---:|---:|---:|
| 100 | −5.8 | 24 | 7.72 → 9.56% | 7.00 → 8.96% | 7.09 → 9.05% | 0 → 0 |
| 250 | −5.3 | 24 | 5.20 → 6.91% | 6.97 → 9.00% | 7.16 → 9.11% | 0 → 0 |
| 300 | −4.9 | 64 | 3.22 → 4.40% | 8.44 → 6.52% | 8.63 → 6.68% | 3 → 0 |
| 320 | −4.6 | 32 | 78.34 → 3.03% | 30.22 → 7.29% | 30.61 → 7.46% | 11 → 1 |
| 320 | −4.0 | 32 | 1.00 → 1.41% | 1.70 → 2.35% | 1.82 → 2.49% | 0 → 0 |

At 250 the first pass rose from 42 to 48 reports but the final miss rate worsened. At 320 the same frames favoured opposite choices after only 0.6 dB of extra energy. The model reproduces the reversal but predicts a much sharper transition.

At 300 the direction disagrees. One severe failure in 24 initial frames prompted a further 40 draws. Two more severe failures occurred with equal power, none with the split. On frames without severe failure the mean miss rates were 5.05% and 6.52% respectively. The pooled miss reduction has a paired resampling interval spanning zero. This is the main reason to incorporate the probability of a stall in the design itself.

## Maximizing the worst noise tolerance

Choose a terminal level $s$ with $C_w(s)\le\epsilon$. If $N<\inf_{z\ge s}(z-\beta_K U_w(z))$, cancellation passes below $s$. Conversely any point above the desired cutoff where the update is at least $z$ prevents that descent. This gives a linear program at fixed $s$. Maximize $r$ subject to

$$
 w\ge0,\quad \sum w_j=\sum p_jw_j=1,\quad C_w(s)\le\epsilon,\quad
 r b_K+\beta_K U_w(z)\le z\qquad(z\ge s,\ K\in\mathcal K).
$$

Here $b_K$ is a separate upper estimate of the best noise allowance when optimizing only that load. The objective limits the worst loss in dB across loads. Equality gives a limiting noise threshold. Use a strictly smaller noise for the descent argument.

[allocation.py](allocation.py) scans $s$ on a grid. For the conservative calculation, use the left endpoint for $z$ and the right endpoint for $U$ in each interval, with $U\le1$ beyond the grid. For the optimistic calculation, keep only nodes strictly above the lower endpoint of the interval containing the cutoff. A feasible continuous cutoff must satisfy these relaxed constraints. Solve by adding violated rows until the residual is below $2\times10^{-7}$. The two numerical optima bracket the ratio **for the chosen population model, energy alphabet and common normalizers**, before rounding placement counts. There is no claim of optimality for the physical channel.

At eight antennas, set $\eta=0.97$, $\mathcal K=\{10,100,200,250,300,320\}$ and $p_j=0.60,0.65,\dots,2.00$. From the 10% goal reserve 2% for false returns and a conservative 0.49% for shared placements. With noise grid spacing 0.0001 the ratios were **0.9498 to 0.9529**. The resulting counts were 8,356 at 0.85, 12,097 at 0.90 and 12,315 at 1.20 before the final mean correction. This is the `lp` arm. Changing $\eta$ to 0.876 (first-pass fit to the new receiver) almost removes the spread. For 2% with the 20-bit tag, a 0.0005 grid and $\eta=0.97$, the population calculation prefers equal power. The finite simulations show why that recommendation needs testing.

## A finite-load check without assuming independent passes

[finite.py](finite.py) bounds the mean missed fraction of the **unprojected threshold model**. With $a=\eta/D$, include self-interference on both sides, giving tolerance $T=X(2M/(LQ)+a)$. At threshold $z$ let $R(z)=X\mathbf 1_{T<z}$. The next disturbance is $N+a\sum_i R_i(z)$. Starting at infinity this also describes the finite, synchronous cancellation process as the thresholds descend. For a deterministic step from at most $z$ to at most $y$, a Chernoff bound on failing the step is

$$
 c(z,y)=\min_{\lambda\ge0}\exp\{K\log E[e^{\lambda R(z)}]-\lambda(y-N)/a\}.
$$

Use 32 positive rates below $M/p_{\max}$ and include the trivial bound one. Conditional on $p,Q$, put $x=Mz/[p(2M/(LQ)+a)]$, $u=1-\lambda p/M$. Integration gives $1-F_M(x)+u^{-M}F_M(ux)$ for the moment. Average over $p,Q$. For any predetermined descending path from infinity to $s$, the expected missed fraction is at most $P(T<s)+\sum c(z,y)$ by a union bound. Dynamic programming minimizes this bound over paths of at most 32 steps. Every step uses the same original random variables, so no independence across passes enters the argument.

For the original four levels at 320 devices and a 7.5% miss target, the model simulation gave −4.46 dB and the sufficient value was −3.77 dB. For equal power the respective values were −3.83 and −3.03. This check omits projection, false reports, correlated decoding errors and discovery failures. Use the [completed receiver results](README.md) for decisions.
