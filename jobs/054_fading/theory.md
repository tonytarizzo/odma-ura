# What survives an unknown channel?

## Observations and ambiguities

The complex observation is $Y=\sum_i x(w_i)h_i^\top+Z$ with $n$ rows and $M$ antennas. Noise is iid circular Gaussian with $\mathbb E|Z_{jm}|^2=N_0$. Each device sends the same waveform across the array. Only the received coefficients change. One arbitrary channel vector per report stays constant across the frame. Timing, frequency, antenna calibration and the public design are shared. The simulator sets $N_0=1/(100\gamma)$ at linear transmit $\gamma=E_b/N_0$. Each antenna has mean squared gain one. Neither side is given a channel realization. The decoder never receives the law, $K$, $N_0$ or $\gamma$.

* A zero gain is invisible. Arbitrary nonzero gains can absorb any nonzero scalar relating two codewords, including a global sign. For a single packet one must distinguish **lines**. Different masks have different support unless the placement bank repeats a set. Within a mask the polar transform is invertible. Below we check why complements are excluded.
* With several devices and a proposed set of distinct columns $X$, a noiseless explanation exists exactly when every antenna column lies in its span. A full-column-rank $X$ then gives unique gains. If gains have a joint density, the probability of also fitting a particular rival space is zero unless it contains the true space. There are finitely many rivals. This is a criterion, not a verification over the entire dictionary. Subsets, supersets, exact dependencies and poorly conditioned near aliases need care. A unique sparsest explanation requires excluding every equally small or smaller rival that contains that span. The rank of $Y$ is at most $M$ and gives no general count at these loads.
* Repeat a complete message and the two channel vectors add. Even with zero noise and known message, distinguishing one vs two iid Rayleigh contributions has equal-prior error 37.5% at $M=1$ and 16.68% at $M=8$. In contrast, at most $\binom{320}{2}/2^{100}$ of uniform frames have a full duplicate by a union bound. [Derivation, energy meter and noise estimates](moments.md).
* The 18-bit rule allows only one report per mask. With $P=32768$ placements this alone forces mean missed-copy fraction at least $1-P[1-(1-1/P)^K]/K$ for $K>0$, about 0.38% at 250 and 0.49% at 320. It always returns a multiset with multiplicities zero or one.

## How expensive is one weak report?

For **equal packet energy and independent Rayleigh branches**, compare the usual frame with a frame missing one labelled device. Supply the test with the device's uniform word, all other signals and the true noise variance. Under the smaller frame the word is independent of the output. Its probability of appearing in a list of size at most $D$ is bounded by $D/2^{100}$. The decoder under study sees only the unmodified frame. The extra information is solely for a converse.

Subtract the other signals. For a unit-norm codeword $x$ the sufficient energy $\|x^H Y_{\rm clean}\|^2/N_0$ has law $G\sim\Gamma(M,1)$ without the device and $(1+100\gamma)G$ with it. The likelihood ratio increases in this energy. Let $Q_M$ be the upper tail of $G$ and $F_M=1-Q_M$. Neyman–Pearson therefore gives
$$
p_{\rm missed\ copy}\ \ge\ p_{\rm membership\ miss}\ \ge\
 F_M\!\left(\frac{Q_M^{-1}(D/2^{100})}{1+100\gamma}\right).
$$
At $D=320$ the necessary transmit dB for 5% misses are 10.927, 2.781, −2.700 and −6.844 for $M=1,2,4,8$. This is a lower bound on energy. It cannot be applied unchanged to unequal powers, correlation, shadowing, deterministic amplitudes or a different output cap. See [related converse](literature.md) and `summary.genie`.

**Adjacent loads.** If the *same* receiver also has expected false fraction at most 2% at $K-1$, its expected excess count there is at most $0.02D=6.4$. Test whether the returned multiplicity of the supplied word exceeds its count among the other labels. Under the smaller frame this event has probability at most $6.4/2^{100}$ by summing over the independent word. Under the true frame this test agrees with membership except for a duplicate, of probability at most $(K-1)/2^{100}$. Substitute 6.4 for $D$ above and subtract that tiny probability. The resulting values are 11.186, 3.030, −2.466 and −6.626 dB. This strengthening is conditional on performance at another load.

## Read the direction before the bits

Each placement sends 256 BPSK signs with independent public rotations from $\{1,-1,i,-i\}$. After undoing the rotations, stack real and imaginary parts across antennas. In isolation the samples fall near $+g$ and $-g$, where $g$ includes chip amplitude. Unknown signs disappear from the outer product. The receiver symmetrizes the empirical residual covariance with its common quarter-turn, then uses a symmetric inverse square root. This commutes with the de-rotation. For standardized independent interference the expected local second moment is $I+gg^\top$. We estimate the line by the principal direction $u$, its amplitude by $\sqrt{(\lambda_{\max}-1)_+}$, and use $2\sqrt{(\lambda_{\max}-1)_+}u^\top y_j$ as the soft bit after public signs. Self-whitening, selecting high energy and estimating the line from the same samples all bias this model. The path score $256\log 2$ minus the SCL metric is a ranking heuristic in nats.

**One list.** The last free polar input is index 255. Its generator row is all ones, so a global sign reversal flips only the last check bit. The unconstrained list can check either sign by comparing the first $r-1$ tag bits. The full suffix determines the last bit for re-encoding. This excludes two valid complements. In the CRC16 control check syndrome zero or the last-bit syndrome. Reversal gives equivalent likelihoods under the paired sign hypothesis. List pruning and floating-point ties still matter. The line and sign tricks have [precedents](literature.md).

**Interference with one antenna.** For a rival $b$ with estimated strength $a_b$ and unit axis $u_b$, its contribution along the target direction at a shared site scales as $a_b (u_b^\top u_{\rm target})^2$ after rotating both directions into that site's coordinates. Accumulate three real entries of a symmetric two-dimensional covariance per site, subtract the target's term, and retain a background for unmodelled power and thermal noise. `variance_weights` specifies the cutoffs. This is a diagonal approximation across time. With coherent positive gains a public quarter-turn puts some rivals exactly in the other quadrature. Plain sign scrambling cannot do that. Fit accepted channels jointly by least squares on **the original observation** and rescreen the residual.

**Large array alternative.** For the de-rotated rows $z_j\in\mathbb R^d$, $d=2M$, set $A_j=z_jz_j^\top-I$. The score in `scatter_score` is
$$
\frac{\sum_{i\ne j}\operatorname{tr}(A_i A_j)}{L(L-1)}
+ \frac{1}{4L}\sum_j\operatorname{tr} A_j,\qquad L=256.
$$
Under a fixed line and independent unit Gaussian noise the first term has mean $\|g\|^4$. Under independent white noise its variance is $4d(d+1)/(L(L-1))$, since the covariance operator of a centered Gaussian outer product on symmetric matrices is $2I$. Terms sharing only one index have zero covariance. This term is uncorrelated with the trace term under that null. The coefficient 1/4 is heuristic. The calculation uses a Gram matrix and removes diagonal pairs, with float32 screening and float64 final eigensystems. Actual residuals are neither independent nor externally whitened.

**Two reports on one mask.** With signs $s_j,t_j$, the noiseless outer product is $hh^\top+gg^\top+s_jt_j(hg^\top+gh^\top)$. Thus it takes two values, even for collinear nonzero channels if both signs of the product occur. The two lines give $h+g,h-g$ up to orientation and interchange. The resulting ambiguity is a signed permutation of the users. The experimental `pairs` arm clusters outer products in the top two coordinates, refines the four means and tries two lists. This only helps if the shared mask is actually challenged. It uses the 24-bit budget.

## Paying for an adaptive search

The following two tag bounds use **ideal independent random public tables**, one per placement, independent of the uniform messages, masks, rotations, channel and noise. They apply to the preselected algorithm averaged over that ensemble. NumPy's seeded generator is the simulation surrogate. Public tables can be reused, but this proof gives neither a conditional certificate for a particular installed bank nor protection against adversarial traffic. All candidates, scheduling, pruning and cancellation must ignore unconsulted table entries. In particular, using the tag to guide list construction would change the argument.

### Why include products?

For the 85-bit suffix $x$ use the 102-dimensional binary vector
$$
\phi(x)=(1,x,x_0x_1,x_2x_3,\ldots,x_{30}x_{31}).
$$
A table consists of 24 independent binary rows acting on $\phi$. Transmit the first $r$ outputs as outer checks inside the polar code. Given all transmitted tags, the first $r-1$ bits of any wrong suffix on a mask are still uniform if its feature vector lies outside the span of that mask's transmitted features. This follows row by row from conditioning a uniform linear functional on its restriction to a subspace. Independence between different wrong candidates is unnecessary.

Any three distinct features are independent by the constant and linear entries. For three true suffixes $x,y,z$ the only possible distinct dependent suffix is $w=x+y+z$ over $\mathbb F_2$. Each product coordinate then requires the corresponding two-bit slices of $y+x$ and $z+x$ to have determinant zero. Among 16 ordered pairs of two-bit vectors, six are independent. All 16 disjoint coordinate tests therefore pass with probability $(5/8)^{16}$ for **unconditioned** iid suffixes. Including repetitions in this upper bound avoids conditioning on distinct draws. Take a union bound on four reports sharing a placement or a bad triple. For $K\le320$,
$$
\delta\le \binom{320}4 P^{-3}+\binom{320}3P^{-2}(5/8)^{16}
=1.491761\times 10^{-5}.
$$
Outside this event every wrong suffix has the stated marginal uniformity even on active masks. Conditioning on the entire true message set and all true tag values fixes every transmitted waveform. Observations convey no further information about unused tags.

### Two different error objectives

**24 bits, chance of any false report.** Consider a hypothetical trajectory that lets true matches through but suppresses every wrong match. Given the transmitted information and observation, this trajectory does not depend on unused tags. Through the first false match, the actual queries coincide with it. Each eligible raw path compares 23 bits because either orientation passes. Across at most 80,000 logical checks, including duplicate attempts and any pair review,
$$
\Pr(\text{at least one false return})\le\delta+80000/2^{23}<0.009552.
$$
This controls a family-wise error probability. It does not bound missed copies. Both designs count paths in order up to the first passing path of each list, even if code evaluates a vectorized comparison. Later comparisons in that list must affect nothing.

**18 bits, expected false fraction.** At most one output per placement, at most one list per placement per round, 20 rounds and 32 paths per list. Fix the observation, all true messages and tags and all tables except one unresolved placement $p$. Consider the trajectory forcing wrong checks at $p$ alone to fail. It can make arbitrary decisions elsewhere. Reaching the next query on $p$ restricts its unused entries only by previous failed checks on this trajectory. A true match would have retired the placement. At most 640 previous exclusions remove at most $640/2^{17}$ of its conditional probability mass. A new wrong comparison thus succeeds with conditional probability at most $1/(2^{17}-640)$. This remains valid for dependent paths or repeated queries.

Just before a check let $\ell$ be the number already accepted, including earlier additions in the current batch. A false success contributes at most $1/(\ell+1)$ to the **final** false fraction, since the output only grows or is entirely vetoed. Charge this amount whether the query succeeds or fails. Truncate the next list to keep the sum at most 2,560. Conditional expectation and summation over all queries give, for false count $V$ and output length $R$,
$$
\mathbb E\,\frac{V}{\max(1,R)}
\ \le\ \delta+\frac{2560}{2^{17}-640}
\ <\ 0.01965 .
$$
The slack also covers rounding of the floating-point counter. The proof uses no Gaussian likelihood approximation. Changing the power profile, antenna count or channel law leaves the argument intact if independence and the query rules hold. Resetting the counter after a stall, dropping previously accepted reports selectively, revisiting a successful placement or choosing among several full attempts with separate budgets can invalidate it. See [LOND and related work](literature.md).

### Silence is different

For any **fixed** unit direction $x/\|x\|$ and iid circular complex Gaussian noise alone,
$$
\frac{\|x^H Y\|^2}{\|x\|^2\|Y\|_F^2}\sim\operatorname{Beta}(M,M(n-1)).
$$
Orthogonal projection splits independent Gamma energies. Use the inverse upper tail at $10^{-3}2^{-100}$. Unless at least one accepted waveform passes this test on the original observation, return nothing. A union bound over all $2^{100}$ possible reports gives at most 0.1% probability of **any** output in silence for a fixed bank, even after adaptive selection. It offers no guarantee on a lightly loaded nonempty frame.

## How much power variation?

A simple guide for dense traffic ignores fading and models uncancelled energy as white. Let $u$ run from weakest to strongest, $e(u)$ be assigned power of mean one, $C(u)=\int_0^u e(t)dt$ and $\eta=K/[(n-q)N_0]$. Equalizing ideal strength at the instant of strongest-first cancellation requires $e(u)\propto1+\eta C(u)$. Solving with $C(0)=0,C(1)=1$ gives
$$
e(u)=\frac{\log(1+\eta)}{\eta}(1+\eta)^u.
$$
This is a diagnostic, since devices do not know $\eta$ and residual interference is structured. At 320 users, 3,200 uses and −3 dB, ideal log range is about 1.82. Fading already provides a random spread. Smaller ranges and the existing four levels were tested in [the ledger](README.md#experiment-ledger). Power diversity may buy the first cancellations at the expense of users assigned weaker packets.
