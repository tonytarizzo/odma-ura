# Tractable polar decoding: research and implementation log

Updated 4 November 2026. This chronological research log records exploratory reasoning, controls and decisions; [Report 9](../reports/09_polar_bayesian_approximations.tex) owns the algebra and [Report 10](../reports/10_polar_decoder_designs.tex) the decoder catalogue; references below to Report 11 mean the [archived former report](../archive/polar_reference/11_tractable_polar_decoding_full_2026-11-03.tex); earlier entries retain their dates and superseded plans. The author's paper-outline scratchpad is separate.

## Aim and working boundary

Keep the Report-8 encoder as a fixed reference, known K/noise, IID source and multiplicity-aware PUPE. The 29 October sum-geometry continuation also studies explicitly labelled encoder modifications. Use Reports 7 and 9 to remove full-payload computations and identify useful structural approximations. A small representation is not enough: charge discovery, normalization, repeated residual contexts, mixing and count readout. New constructions need comparison with established methods before any novelty claim. Job038 subsequently adds a focused encoder comparison using existing receivers and matched D2 calibration; it does not introduce a learned inference family.

## 31 October: compare retained decoders with published systems

The user asked for tractability/compute compared with the original Polar ODMA–URA paper and related
receivers. The short answer is that the published design has already demonstrated a native B100,
n30000, K50/100-scale receiver, whereas DEC-26/32 have not demonstrated effective multiuser recovery
at growing payload. DEC-14 is the small-alphabet accuracy reference and scans all 2^B messages.
Do not equate an M-free interface or B100 K1/2 execution with fixed-PUPE scaling.

Ozates, Kazemi and Duman, [Unsourced Random Access Using ODMA and Polar Codes](https://doi.org/10.1109/LWC.2024.3359270),
rank P=2^Bp patterns, run single-user CRC-SCL on selected patterns and iteratively cancel decoded words.
In their Gaussian case, pattern screening costs O(P*Nc) additions per pass and their idealized polar
term is O(L*K*Nc*log Nc); the total must also charge every screening/SCL/SIC round and any excess
candidate patterns. Their B100 Gaussian example uses n30000, Nc512, CRC16, list128 and Bp12/13 at
K50/100. Their equal/unequal power choices vary with load. The paper counts idealized operations;
our implementation's exact-log NumPy code, data movement and hardware are different.

The source-audited balanced B14/n256/K26/IID comparison uses the same signals and noise, but the ODMA
row is our **energy-aware small-B adaptation**, not the paper's published B100 experiment. At 4/10dB,
three-seed PUPE is 70.628/52.619% for ODMA, 6.030/.341% for DEC-14, 31.510/4.778% for DEC-26,
and 30.198/3.135% for DEC-32. ODMA uses CRC8 and list8 versus DEC-32's list16; the native receiver
returns a deduplicated list, and multiplicity-aware counts are a harder/different output contract.
These small-B results show no superiority to the published B100 system.

As a separate **one-seed, 256-frame work-count** diagnostic at 4dB, ODMA averages 113.81 polar-list
trials; DEC-14 computes 13,123,584 full-word scores; DEC-26 makes 801 residual contexts, 205,056
pattern scores and 6,408 basis constructions; DEC-32 adds 128 single-slot proposals and 1,024 SCL
calls (about 849 empty), beyond its beam initializer. Each counter measures different work, not an
operation-equivalent or same-hardware timing ratio. These include all searched states actually run;
setup, storage, proposal normalization, output count handling and convergence/mixing still matter.
Measured 3-seed seconds are in the 30 October audit, not a controlled architecture comparison.

If a width32 beam filled at every depth for the paper-like K100, P8192, Nc512 example, it would score
1+(K-1)W=3169 residual contexts and about 13.3 billion pattern-coordinate terms, versus 4.19 million
for one pattern pass; this is a code-derived budget illustration, not an execution, speed measurement,
accuracy guarantee or proof that 32 states suffice. Single-pass paper costs must also be multiplied by
actual rounds. Pattern screening alone remains exponential in Bp; basis flips avoid the 2^Bc payload
scan but their count, per-context rank work and required W/R may grow with difficulty. Sparse tail
storage still caches dense n-vectors per generated waveform. DEC-27/28 build all-pattern proposals on
repeated MH contexts; DEC-30 adds joint polar pair work plus singles; their B14 results remain incomplete.

Nearest additional work: [Pradhan et al.](https://arxiv.org/abs/1911.01009) already combine pattern/
spreading discovery, MMSE, single-user polar lists and SIC. [CCS-AMP/BP](https://arxiv.org/abs/2010.04364)
uses a different sectioned encoder and outer association; the paper reports O(m log m) per AMP iteration
with subsampled Hadamard transforms, plus BP/association and iterations, with m containing all section
states. Neither scheme gives our count-tail target for free; unlike our code, they have demonstrated
large-payload settings under their own models. Recent [ODMA/MIMO soft-output polar work](https://arxiv.org/abs/2608.28085)
already feeds polar soft information back to pattern detection and runs message passing. Its separate
pilot, multi-antenna fading model, candidate assumptions and symbol-level posterior differ from the
fixed single-antenna known-K physical/count posterior here; its paper gives per-iteration costs, not a
matched count-risk/runtime comparison. General pattern/polar feedback is established prior art.

The actionable research gap is to use the exact count posterior to retain only the multiuser information
that changes final count decisions, without redoing all-pattern/all-payload discovery for every beam
context. A proposed receiver must report pattern discovery, repeated contexts, association, stored
state, normalization/correction, count readout, and budget needed for performance as b/K grow. Compare
against the adapted original receiver at matched channel/code/power, then separately test native-scale
B100; no paper-level PUPE or compute win is presently shown. See Report 11 for the cost comparison.

## 30–31 October: evaluate external synthesis, status register and structural scaling gate

The user supplied a Gemini synthesis and requested durable one-line variant statuses, evaluation of
its proposed fixes, and an algebra-led answer on encoder construction, effective tractable decoding
and parameter scaling. The new register in CURRENT_STATE is authoritative for current priorities;
update each existing line as evidence changes. CLOSED refers to a finite trial/budget, PARKED means
no active broad work, OPEN retains unresolved evidence, and REFERENCE/ACTIVE distinguish controls
from research focus. User is submitting Job038; no new submission was made here. Shared campaign
runtime, reference_contract and Job038 files remain unchanged.

**Corrections to the synthesis.** Similar D2 curves and a small second-moment defect do not establish
geometric saturation or solve energies for PUPE. Positive energy fixes no same-pattern kernel alias,
but other distance objectives and mixed-pattern aliases remain energy-dependent. The 1.061e-6 bound
covers the recorded four-slot witnesses only; it is not a bound on all ambiguity or noisy encoder loss.
The finite search records a maximizing three-row set, not a uniqueness certificate. Do not permanently
close generator/CRC design from one failed repair, or close all certificates from a vacuous global envelope.
D2/native SIC do not use the same exact count-tail law as the posterior constructions. Report 8 now gives
explicit native-family counterexamples to the asserted sufficiency of CRC/full rank/tightness.

The per-parent width cap in DEC-14 preserves the global top-width selection; it cannot by itself prevent
one parent's children filling the beam. Both beams commit sequentially. Discovered words disappearing
from numerical tails suggest a stage to inspect, but do not establish screening, compensation, pruning or
mixing as a unique cause. The pair methods choose slots independently of their current words; their list
component proposes same-pattern pairs even from mixed-pattern old slots, while the defensive component
has full support. Uniformly chosen true slots share a pattern with probability 1/P, but a K26/P256 frame
has at least one repeated pattern with probability about .731. Neither number proves why DEC-31 loses.
Placement redesign is one possible lever; energies and characters also change cross-pattern coupling.
No order-of-magnitude vectorization speedup is established or needed for the research decision.

**Character screen.** Derive H[p,g] by amplitude-weighted row grouping; the signed constant plus the
absolute nonconstant coefficients is a valid maximum-correlation upper bound, O(P*Nc) work. Grouped
quadratic energy is a different statistic, not exact maximum likelihood. The bound remains loose under
inconsistent parity signs and selecting its top eight patterns remains a heuristic. In a beam, include
the parent orbit and multiplicity penalty before interpreting any child ranking certificate. Report 11
records these formulas and the distinction from omitted posterior-mass/count-risk certification.

**Excluded-self MH.** For a fixed outside context, condition the full-support proposal q on y != x and
multiply the usual MH ratio by (1-q(x))/(1-q(y)). This is reversible and increases every off-diagonal
transition relative to the independence kernel. It is classical metropolized-Gibbs/Peskun algebra,
with approximate SCL lists replacing an exact conditional; nearest source is Liu (1996), DOI
10.1093/biomet/83.3.681. No finite-start PUPE improvement follows. Without the extra factor the target
is wrong. Rejection conditioning reuses the proposal but costs at most about ten draws in expectation
at defensive .1 (no finite worst-case bound); retaining only changed states would bias the empirical law.
A concentrated two-state conditional is the strongest simple obstruction: all distinct alternatives can
still be rejected. This is an optional prototype, not a correction of a faulty existing MH kernel.

**Discriminating control:** `jobs/037_polar_tractable/diagnose_beam.py` uses the existing contract and
isolates these hypotheses from frozen runtime. First two B14/seed3201/K26 frames at 4/10dB were declared
before execution. Raw-screen beam exactly replays all four archived DEC-26 count decisions. Truth labels
prefix compatibility only; it never selects candidates. An explicit small-alphabet best-parent oracle
scores 26*16384 words/run, charged separately from procedural inference.

| Screen / patterns / width | 4 dB mean PUPE | 10 dB mean PUPE |
|---|---:|---:|
| Raw / 8 / 32 | 46.15% | 25.00% |
| Character / 8 / 32 | 36.54% | 1.92% |
| Character / 16 / 32 | 19.23% | 1.92% |
| Character / 8 / 64 | 36.54% | 0.00% |

These are only two frames per cell, not a replacement for the three-seed audit. Wider screening and
wider state retention are different operations. On one 10dB frame character screening loses the last
truth-compatible prefix earlier (depth 10 versus 14) but lowers PUPE from 50% to 3.85%: prefix survival alone
cannot predict the count decision. The explicit best-parent oracle attributes many missing top children
to screening, but covers one parent/context and is not a global causal decomposition.

Matched raw-screen SCL-chain controls at 10dB make zero state changes both before and after exclusion:
PUPE stays 50%/0% on the two frames. Original kernels propose self 115/118 times in 128; excluding self
proposes no self but rejects all alternatives, with 1223/1161 internal draws. The nominal acceptance issue
is real, but removing it alone is not an effective correction. Park this tweak; do not add a new DEC family.
Compensated/mixed-pattern errors and poor alternative lists remain hypotheses. Next observe whether an
independent-seed character screen improves the same stage; only then measure whether joint alternatives
are available and inaccessible to single-slot moves. No wall-clock threshold decides these questions.

**A concrete scaling obstruction.** Applying Report 7's pair-rank test to native CRC8 generators gives:
b6/Nc32:29 distinct rows,0 bad nonzero differences; b8/Nc32:31 rows,2 bad; b8/Nc64:59 rows,0 bad;
b12/Nc64:64 rows,3 bad. All have full payload rank. Direct MSB-first code encoding verifies
{0,168} <-> {106,194} for b8/Nc32 and {0,256} <-> {512,768} for b12/Nc64. The latter has Q=I:
unique character rows plus feasible tight-frame balancing can coexist with a two-user alias. These
same-pattern equalities survive positive energies, yet their existence alone does not establish a PUPE
floor at a specified mixed-pattern source/load. All 4095 differences at b12 were checked; complete
pair certification is exponential in b, while checking a supplied witness is cheap. Pair injectivity of
b8/Nc64 supplies no K3/full-system guarantee.

Report 8 also explains a known deterministic low-degree-character construction: m=sum_{j=1}^t C(b,j)
rows guarantee known-pattern K<2^t, by the trade theorem already in Report 7. Its row generation and
encoding are polynomial in m*b, but the resources can be prohibitive (b12/K26 uses 1585 rows), the native
polar receiver changes, and mixed-pattern/noisy inference remains open. Thus we have deterministic
fixture generation and classical constructive guarantees; no universal efficient optimal encoder.

**Scaling plan:** start structural checks now, hold n256/Bp6/CRC8 and distinguish b6->8 at Nc32,
Nc32->64 at b8, and b8->12 at Nc64. Changing B changes rate and Eb/N0-to-noise conversion; increasing
Nc changes resources and expected overlap 4->16. Then known-pattern K1 proposal tests, full-message K2/4,
and only later a larger-load PUPE grid. Use explicit controls where affordable. Job038 still answers the
separate matched six-bit encoder question; no source/manifest change is needed for this diagnostic.
Effective small-alphabet decoding exists (DEC-14), and legal M-free receivers exist (DEC-26/32);
effective growing-payload multiuser performance has not yet been established.

The 31 focused posterior/proposal/execution/harness/Job038 tests pass; both updated reports compile.
Shared runtime matches the pinned contract, and all generated diagnostic files remain ignored.

## 30 October: returned-result audit, pruning decisions and common-D2 encoder test

This supersedes the priorities and the two-receiver Job038 plan below; older entries retain their
original scope. The user requested analysis of returned Jobs036/037, closure of weak avenues, common-D2
comparison against balanced and learned dense encoders, and a concrete next decoder direction.

`jobs/037_polar_tractable/audit_results.py` independently checked **1,130,406** saved frame records:
manifest/config, reviewed source hashes and decoder budgets for completed runs, archived physical
matrices and input arrays against D2, observation hashes, legal counts, recomputed count-PUPE and
candidate recall. Only full 256-frame cells from certified complete runs enter matched contrasts;
partial cells are separate diagnostics. Seed sets are explicit, with paired frame and seed intervals.
No run was submitted/cancelled and no active-campaign runtime file changed.

| Local snapshot | Complete | Partial, uncertified | Source-guard failure | Absent |
|---|---:|---:|---:|---:|
| Job036, original 81-shard manifest | 36 | 27 | 1 | 17 |
| Job037, 60 rows | 42 | 18 | 0 | 0 |

All 42 selected balanced Job035 control runs are complete, including the three DEC-05 retries.
Job036 B14/DEC-19/seed3201/K22–26 contains 4096 frames but its downloaded log reports source changes
before final certification. It is excluded. Missing local files do not establish live scheduler state;
some absent original036 rows were previously deprioritized. Do not resubmit them automatically.
A refreshed copy is needed if HPC has finished more work than this local snapshot contains.

Three seeds, K26, 256 IID frames/seed/cell, balanced reference; PUPE in percent:

| Decoder | B12,4dB | B12,10dB | B14,4dB | B14,10dB |
|---|---:|---:|---:|---:|
| D2 | 2.519 | .456 | 40.400 | 8.569 |
| DEC-14 explicit multiset beam | .310 | .045 | 6.030 | .341 |
| DEC-25 SCL-only beam | 14.108 | 1.808 | 69.381 | 35.732 |
| DEC-26 basis beam | .671 | .050 | 31.510 | 4.778 |
| DEC-29 frozen-cache correction | .621 | .035 | 31.425 | 4.612 |
| DEC-31 XOR pair correction | .366 | .020 | 30.464 | 3.400 |
| DEC-32 SCL single-slot correction | .270 | .010 | 30.198 | 3.135 |

DEC-14 minus D2 at B14/K26/4dB is −.34370, paired three-seed t95 [−.37177,−.31563].
DEC-32 minus DEC-26 is −.01312 [−.01939,−.00685] there and −.01643 [−.01947,−.01339]
at 10 dB. These are descriptive exploratory intervals, not multiplicity-corrected held-out inference.
Recorded B14/4dB seconds/frame: D2 .049, DEC14 .587, DEC26 2.236, DEC32 3.855. Different HPC
executions and excluded training/setup prevent a controlled same-node timing claim; procedural
execution has not yet bought practical speed at these six-bit payload sizes.

**What can close at current budgets:** SCL-only beam25 as the main search, the fixed four-center
cache29, the unconditional common-product/beam IS33, and the union-beam34 are not priorities for
further broad sweeps. In completed B12/K26 4/10dB cells, DEC-33 returns exactly DEC-26's hard counts at about
5.6–5.8 times its recorded cost; ESS≈511–512 while the expected-risk bound is 1. High ESS is not
independent discovery or posterior accuracy. DEC-34 adds about 5.5 times cost without useful gain there;
its B14 runs remain uncertified, so the claim is B12-specific. DEC-31 loses to simpler DEC-32 at the highlighted
B12/B14 cells; keep it as an ablation, not the default joint correction. This closes these finite
implementations/budgets, not the underlying mathematical methods.

**Job036:** B14/seed3201/K26/4dB, DEC-15/16/17/18 yield 24.084/5.965/6.115/6.070% versus DEC-14's 6.130%.
At 10dB their errors are 1.277/.270/.165/.120% versus DEC-14's .346%. Product-free beam DEC-16 is already strong;
17/18's high-SNR gains are worth understanding but cost roughly 33–48s/frame versus beam .44s.
Current unconditional product mixtures and SMC composites DEC-20–24 do not justify a new broad bank.
Preserve a cheap, targeted correction question; do not infer family-wide failure from one seed or
finite budget. The failed DEC-19 hard-load row and incomplete B14 cells cannot settle all pair-refinement
comparisons. B14 parity chains DEC-27/28 and four-symbol DEC-30 remain open pending complete results.

**Failure localization:** at B14/K26/4dB, DEC-26's visited-word missing-copy floor is 4.41%, its positive
numerical-tail capacity floor 24.44%, and actual loss 31.51%. At 10dB these are .336%,2.639%,4.778%.
For a saved tail table define capacity c_w=max{j:tail(w,j)>0}; any action using that capacity misses
at least 1−sum_w min(a_w,c_w)/K. This is an optimistic information-support diagnostic, not a posterior
certificate: capacities need not coexist in one state, and zeros can reflect pruning, sampling or
floating underflow. Thus global candidate recall alone cannot identify the failing stage.
At B14/10dB, DEC-32 accepts 114.37 of 128 moves on average but changes state only .582 times. Its low empirical
support explains most remaining error; large nominal acceptance cannot be used as a mixing argument.

**Next decoder experiment:** keep DEC-14 as the performance reference and DEC-26→32 as the procedural reference.
Instrument where true prefixes leave the beam (truth for analysis only), comparing screen breadth and
beam width on the same predeclared B14/K26 4/10dB frames. Separate word discovery, joint-state retention,
positive-tail support and allocation loss; include full setup/repeated-context work. Then test a smaller
correction budget from the retained configurations at matched elapsed work. A mixed-pattern affine
provider is justified only if these errors require coordinated moves and its conditional draw pays
for setup/normalization. No new DEC family or broad HPC submission is needed before this diagnostic.

**Encoder:** Job038 now has nine encoder labels and only common D2 in the primary comparison. The four
reference/repair3 × uniform/balanced arms are joined by frozen/learned dense, frozen/learned sparse and
learned polar energy from Jobs032/034. All 30 archives are available. Their physical matrices and D2 are
reevaluated on the current paired IID count frames, with recorded float64 unit normalization of stored
float32 columns; old IID membership metrics are not imported. Only 12 repaired calibrations need
training. 54 rows, 27,648 D2-frame evaluations, 3,072 separate pattern/outside-oracle diagnostics. Dense
uses 256 occupied coordinates rather than 32; joint historical training spends encoder optimization too.
The original 2x2 effect is kept separately from comparisons against dense. No custom decoder is added.

All 42 reusable control rows completed locally, with 21,504 frames independently checked for physical
signals, unit power, count-PUPE and cross-encoder truth/noise pairing. All 12 archived reference replays
preserve their decisions. Maximum column rescaling is 4.915e-7. The nine-arm execution/merge smoke and 20
focused regression tests pass; Reports 8/10/11 compile. Repair production training remains pending:
submit Job038 rows 1–24 from a stable checkout (twelve reference replays plus twelve repair calibrations),
or copy the complete controls and let the full array skip them. No job has been submitted.

The fresh common-D2 controls also show why learned dense must not be the only comparator.
At B14/K26, three seeds and 128 IID frames/seed/cell, count-PUPE in percent is:

| Encoder | 4 dB | 10 dB |
|---|---:|---:|
| Balanced polar | 40.775 | 9.315 |
| Fixed dense | 40.525 | 9.535 |
| Learned polar energy | 41.496 | 9.445 |
| Learned dense | 43.219 | 14.253 |

These are 128-frame encoder-control results, separate from the 256-frame decoder table above.
The paired three-seed 95% t interval for balanced minus fixed dense at 10 dB is
[−2.48, 2.04] percentage points; against learned dense it is [−14.67, 4.80].
The point estimates do not establish a general ranking. Keep all these controls, report training costs,
and wait for the repair arms before drawing conclusions about the proposed signature.

Report 8 is retitled **Encoder geometry and multiuser sum design** and explains deterministic generation,
known frame/KL/adder-code foundations and the bounded next programme. The finite three-row search is
not a general construction theorem; the combinatorial encoder space is not exhausted. A clear stopping
rule is to evaluate this candidate, validate a useful win on new seeds/full grid, or close it if the
conditional-distance gain fails to yield common-receiver benefit. More encoder families are not needed
merely because the algebra permits them. Generated evidence and commands are in the experiment bank.

## 30 October: implement the discriminating encoder comparison

The user requested a new job extending earlier encoder work, comparison with balancing and historical
results, and a concrete decoder continuation. Job034 owns learned energy/D2, Job035 owns deterministic
balance/full-message controls, and Job037 already owns the tractable decoder bank. Added Job038 locally
under `jobs/038_polar_signatures/`; shared runtime files remain unchanged so existing source audits retain
their meaning. No new Markdown file or DEC family was needed. Commands and complete budgets are in the
existing experiment index.

The selected test is the four-arm reference/repair3 by uniform/balanced comparison, with fixed Nc32,
n256, B12/B14, placement and per-message power. Only repeated output-character rows are replaced;
the original native CRC/SCL receiver is incompatible. Matched D2 and existing DEC-26 basis proposals
score the actual modified waveforms. DEC-26's implementation constructs an unused polar object even
in basis-only mode: the wrapper carries the original CRC metadata for that constructor, the job rejects
SCL/union modes, and an independent test fails if SCL is called. This is a compatibility detail, not
an assertion that the new signature is still decoded by the original CRC/SCL map.

The four historical cells K7/26 at 4/10 dB, 128 IID frames/cell and three old seeds give 24 array rows,
24,576 receiver-frame evaluations. D2 retains the historical distinct-source training contract on the
full load/SNR range. Twelve reference checkpoints are reused; twelve repaired calibrations are new.
Job034's learned-energy optimum is historical context only, so this experiment must not claim superiority
to learned energies from a win over deterministic balancing. The 39-symbol extension is deferred because
it changes occupied resources and overlap, requiring its own fair control.

A separate first-two-slot oracle preserves source weighting without looking for favorable witnesses.
Given the outside users and the two patterns, its ordered 64² pair posterior exactly accounts for same-
pattern repeated messages and permutation masses. Count tails determine the two-copy action. It records
near-competitor distances, pair evidence/risk, overlap and cost, stratified by same/mixed patterns. This
does not compare alternative pattern allocations, solve message discovery, or establish global Bayes
risk. It provides a limited geometric control beside the full receivers' candidate recall and PUPE.

One provenance check changed the implementation: recomputing balanced amplitudes locally differs from
the archived HPC values by up to 5.55e-17. Exact checkpoint hashes correctly rejected that regeneration.
The default now validates and freezes archived amplitudes for both signature arms, reconstructing the
original matrix exactly. A separately labelled fresh-reference mode regenerates and retrains instead.
All12 historical one-frame D2 replays then preserved input hashes and count decisions. Eight B12/B14
four-arm smoke runs pass, including short matched training and the merger/plot path. No production
PUPE ranking follows from these checks. Final evidence is generated under
`jobs/038_polar_signatures/results_validation_final_2026-10-30/`.

Validation passes 46 focused tests covering physical operators, oracle pair tails against direct
enumeration, legal count actions, procedural compatibility, paired comparisons and job/reuse contracts.
Full-budget DEC-26 K26/4dB probes take approximately 0.55–0.70s/frame locally; previous reference D2
training took 19–51 min/calibration. A rough 9–10 aggregate job-hour estimate combines these proxies;
training on the repair and HPC hardware may differ. The job requests 2 CPUs/16 GB/24 h per row. The user
explicitly requested **no concurrency caps, now or in future**: removed caps from scripts, current
submission instructions and tests, and added the rule to AGENTS.md. Historical timing assumptions in
older entries describe their original planning context, not current submission policy. No jobs submitted.

For now the encoder's next useful step is this evidence, not more row searches. For decoding, the affine
orbit result gives a local invariant move but recorded exact witnesses are rare and it cannot discover
other waveform modes. Sparse-Walsh packet identities need measurements the reference does not transmit.
Neither warrants a new broad HPC family. Continue with the existing Job037 bank, then a bounded mixed-
pattern conditional-provider experiment: measure sector construction, envelope acceptance, actual moves
and conditional tail error in imperfect outside contexts, against existing pair proposals at matched
total work. If useful, integrate it as a proposal variant inside an existing corrected chain and test
global mixing/PUPE. If sector setup or envelope slack dominates, record that failure before adding a DEC.

## Earlier tractability passes: retained starting point

- Exact single-slot residual likelihood supplies polar LLRs. A finite SCL list is a candidate rule, not a partition function. Exact physical rescoring and an explicit prior mixture make its proposal density usable.
- Grouped characters admit a normalized independent-parity reference and pointwise envelope. A dependent triangle proves that exact rejection correction can still be exponentially inefficient.
- Replacing envelope weights on explored payloads improves the bound while a product-coordinate exclusion trie samples the complement directly. This repairs one triangle but a fixed global flip radius fails on repeated conflicts; small exact components repair that control, not every actual code.
- Score oscillation transfers bounds across nearby residuals and permits corrected reuse. Small count-tail representations remove the output alphabet axis, but obtaining representative configurations remains the difficult part.
- Same-pattern pair discovery has four-symbol polar and XOR-first variants. The XOR guide omits a code-consistency partition factor; physical rescoring corrects retained pair scores, not undiscovered pairs.

These observations motivated the implementations below and the mixed-pattern investigation that follows. The old three logs remain retired; this is the new tractability log requested by the user.

## Structural pass: overlap parity conditioning

## Question and scope

The same-pattern four-symbol channel does not handle arbitrary mixed-pattern overlaps. Report 7 already groups each pair by overlap parities, but its implemented contraction still groups/copies all V payload weights and stores up to 2^(r_left+r_right) table entries. Can its structural observation be combined with the affine character operations and pointwise envelopes in Report 11 to perform mixed-pattern block updates without materializing V?

The proposed answer is conditional and finite: fix a hypothesized ordered tuple of patterns and an outside residual. Condition only selected overlap parities, chosen so each retained interaction has at least one fixed endpoint. The remaining payload laws become independent affine one-user problems. Their exact or bounded normalizers and available full-space proposals give an executable block operation. The exponential variable is the total conditioned rank; it is not guaranteed small.

## Exact algebra (checkpoint before checks)

For m slots with fixed patterns p_k, expand the physical block score after removing the common residual norm and m unit self-energies:

    S(v_1,...,v_m) = sum_k s_k(v_k) - sum_{k<l} sum_{g,h} J_kl(g,h) chi_g(v_k) chi_h(v_l),
    J_kl(g,h) = sigma^-2 sum_{shared resources with local rows g,h} sqrt(e_ki e_lj).

The unaries s_k are r dot phi(p_k,v_k)/sigma^2. Constant row keys are exact: J(0,0) contributes a common constant; J(g,0) and J(0,h) shift one unary. Remove these before declaring interaction rank. Every remaining J is nonnegative for the fixed positive amplitude encoder. The equations can also use signed grouped J with absolute values in bounds.

Choose a subspace W_k of payload characters for each slot, with row basis H_k and rank r_k. A nonconstant cross-factor (g,h) is covered if g belongs to W_k or h belongs to W_l. Condition alpha_k=H_k v_k. Any covered factor is now either a known constant (both endpoints covered) or a unary character on the other endpoint. The retained score has the exact form

    S_W = c(alpha) + sum_k t_{k,alpha}(v_k), with H_k v_k=alpha_k.

Thus

    Z_W = sum_alpha exp(c(alpha)) product_k Z_{k,alpha},
    Z_{k,alpha} = sum_{v_k: H_k v_k=alpha_k} exp(t_{k,alpha}(v_k)).

No extra sector prior or 2^-r factor belongs in this unnormalized payload sum. Every payload tuple belongs to one sector, and each affine law contains 2^(b-r_k) payloads. Using restricted character maps retains all polar/CRC constraints. A standard unconstrained SCL call is not automatically a sampler for these arbitrary parity restrictions.

For a pair, choose W_p to span all nonconstant left overlap rows and W_q=0. Then c may be absorbed into the restricted left unary, while right fields shift by the known left signs. Only 2^r_left sectors are needed. Reverse orientation can use r_right instead; compare actual inner costs as well as rank. This replaces a two-sided table with one-sided affine queries, not with free known partitions.

## Rank budget, exact correction, and limits

A limited rank cover can omit uncovered factors. Write S=S_W+D with

    |D| <= T(W) = sum_uncovered |J_kl(g,h)|.

Then e^-T Z_W <= Z <= e^T Z_W, and TV(pi,pi_W) <= tanh(T/2) from log-density oscillation 2T. This is a fixed-pattern block comparison, not a guarantee on the stationary law of approximate Gibbs updates in changing contexts. If instead pi_W can be drawn exactly, rejection with exp(D-T) restores pi and has acceptance at least exp(-2T). Low noise can destroy this guarantee even for small raw energy overlaps.

More generally use Report 11's pointwise one-user envelopes exp(t_k)<=U_k q_k on each affine support. Define E_alpha=exp(c(alpha)) product U_k and U_W=sum E_alpha. Draw alpha proportional to E_alpha, draw the independent q_k, then correct by the physical score using the envelope exp(T) U_W. This uses normalized available proposals and finite sector sums, not unknown Z_k. Available one-user lower bounds similarly give L_W=sum exp(c) product L_k and acceptance lower bound exp(-2T) L_W/U_W. If no factors are omitted, the exp(-2T) penalty disappears; the inner envelope looseness remains.

The count prior remains uniform on ordered IID payloads conditioned on the patterns; no extra factorial factor is introduced. Projection of complete ordered K-slot samples yields the count prior. An exact corrected block move preserves its conditional posterior, while mixing and final count tails remain separate. Distinct-message exclusions introduce additional factors and require separate treatment.

## What is and is not structurally new

Conditioning to simplify a factor graph is established. Targeted primary comparison: Bidyuk and Dechter, *Cutset Sampling for Bayesian Networks*, JAIR 28 (2007), https://www.ics.uci.edu/~csp/r137.pdf and https://arxiv.org/abs/1110.2740. Their cutset/Rao-Blackwell mechanism already combines assigned variables with exact residual inference. Report 10 DEC-09 also already allows conditioned feature cutsets. No general novelty claim is warranted.

The concrete extension to review is the combination of physical cross-character coefficients, one-sided affine polar sectors, shared rank accounting across multiple overlaps, and Report 11's normalized pointwise envelopes. It avoids the existing full-V grouping stage for this conditional operation and provides an explicit rank/omitted-energy tradeoff. Testing whether current banks offer useful low ranks or cheap tail bounds remains necessary.

## Finite algorithm, cost and selection obstruction

Given a fixed pattern tuple and outside residual:

1. Intersect supports, group physical cross-coefficients by endpoint row keys, and absorb constant-row factors into unaries. Build candidate row spans by elimination. For the simple mixed pair operation, choose one endpoint's complete nonconstant overlap span; no combinatorial cover search is needed.
2. For each alpha in the 2^R joint sectors, solve H_k v_k=alpha_k using cached right-inverse/nullspace maps. Shift unary fields using covered factors; if both endpoints are fixed place the factor in c(alpha). Construct each affine character envelope, its lower bound and normalized full-support sampler. Accumulate sector upper/lower weights.
3. Draw sectors proportional to their upper weights; draw full payloads from their affine proposals, including uniform free bits when score rank is deficient. Correct with the actual physical score and exp(T) U_W. This is an executable exact conditional draw with random, potentially enormous runtime. Capped hold-on-failure or MH give invariant kernels if the outside context/pattern tuple and chosen proposal agree forward/reverse.
4. Reconstruct complete ordered K-slot configurations, then use the existing sparse count-tail/readout procedure. These conditional operations do not independently solve joint discovery or convergence.

Geometry, coefficient grouping, binary row maps and a chosen cover are independent of the residual and can be cached for a fixed pattern tuple. Unary field coefficients, inner envelope weights and sector weights depend on the residual. Per-sector envelope setup is polynomial using the independent-character reference (coarsely O(d b^2+d log d) scalar/bit operations per slot, after handling maps); the expected rejection count may be exponential. A conservative cover setup costs polynomial preprocessing plus 2^R(E+sum C_inner), where E is the grouped interaction count. For a rank-budget greedy heuristic, a naive implementation that tests all endpoint rows and rescans factors at each addition costs O(R E^2 b^2) binary/scalar work; this selection cost must not disappear from the account. An all-row one-sided cover avoids this optimization overhead.

Store 2^R sector weights plus one sector's working inner data and rebuild the chosen sector, or cache all inner proposals at proportional storage cost. Affine maps and restricted character keys cost polynomial memory in m,b,d; the bank remains Theta(Pd). Each rejection attempt pays sector selection, affine payload generation, code evaluation and physical scoring. A usable certified upper bound on mean attempts is exp(2T) U_W/L_W. Extra conditioned parities can reduce inner envelope slack, so the least-rank cover is not automatically the least-work cover.

For J outside contexts and H candidate pattern tuples, multiply setup/draw costs by JH unless a specific valid cache reuse is supplied. Exhausting pattern tuples costs P^m; exhaustive all-slot pair selection costs K choose 2 choices. Exact fixed-pattern payload updates preserve only that conditional block law and need other pattern-changing moves for irreducibility across pattern allocations. Distinct-message source laws add exclusion constraints and are not derived here.

An elementary obstruction prevents borrowing Report 11's greedy matroid optimality: in one-sided selection, weights 9 on e1,e2,e1+e2 and 10 on e3,e4 make greedy choose e3,e4, retaining weight20. The rank-two span of e1,e2 retains27. In the full rank-cover problem with one-bit slots, each selected slot covers incident factors, already giving ordinary vertex-cover choices. The constructive route does not assume cheap global optimization of the best cover.

For uniform independent d-subset placements, expected overlap is d^2/n. With d proportional to b and n proportional to d, this overlap grows with b; nothing forces the relevant parity rank to stay bounded. Maintaining constant expected overlap under that random placement law requires n on the order of d^2, which changes the channel-resource scaling. Rank b gives 2^b sectors in this procedure, not a lower bound against every other algorithm. Weak raw overlap coefficients also need not be negligible after division by sigma^2.

The fixed-block approximation has an additional conditional decision bound: with the outside K-m true copies and patterns fixed, any fixed action's PUPE varies by at most m/K across the remaining tuples. Therefore a Bayes action for pi_W has regret at most 2(m/K) tanh(T/2) under the exact block law. Every count-tail error is at most tanh(T/2). Neither statement proves global accuracy for repeated approximate updates with changing contexts.

## Completed independent checks

Script: `tests/polar_tractability_structural_checks.py`; run with `uv run python -m tests.polar_tractability_structural_checks`.

- The physical fixture uses the actual b3/d16/CRC4 generator, three unit-energy positive-amplitude patterns in a star, and deliberately includes constant-row interactions that must become unaries/constants. It is a conditional algebra control, not a full balanced bank or performance experiment.
- All512 payload tuples are evaluated for12 seeded residuals and four covers (rank0,1,2,4). The script independently compares the direct Gaussian waveform score with the factorized law, verifies affine constraints, exact full-cover partition, omitted-factor bounds, proposal normalization, pointwise acceptance and correction, TV and the certified acceptance lower bound. Maximum discrepancy: 5.329070518200751e-15.
- Both star edges use the same rank-two central span, so jointly conditioning it costs four sectors, not the16 obtained by redundantly treating edge signatures independently. On the first fixture: rank0 has T=.291777, TV=.060676 and corrected acceptance .189223; rank1 has T=.128012, TV=.039064 and acceptance .267283; rank2 retains every factor with acceptance .349873; additionally conditioning leaf parities (rank4,total16 sectors) raises envelope acceptance to .692925. These values illustrate the algebraic cost/acceptance tradeoff only.
- A separate same-pattern pair control includes all ordered duplicate payloads and full-rank affine restrictions. A check verifies the rank-greedy20 versus optimum27 counterexample.
- Final consistency review corrected that same-pattern control to reuse exactly the same energy vector as well as support for both slots; equality of payloads now gives identical physical waveforms, as required by the fixed encoder. All checks still pass. This did not alter the main star fixture or census.
- A full placement/generator census uses the repository's B12/n256/seed3201 bank, b6/d32/CRC8, all2016 unordered distinct pattern pairs, and removes constant-row factors first. Histograms of min(left nonconstant rank,right nonconstant rank): rank0:19, rank1:123, rank2:331, rank3:544, rank4:541, rank5:374, rank6:84. Sum of one-sided sector counts is31,941; sum of comparable two-sided nonconstant table entries is1,093,347. Neither number is a timing estimate; each sector requires inner envelope/partition work. This also differs slightly from Report7's original table census because it first absorbs factors whose opposite endpoint row is constant.

The proposed derivation is now integrated into Report 11. This structural subtask changed only its independent check script; runtime implementation and verification are recorded separately below.

## Defensible stopping point

The pass establishes an explicit structural bridge for mixed-pattern and small joint blocks, with all-sector normalization and exact correction available without payload tables. It does not establish small useful ranks at growing b, favorable inner acceptance, inexpensive pattern discovery, or fast outer mixing. The closest established methodology is conditioning/cutset inference; the concrete encoder-specific combination deserves evaluation but not an unsupported novelty claim. A targeted next experiment can measure cover setup, conditioned rank, inner acceptance and complete conditional draw cost on actual residuals alongside the routes being implemented. No broader architecture choice is implied.


## Decoder implementation pass, 29 October

The current operations now have complete finite-budget implementations in `framework/polar_tractable.py`, with pair discovery in `framework/polar_pair_proposals.py` and registration in the existing decoder bank.

| ID | Variant |
|---|---|
| DEC-25 | SCL candidate lists + multiset beam |
| DEC-26 | Independent reliable-basis flips + multiset beam |
| DEC-27 | Independent-parity proposal + single-slot physical MH |
| DEC-28 | Finite-set repaired parity proposal + single-slot MH |
| DEC-29 | Fixed cache of repaired proposals + residual selection and physical MH |
| DEC-30 | Same-pattern four-symbol pair MH alternating with single-slot SCL-list MH |
| DEC-31 | Same-pattern XOR-first pair MH alternating with single-slot SCL-list MH |
| DEC-32 | SCL-list/prior mixture + single-slot MH |

Every method is nonlearned and IID-only. `run(name, scenario, **params)` accepts a procedural `PolarScenario`; it returns a sparse dictionary of Python integer message IDs and count-tail metadata. Existing dense `Scenario` inputs use the same implementation through the harness's geometry provider and a dense hard-count adapter. Earlier decoders remain unchanged. The small-B harness still constructs Phi and therefore does not become a large-B harness merely by choosing one of the new methods.

Explicit implementation choices:

- A beam's final weights include the multiset factorial prior. A chain updates ordered slots under the uniform IID prior and must not add factorials again. Both allocate K copies from tails, not posterior means or MAP counts.
- The continuation guide is isotropic. Final retained-state weights and MH ratios use the physical Gaussian likelihood.
- Basis candidates traverse increasing flip cardinality in the declared greedy basis order, capped by `max_refine`. This is not a globally best-first weighted-flip search. The explored set consists of actual full payloads; its complement remains available.
- Pattern screening scores all P patterns, then sends at most `patterns` to SCL/basis discovery. Fresh parity samplers construct all P envelopes. This remaining pattern cost is explicit.
- Chains start from an SCL multiset beam of width `init_width`. Initialization is fixed across proposal families but can depend on each decoder's recorded RNG seed if a parent has no CRC-valid extension.
- CRC-empty lists are not interpreted as absent patterns. List proposals use the prior when empty; empty beam parents receive one recorded uniform prior draw. This gives legal output, not successful discovery.
- The repaired sampler uses the actual finite-set envelope and directly samples its complement. The cached variant freezes centers after initialization; nearest-center choice depends only on the outside residual and the exact proposal ratio is retained.
- Pair lists contain same-pattern proposals, but their defensive ordered-pair prior and alternating single-slot moves retain access to other pattern allocations. Pair physical scores include unoccupied coordinates when compared across patterns. XOR-first discovery still omits its code-consistency mass.
- `candidate_ids` means all physically scored/cached words, including rejected proposals and initialization. Its truth-only recall is a discovery diagnostic, not posterior support coverage. Tail metadata separately identifies the empirical/restricted inference support.
- Prototype waveforms are dense n-vectors cached within a call, so memory is O(n times generated words); polar recursion currently copies arrays. No optimized-runtime claim follows from avoiding M.
- Finite-chain output has no mixing guarantee; exact-invariant kernels are not exact posterior samples. Envelope guarantees refer to real-arithmetic identities checked numerically, not interval certificates.

The mixed-pattern parity-cover result remains theory plus independent finite checks. It needs affine restricted proposal providers, sector preparation and pattern-changing outer updates before becoming another decoder.

### Validation

The focused suite passes **66 tests**, comprising existing bank/family/combination regressions plus **25 new tests** (10 pair, 9 procedural algebra, 3 harness, 3 bounded execution). Tests independently check physical waveform equality, bit ordering, proposal normalization and branch laws, repaired bounds, cached/single/pair detailed balance, count collisions, exhaustive-beam REF endpoints and sparse/dense-interface equivalence. Python compilation also passes.

All eight new variants execute directly at B100 with P4/b98/N128/CRC16/n256, at K1 and K2 with tiny budgets, without a Phi attribute or an alphabet array. IDs above 64 bits survive the Python interface. The noiseless single-user observation is recovered at positive declared variance 1e-4. K2 checks legal counts and reproducibility, not recovery. This is an execution control, not a B100 PUPE result or a scaling theorem.

```bash
uv run python -m unittest tests.polar_decoder_bank_test tests.polar_decoder_families_test tests.polar_decoder_combinations_test tests.polar_tractable_test tests.polar_tractable_execution_test tests.polar_tractable_harness_test tests.polar_pair_proposals_test
uv run python -m compileall -q framework baselines benchmarks src tests
```

The five tractability algebra modules also pass; the structural control's maximum discrepancy is 5.33e-15. Reproduction commands are indexed in the experiment bank.

### Paired smoke runs

Generated outputs remain ignored under `results/`:

- `tractable_smoke_2026-10-29`: B4/n12/P4/N8/CRC4, balanced bank3217, IID, K1/2/4, Eb/N0 -4/4/10 dB, 32 frames/cell. REF, DEC14, DEC25–32, trained D2 and adapted ODMA: **3,456 decoder-frame evaluations**. The two common bound overlays remain in the plots. New beams use width8, patterns4, list8, max_refine8; chains use samples32/burn_in32/init_width4. All new methods improve with SNR in this smoke, but some retain high-SNR discovery/mixing errors. Finite observed PUPE may fall below REF by chance; conditional posterior regret remains nonnegative.
- `tractable_mini_B12_2026-10-29`: B12/n256/P64/b6/N32/CRC8, balanced bank3201, IID, K2/7, Eb/N0 4/10 dB, four frames/cell; DEC14, DEC25–32 and ODMA: 160 evaluations. All new variants recover every transmitted copy in these easy cells; this sample is too small to infer a low error rate.
- `tractable_stress_B12_2026-10-29`: same contract, K22, four frames/cell: 80 evaluations. `tractable_combined_B12_2026-10-29` merges both B12 runs with source/config/pairing checks. New beams use width8/patterns8/list8/max_refine8. Chains use samples16/burn_in16/init_width2. DEC14 width8 is the explicit control. No new B12 D2 training or formal performance comparison is claimed. B12 bounds were omitted to keep this diagnostic small; the B4 comparison retains them.

B12/K22 diagnostic, **four frames per cell**:

| Decoder | PUPE at 4 dB | PUPE at 10 dB |
|---|---:|---:|
| DEC-14 | 0.0114 | 0.0000 |
| DEC-25 | 0.5227 | 0.0114 |
| DEC-26 | 0.0114 | 0.0000 |
| DEC-27 | 0.3977 | 0.0341 |
| DEC-28 | 0.4545 | 0.1477 |
| DEC-29 | 0.5455 | 0.2159 |
| DEC-30 | 0.5455 | 0.1705 |
| DEC-31 | 0.4432 | 0.1136 |
| DEC-32 | 0.5114 | 0.1705 |
| ODMA | 0.4205 | 0.1250 |

The important signal is a discovery failure, not a justified winner across methods. At K22/4 dB, DEC25's physically scored candidate recall is 0.614 versus 1.0 for DEC26. About 86% of its screened pattern SCL calls return no CRC-valid payload, and 186 beam-parent extensions across four frames require the declared prior draw. Many screened patterns can be wrong, so this percentage alone is not a causal CRC ablation. Nevertheless, the basis route constructs valid CRC/polar payloads directly and avoids late CRC filtering; this is a concrete structural difference worth investigating. Both beam variants otherwise use the same continuation/scoring/readout machinery.

The chains have only 32 total moves across 22 slots and a narrower SCL initializer. Their results therefore confound initialization, candidate discovery, proposal quality and mixing. Cache acceptance can also be poor after moving away from a fixed center. Do not close corrected sampling or pair moves based on this smoke, and do not call accepted-move fraction a mixing statistic (self-proposals count as accepted).

### Next discriminating work

1. Use the same strong basis/union initializer across correction variants and record actual changes, initialization PUPE and final PUPE. Compare matched total work as well as fixed iteration counts; 32 updates is only about 1.5 nominal single-slot sweeps at K22.
2. Examine SCL list width and early CRC/parity consistency against basis/union discovery, then increase payload length. The present B12/B14 payload remains six bits; seven radius-one candidates are a substantial fraction of that small payload alphabet.
3. For the new parity-cover construction, measure conditioned rank, setup and corrected acceptance on actual residual contexts before building a full outer decoder. Exploit shared overlap rows, and include pattern discovery and repeated contexts in the cost.

These are follow-up controls, not implemented combinations or HPC jobs. The current pass adds no HPC scripts, commits or pushes.

## Whole-decoder error and paired HPC preparation, 29 October

The next question is whether the conditional guarantees can say something about a complete decoder in expectation. Existing bounds cover omitted conditional mass, envelope slack/acceptance, residual transfer and dropped interactions. They do not turn finite MH output into independent posterior samples. An empirical ESS or accepted-move fraction does not close that gap.

### Common tilted product plus an exchangeable beam

For a fixed observation and any fixed vector t, the repaired parity construction gives a normalized full-support word law q_t and a pointwise envelope exp(t^T phi(w)) <= U_t q_t(w). For an ordered K-tuple W, write S(W)=sum phi(w), Q_t(W)=product q_t(w), and f_y(W)=M^{-K} exp(-||y-S||^2/(2 sigma^2)). Completing the square gives

```
f_y(W) <= C_t Q_t(W),
C_t = (U_t/M)^K exp(-t^T y + sigma^2 ||t||^2/2).
```

The discarded factor is exp(-||S-(y-sigma^2 t)||^2/(2 sigma^2)) <= 1. This accounts for the whole physical interaction; it does not assert independence of the target. The current guide sets t=y/(sigma^2+(K-1)/n). Validity holds for any fixed t; usefulness need not.

Let A be the retained multiset beam, with exact count weights f_#(a)=K!/prod a_w! times the ordered weight. Then Z_A=sum_A f_# is a lower evidence bound. Draw from a mixture of Q_t and the beam's normalized count law followed by a uniform shuffle. Each tuple's beam density is its count probability divided by its orbit size. Both mixture components are exchangeable, so density evaluation uses a product and an orbit factor, not K! permutations or a permanent. A slot-dependent product would lose this simplification.

For beam weight lambda<1, importance weights obey w=f_y/q <= C_t/(1-lambda)=C, and the normalized ratio r=w/Z obeys r<=C/Z_A=bar_kappa. No full message alphabet is needed. The beam and all proposal choices are frozen before H independent draws. Setup comprises beam discovery and one all-pattern repaired reference; draws reuse it. A common product can be a poor multiuser proposal, so this removes repeated preparation rather than promising good variance.

### Expected decision loss without a denominator penalty

For every count tail I_{w,j}, r I is in [0,bar_kappa] with variance at most bar_kappa. Bernstein's exponential-moment bound, applied to both signs of all MK tail errors, yields

```
E[max_tail |H^-1 sum r_i I_i - T|] <= sqrt(2 bar_kappa log(2MK)/H) + bar_kappa log(2MK)/(3H).
E[excess conditional PUPE] <= min(1, twice the preceding expression).
```

The readout maximizes self-normalized empirical tails. Their denominator is common to every action and positive, so the same action maximizes unnormalized tails. Comparing the two actions directly avoids adding a self-normalization denominator error. The expectation is over independent proposal draws, conditional on y and the fixed proposal; this is not a pointwise error certificate. Averaging over Y gives an ensemble excess-risk bound. Absolute PUPE additionally includes the unknown Bayes risk. The bound can be 1, hence uninformative, when the global envelope/evidence ratio is large. A tighter worst-case upper bound is not itself a performance ranking.

This combines earlier Report-7 count tails and orbit accounting, Report-9 independent weighted sampling, and Report-11 parity repair into **DEC-33**. Mixture importance sampling and exponential tilting are established techniques; no general novelty claim is made. Independent tiny checks enumerate all ordered tuples at K1/2/3, verifying normalization, exchangeability, the complete envelope, the beam evidence lower bound and weighted count tails. A separate exactly summable sampling experiment checks the expected-regret inequality.

**DEC-34** combines SCL and basis candidates before the existing beam pruning. At a fixed residual its candidates contain both lists. The resulting complete beams need not be nested because their later contexts and pruning differ; no monotone PUPE claim follows.

For the planned Job037, chain proposals share a stronger basis-beam initializer. The runtime default remains SCL for historical reproducibility. The harness records initial PUPE only after decoding, and actual state changes separately from accepted self-proposals. These controls address the initialization confound in the earlier smoke.

Work in progress: complete matched smoke checks, measure full-budget frame costs, pin the historical-control compatibility audit and generate the CPU array. The flat report/shared style, test directory, decoder bank and ignored generated-result locations are preserved. The author-owned paper outline is untouched.

### Completed verification and observations

The final focused suite passes **81 tests**, including the old decoder bank, families, combinations and Job036 guards, all procedural/pair tests, the new whole-tuple tests and Job037 manifest/source/reuse checks. Python compilation, PBS shell syntax and whitespace checks pass. New DEC33/34 also execute directly at B100 for K1/2 with sparse Python-integer counts; the K1 noiseless control recovers its transmitted word, while K2 asserts legality and reproducibility only. No large-payload PUPE claim follows.

The paired B4 run `results/tractable_matched_smoke_2026-10-29/` contains **1,872 evaluations**: REF, DEC14, ten tractable variants and adapted ODMA; K1/2/4, -4/4/10dB, 16 frames/cell. Its saved config records the smaller local budgets and matched basis initialization. All new variants improve from low to high SNR. Exact conditional regrets are nonnegative even when finite observed PUPE happens to beat REF. Both coding bounds and plots are retained; the plot layout was inspected.

The global envelope was vacuous throughout this first smoke. A small exact tightening is available at K1: the selected t=y/sigma^2 makes the discarded square equal ||phi(w)||^2=1, so multiply C_t by exp(-1/(2 sigma^2)). This changes only the certificate, not draws or scores. The final runtime/source audit includes it. `results/tractable_importance_bound_smoke_2026-10-29/` repeats REF/DEC33 (288 evaluations) and verifies all 144 DEC33 outputs and observation hashes are identical. Average K1 expected-regret bounds become 0.496/0.483/0.483 at -4/4/10dB; observed conditional regret is zero there. At K2/4 the bounds remain 1 despite average measured conditional regret below .008. The bounds are mathematically valid, but not presently sharp predictors. Earlier smoke directories preserve their original source hashes and are not rewritten as final-source runs.

`results/tractable_matched_B12_2026-10-29/` uses actual Job037 budgets, B12/b6/N32/n256/CRC8, seed3201, K22, 4/10dB and four frames/cell (96 evaluations across DEC14, DEC25–34 and ODMA). At 4dB DEC25 has PUPE .01136; DEC26–34 and DEC14 have zero; ODMA has .42045. At 10dB all tested research decoders have zero; ODMA has .125. All six chains' initial PUPE is already zero. Across the four 4dB frames, DEC27/28/29/32 make no actual changes; DEC30 makes three and DEC31 one. The improvement over the earlier smoke therefore chiefly removes the initialization/search-budget confound. It does not demonstrate useful mixing or a correction benefit. The single B14/K26/4dB timing fixture still has .5 PUPE for most basis-initialized receivers: harder discovery remains a real boundary.

### HPC preparation and historical compatibility

Job037 contains 60 rows (DEC25–34 x B12/B14 x three seeds), each with four loads, eight SNRs and 256 frames/cell. The total is 491,520 decoder-frame evaluations. Requests are CPU-only, two CPUs/16GB/72h each, with four concurrent rows at most. All physical parameters, source model, seeds and observation streams match the balanced Job035/036 contract. No new D2 training or ODMA rerun is queued. All beams use width32; chains use basis init_width32, burn64, samples64; DEC33 uses 1024 independent tuples. The job README owns the full parameter matrix and queue/merge commands.

The compatibility contract was reconstructed from three actual Git snapshots, not inferred from result labels. Unchanged dependency modules match byte-for-byte. Existing encoder, fixture, metrics, bounds, training and decoder bodies remain unchanged; registry/sparse adapter and new harness diagnostic/setup branches were reviewed. Historical research overrides are pinned (notably DEC07 guide_log_floor=-1000 versus default -80). The Job036 source checker recognizes only this explicitly pinned forward transition, retaining rejection tests for altered historical dependencies/definitions/inventory. The current merger checks all selected complete cells/seeds, parameter values, source hashes, matrix hashes and per-frame input hashes. Missing controls cause an error, not silent cohort changes. `results/tractable_historical_reuse_2026-10-29/` successfully merged real B12/seed3201 D2, ODMA, DEC14 and DEC24 originals; provenance remains attached to each run.

Single-frame full-budget K26/4dB probes took .58–3.59s/receiver at B12 and .54–5.40s at B14. Straight multiplication gives about 1.2–12.3 row-hours, 271 job-hours overall, or 68h with four active jobs before queueing. These are deliberately labeled rough laptop-based extrapolations, not measured HPC throughput or a PUPE study. Saved probes are `results/tractable_job037_probe_B12.json` and `_B14.json`.

Report 11 was edited in place and compiled successfully using the existing desktop editor. Its flat location, shared report style and aim-led opening remain intact. Per the current editor instruction, no separate PDF was exported: the adjacent saved PDF predates this addition, while the editor preview uses the new source. The author-owned paper outline and preexisting log deletions were left untouched. Generated results remain ignored. No commit, push or job submission was performed.

### Next research gates

1. Improve full-configuration envelope tightness using known waveform geometry, or several shared tilts, without restoring exponential setup. The present multiuser bound identifies a gap, not a useful performance prediction.
2. Resolve discovery failures as payload length grows: parity/CRC-aware lists, basis search and their union need matched work/coverage measurements. B12/B14 still have six-bit payloads.
3. Turn the mixed-pattern parity-cover algebra into an affine conditional provider only if measured overlap ranks and preparation/acceptance costs support it. It remains checked theory, not an implemented DEC entry.
4. Test corrections on cases where the matched initializer is imperfect, reporting actual state changes and paired loss against that initializer. Zero errors from an unchanged correct initializer cannot rank these kernels.

These are concrete continuing paths; neither the available algebra nor this smoke establishes a feasible multiuser B100 receiver. Learning remains outside this pass.

## Sum geometry continuation, 29 October: question and discovery record

The current user reopens encoder design alongside tractable inference, keeping the present encoder as the reference. Read CURRENT_STATE, the experiment index, Report 7's identifiability/count-class derivations, Report 8's energy moments and distance caveats, Report 9's class-conditional correction, Report 10's count readout and Report 11's proposals/overlap operations. The four pre-existing Job036/037 shell/README modifications are outside this investigation.

**Precise question.** Does the first four-user alias reflect missing affine sets of characters, and can that description produce a finite repair criterion and an alphabet-free operation that preserves count uncertainty? For one known pattern with positive energies, put E_g=sum_{i:ell_i=g} e_i. For z=a-a', the squared distance is sum_g E_g (H z)_g^2. Thus row multiplicity and energy affect distances through E_g; a positive reweighting cannot change the integer kernel. CRC and the polar information set act through the effective generator, not through a generic label 'polar'.

**Algebra before measurement.** For an r-dimensional payload subspace U and two different cosets a+U,a+d+U, put F(U,d)={g:g annihilates U, g dot d=1}. Their Fourier difference has magnitude 2^(r+1) exactly on F and zero elsewhere. Consequently d_signal^2=4^(r+1) sum_{g in F} E_g. Equivalently, define W_U=span(G intersect U-perp)-perp. All cosets inside a+W_U have the same signal, with class size 2^(dim W_U-r). Computing W_U from a supplied basis of U is polynomial in Nc and b; searching every U is not. This gives a complete criterion for coset competitors only.

**Actively rejected explanations.** Pair injectivity does not imply triple injectivity for a general binary linear sign code. The b=4 row set {0,1,2,5,6,7,9,10,11,15} has full rank and passes every pair-rank condition, yet {0,1,2} and {4,8,15} have equal sums. This also rejects a universal power-of-two first-alias rule. A low-degree character/trade certificate was another possible explanation of the selected threshold: a complete degree-two set after a binary change of basis would exclude trades of volume below four. An exhaustive independent-basis clique search finds no such basis in the selected G. Do not use that sufficient theorem as an explanation of this fixture.

**Initial finite findings, awaiting the retained check below.** Enumerating the 651 binary payload planes gives precisely 392 two-member and 12 four-member ambiguous coset classes, matching the previous full K4 census. Their 464 pairwise equalities occupy 58 different missing Fourier supports, each occurring eight times. A set-cover calculation suggests seven missing characters are necessary and sufficient to separate all these equalities while retaining the old characters; a seven-row witness is {8,13,19,52,60,61,63}. An independent integer exhaustive check, rather than only the floating MILP solver status, will certify the lower bound. The best three-row addition hits only 40/58 supports. Replacing three duplicates therefore cannot eliminate the first aliases.

**Prior-work comparison.** The noiseless shared-codebook multiset target is the classical B_h-code problem; Gu, *Zero-error communication over adder MAC* (2018), https://arxiv.org/abs/1809.07364, distinguishes it from user-specific uniquely decodable code tuples. The low-degree sufficient condition is established trade theory: Ghorbani et al., *On the volumes and affine types of trades*, https://arxiv.org/abs/1810.02296, Lemma 4. These are not new general coding theorems. Sparse Walsh methods, especially Li et al.'s SPRIGHT, https://arxiv.org/abs/1508.06336, already use affine character queries and sparse recovery. Their query access, source/noise scaling and designed measurement sets must be reconciled with the fixed rows, unit message energy and unknown overlapping patterns here. The concrete contributions under examination are a verified fixture classification/repair obstruction, physical distance accounting and a conditional count-preserving operation.

### Validated outcome and direction change

The retained check is `tests/polar_sum_geometry_checks.py`; its command and generated JSON are in EXPERIMENT_BANK. It independently compares actual class members from the full integer K4 census against the affine census. They agree exactly. Distance identities across all plane/coset pairs agree within 7.11e-15. The integer cover certificate exhausts all 1,623,160 six-subsets: maximum coverage is 55/58; the seven-row witness covers all. The best three-row cover 8/20/61 leaves 144 two-member classes (288 multisets) after replacing only repeated rows, with minimum Hamming distance 12. This improves the earlier exploratory three-row choice's 152 classes but does not establish risk optimality.

A targeted noisy-geometry check uses exactly the B12/seed3201 reference placements, known pattern 0, and all 2,080 K2 multisets. Under uniform/balanced energies the reference minimum squared distances are 1/.8014282121; the three-row replacement gives 1.5/1.2716568767 with the same energies and coordinates. The reference's 2,162,160 competing-pair distances include 982,704 increases and 1,179,456 decreases under balancing. Thus balancing is not monotone for sum geometry, while the three-row candidate has a concrete conditional separation gain worth retaining. Neither fact compares full-system PUPE, and no receiver was run. The closest balanced reference competition is {0,43} versus {4,47}.

The seven-parity extension is a constructive B4 signature when all old characters remain. Allocating energy eta/7 to each new row and scaling the old profile by 1-eta separates every old four-user alias by squared distance at least 64 eta/7; old nonzero distances retain at least their 1-eta fraction. It costs 39 occupied symbols instead of 32, changes overlap and payload bits per occupied symbol, and does not automatically preserve resource balance. A fixed-length arbitrary redesign is not ruled out; deleting old distinct characters can create new aliases. Neither this extension nor the three-row replacement is silently substituted into the production polar/SCL encoder.

The affine criterion also yields an exact conditional operation. For four selected ordered slots on a common pattern whose distinct payloads form a plane, compute W_U and shift all four by a uniform d in W_U. Forward/reverse laws and likelihoods agree under IID uniform messages, so acceptance is one. The orbit's count-tail formula keeps outside multiplicities and gives each represented payload block-inclusion probability 1/J. With outside counts c12=2,c1=1, the two induced count vectors have factorial weights 1/6 and 1/2; the slot-selection multiplicities compensate exactly. A uniform count-space replacement would be wrong. Distinct-source shifts intersecting outside messages can be rejected symmetrically. The routine only moves within a waveform class, so it supplies no global discovery or mixing result. Basis construction is polynomial for a supplied plane, and a 100-bit nullspace control contains no payload alphabet. Enumerating eligible quadruples or affine groups is explicitly charged in Report 11.

The conditional near-alias bound preserves source-weighted identity and accounts for log-likelihood oscillation, with a separate group-evidence error. Twenty finite groups verify the stated TV inequality. A short-Walsh packet identity independently checks repeated-message singleton recovery and the unit-power bin-noise variance sigma² Nc/2^q. This is the known sparse-Walsh interface, not permission to query untransmitted characters. Existing orbital MCMC (Niepert, https://arxiv.org/abs/1206.5396) also precedes the general symmetry move; the contribution here is the explicit row-nullspace and count handling.

The strongest relevance limit is source frequency. The probability of containing a recorded four-user witness is at most 6.79e-5 at B12/K26 and 1.06e-6 at B14/K26 under IID, with nearly equal distinct-source bounds. Those are prior witness-event bounds, not all-alias or noisy-risk bounds. They redirect practical attention toward two/three-user near competitors, mixed patterns and proposal coverage rather than a broad campaign aimed only at eliminating K4 equalities. The next discriminating control is a matched conditional exact-posterior or candidate-coverage comparison of the reference and three-row signature, followed by mixed-pattern checks; a performance benefit remains open.

Validated results are integrated into the existing Reports 7/8/9/11, with the local-operation link in Report 10. No new Markdown files, DEC families, runtime sources or HPC jobs were created. A first packet-noise check used zero absolute tolerance for theoretically zero off-diagonals; changing it to 1e-14 accounts for observed 2.1e-17 floating roundoff, without changing the identity or the integer certificates.

### Final verification

The retained sum-geometry script passes with the final three-row distance control included (5.69 s on this local run). `uv run python -m unittest tests.polar_exact_reductions_test tests.polar_energy_geometry_test` passes all 12 tests; `compileall` on the new script and `git diff --check` also pass. All five edited LaTeX sources, Reports 7–11, compile successfully using the desktop editor. These compilations validate the saved sources/live previews; no adjacent PDF exports or generated results were added to git. The four pre-existing Job036/037 edits remain untouched.

---

## Preserved earlier tractability record, 26–27 October

The following is the original earlier log, retained in full. Its paths and commands describe the layout at that time; consult the experiment bank for current commands and report locations.

# Polar tractability investigation

## 26 October 2026 — first algebra-first installment

Scope: fixed analytical polar/CRC, transmission patterns and KL-balanced energies; known K and physical noise;
IID full messages and multiplicity-aware PUPE. Accuracy concessions are allowed when declared. This work adds
Report 11 at `docs/reports/11_tractable_polar_decoding/main.tex`, without changing existing reports, decoders,
experiments, the author-owned archive or HPC jobs. The project was created with the app's LaTeX project tool.

### Evidence and initial direction

Read Reports 7–10, the current state/experiment bank, relevant research logs, the 26 October scaling audit,
the polar implementation, and the parked revisable-sampling prototype. Earlier memory was used only to locate
the exact-versus-approximate boundary, then checked against current repository evidence.

The full-M Job035/036 results are useful small-B accuracy references, not the only existing algorithmic work:
`tests/polar_revisable_sampling.py` already contains SCL-list/prior full-support proposals, correct forward/reverse
pair densities and sparse count-tail allocation. Its exact-reference audit uses enumeration, whereas its proposal
operation does not enumerate payloads. Do not call those ingredients new or infer useful mixing from invariance.
Report 9 Entry Q already groups restricted character rows and gives exact independent-character partitions.

The working question is not how to hide M behind a sparse final list. Charge pattern preparation, all residual
contexts, candidate generation, proposal normalization, global inference, sparse readout and memory. With an arbitrary
frozen P-by-d placement/energy bank, P=2^Bp remains in input size. Payload scaling needs bounded Bp and growing b/d;
the B12/B14 experiment keeps b=6,d=32 and increases only P. Fixed search budgets are not fixed-PUPE guarantees.

### Derivation: a normalized independent-parity envelope

For an exact one-slot conditional, the outside residual r gives score
`s_p(v)=r^T phi(p,v)/sigma^2=sum_i h_pi (-1)^(ell_i^T v)` with `h_pi=sqrt(e_pi)r_position/sigma^2`.
Physical rescoring is necessary across patterns: SCL path metrics include pattern-dependent channel constants.

After fixing an affine payload prefix `v=v0+Rz`, group identical restricted character rows:
`s(z)=H0+sum_g H_g chi_g(z)`. Retain independent rows F and let
`D_F(z)=sum_{g notin F} H_g chi_g(z)`, `R_F=sum_{g notin F}|H_g|`.
Then `Z_F=2^(q-rank F) exp(H0) product_{g in F} 2cosh(H_g)` normalizes a full-support proposal.
Sample its independent parity bits with logistic probabilities and solve the binary system, choosing free bits
uniformly. This is polynomial arithmetic without a payload scan. Binary factorization and changing bases are charged.

The exact partition satisfies `exp(-R_F) Z_F <= Z <= exp(R_F) Z_F`. Greedy independent-row selection in decreasing
`|H_g|` minimizes both R_F and this particular upper bound: the latter's inclusion benefit is
`|H_g|-log cosh(H_g)`, also increasing with magnitude. This optimizes only this bound family.

Across patterns, choose pattern with probability `U_p/sum U_p`, draw its basis proposal, and accept with
`exp(D_F-R_F)`. The accepted law is the exact one-slot conditional, with acceptance `Z_all/U_all`.
No exact polar partition is needed to execute it; expected runtime is the unknown reciprocal acceptance.
A finite rejection cap must return failure or use a valid invariant alternative, not quietly substitute a raw proposal.
The bound also certifies a discovered list's conditional missed mass by `1-Z_list/U_all`; it is not a full multiuser
certificate when the outside configuration is uncertain.

### Reversal: exact correction can be exponentially slow

Do not promote the product-parity proposal to a chosen scalable decoder. The actual b=6,d=32,CRC8 generator
has 28 distinct nonzero character rows, rank six, and contains keys `(2,5,7)` with `2 xor 5=7`.
For coefficients `(t,t,-t)`, its score on the two independent signs is `t(x+u-xu)`. Any two-character basis
gives acceptance

`A(t)=(3 exp(t)+exp(-3t))/(exp(t)*(2cosh t)^2) ~ 3 exp(-2t)`.

Exact values: t=2 gives .0529940; t=4 gives .001005713; t=8 gives 3.37605e-7 (about 2.96 million attempts).
These scores are realizable on one known-pattern residual because amplitudes are positive and occupied resources
are distinct. This is a conditional algebra obstruction, not a measurement of typical residuals or PUPE.

A targeted alternative is to retain a few dependent parity factors jointly in a normalized reference. The triangle
requires only four parity assignments and is then exact. More generally the joint state size/elimination width and
the cost of choosing useful factors must be charged. Whether a small set resolves relevant conflicts remains open.

### Additional deductions retained for Report 11

* A Gaussian continuation guide with scalar covariance yields ordinary polar LLRs; a diagonal covariance adds a
  pattern-dependent quadratic constant. A dense covariance creates characters `ell_i xor ell_j`, so it is still a
  character score but not generally an ordinary d-channel SCL input. Dropping those terms is a guide approximation.
* H weighted legal configurations need only O(HK) nonzero tail levels: `sum_w max_h a_hw <= HK`. Heap allocation costs
  O(C_s+K log C_s), C_s<=HK, and message labels cost B bits. Sparse readout is existing machinery, with this accounting
  making clear that an M-by-K table is not mathematically required.
* Restricting actions to C using the original posterior loses at most the posterior expected outside-copy fraction.
  Conditioning the entire posterior on all copies lying in C instead has an omitted-event-mass bound. They differ:
  K=4, mass .25 on aaaa and .75 on bbbc, C={a,b}, gives outside-copy fraction .1875 but conditioning regret .5.
* If H independent exact posterior draws were available, a union bound over MK count-tail events gives
  `H >= [B log 2 + log(2K/delta)]/(2 eta^2)` for uniform tail error eta and excess Bayes risk at most 2eta.
  Sparse empirical readout still suffices. This isolates posterior sampling/discovery as the unresolved barrier;
  correlated chain states and self-normalized IS draws do not satisfy that premise merely by having exact targets.
* Bounded SCL/list proposals, restricted multiset beam, IS, local/pair MH and small joint-parity references remain
  alternatives. The number of distinct residual contexts J can be KW or HK and must not disappear in cost claims.

### Tiny independent checks

`uv run python docs/reports/11_tractable_polar_decoding/checks.py` passes. Forty random q=4 character fixtures
(16 payloads each) verify normalization, the envelope, optimal independent-basis weight by exhaustive subsets,
list-mass bounds, rejection identity and detailed balance of a list/parity mixture. Maximum discrepancies:
normalization 1.11e-15; correction identity 8.88e-16; detailed balance 2.78e-17. Envelope/partition ratios ranged
1.309–55.964 on arbitrary scores; this is not an operating-point study.

The actual CRC8 generator verifies the triangle and acceptance formula. Twelve random SCL calls return five
nonempty CRC-valid lists; their path metrics match physical channel metrics to 3.55e-15. Empty lists are explicit
outcomes, not silently repaired. All 15 count states for three words/K4 verify sparse tails and exhaustive minimum
risk, with tail discrepancy 1.11e-16. These are double-precision identity checks, not rigorous interval arithmetic.

### Current research boundary

The defensible next questions are list coverage on competing residuals, value per additional residual context,
envelope tightness and small joint-factor repair, and finite-budget inference error at matched complete work.
No evidence yet establishes favorable acceptance, adequate nonexhaustive discovery, fast mixing or fixed-PUPE
polynomial scaling. Do not turn this first installment into a selected architecture or a broad new survey.

## 27 October 2026 — continuation: spend finite search to tighten a positive envelope

The user requested completion of the first installment followed by further exploration. Parent review/compilation
owns `main.tex` and `checks.py`; this continuation uses `continuation.tex` and `continuation_checks.py`. The parent
is independently studying residual-context reuse. This pass instead asks whether a bounded deterministic search
can repair the independent-parity envelope without giving up its available normalization and sampler.

The relevant classical connection is ordered-statistics decoding: choose a reliable independent information set,
then reprocess low-weight flips of its hard decisions. The primary source is Fossorier and Lin, IEEE TIT 1995,
DOI 10.1109/18.412683, [publisher record](https://ieeexplore.ieee.org/document/412683/).
That attribution motivates candidate construction, not a transfer of its single-user performance claims to URA.
The additional object here is a positive partition envelope and exact conditional sampler for the full remaining
payload space, with multiplicity semantics retained in the outer receiver.

For the grouped character score, let F span all nonzero-coefficient keys and have rank r. Independent parity
coordinates under q_F disagree with their favored signs with probabilities `p_j=1/(1+exp(2|H_j|))`. Every assignment
has `2^(q-r)` equal-score payloads; rank-deficient cases must retain that cell multiplicity and sample free bits
uniformly rather than discard full message identities.

Let C_t contain parity-coordinate assignments with at most t flips. Its size is
`N_t=sum_{j=0}^t binom(r,j)`. Enumerate their exact **cell** masses, giving Z_t, while a capped Bernoulli-count DP
computes `tau_t=Q_F(number of flips>t)` in `O(r(t+1))` work. Since the initial pointwise envelope is `E=U q_F`,
replace its value by the exact physical weight on C_t and leave it unchanged outside. The total is
`U_t=Z_t+U*tau_t`, with `Z<=U_t<=U`, and omitted target mass at most `U*tau_t/(Z_t+U*tau_t)`.

An exact proposal samples the explored cells proportional to their exact mass with mixture weight `Z_t/U_t`,
or q_F conditioned on `number of flips>t` with mixture weight `U*tau_t/U_t`. Suffix Bernoulli-count tables supply
that conditioned draw directly; using rejection from q_F would hide a potentially large `1/tau_t` cost.
Accept explored cells automatically and outside cells with the original `exp(D_F-R_F)` correction. The accepted
law is exact, with acceptance `Z/U_t`. Unknown patterns still need their own envelope masses and a sum over P.

For the frustrated triangle `(a,a,-a)`, t=1 explores three parity cells and yields
`U_1=3 exp(a)+exp(-a)`, compared with `Z=3 exp(a)+exp(-3a)`. Its acceptance tends to one although the original
product-envelope acceptance tends to zero. This repairs that disclosed mechanism using O(r) explored cells,
without proving that bounded t repairs general residuals. The next check is an independent fixture that forces
many conflicts, so the remaining combinatorial boundary is not hidden by this favorable example.

### Correction and generalization after review

The parent noticed that **radius zero already repairs the triangle**: replacing the favored cell's overlarge
`exp(3a)` envelope mass by its exact `exp(a)` gives `U_0=3exp(a)+exp(-a)`. The single-flip cells already saturate
the envelope, so radius one has the same U. This correction is retained explicitly rather than presenting the
initial radius-one calculation as the minimal construction.

The more general identity needs no Hamming ball. For any finite explored set A and positive envelope `E=UQ>=f`,
set `E_A=f` on A and `E_A=E` outside. Then `U_A=Z_A+U Q(A^c)`, monotonically decreasing with additional states,
and each explored state's gain is `E(w)-f(w)`. Exact rejection uses the normalized repaired envelope and accepts
outside with `f/E`; its expected attempts are `U_A/Z`. A known lower envelope `LQ<=f` gives the interval
`[Z_A+L Q(A^c), Z_A+U Q(A^c)]`. The same proposal has normalized importance second moment at most `U_A/Z`.

For an arbitrary explored list, transform payloads into independent parity plus uniform free coordinates and
build an exclusion trie. A positive recursion computes the probability of avoiding listed leaves beneath each
prefix; those values give exact sequential complement draws in O(q) traversal after O(|A|q) trie preparation.
This avoids both cancellation in `1-Q(A)` and a hidden expected `1/Q(A^c)` cost from rejection-sampling the
complement. Label conversion and inverse binary maps are separately charged. Thus SCL lists can repair the same
envelope; reliable-basis flips are an alternative discovery rule, not a required architecture.

The triangle also separates discovery from sampling: one explored cell has target mass approaching 1/3, and its
omitted-mass bound approaches 2/3, although repaired full-space acceptance tends to one. The remaining sampler
actually finds the other modes. A list-only approximation must not inherit the repaired sampler's conclusion.

### A second boundary and its exact control

For m independent frustrated triangles, a fixed flip radius can still fail exponentially. At large strength a,
target flip count approaches Binomial(m,2/3). With fixed m and t<m-1, the remaining-envelope term has ratio to
the target of order `exp(2a(m-t-1))`. At a=4, one-cell repair acceptance is .999888 for one triangle, .000754348
for two, and 3.81784e-10 for four. Radius one only raises the four-triangle case to 3.25330e-7.

This is not a general hardness construction: the independent triangles factor into exact four-state components,
so an exact reference handles that family in O(m) local tables. Given any binary character basis, express all
other keys in that basis and connect the coordinates co-occurring in each character. Connected components yield
an exact partition factorization; charge their ranks and table sizes. Structural checks without payload
enumeration give one component of rank6 for b6/d32/CRC8, rank32 for b32/d128/CRC16 and rank88 for b88/d512/CRC16,
when every nonzero generator character is present. Hence no automatic favorable large-payload decomposition is
established for this construction. These are structure controls, not measured inference regimes.

### Continuation checkpoint and verification

`continuation.tex` contains section-only material for parent integration. `continuation_checks.py` verifies 30
five-bit fixtures (32 payloads), arbitrary-list repaired normalization, positive exclusion-trie probabilities,
monotone envelopes, omitted-mass bounds, count-DP tails and exact accepted densities. It also verifies the triangle,
uniform free-cell multiplicities, independent-triangle factorized partitions and the component structure controls.
Command: `uv run python docs/reports/11_tractable_polar_decoding/continuation_checks.py`.
Maximum identity discrepancy: 1.33227e-15. No production decoder or performance benchmark was added.

The new defensible boundary is finite explored-set repair plus an accessible complement sampler. Whether
preparation pays for itself, how many useful residual contexts/draws can share it, and whether full multiuser
inference moves between competing explanations remain unresolved. The parent's independent residual-reuse
derivation can transport the repaired pointwise envelope, so the two results combine without assuming a winner.

## 27 October 2026 — independent review and residual-context reuse

The first installment passed the desktop compiler and latexmk; all eight pages were rendered and inspected.
The expanded checks include constant/rank-deficient cases, affine-prefix grouping, a multi-pattern envelope
identity and exhaustive minimum-log-envelope selection. Their largest reported discrepancy was 7.11e-15.
The report now uses the updated deterministic-check numbers. No runtime or HPC source was changed.

A parent-side continuation asks whether the expensive residual contexts can be shared. For a fixed encoder,
noise and allowed domain, the score difference is Delta r^T phi(w)/sigma^2. A certified interval [l,u],
obtained from unit norms or grouped character sums without enumerating payloads, has width Omega=u-l.
It gives TV(pi_r,pi_r0)<=tanh(Omega/4) and transports a cached list's missed-mass bound epsilon0 to
exp(Omega)*epsilon0/(1-epsilon0+exp(Omega)*epsilon0). This is a conditional comparison, not a joint decoder
certificate. The derivation is saved in residual_reuse.tex.

More usefully for exact correction, if exp(s0)<=U0*q0, the same cached proposal satisfies
exp(sr)<=exp(u)*U0*q0. Its new rejection acceptance is at least exp(-Omega)*Z0_lower/U0; this also gives
a fixed-context independence-MH minorization. It saves reconstruction, not physical rescoring or mixing.
Nearest-center selection, grouped pattern scans, cache storage and the possibly poor covering number are
charged. High SNR shrinks useful residual neighborhoods. A frozen bank and identical forward/reverse
selection are essential; arbitrary state-history adaptation is not covered.

### Integrated review and deliverable, 27 October

Both investigations are now integrated in the 14-page Report11. The parent reviewed the continuation's
envelope/complement identities and counterexamples; the independent agent reviewed the residual-reuse
proofs. The latter review added the cached-law error term: eta0+tanh(Omega/4), capped at one, when the
stored conditional is itself approximate.

All three check scripts pass: 40 initial character fixtures, 30 continuation fixtures and 40 balanced
polar residual-context pairs, plus the stated edge cases and structural controls. Reuse's largest
reported correction/invariance discrepancy is 1.11e-16. No stochastic operating-point performance or
multiuser mixing claim follows. The desktop compiler and latexmk both succeed; all 14 final pages were
rendered and visually checked, with no overfull boxes or unresolved references. Source, checks and PDF
are in the self-contained project, and README/current-state/experiment-bank links are updated.

Further theoretical work remains: combine small joint-factor references with selective repair, choose
exploration by envelope slack versus target coverage, and understand global user-coupling and useful
residual reuse regions. This is a completed pair of investigations, not the closure of tractability work.


## 1 November: audited returned Jobs 036, 037 and 038

This entry supersedes the 30 October local-completion snapshot. The user requested an independent
analysis while Astra continues decoder research; avoid touching its active report/source changes.
The rerunnable audit `jobs/037_polar_tractable/audit_results.py` checked 1,234,688 saved frame records
against manifest/config, approved source, matched codebooks/inputs, counts, metric and summaries.
Its outputs are `jobs/037_polar_tractable/results_analysis_2026-11-01/`. Counting files is not
certification: Job036 has 57 complete rows, four failed source guards, three partial/uncertified
rows, and 17 absent original rows. Job037 has all 60 rows complete. All 42 selected Job035 controls
remain complete. The 17 absent Job036 rows include previously deprioritized work; do not infer live
scheduler state or resubmit them automatically.

The four source-guard failures are B14/seed3201 DEC-19/K22–26 and DEC-22, DEC-23, DEC-24. The three
other uncertified rows are DEC-19/seed3202/K22–26 and DEC-19/seed3203/K7–15 and K22–26. All failed
rows are excluded even where 8,192 frames exist. B14 DEC-22–24 have two certified seeds (3202/3203);
at K26/4dB they yield 27.04/27.21/25.16% versus DEC-14's 5.98% on those same seeds. B14 DEC-19
remains unresolved; no automatic resubmission of weak composite variants is justified.

Complete B14/K26, 3 seeds x 256 IID frames/cell, matched balanced encoder, count-PUPE (%):

| Decoder | 4 dB | 10 dB | Interpretation |
|---|---:|---:|---|
| DEC-14 | 6.030 | 0.341 | explicit alphabet accuracy reference |
| DEC-15 | 24.454 | 1.327 | guide/product mixture loses substantially to beam |
| DEC-16 | 5.879 | 0.250 | small exploratory gain; explicit, costly |
| DEC-17 | 5.975 | 0.220 | small exploratory gain; explicit, costly |
| DEC-18 | 5.995 | 0.205 | small exploratory gain; explicit, costly |
| DEC-20 | 28.466 | 2.544 | current SMC variant trails beam |
| DEC-21 | 26.527 | 2.093 | current SMC variant trails beam |
| DEC-26 | 31.510 | 4.778 | procedural beam reference |
| DEC-27 | 30.659 | 3.315 | correction helps relative to 26 |
| DEC-28 | 30.238 | 3.200 | correction helps, near 32 in these cells |
| DEC-30 | 30.549 | 3.360 | pair correction, below 26 but above 32 here |
| DEC-32 | 30.198 | 3.135 | retained procedural reference |
| DEC-33 | 31.525 | 4.778 | near 26; risk bound remains 1 |
| DEC-34 | 31.295 | 4.698 | small effect here; not uniformly zero |

The DEC-16/17/18 vs 14 three-seed 95% paired t intervals include zero at these two SNRs; the mean
0.341->0.205% improvement at 10dB is exploratory and costs much more at the tested budgets, without
a scalable proposal. DEC-27/28/30 improve 26 but their differences from 32 include zero in the two
highlighted cells. Keep 28 as an ablation: at B14/K7/0dB it gives 22.34% vs 23.94% for 26 and
24.33% for 32 (paired seed CI for 28-32: [-2.48,-1.50] percentage points). Thus no blanket closure
of parity correction. Conversely, 32 can worsen 26: B12/K7/-4dB is 67.43% vs 64.34%. At B14/K26/6dB
34 gives 15.58% vs 15.996% for 26 (seed CI difference [-0.691,-0.141] pp), while 32 gives 13.912%;
park its tested union rather than claim it never helps. DEC-33 matches all 768 hard decisions of 26
in the B12/K26/4/10dB cells and 767/768 at B14/K26/10dB, with an expected-risk bound of 1.
At B14/K26/4dB, 26 visits words covering 95.59% of copies, yet loses 31.51%; the optimistic positive-
tail capacity floor is 24.44%. For 32, its floor is 30.01% and loss 30.20%, with only 0.86 actual
state changes on average in 128 steps. Numerical zeros can arise from pruning, finite samples or
underflow; these truth-only diagnostics do not uniquely identify the cause. See the paired error
and full-grid outputs; three-seed intervals are exploratory and not multiplicity-corrected.

Job038: all 54 rows / 27,648 D2 frames are complete. `jobs/038_polar_signatures/merge.py` checks
manifest/source/coverage/pairing; `results_analysis_2026-11-01/independent_full_audit.json` records
an independent reconstruction of every saved signal, truth/noise hash, unit-column energy, legal
counts and PUPE. Maximum energy error is 3.56e-15 and signal reconstruction error is zero. All 12
repair rows change exactly generator positions 17/21/30 and preserve their matched placements and
amplitudes. All 12 reference replays preserve historical hard decisions. Repair training ran 111–200
epochs; all restore their best state, with B12/uniform/seed3203 hitting the 200-epoch cap. The 30
older controls use their archived jointly/fixed-trained checkpoints and precision normalization.

Common-D2 count-PUPE (%), 3 exploratory seeds x 128 IID frames/cell, K26:

| Encoder | B12/4dB | B12/10dB | B14/4dB | B14/10dB |
|---|---:|---:|---:|---:|
| Original uniform | 4.407 | .471 | 44.040 | 12.520 |
| Original balanced | 2.604 | .561 | 40.775 | 9.315 |
| Repair uniform | 3.536 | .431 | 42.528 | 10.857 |
| Repair balanced | 1.853 | .431 | 39.704 | 8.353 |
| Fixed dense | 1.873 | .431 | 40.525 | 9.535 |
| Learned dense | 2.324 | .431 | 43.219 | 14.253 |
| Fixed sparse | 2.464 | .431 | 43.820 | 14.633 |
| Learned sparse | 2.815 | .431 | 42.708 | 12.700 |
| Learned polar energy | 2.214 | .481 | 41.496 | 9.445 |

Repair-balanced minus reference-balanced is -0.751 pp at B12/4dB (seed CI [-1.592,+0.090] pp),
-1.072 pp at B14/4dB ([-5.489,+3.346]), and -0.962 pp at B14/10dB ([-2.081,+0.158]). All
three seed differences favor repair in B12/4dB and B14/10dB; B14/4dB includes one reversal.
B14/4dB repair-minus-learned-dense is -3.516 pp ([-6.352,-0.679]), but this is one exploratory
comparison among many; B14/10dB interval includes zero. Fixed dense sometimes beats repair on a seed,
so do not infer non-inferiority/equivalence or a general ordering. Source/channel/energy/B/K match;
dense occupies 256 coordinates versus 32 for polar, and joint learned training optimizes encoder too.

All 27,648 hard D2 outputs contain only 0/1 counts. On the 384 B12/K26 frames, 43 repeated-message
copies yield an empirical unit-count collision floor of 0.4307%; repair, dense-fixed, dense-joint and
sparse controls attain exactly that floor at 10dB. This is a receiver/readout limitation, not an
encoder-equality proof. B14/K26's corresponding floor is 0.1202%, far below its observed losses.
The four-arm genie pair diagnostic reveals outside users and two patterns; in 96 B14/K26 balanced
pairs, repair increases minimum distance for 85, decreases it for 11; mean difference +0.0447.
This is a conditional geometric observation, not a full-system posterior-risk or PUPE guarantee.

Recommended next evidence: hold off broad extra decoder/encoder sweeps; continue count-tail/joint-
state discovery, retain DEC-14 and DEC-26->32 references and the DEC-28 exception. If resources justify
confirming the repair, choose held-out codebook seeds and more frames with matched D2 and include the
existing DEC-14 on repair/reference to separate D2-specific effects. The native CRC/SCL receiver
remains incompatible with the repair. No new HPC job was submitted. Relevant plots are
`results_analysis_2026-11-01/B14_K26_completed_families.png` for Job037 and
`jobs/038_polar_signatures/results_analysis_2026-11-01/paired_encoder_contrasts.png` for Job038.

## 1 November: exact guide discovery exposes a separate retention failure

**Question and starting target.** Keep the original balanced encoder, IID source, known K/noise and
multiset count-PUPE. Report 7 gives the full count posterior and the first-j-slot marginal through
the remaining-user likelihood H. Report 9 separates continuation error from support restriction;
Report 10's bounded configuration family supplies the existing receiver context. A beam's Gaussian
continuation score is neither that exact H nor a bound on it. Can we remove approximate child discovery
while holding this guide, state width and final count readout fixed? This is a discriminator, not an
assumption that the beam or an MH correction is the eventual answer.

**Construction and independent checks.** Extended the existing `diagnose_beam.py`, without changing
campaign runtime. Restrict a pattern payload by successive bits, regroup its signed characters, and
bound the remaining correlation by signed constant plus absolute nonconstant coefficients. Include
the parent's orbit and residual offset; omit the nonpositive repetition penalty only in the bound,
then restore the exact factorial prior at leaves. A global priority queue covers all parent/pattern
roots. Once its maximum bound falls below the Wth distinct child's score, the guide's top W is exact
in real arithmetic. Repeated derivations of one multiset do not add source mass. Iterate the operation,
then normalize physical weights on the complete retained states and allocate sparse count tails.
This preserves `run(scenario, **params) -> (counts, meta)` behavior; `ranked_run` is an isolated control,
not another registered DEC family. Report 11 owns the derivation and complete cost formulas.

Tests independently enumerate all payloads under many restricted character prefixes, compare child
rankings with duplicate parents and repeated messages, compare complete tails/actions to explicit
DEC-14 and verify total expected count K. The float64 guard is tested, not a directed-rounding proof.
The search's node cap raises an unresolved error. A zero-residual counterexample visits all payloads
for width1, and a wider-than-alphabet test returns every state without inventing a finite cutoff.
Thus avoiding a mandatory payload array does not guarantee subexponential work or memory.

**Predeclared independent-of-pilot comparison.** Seeds3202/3203, first four B14/K26 frames at each
of 4/10dB; all use b6/Nc32/CRC8/P256/n256, the same amplitudes/placements and physical observations.
Rate B/n, unit word power, occupied resources, source law and receiver knowledge do not change.
The 16 physical frames yield 48 complete receiver executions. Raw8/W32 replays all 16 DEC-26 outputs;
ranked/W32 replays all 16 DEC-14 outputs. Neither truth nor an explicit codebook guides these searches.
The full-alphabet controls are separately archived and source/input matched.

| Complete receiver | Missed copies / 208 at 4dB | At 10dB |
|---|---:|---:|
| Raw8/W32 | 48 | 5 |
| Character8/W32 | 23 | 3 |
| Ranked/W32 = DEC-14 | 21 | 0 |
| D2 | 93 | 14 |
| Energy-aware small-B ODMA adaptation | 154 | 103 |

Character screening helps four 4dB frames and two 10dB frames; others tie. Retain the lead without
claiming population superiority. Copies within a frame share inference errors, and only two codebook
seeds are represented. Ranked discovery averages 301134/154272 prefix pops, 1749/1869 payload leaves
and 205056 pattern roots per frame. DEC-14's equivalent traversal scores 13123584 explicit children.
Peak frontier is 17427–29578 nodes, with 1,900,544 bytes of root coefficients plus dictionaries, labels,
waveforms and count states. Local mean seconds are raw .88/1.00, character .90/1.03, ranked 5.48/2.65;
competing local work prevents a controlled timing claim. The data do not establish growing-payload
performance. The search still repeats all-pattern work and can expand an exponential frontier.

**A witnessed retention obstruction.** On all four erroneous ranked runs, the transmitted state is
outside the beam and exceeds its entire retained evidence by log ratios 27.386, 75.690, 22.517 and
15.973. One omitted state's weight gives the rigorous inequality P(beam|y) <= Z_beam/(Z_beam+weight),
with all four upper bounds below 1.16e-7. Truth supplies that state only after the run; this is not
a receiver certificate. Nor is low beam mass a count-regret bound: three decisions miss only one copy.
Count tails can be useful even when the full posterior approximation is very poor. The last
truth-compatible prefixes disappear at depths 9/10/13/7. On seed3202/4dB/frame2, ranked discovery
misses 18 copies versus 16 under screened discovery, directly refuting monotone realized-PUPE benefit
from better guide ranking. A post-hoc width64 replay still misses 18 and loses the compatible prefix;
one width doubling fails on this frame, not on every possible budget or guide.

**Do coordinated pairs explain what remains?** Full-alphabet cyclic maximization of ordered-slot
physical conditionals repairs the three one-copy errors in one replacement each. It does not move on
the 18-error case: every distinct single replacement loses at least 6.1164 log-likelihood units.
The exact random-slot Gibbs probability of leaving that particular state is .0002438/update.
This is a state-local calculation, not a mixing-time theorem. All 23409 replacements of two excess
copies by two missing true copies also lose; the best joint gain is -24.718, even with +20.650 from
their negative waveform-difference inner product. The general joint-gain identity and an independently
checked generic four-word physical counterexample show why pairs *can* help; this actual frame does
not support assuming these direct pair repairs suffice. Other intermediate words, downhill moves
and larger blocks are not ruled out. These diagnostics cost an n*M matrix and 851968–1277952 explicit
word scores per failed frame, plus the truth-directed pair enumeration. They are not a receiver.

**Prior work and narrowing.** Re-read the original ODMA paper, Pradhan's spreading/polar/SIC paper,
[Trofimiuk et al.'s sequential polar search](https://arxiv.org/abs/1808.07268), and the
[2026 soft-output ODMA work](https://arxiv.org/html/2608.28085v1), especially Algorithm 2 and its
per-iteration complexity section. Candidate-pattern refinement using polar soft output already exists;
that algorithm fixes other users to their leading patterns while testing an alternative, under its
pilot/channel-estimation and fading model. Generic tree search, reliable-basis reprocessing and
pattern feedback are not novelty claims. Our result is a checked guide-ranking specialization and
a measured separation between discovery, retained explanations and count decisions.

Retain character screening as an active cheap diagnostic, exact ranked discovery as a reference,
and DEC-14 plus original ODMA and D2 as meaningful controls. Close the discovery-only explanation
and the single width32->64 repair for the hard frame. Keep single-slot revision relevant to isolated
errors; park automatic pair-proposal implementation until it addresses the observed basin. The next
question is how to preserve or regenerate competing complete explanations when the continuation
guide favors an incompatible partial configuration, and what information their tails actually need.
Do not reopen encoder design from these receiver failures.

**Provenance and current jobs.** Outputs remain ignored under
`jobs/037_polar_tractable/results_discovery_2026-11-01/`; the experiment index gives commands and files.
The matched-run source snapshot preserves its original hash; subsequent edits add the retention audit
and a wider-than-alphabet metadata fix without changing those run decisions. The first local audit
verified 1,136,806 records and 45 complete Job037 rows. Results arrived during this work; the separate
returned-results entry above supersedes it with 1,234,688 records, 60/60 Job037 and 54/54 Job038 rows.
The newer analyzer and frozen runtime hashes were checked again. The SSH connection closed before
a live scheduler query; no job was submitted, canceled or modified. Job038 and common runtime source
hashes are unchanged. Preserve the other analysis's status updates and encoder interpretation.

One existing job-test failure is unrelated: the tracked Job037 PBS script uses `1-60%4`, but its test
expects `1-60`. The same mismatch is present in HEAD. Neither scheduler source nor test was changed
to make this decoder investigation pass; no new concurrency limit was introduced.

**Verification.** The eight focused tractable/execution/harness/pair/importance/signature/posterior/
metric suites pass 68 tests. The ten diagnostic tests pass again after the final metadata-only edit.
`git diff --check` and compilation checks pass. Reports 10 and 11 compile successfully; their changed
pages were rendered and visually checked. All 57 frozen runtime/Job038 source files still match the
pre-work hashes, and generated experiment artifacts remain ignored. The saved matched-run script
matches its manifest hash; later diagnostic additions do not replace that provenance snapshot.

## 1 November: encoder closure and decision information after the retention failure

**User decision and fixed setup.** Repair + balanced is now the preferred encoder for this fixture;
broad encoder searches are closed. This is a design/research decision, not a stronger statistical
claim about Job038. Original balanced remains the decoder benchmark for continuity. Larger payloads
and full-setup comparisons with published receivers are deferred while inference matures. The current
status register and Report 8 supersede earlier instructions to begin structural scaling or more
encoder controls. Existing algebra, finite generator counterexamples and all historical evidence remain.

**Questions.** The hard frame survives exact guide discovery, W64 and tested local repairs. Is loss
of non-isotropic prior covariance responsible? More fundamentally, what part of the posterior must
a decoder approximate to make the count decision? Revisited Report 7's exact posterior/decision
contrasts, Report 9's entries F/M/N and Report 10's finite completions before changing code. The
posterior remains IID known-K AWGN with the exact count factorial, and the loss remains matched copies.

**Decision algebra, owned by Report 9.** The existing mean/collision argument sharpens from posterior
pair counts to posterior excess copies D=K-|support A|. Exact top-K mean ranking with a one-copy output
has conditional regret at most the expected excess copies on its selected words divided by K.
Averaging over the correctly specified Bayesian joint law then uses the prior expectation of D:
the bound is [K-M(1-(1-1/M)^K)]/K, or at most (K-1)/(2M). It equals .076257 percentage points at
B14/K26 and .304581 at B12/K26. This is an averaged regret allowance for **exact** means, not a
per-frame statement, a PUPE prediction or an implementation. Mean estimation/discovery errors add
their own selection term. The first factorial moment still requires K-1-user continuation evidence.

The earlier warning that small prior collision rate is insufficient remains correct **pointwise**.
A four-word orthogonal physical example at y=2*phi_1 and small AWGN makes conditional regret nearly
1/2 despite a prior averaged allowance 1/8. A second exact example gives disjoint joint laws with
identical count tails and a unique common Bayes action. Report 9 proves the risk/normalized-tail-L1
bound and its coupling interpretation. These clarify the decision target; they do not provide a
cheap omitted-tail certificate or turn joint posterior approximation into a solved problem. No
novelty claim is made for the elementary decision inequalities or classical Gaussian closure.

**Covariance discriminator.** Construct the exact prior covariance by matching equal polar characters,
including zero and repeated rows, without a payload scan. Replace only the isotropic continuation
metric by sigma²I+h*Sigma, retaining the word-dependent quadratic self-term, exact orbit weights and
physical final count tails. Its score has linear character keys and pairwise XOR keys, so an adaptive
prefix implementation is algebraically possible, but adds up to O(Nc²) groups per pattern. First
test the statistical assumption with a clearly explicit-M implementation in the existing diagnostic.

The predeclared follow-up reuses the same inspected 16 B14/K26 frames, seeds3202/3203, 4/10dB; this is
not an independent validation panel. Original balanced b6/CRC8/Nc32/n256/P256, unit word power,
rate B/n, resources, known K/noise and IID count loss are unchanged. Truth only labels the trace/output.

| Complete decision | Missed copies / 208 at 4dB | At 10dB |
|---|---:|---:|
| Isotropic explicit beam / DEC-14 | 21 | 0 |
| Exact-prior-covariance beam, W32 | 19 | 0 |
| Unit-count output from isotropic beam means | 21 | 1 |
| Unit-count output from covariance beam means | 19 | 1 |
| One-pass prior-Gaussian first-moment ranking | 121 | 104 |

Covariance changes the hard frame 18->15 errors, while another worsens 1->2. Its last compatible
prefix still disappears at depth10. The covariance differs from I/n by .08864/.08854 in relative
Frobenius norm on the two seeds. Thus isotropy is not the complete explanation, and this control
does not justify a new procedural covariance search or a broad sweep. The covariance receiver pays
13,123,584 word scores/frame, one eigendecomposition, an n*M rotation and K quadratic tables.
Three principal n*M arrays each use 33,554,432 bytes; score storage peaks at 4,194,304 bytes and
covariance/rotation use 1,048,576 bytes, plus other storage. Local .422/.404 seconds/frame are neither
a controlled historical timing comparison nor a growing-payload result. Report 11 gives complete
asymptotic time/memory accounting, including explicit dictionary construction and state bookkeeping.

**The readout and estimator are different questions.** Under each retained beam law, means and tails
give identical actions on 15/16 frames, including every failed 4dB frame. The exception is the actual
repeated-message frame seed3202/10dB/frame2: tails recover it; a one-copy action loses one copy. Its
restricted-law regret and excess-copy bound both equal 1/26. The finite sample is not an evaluation
of the averaged full-posterior theorem. The Gaussian first-moment control uses Report 9's r=1 formula
with prior-moment continuation and explicitly ranks M words; it is the first-depth covariance-guide
ranking. Its large losses expose poor inference of means, not insufficiency of exact means in the
averaged low-collision result. It pays O(n³+n²M) dense work and an M-word ranking, separately from
the cheap sparse post-hoc readout. No full-alphabet cost is hidden in a procedural claim.

**Narrowing.** Park exact-prior-covariance continuation as the primary repair. Close the tested
one-pass prior-Gaussian mean ranking for effective recovery at this load. Close near-complete joint
mass recovery as a *necessary* decision criterion, while keeping omitted-mass diagnostics useful.
Retain the multiplicity-aware tail contract, the original balanced benchmark, DEC-14, D2 and the
existing ODMA adaptation. Accurate data-conditioned marginal contrasts with competing interference
explanations are the next algebraic question. This does not close tilted/cavity/multimodal methods
as a class or authorize another family solely for coverage. Broad encoder work and full-setup
comparison are closed/deferred as requested.

**Verification and provenance.** All 73 focused regression tests pass, including direct quadratic
enumeration, exhaustive tiny posterior tails, exact covariance for zero/repeated characters, the
averaged-risk identity and both counterexamples. The CRC0 test fixture has tied waveform aliases;
independent quadratic evaluations may reorder exact ties, so the test compares state membership and
the resulting probabilities/actions. The first decision-audit run failed only while formatting a
relative input path for its provenance output; corrected it and reran successfully, without replacing
any prior artifact. New ignored outputs are under `results_covariance_2026-11-01/`, with separate
source snapshots for the receiver run and readout audit, both hash-verified. The previous discovery
and Job038 snapshots are preserved; all 57 frozen runtime/Job038 source hashes still match. No HPC
job or scheduler script was changed or submitted. The known unrelated Job037 PBS-test mismatch remains.

## 2 November: separate screening observations and competing complete explanations

**Question and fixed contract.** Does character-aware discovery retain its earlier advantage on other
observations, and is diversity of interference explanations more useful than simply widening the same
search? Keep original balanced B14/K26, b6/Nc32/CRC8/n256/P256, unit word energy, IID uniform source,
known K/noise and matched-copy count loss. No encoder, rate, power, resource or receiver-information
change. The first panel predeclared frames4–11 on seeds3201–3203 at 4/10dB: 48 observations separate
from earlier diagnostic frames, but not new codebook seeds. The index owns commands/artifact mappings.

**Screening result and counterevidence.** Character8/W32 misses 143/21 copies at 4/10dB, versus raw32
190/24 and archived DEC-14 43/0, each out of 624. However, seed3201 at 4dB worsens 31->35, and seed3202
at 10dB worsens 3->20 while seed3203 improves 20->0. Character bounds are admissible guide bounds,
not posterior pattern evidence or a uniformly better fixed-eight-pattern ordering. Retain screening
as a lead; reject the stronger explanation that replacing this ordering consistently solves discovery.

**Algebraic construction, then post-hoc discriminator.** Motivated by those complementary failures,
retain both screens' final complete count states. Deduplicate their union and normalize the physical
IID posterior weight, including K!/product(a!), once per unique multiset. Allocate count tails from
that law. Report 11 owns the formula and cost. This is the exact posterior conditioned on the union,
with omitted mass uncertified; no mixture coefficient, importance weight or truth-dependent choice.
It preserves full-word association and multiplicities within retained states, discarding all other
states. Neither realized-loss monotonicity nor full-posterior accuracy follows from adding states.

Compare pooled raw+character W32 against raw W64 on the same 48 observations. Pooling was chosen after
seeing screening results: it is explicitly post-hoc, not an independent validation. Missed copies are
126/3 pooled versus 163/13 wide. Pool errors by seed are 21/48/57 at 4dB and 1/2/0 at 10dB; the result
improves on raw32 on every seed at 4dB, but still trails explicit DEC-14 substantially there. It is
worse than the better component's realized loss on two 4dB frames, so this is not an oracle component
selector. Character W64 is untested; no optimal budget allocation claim follows. Archived DEC-32,
D2 and the native ODMA adaptation miss 186/15, 266/83 and 431/341 respectively on this panel. Input
hashes match; every pooled raw/character component replays its reference decision (96 checks).

**Costs and scope.** Both complete searches are charged. Pool/wide use 1602/1593 contexts,
410112/407808 pattern evaluations and 12816/12744 basis builds; wide has only 56 candidates at its
first depth, making work nearly rather than exactly matched. Union sizes are 33–64 states. New union
waveform cache bytes are 106496–301056; component caches use 6199296–11915264, with sequential peak
rather than sum, plus retained metadata, model and search arrays/object overhead. Report 11 accounts
for union deduplication, physical scoring, re-encoding and sparse tails in addition to both searches.
Local mean seconds are 1.401/1.483 pooled versus 1.242/1.282 wide: no speedup is claimed. Avoiding an
M-word dictionary does not remove repeated P-pattern scans or establish bounded cost as payload grows.

**Assessment and narrowing.** The observed raw32-to-DEC14 gap closes by 43.5%/87.5% under pooling,
descriptively on this panel. Keep it as a focused construction within the existing bounded-state
approach, without a new DEC family or campaign default. It gives concrete evidence for partial gap
closure, while the remaining low-SNR gap and post-hoc scope prevent stronger claims. The completed
campaign remains DEC-14 6.030/.341% versus DEC-32 30.198/3.135%, at 768 frames per SNR; selected small
panels must not replace it. The next question is economical retention of competing data-conditioned
explanations, with held-out observations before promotion, rather than more unmotivated families.

No present bound establishes a tractable-specific accuracy ceiling. Exact exponential formulas are
not computational lower bounds on every approximation. The measured one-slot basin, failed pair
repairs and finite-budget misses close specific explanations, not all inference mechanisms. The
decision-information algebra also rules out requiring near-complete joint posterior mass. Conversely,
none of this proves polynomial-time recovery or that the full explicit-receiver gap can be closed.
Keep prior-covariance-only continuation parked and the tested one-pass prior-Gaussian mean control
closed; retain the original balanced benchmark and multiplicity-tail contract. Encoder work stays
closed with repair + balanced selected. Published full-setup comparisons remain deferred as requested.

**Provenance.** Both new runs have manifests, start/end runtime/source guards, immutable diagnostic
source snapshots and complete per-frame records under ignored output directories. The separate
screening run has 48 records and pooling/wide comparison 96. No HPC work was submitted or changed.

**Final checks.** All 74 tests across the eight focused tractable/execution/harness/pair/importance/
signature/posterior/metric suites pass. Compilation and `git diff --check` pass. Reports 8, 9 and 11
compile without remaining warnings; changed pages were rendered and visually checked. All 57 frozen
runtime/Job038 files match pre-work hashes, both new source snapshots match their manifests, completion
counts agree and comparison-input hashes verify. Generated results remain ignored. No local decoder
job is running at handover; live cluster status remains unverified after the previously recorded SSH
failure. The known unrelated Job037 PBS-test mismatch is preserved, not included in the passing suite.

## 2 November, continued: principled continuation, discrete corrections and residual conditioning

**Steering and question.** The user asks for a principled algebraic construction rather than pooling
qualified search outcomes. Pooling is now a reference/parked main direction. Re-read the exact
Report-7 residual posterior, Report-9 F/M/N/Q and the corresponding Report-10 interfaces. Keep the
fixed original balanced decoder benchmark and all encoder/job decisions. No local decoder process
was active at the start; current files and provenance were inspected rather than assuming the handover.

For an unordered prefix of d labeled IID slots, the exact marginal weight is
`d!/product(a!)*L_(K-d)(y-Phi*a)` up to depth-common factors. The missing computation is the
future *evidence*, not the best completion. The smallest structured refinement of Gaussian
continuation is to retain one future message exactly. Report 9 now owns the positive hierarchy
`L_h^[q]=T^q S^(h-q)g`, where T is exact one-word convolution and S its moment-matched Gaussian
counterpart. It retains q complete future messages, with repetitions, while Gaussianizing h-q.
Both endpoints are exact; likelihood smoothing is consumed once. The signed convolution-defect
identity telescopes exactly. Uniform defect bounds would control the remainder, but observing
small local corrections does not provide them. This reuses the existing residual/character algebra,
with no novelty claim or new decoder ID.

**A discriminator before a new receiver.** Replay the original explicit beam to its first compatible
prefix loss in each of the four inspected failed frames. Freeze its32 parents and take its top256
isotropic children plus *every* compatible child of those parents. Truth labels and injects diagnostic
candidates: this is oracle-labelled, not a receiver. Compare the same panels under isotropic,
exact-prior-covariance Gaussian and one-discrete/exact-covariance continuation. Original balanced
B14/K26/b6/Nc32/CRC8/n256/P256, IID source, unit power, known K/noise and count loss stay fixed.

| Seed/frame at4dB | Cut / h | Panel | Best compatible ranks: isotropic / covariance / one discrete |
|---|---:|---:|---:|
| 3202/1 | 9 / 17 | 269 | 86 / 63 / 55 |
| 3202/2 | 10 / 16 | 268 | 40 / 37 / 37 |
| 3203/0 | 13 / 13 | 297 | 36 / 25 / 19 |
| 3203/3 | 7 / 19 | 289 | 34 / 44 / 25 |

On the hard cut the best compatible child is .121666 log units below the32nd incompatible one.
All compatible children of the frozen parents were included, so enlarging the competitor set cannot
repair this particular ranking. Conversely apparent survival in a restricted panel is not a
full-alphabet result. Each panel costs 4.39–4.87M explicit future-word scores, plus 3.16–6.31M replay
scores; a 32MiB dictionary and 4MiB query batch are only part of its storage. Report 9 gives complete
O(n³+n²M+Rn²+RnM) query accounting. Local .17-second panels do not establish scalable performance.

**What one exact future user restores.** All cumulants above order2 scale as q for the hybrid sum,
versus h for the actual sum. Thus q=1 restores only1/h of them. This suggests accumulating the
correction, but the exact source-mixture derivative is `h*(L_h^[1]-G_h)`: its first-order extrapolation
`h*L_h^[1]-(h-1)*G_h` is signed. It is nonpositive on 0/269, 71/268, 113/297 and 54/289 panel states.
A separate scalar physical counterexample X in{-1,1}, h2, sigma²=.1, r6 gives -3.78390e-5.
Close that unmodified response as a positive likelihood provider; clipping/exponentiation does not
inherit the derivation. An independent two-dimensional, unit-energy four-word example also shows
q1 can reverse a residual ordering that q0 gets right. No monotone hierarchy-performance claim survives.

The existing character product algebra gives a useful inexpensive diagnostic: group the coefficients
of t'(X-mu), square by XOR convolution, and read the second, third and fourth moments by character
orthogonality. O(P*D²) work and O(min(D²,2^b)) streamed working keys suffice per direction; no M-word
scan is required. The selected fixture fills64 keys, and direct full-alphabet checks agree within9e-19.
Tiny tests also cover zero and repeated character rows. This is a moment operation, not a likelihood,
normalization, discovery mechanism or count receiver. Under nonuniform tilt the uniform-orthogonality
shortcut no longer applies. Park one unconditioned discrete user as the primary repair, not the whole
positive hierarchy or all conditional approximations.

**Condition all remaining users, using an existing exact identity.** The failure suggests comparing
prior-centered closure with residual-conditioned reference laws. Entry N's change of measure is exact
for every theta; minimize its strongly convex log prefactor using the exact finite one-word partition,
then evaluate its Gaussian continuation with the determinant and physical change-of-measure factor.
Also retain one discrete user under that same nonuniform law. These are evidence-query approximations,
not DEC-02's product posterior readout. No truth enters the query calculation itself.

First inspect all17 compatible hard-cut children against the32 strongest covariance-incompatible
competitors. Per-query tilt retains all17 in its top32. Then expand to the entire saved268-candidate
panel: the tilted Gaussian keeps14 compatible children and the tilted one-discrete closure15.
Both rank a compatible child first; margins over the32nd incompatible state are4.62072/4.94153.
This is substantially stronger mechanism evidence than the unconditioned q1 correction. It remains
selected, oracle-labelled, partial-candidate inference evidence, not full-message recovery.

The full panel consumes10,630 explicit partition evaluations, 268 covariance/closure computations and
40.48 local seconds. All optimizations terminate successfully; max gradient infinity norm1.49e-6.
Exact Jensen/tilt likelihood bounds are still545–548 log units apart, so no ordering certificate follows.
Cost is O(R*(L*n*M+n²*M+n³)) plus dictionary generation, with O(n*M+n²+M) working arrays for streamed
queries. This retains explicit M and cannot be presented as the tractable answer. The next question
is whether residual conditioning can be shared/reused without losing its decisive information.

**A complete low-reuse-cost control.** Before inventing adaptive machinery, fit a single theta at the
full observation with h=K; freeze its tilted mean/covariance and retain the exact change-of-measure
factors in every beam score. Report 11 owns the formula. A global reference assigns one approximate
score per multiset, independent of the discovery parent. At h0 the theta terms cancel exactly; the
final state weights and count-tail decision use the physical posterior. This extends the existing
explicit covariance-beam diagnostic, preserving `run(scenario, **params) -> (counts, meta)` semantics.

On the same16 inspected frames, the complete fixed-root W32 receiver misses19/0 copies at4/10dB out
of208, compared with DEC-14 21/0 and prior covariance19/0. The hard frame improves18->11 and its
last compatible prefix survives to depth10, then disappears at11. Other frames acquire new errors;
there is no reliable aggregate superiority over the covariance control. All10dB frames, including
the repeated-message observation, are recovered. Setup uses48–59/98–134 full partition evaluations
at4/10dB, tilted dense covariance, then the existing13,123,584 explicit child scores/frame. Local
means .527/.654 seconds are not controlled historical speed comparisons. Record all setup, rotation,
score, waveform and state storage; no hidden full-alphabet operation is called procedural.

**Narrowing.** Keep the positive hierarchy as an algebraic reference, park the one-discrete prior
shortcut, close the unmodified signed response, and retain fixed-root tilting as a reference rather
than the main remedy. Residual-specific continuation conditioning is the active, principled lead;
its exact source transformation is established, while useful approximation, economical partition
queries, context reuse and complete count recovery remain separate unresolved requirements. Existing
character screening remains a local reference primitive. No new family or broad sweep is scheduled.
Encoder work stays closed and the original balanced benchmark remains fixed. No novelty, full-setup
published-method or general tractable-accuracy-ceiling claim is made.

**Artifacts and execution.** Completed cut/response/tilt records and immutable source snapshots are
in ignored `results_continuation_2026-11-02_checked/`; fixed-root receiver records are in
`results_root_tilt_2026-11-02/`. The initial unsuffixed continuation attempt stopped on a NumPy-int
JSON serialization bug before recording a complete frame; it is preserved as an incomplete attempt.
After explicit integer conversion, the checked run completed. Manifests precede runs, start/end
runtime/source guards remain, and snapshots preserve each earlier implementation as later diagnostics
are added. No scheduler, campaign runtime, encoder or job source was changed or submitted.

**Final verification.** All80 focused tests pass across the tractable decoder, execution, harness,
pair-proposal, importance, signature-job, posterior and PUPE suites. Edited Python files compile and
`git diff --check` passes. Reports9/11 compile without warnings; the changed PDF pages were rendered
and visually checked. All57 unique frozen runtime/Job038 files still match the archived hashes.
Generated diagnostic outputs remain ignored by git. Existing unrelated edits are preserved; no
cluster job was submitted, cancelled or modified, and live scheduler status remains unverified.

## 2 November, continued: rare source repetitions and the inner conditioned partition

**Question and scope.** The user asks whether the eventual large message alphabet, such as B100,
permits simplifications that are obscured by the small fixture. Re-read AGENTS, handover/register,
experiment index and Report7/9/10/11 posterior/continuation material. Checked current dirty state,
local processes and saved source/input provenance; no local decoder process was active before this
work. No scheduler action or larger-payload receiver run is authorized by the algebraic comparison.
Keep the original balanced decoder benchmark and closed encoder work; preserve earlier edits.

**A supported simplification, with the right source and loss.** Report9 Entry M already proves that
selecting one copy of the K largest exact posterior means has averaged excess matching loss at most
E[excess copies]/K <= (K-1)/(2M), under correctly specified IID uniform messages. At B100 this is
9.861e-30 for K26 or3.940e-28 for K1000, in fractional loss. These are source-law illustrations, not
channel feasibility or recovery results. Retain the IID posterior rather than introducing exclusion
machinery merely to force a distinct source. The simplified action needs no higher count tails, but
its exact means still need (K-1)-user residual evidence and full-message discovery. Approximate-mean
selection error is separate. The current fixture keeps multiplicity outputs and metrics unchanged.

Extend the bound to nonuniform IID probabilities pi: [K-sum_w(1-(1-pi_w)^K)]/K, bounded by
(K-1)/2*sum pi_w^2. Thus B alone is not enough for a concentrated source. Report9 also sharpens the
distinct-target comparison: the exact distinct Bayes rule has conditional excess loss at most the
posterior any-repeat probability, hence averaged excess at most its prior probability. This follows
from the posterior mixture, not a pointwise replacement by the prior probability. The exact-mean
one-copy bound is usually sharper and keeps the original source.

**Do not confuse collisions.** At B12/B14 K26, any full-message repetition has probability
.076432/.019651; the per-copy mean-action bounds are much smaller. At P256/K26, any shared placement
pattern has probability .731235 and expected equal-pattern pairs1.26953. Increasing payload bits
at fixed P does not change these values. Even distinct messages interfere through overlap. The
independent-support formula Nc^2/n gives4 for32/256 and8.738 for512/30000; it is not a bank-specific
measurement. Any later comparison must state Bp/Bc/P, polar/CRC/rate matching, Nc/n/K, source and
noise/energy conventions. At unit word energy, fixed Eb/N0 implies sigma²=1/[2B(Eb/N0)]; rate and
physical noise do not remain fixed just because the same dB label is used. No such receiver comparison
is run here, and broad encoder searches remain closed.

**An exact obstruction to a different proposed shortcut.** For a uniform allowed alphabet S, its
distinct h-user tilt MGF equals psi(theta)^h * Pr_q^h(no repeat) / Pr_uniform^h(no repeat), with
q(w) proportional to exp(theta'phi(w)). The nonuniform numerator cannot be discarded using the original
source's collision rate. A known K-word-set posterior is an even simpler counterexample: its exact
symmetric slot marginals are uniform on that set, but their product repeats with probability
1-K!/K^K although the actual posterior never repeats. This is .90625 at K4, independent of the ambient
alphabet size. Close the implication from rare repeats to independent/distinct conditioned slots;
do not close the exact IID tilt identity or all conditioned approximations.

**Three selected current-fixture queries.** Before running, select the best tilted-Gaussian compatible
child, best incompatible child and most diffuse fitted reference from the saved268-candidate hard
cut. This uses inspected scores/truth labels: oracle-selected local inference diagnostics, not receiver
decisions. Original B14/K26/b6/Nc32/CRC8/n256/P256, IID/known K/noise/count loss, archived encoder and
observation remain fixed. Each has h16. Tilted effective alphabets152.47/188.07/251.65 have exact
reference-law repeat probabilities .534616/.464673/.377048, versus uniform .00729976; pattern-repeat
probabilities .744150/.741444/.633859. These are NOT posterior collision estimates. Each exact
repeat calculation takes262,144 positive elementary-symmetric updates, O(Mh) time/O(h) extra memory
after supplying M probabilities. Fitting still takes37–44 full-M partition evaluations and dense moments.

**A precise inner operation, then a cost discriminator.** Extend the existing character-prefix code:
within each full-cover cell, write score a0+sum a_g chi_g, group zero/repeated keys, and bound its
uniform exponential mean between exp(a0) and exp(a0)*cosh(sum|a_g|). If the active keys are independent,
both bounds equal exp(a0)*product cosh(a_g). Jensen and the exponential chord prove the inequalities;
child intervals are nested, so refinement raises the global lower sum and lowers the upper sum.
Sum with original cell masses, keeping every pattern covered. Split the largest absolute mass gap.
No individual payload word is generated and no shortlist is relabelled a partition. A cap leaves its
actual unresolved interval. The current code evaluates the algebra in float64, not directed rounding.

At h16, log-partition widths1/16 and.1/16 bound only the log-prefactor widths1 and.1. The three
queries need9,582/9,758/9,624 created cells at the looser tolerance and12,168/12,356/12,008 at the
tighter. All six intervals contain the explicit sum and meet their requested numerical widths.
Tight runs still have4,342–4,622 exact terminal cells plus1,684–1,790 unresolved cells. Peak frontier
2,640–2,697, coefficient keys16,232–16,288; roots, exact-cell totals, heap/key overhead and model
storage are additional. Charge O(PNc+ND²+NlogN) conservative key/arithmetic work, bit length in GF(2)
operations, and O(PD+frontier*D+exact_cells+n) working scalar/key storage beyond the model. N can
be O(P*2^b). The fit/check dictionary separately costs32MiB plus other fit arrays. Local .046–.071s
is not evidence of payload scaling or a historical speed comparison.

This only bounds psi: no nonuniform mean/covariance, determinant, optimization-gradient or Gaussian-
closure accuracy follows. The Jensen lower masses are not pointwise lower word weights; normalizing
them does not supply a coherent tilted law. Repeating this tree per residual, with marked queries,
has not demonstrated savings. Keep full-cover contraction as a reference and park this plain
per-query version as the primary implementation. Retain stronger independent-block contractions and
conditioned partition/moment reuse as focused possibilities, without another family or broad sweep.

**Structural checks and limits.** Independent tests enumerate tiny nonuniform injective tuples,
verify the distinct-tilt identity and dependence counterexample, compare cell/full-cover bounds with
enumeration, check unfinished caps, and exactly integrate100 independent keys without a payload scan.
The actual local generator has28 nonzero grouped keys/rank6; basis-only larger-generator checks give
511/rank87 and511/rank88. Distinct rows do not imply independent characters. These checks use only
basis encodings, not2^b words, and inherit the recorded local-versus-published encoder caveats.

**Artifacts and status.** Ignored `results_partition_collision_2026-11-02/` contains a pre-run manifest,
immutable diagnostic source, three query records and completion summary. Input hashes include the
archived encoder/observation and both prior diagnostic panels; start/end runtime, script and input
checks pass. No original artifact is overwritten. Large-alphabet exact-mean targeting is retained with
its averaged count-loss allowance. Residual-conditioned continuation remains active; plain full-cover
per-query partition refinement is reference/parked; the rare-repeat-to-independent-slot implication is
closed. These results neither close all tractable approximation routes nor establish a recovery ceiling.

**Verification.** All85 tests pass across the eight focused tractable/execution/harness/pair/importance/
signature/posterior/metric suites. The additional finite-channel test independently checks nonuniform
mean-action and distinct-target regret bounds. Edited Python files compile and `git diff --check`
passes. Reports9/11 compile without warnings; all changed pages and adjacent transitions were rendered
and visually checked. All57 frozen runtime/Job038 hashes remain unchanged. The new source snapshot,
input hashes and three-record completion count verify, and generated outputs remain ignored. No
local diagnostic remains running; no cluster job was submitted, cancelled or altered. Live cluster
status is not established by this local audit. The pre-existing unrelated PBS-test mismatch is preserved.

## 2 November, continued: decision contrasts before absolute continuation accuracy

**Direction.** The user renews the algebra-first request: seek a mathematical mechanism that removes
computation while controlling the final decision, rather than another heuristic beam variant. Read
the current state and the relevant exact/approximate/tractable derivations. Preserve the original
balanced decoder reference, selected fixture repair, IID source, known K/noise and count loss. Broad
encoder work remains closed. This pass changes no production decoder, campaign or scheduler file.

**First deduction: error should be measured in comparisons.** Write L_h(r) for the prior expectation
of exp(-||r-S_h||²/(2v)), with v=sigma², rather than the unnormalized H_h=M^h L_h. For the uniform IID
source, m_w=E[A_w|y]=(K/M)L_(K-1)(y-phi_w)/L_K(y). Thus m=K*softmax(s), where
s_w=log L_(K-1)(y-phi_w). If estimated scores have full-alphabet error oscillation Omega, the
one-copy top-K action has conditional excess count loss at most E[D(A)|y]/K+tanh(Omega/2), capped1.
Pair the equally sized true/estimated selection differences: their total mean masses a,b satisfy
a<=exp(Omega)*b and a+b<=K. The original optimistic-mean/count argument supplies the repeat term.
Common score error cancels regardless of its size. Source averaging replaces the repeat term by
at most (K-1)/(2M), not pointwise. The same selection bound holds if every selected/unselected
exchange has log-mean deficit at most epsilon. On a shortlist C, add sum_(w outside C)m_w/K;
candidate discovery is not hidden by the comparison simplification. These are sufficient guarantees,
not statements that every useful decoder must certify every exact mean.

**Second deduction: an exact midpoint cancellation.** For x=phi_u,z=phi_w, let d=x-z,
r=y-(x+z)/2 and Q_r be the exact h=K-1 user law reweighted by its Gaussian likelihood at r.
Let mu=E_Q S_h and Z=d'(S_h-mu)/(2v). Completing squares gives

    log L_h(y-x)-log L_h(y-z)
      = d'(r-mu)/v + log E_Q exp(-Z) - log E_Q exp(Z).

The even part of the scalar log MGF cancels exactly. A symmetric centered projected law needs no
odd correction even if strongly non-Gaussian. No infinite cumulant series is assumed. However the
midpoint mean is conditional on a full multiuser observation: it is not the prior mean or a one-user
exponentially tilted mean. The classical Gaussian score and normalizer-ratio path identities are
credited to Efron and Gelman–Meng in Report9; no broad novelty claim is made.

**Finite controls.** Jensen and |sinh(t)-t|<=|t|³ cosh(t)/6 bound the odd correction by
E_Q[|Z|³ cosh(Z)]/3. Alternatively integrate f(t)=E_(Q_(r+td))[d'S] on [-1/2,1/2]. Its second
derivative is the projected conditional third cumulant divided by v², so midpoint quadrature bounds
the contrast error by sup_t |kappa3_t|/(24v³). A support span Delta gives Delta³/(96v³).
Under IID sums, Delta=h times the one-word projected span. Grouped-character constant +/- absolute
coefficient sums bound that span without a payload scan, at O(PNc) arithmetic per supplied direction
after grouping. Pattern growth, bit/key costs and the conditioned mean remain charged. At fixed
unit energy and Eb/N0, v=1/(2B*EbN0), so this range bound can worsen as B³ if the span does not shrink.
Large-B full-message collision relief is not an inference-accuracy mechanism.

**Physical obstruction.** Two eight-word unit-energy codes in R³ share the query words +/-e1 and
the same zero conditioned mean and covariance diag(.49,.30,.21). Reflect the first coordinate of
the remaining six words only. At K2,y0,v.3 their h1 midpoint laws are uniform, yet the exact log
contrasts are -.288792596955 and +.288792596955; both linear estimates vanish. Report9 gives all
vectors. This is a generic physical control, not the fixed polar encoder or a complexity lower bound.
It closes the unconditional assertion that exact conditioned first/second moments suffice.

**Independent checks and finite polar discriminator.** Add the isolated
`tests/polar_decision_contrast_checks.py`: seven tests verify normalized continuations against exact
count means, midpoint identity against endpoint enumeration and independent numerical path integration,
both remainder bounds, non-Gaussian symmetry, the physical counterexample, exchange/shortlist/count
regret and character support bounds. The audited fixture is the existing balanced B4/P4/b2/CRC4/Nc8/
n12 reference with placement3217, K3 and uniform IID sampling. Four truth/noise draws (RNG9100–9103)
are paired across variances .05/.3/1, hence12 observations of four paired draws. Repeated messages
are permitted and occur. Every query enumerates136 h2 count states with correct multinomial weights.

Each variance has480 pair comparisons and156 exact top-three boundary exchanges. Supplying the
exact midpoint mean but dropping the odd correction reverses29/1/0 comparisons and8/1/0 boundary
exchanges, respectively. Maximum absolute log errors are11.007751/.316237/.010658. Taking the minimum
of the exact-law weighted cubic and exact-span bounds certifies159/407/479 signs, including48/137/156
boundary signs. Exact support spans alone certify0/2/296; conservative character spans certify0/2/294.
Every sign control still has an oracle conditioned mean. All1,440 midpoint identities/remainder
bounds pass and all certified signs agree with direct enumeration in float64. These are numerical
checks of proven finite inequalities, not directed-rounding certificates or PUPE estimates.

**Cost and conclusion.** Each observation uses120 pair-specific conditioned laws,16 continuation
scores and two endpoint sums/pair for validation. Exact conditioning still visits
binomial(M+h-1,h) states, and checking all selected/unselected comparisons can cost K(M-K).
No matrix-free implementation or B100 decoding claim follows. This is useful narrowing: a future
approximation can target shared conditioned projected means and odd corrections, instead of matching
the whole law or an absolute normalizer. But the cheap character remainder alone is inadequate on
the lowest-noise tiny examples. The next derivation must supply a reusable conditional provider or a
bank-specific bound on the odd term, charge discovery, and connect its errors to the exchange bound.
Do not substitute prior cumulants, an independent tilted reference or a Gaussian without that step.
Residual-specific tilt remains a reference diagnostic and possible provider, not a selected solution.

**Artifacts and verification.** The existing experiment index owns commands. Ignored
`results/polar_decision_contrasts_2026-11-02/checks_v2.json` and adjacent source snapshot retain
fixture/source/dependency hashes, RNG seeds and truth draws; the first `checks.json` is retained.
The v2 source hash is29d5845e1e523532d23463313096214375bec1beed40f5854748bfa34943133f.
All34 tests pass across decision-contrast, posterior, exact-inference and PUPE-metric suites; the
new Python file compiles and `git diff --check` passes. Reports9/11 sources compile in both the
desktop compiler and latexmk, without warnings in the final terminal logs. PDF builds are in the
ignored `pdf_build/` subdirectory. Visual verification stopped after two environment failures
(PyMuPDF unavailable, then pdftotext unavailable), following AGENTS.md; tracked PDFs were not replaced.
The current-state page explicitly identifies sources as current for this follow-up. No cluster
action, new decoder ID, production change or paper-scale recovery experiment was performed.

## 2 November, continued: shared tagged-user law and reciprocal-count correction

**Question and scope.** The user confirms that the comparison/conditional-law ideas are the right
direction and asks to continue. Seek a shared calculation instead of a different midpoint posterior
for every pair. Read the current derivation and existing exact reweighting/character identities to
avoid relabelling an existing prior-moment approximation. Keep the original balanced encoder and
the IID known-K/noise count contract. No production decoder, campaign, scheduler or encoder file changes.

**One common conditional law.** Fix a nonempty receiver-supplied complete-message set C. Let U be
the K-1 remaining labeled IID words, each still ranging over the full alphabet, and write r=y-sum_U phi.
For c in C set g_c(U)=exp(-||r-phi_c||²/(2v)), G_C=sum_C g_c and rho_c=g_c/G_C. Then
Q_C(U) is proportional to pi_h(U)G_C(U), and E_Q rho_c=m_c/sum_C m. This follows directly by cancelling
G_C in the expectation. Thus one shared law gives all original posterior-mean comparisons in C,
through bounded responsibilities. It integrates candidate likelihoods exactly, including the effects
isolated by the midpoint odd term. It is not an independent tilted law, and restricting every
nuisance word to C changes the target. A target density is now explicitly evaluable at a supplied
state; useful sampling has not been assumed or proved.

For top-K mean selection within C, bounded action features F_T=sum_(c in T)rho_c give selection
regret at most2*beta_C*epsilon when every action expectation is within epsilon. Add omitted mean mass
alpha_C=1-beta_C and the earlier conditional repeat allowance. Exact independent Q_C samples give
the stated Hoeffding/union bound with log binomial(|C|,K), but finite correlated chains do not inherit
it automatically. This is a readout/error statement, not an independent-sample oracle.

**Exchangeability gives an exact count correction.** Given full counts a, a uniformly tagged user
lies in C with probability a_C/K. Therefore the raw tagged construction induces count law
P_tag(a)=a_C P_y(a)/E_y A_C. Correct by1/a_C. Since the tag itself always belongs to C,
a_C=b_C(U)+1 regardless of which c is drawn. The corrected nuisance target is therefore

    Qbar_C(U) proportional to pi_h(U) G_C(U) / [b_C(U)+1].

Drawing the tag from rho after U~Qbar_C gives exactly P_y(a | a_C>0). This is a statement about the
full count vector; the corrected labeled joint representation need not be exchangeable in the tag.
Alternatively thin raw tagged draws with acceptance1/(b_C+1), which is in[1/K,1]. That costs at mostK
supplied draws per retained draw, but creates no independence. Direct corrected MH avoids thinning.
Conditional tails are E_Qbar[1{b_w>=j}+1{b_w=j-1}rho_w], with rho_w=0 outside C. Output words can lie
outside C, and repeated copies survive exactly. With C equal to the entire alphabet, the correction
is constant1/K and the original count posterior is recovered.

**A weaker discovery event, with an honest error allowance.** Let E_C mean that at least one
transmitted word belongs to C. The exact conditional count Bayes action has excess original loss
at most delta_C(y)=P(E_C^c|y), by the posterior mixture. If C is a function of y, averaging bounds
excess loss by the probability that this candidate rule misses every transmitted word. It does not
require all transmitted words to be in C. Additional conditional decision regret xi contributes
(1-delta_C)*xi; a TV-eta shared-law approximation yields xi<=2eta after the exact tag/readout kernel.
No one-copy action or small collision assumption is required. This does not compute delta_C cheaply;
a truth hit on an inspected frame is not a posterior certificate. Freeze C during sampling unless
target adaptation is explicitly accounted for.

**A specific transition improvement.** For corrected component weights
gamma_c(U)=pi_h(U)g_c(U)/(b_C+1), compare two kernels on the same nuisance state space using the same
tag-independent proposal q. A refreshed-tag kernel first draws c from rho(U), then performs MH
holding that tag fixed. Its off-diagonal flow is sum_c min(gamma_c(U)q(U'|U),gamma_c(U')q(U|U')).
The marginal kernel takes the minimum after summing over c. The latter is at least as large, so the
marginal kernel dominates off diagonal and both obey detailed balance with Qbar_C. The same proof
holds for the uncorrected Q_C. Dirichlet-form ordering implies no smaller lazy finite-state spectral
gap. This is per proposal, not per second; q must be identical and tag-independent. It does not
compare arbitrary DEC-32 proposals or different initializations.

Collapsing and marginal/auxiliary ordering are established: primary sources checked include Liu1994
and Titsias–Papaspiliopoulos2018 (arXiv1610.09641). Their references are in Report9. The count
correction and source-specific error/cost account are derived explicitly here; no broad novelty
claim is made. Partially collapsed updates are implemented through their explicit target density,
not by mixing incompatible conditionals from separate targets.

**Constructible cost.** Under unit word energy,
log G_C=-(||r||²+1)/(2v)+logsumexp_(c in C)(r'phi_c/v). The common norm cancels in rho, but dropping
it in nuisance-state MH is incorrect. Add -log(b_C+1) for the corrected target. After caching |C|
sparse codewords, a one-slot proposal requires O(|C|Nc) target work plus polar encoding, proposal and
reverse-density evaluation. Sparse residual/norm changes touch at most2Nc positions. Cache membership
in C to update b_C. Storage is O(n+(|C|+K-1)Nc) plus IDs and the procedural model/bank. No full-M scan
or polar partition is required for this supplied-state operation. Sparse tails require K-1 base
increments and |C| fractional next-tail increments per sample. Candidate construction, initialization,
discovery through nuisance states and the number of useful transitions remain charged.

**Independent finite checks.** Add ten tests to the existing decision-contrast module (17 total).
They compare original means with the shared-law responsibilities; expose the all-users-in-C and
uncorrected-count shortcuts; verify size bias and reciprocal-count tails for K1/2/3; verify the all-miss
regret inequality; test symmetric/asymmetric proposal balance, off-diagonal ordering and singleton
equality; compare sparse physical scores; and check a surviving three-user barrier. Exact count laws
are enumerated independently from the labeled nuisance laws.

The paired audit reuses four tiny balanced B4/P4/b2/CRC4/Nc8/n12/K3 truth/noise draws at variances
.05/.3/1. C is either all16 words or the fixed eight even IDs, without truth-based selection. Each
of24 cases enumerates256 ordered nuisance states and exact256x256 kernels for raw/corrected targets.
Mean-ratio error is at most5.6e-16, corrected-tail error6.7e-16. In corrected chains, averaged
stationary move probabilities (refreshed -> marginal) are .015054->.077023, .214053->.269542,
.489300->.510239 for full C and .008823->.019061, .210383->.243465, .493956->.510188 for eight words.
These exclude self-proposals. Marginal/refreshed lazy-gap ratios for full C at variance.05 span
1.84–5447.84, with the largest relative to a particularly slow comparator; this is no wall-clock or
PUPE speedup. Marginal MH evaluates all candidate factors at proposed states, the refreshed comparator
its chosen tag. For even-ID C, all-miss posterior probabilities range from below1e-6 to.140155;
thinning acceptance spans.333422–.999644. All quantities here use explicit reference enumeration.

**A surviving barrier.** Take two equilateral triangles of unit vectors at angles0/120/240 and
30/150/270 degrees, K3,y0 and full C. The two zero-sum triples produce two disjoint six-state
nuisance components at zero energy. A one-slot nuisance change cannot cross between them without
positive energy, even with the tag integrated. The marginal lazy gap tends to zero as v->0.
Exact matrix estimates at v=.3/.1/.03/.01 are .08652/.06551/.003788/5.0633e-7. At.01 the cut bound
is1.0127e-6; the refreshed gap is below2e-12 numerical resolution, not negative. This is a generic
physical mixing obstruction, not a fixed-polar impossibility or a PUPE failure certificate: symmetric
equal-sum modes can admit tied optimal decisions. It preserves the distinction between mixing and
decision accuracy and warns against expecting one marginalized tag to remove every higher-order barrier.

**Result and next gate.** Retain the shared tagged law and exact count correction as an active
construction. The next focused discriminator is the existing hard frame with a frozen receiver-generated
C and a charged common proposal: does integrating one tag materially change its measured barrier?
No new receiver family or campaign default is selected, and no B100 recovery result is asserted.

**Provenance and verification.** Ignored `results/polar_tagged_comparisons_2026-11-02/checks_v2.json`
has24 polar cases, four barrier cases, source/dependency/fixture hashes, RNG seeds and truth draws;
adjacent `checks_v2.py` is immutable. Its SHA256 is
fb2275711f06cf81bfd198bcea8a2ca64fd08a721bcd4fbcde17cbc2989fc06b. The first `checks.json` and the prior
midpoint artifacts are retained. All44 tests pass across decision-contrast/posterior/exact-inference/
PUPE-metric suites. The file compiles, source/snapshot and all six dependency hashes verify, and
`git diff --check` passes. Reports9/11 sources compile successfully in the desktop compiler. This pass
does not retry the previously blocked PDF visual workflow; sources remain current and tracked PDFs
retain their earlier revision, as stated on the current-state page. No cluster actions were taken.

## 3 November: distinguish tagged movement from exits to different count explanations

**User request and scope.** Explain where shared tagged marginalization helps the decoder and its
likely scaling effect, then continue the next algebraic discriminator. It acts in joint interference
inference, between candidate discovery and count-tail readout. Summing one user over a supplied C
removes a temporary hard commitment and gives an exact evaluable conditional target, with the
reciprocal-count correction preserving multiplicities. Work per supplied step is O(|C|Nc), plus
encoding/proposal/reverse-density work, without a full2^B alphabet sum. Candidate construction,
initialization and the number of useful steps remain the tractability questions. This pass completes
the previously specified hard-frame test; no production decoder or campaign changes.

**Local flow identity.** For one nuisance edge write A_c=gamma_c(U)q(U'|U) and
B_c=gamma_c(U')q(U|U'). The marginal-minus-refreshed unnormalized flow is

    [sum_c |A_c-B_c| - |sum_c(A_c-B_c)|] / 2.

Marginalization helps where tag components prefer opposing directions. This does not say whether
the accepted movement changes the count explanation. For a distinct K-word anchor a contained in C,
define A_a to include every ordered state obtained by deleting one anchor word. Replacing a nuisance
word by the missing word rotates the tag and can reconstruct exactly a; every other nonself replacement
exits A_a. Fixed independence word proposals allow exact aggregation over nuisance permutations.
The K omission-state weights are proportional to G_C/(b_C+1).

**An exit and decision discriminator.** Let e_a be the target-conditional average probability of
exiting A_a in one proposal. The indicator Dirichlet bound gives lazy gap <=e_a/[2(1-Qbar(A_a))].
If all row exit probabilities are <=e_max, every initial state in A_a has expected first-exit time
at least1/e_max and survival probability at least(1-e_max)^t. These are local statements, not
estimates of complete decoding time. Standard conductance/variational context is credited to
Levin–Peres in Report9; the specialized finite calculation is given explicitly.

If the tag reconstructs a with probability at least p_*>1/2 at every state in A_a, any mixture
confined there assigns all K tails selected by a at least p_* and all other tails at most1-p_*.
Its exact count-tail action is uniquely a, including readout from any finite confined trace using
exact tag responsibilities. With outside mixture weight epsilon, (1-epsilon)p_*>1/2 still forces
the same action. This bridges a specific mixing obstruction to decision failure without assuming
that different modes necessarily have different Bayes actions.

For a diagnostic competing count vector t with a candidate hit and at least two replacement copies
separating it from a, its tagged representations are disjoint from A_a. Their total unnormalized
weight, omitting the common IID nuisance prior, is h!*exp(loglik(t))/prod_w t_w!. Summing over possible
tags cancels sum_(c in C)t_c/t_C=1. Thus Qbar(A_a)<=Z_a/(Z_a+W_t), retaining the repeat factorial.
Truth can supply this witness for diagnosis, never for proposals or candidate construction.

**Frozen hard frame and costs.** Reuse original balanced B14/n256/K26/seed3202/4dB/frame2. Set C to
the183 cached words from the archived ranked-W32 receiver; set a to its first retained complete state.
No new optimization or truth augmentation. This is the saved single-slot optimum with18 wrong copies.
The archived candidate/initialization run costs801 contexts,431929 prefix-node removals,1525 payload
leaves and8.41s locally; its search can be exponential. C contains18 distinct transmitted words/19
copies after diagnostic inspection, not a posterior all-miss certificate.

Both corrected kernels use a uniform nuisance slot and fixed word law .9 Uniform(C)+.1 Uniform(M).
The same full-support proposal and exact reverse ratios apply to both; nuisance users are unrestricted.
The diagnostic enumerates all16384 replacement words for each old-word pair. It evaluates974438400
candidate likelihood factors and10648950 directed nonself nuisance edges across325 old pairs.
The dense C-by-M Gram matrix occupies23986176 bytes, with other arrays additional. The final run
took20.37s, which is reference-enumeration time, not a receiver speed measurement.

**Result.** Conditional on the anchor representation set, refreshed -> marginal probabilities per
proposal are: accepted self .00492414 -> .00492414; internal tag exchange2.54649e-11 -> .00492362;
exit1.18551e-6 ->2.41578e-6. Nonself movement rises4155-fold while exits rise only2.038-fold.
Internal tag exchange accounts for99.975% of additional movement. The matched marginal proposal
evaluates183 proposed-state factors versus one for the refreshed comparator, with current-state
responsibilities cached. The exit improvement does not establish equal-work or wall-clock benefit.

Each state's probability of reconstructing a is between.997324687 and1. Every exact confined
count-tail readout therefore retains the18-miss action. At least.498658755 outside sample weight
is necessary before the sufficient majority condition stops forcing a; it is not sufficient for
improvement. Largest row exit probabilities give first-exit-time lower bounds41486 marginal versus
813311 refreshed proposals from every starting state in the set. These are not reciprocals of the
average exits and do not claim an effective sample size.

The transmitted vector has one repeated word. Its log likelihood exceeds the anchor by77.2643,
but its log count weight exceeds it by76.5712 after the log2 factorial penalty. The witness gives
Qbar(A_a)<=5.56690e-34 and lazy-gap upper bounds1.20789e-6 marginal/5.92756e-7 refreshed. This is
a surviving trap for the specified proposal and initialization, not an impossibility theorem for
pair updates, larger blocks or other proposals. Values are float64 evaluations of exact identities
and inequalities, without directed-rounding certificates.

**Decision and next gate.** Keep the exact shared tagged law and count correction. Do not promote
one-slot marginal MH as the solution to the measured hard-frame problem. The next algebraic target
is a constructible proposal for coordinated changes to different count explanations, including
discovery and reverse-density costs. Measure explanation exits and eventual count changes per work,
not only acceptance. Higher-order proposals remain an unproved direction; simply enumerating bigger
tuples would reintroduce the tractability problem. No additional receiver family is selected here.

**Implementation and provenance.** Add only the focused diagnostic/test module
`tests/polar_tagged_barrier_checks.py`. Five tests check asymmetric-proposal flow cancellation,
aggregation against independent full ordered-state matrices, the low-noise triangle trap, repeated
count-component weights and confined-mixture count readout. All49 tests pass with the existing
decision-contrast/posterior/exact-inference/PUPE suites. The physical candidate waveforms match the
archived matrix bit for bit. Identity discrepancy is5.6e-16 and ordering discrepancy2.3e-16.

Ignored `results/polar_tagged_barrier_2026-11-03_v3` contains manifest/results/source snapshot;
source SHA256 is13c791109a332352cdd325e0dc5ae086a53542e55a8ae6c8dddc0047d782daac. All ten source/input
hashes and the snapshot verify. The first directory retains the failed distinct-truth witness guard;
this was corrected explicitly for repeated counts. The completed v2 flow audit is preserved, and
v3 adds the confined-action test and exit/readout summaries without changing the flow values.
Current-state, experiment index, tests README and Reports9/11 are updated in place.
The new module passes py_compile and `git diff --check` passes. Both updated report sources compile
successfully with the desktop compiler. The previously blocked PDF visual workflow was not retried;
tracked PDFs remain at their preceding revision and source links are the current references. Existing
unrelated dirty work is preserved. No cluster, deployment, commit or push actions were taken.

## 3 November: research direction and documentation review

**Question.** The user asks whether continued algebra-first exploration remains worthwhile, and asks
for Reports 8–11 and the working records to be assessed and cleaned for clarity and focus. The user
explicitly says that compiled page images do not need inspection.

**Assessment.** Concrete assumptions do give mathematically tractable conditional operations and
error implications; for example, a sufficiently small global range of pair interaction yields a
product-law total-variation bound, provided the one-user partition and readout are affordable. What
has not been established is that such a favourable, usable assumption holds for this encoder and
target multiuser operating point, or that a complete decoder based on it competes at B100. The hard
frame and prior finite checks limit specific routes; they are not an impossibility theorem. Existing
published ODMA–polar work already demonstrates a B100 receiver under its own stated setup.

Recommend stopping the open-ended search for further posterior representations. A single bounded
feasibility gate is reasonable: find an algebraically motivated, constructible operation for different
joint count explanations, charge discovery, initialization, reverse probabilities, sampling/readout
and complete work, and compare count decisions at matched budget. If there is no plausible operation
or credible favourable regime, park this research line and reconsider the receiver/system comparison.
This is a recommendation for user consideration, not a silently adopted change in target or experiment.

**Editorial decisions.** Report 8's core encoder derivation was already coherent; retain it, add a
plain-language opening and remove repeated Job038 setup and an obsolete roadmap. Report 10 is a useful
historical catalogue; clarify its status, update its reference links and remove a repeated hard-frame
paragraph. Reports 9 and 11 had accumulated extensive derivation/catalogue and chronological material;
replace their main texts with focused syntheses of the target, explicit assumptions, evidence, costs and
limits. Preserve their complete pre-review source derivations and diagnostic history as separately
linked technical references in `docs/archive/polar_reference/`; the archive sources retain the prior
content apart from archive identification, their relative style path and one typographic edit.

The preceding tracked PDFs of Reports 9/11 had 65/30 pages and did not contain the latest source changes.
The focused new PDFs have 3/4 pages; compiling the preserved full sources produces 70/34-page technical
references. Reports 8/10 are 10/24 pages. The prior four PDFs and prior current-state page are saved
locally under ignored `results/polar_document_review_2026-11-03/pre_edit/`.

Shorten `docs/CURRENT_STATE.md` from 696 to 154 lines, retaining the variant register and exact problem
contract while replacing superseded chronological narration with the current evidence and recommendation.
The experiment bank and dated logs retain detailed evidence. Relabel the old Job036 setup as historical,
repair broken relative links, and replace links to the absent PUPE_METRIC.md with the relevant Report 7
discussion. Mark old research logs as historical instead of presenting their stage-specific plans as
current. Their existing files and the preserved technical references are explicitly unignored so they
can be versioned with the links to them. No new Markdown file is created.

**Verification.** All four main reports and both technical references compile with latexmk; log review
finds no undefined references, citations, TeX errors or overfull horizontal boxes. The 49 focused
posterior, count-metric and tagged-law tests pass. Relative Markdown file links in the index, handover,
experiment bank and four logs resolve. No page images were opened, at the user's request. The existing
research code, encoder, results and unrelated dirty changes were preserved; no HPC work was submitted.

## 3 November, continued: restore the algebra-to-decoder structure

**User correction.** The preceding document pass compressed Report 9 too far. The user values its
system-model opening, lettered algebraic observations and the table connecting those observations
to decoder designs. Report 10 should be the complete decoder catalogue, including tractable designs;
Report 11 need not remain an active separate report. Encoder report changes remain accepted.

**Restoration and integration.** Restore Report 9 from the preserved full source rather than trying
to reconstruct the A–T derivations. Preserve the initial model, conclusions, labels, displayed
formulae and completion audit. Move its comparison-contrast and tagged-user follow-ups out of the
middle of Entry M into separately identifiable Entries AH and AI; add the sufficient weak-interaction
example as AJ, and label the existing guide/moment and positive-error-envelope sections AK and AL.

Move the former Report 11's conditional polar score and SCL proposal, independent-parity reference,
finite envelope repair, reliable-parity search, residual reuse, same-pattern pairs, sparse count
readout, mixed-pattern overlap conditioning, tuple-envelope risk bound and affine-alias operations
into Entries U–AD. Keep their mathematical assumptions, costs, counterexamples and prior-art boundary.
Add AE for exact guide ranking, AF for excluded-self MH, and AG for the three-user tagged-chain barrier.
Former Report 11's full source/PDF remains in `docs/archive/polar_reference/`; no diagnostic or result
is asserted to be a scalable receiver. Experimental tables and panel-specific interpretation remain
in the experiment bank, this log and that historical archive.

**Catalogue.** Retain Report 10's original detailed REF and DEC-01–13 descriptions and its A–T mapping.
Add DEC-14–24 explicit combinations and DEC-25–34 procedural variants, explaining discovery, target,
count readout, correction, computational costs and the limits of the finite implementation. Extend the
lettered-observation mapping to U–AL. Also record the complete but unregistered character-screen,
ranked-guide, pooled-screen, covariance/fixed-root-tilt and excluded-self controls without assigning
new DEC identifiers. Shared-tag and mixed-pattern primitives remain labelled operations, not complete
receivers. Distinguish repository defaults from campaign configurations and retain the explicit-harness
and finite-chain limitations.

**Handover and history.** Retire the active `docs/reports/11_tractable_polar_decoding` source/PDF after
preserving the full former version in the archive. Update the documentation index, current state,
experiment bank and encoder-report links: Report 9 owns algebra, Report 10 the decoder catalogue, and
results remain in existing records. Historical references to Report 11 in this chronological log
refer to the archived document; they are not current ownership statements. The focused interim
summaries and original PDFs were saved locally in the ignored `results/polar_document_review_2026-11-03`
review directory before the restructuring. No decoder code, encoder, result data or scheduler was changed.

**Verification.** Every label and every standalone display/equation/align expression from the preserved
pre-restoration Report 9 is present in the restored source. All labels from the moved Report 11 algebra
are present. A source audit finds 38 observations A–AL, all represented in Report 10's observation-to-
decoder tables, and all 34 registered DEC IDs appear in the catalogue. The 49 focused posterior/count/
tagged checks and two excluded-self MH checks pass; 40 independently enumerated small unit-energy IID
cases satisfy the Entry AJ product-approximation TV and count-decision bounds. Reports 8/9/10 compile
successfully to 10/85/28-page PDFs, with no undefined labels/citations, TeX errors or overfull horizontal
boxes in their build logs. Relative file links in the documentation index, handover, experiment bank,
test index and four logs resolve. No page images were inspected, following the user's earlier instruction.

## 3 November — Multiset refitting and what survives the payload increase

Use the multiset as a way to propose a different complete explanation. At B14 a sparse simplex fit, integer rounding and exact physical one-copy improvements from two starting states make a measurable difference on a receiver-generated list. Thinning the discovery beam to width one loses too many true words. At B100 even perfect reranking of the accumulated valid and CRC-re-encoded payload IDs along the observed SIC trajectories offers zero additional matched copies. The terminal oracle points to interference-sensitive payload discovery at K100 and to a single-user list limitation on the three K50 misses. The [experiment bank](../EXPERIMENT_BANK.md#joint-count-refitting-and-b100-candidate-discovery) records the actual panels, runtime and coverage diagnostics. Neither the new fit nor the basis list has demonstrated an advantage over native-style SIC at B100.

**Proposed experiment.** On separate B100 seeds, save the SIC terminal residual and the reliability history of accepted words. Include frames where the returned list reaches K, since false words can fill that budget. Under a fixed budget of new polar calls, compare extra pattern/list search at the unchanged residual with releasing one or two doubtful accepted words and re-decoding. Rank suspects from receiver information, for example by a weak physical removal penalty and their effect on the top residual patterns. The ideal subtraction of every interfering user is a distinct oracle. Measure additional true copies per call, new false words, frame-level paired count-PUPE and full receiver time. If fresh residuals do not yield additional useful words or reduce matched-work loss, park this decoder extension. If isolated single-user errors dominate, evaluate the polar list search itself.

**Count algebra for a rescue.** Fix a trusted multiset b and let the remaining count d have total h = K − |b|. In a branch conditioned on a ≥ b, the exact relative IID weight is proportional to

\[
 \exp\{-\|y-\Phi b-\Phi d\|^2/(2\sigma^2)\} / \prod_w (b_w+d_w)!.
\]

This follows by substituting a = b+d into the physical multinomial weight. A residual user may repeat a trusted word. Replacing the denominator by a residual-only factorial generally changes the branch target. If feasible complete states come from multiple rollback branches, pool each unique full multiset once, score it under the original model and allocate the retained count tails. A fitted fractional count is only a search aid. An underfilled SIC list is a valid output under the loss, but cannot be scored as a complete K-user state. A finite rescue can retain that output if it finds no complete alternative. Exact search within a supplied pool C may still cost binom(|C|+h−1,h) complete states per branch. Charge all repeated discovery, overlap selection, re-encoding and storage.

## 4 November — Outcome of the cancellation rollback experiment

The [completed study](../EXPERIMENT_BANK.md#b100-cancellation-rollback-and-wider-polar-lists) includes a fixed 128-frame one-pass comparison, an equal-call 128-frame progressive comparison, two 32-frame transfer panels, a plain hard-SIC control and a 256-frame independent replication of the selected rule. The first two panels overlap by 64 frames. The replication has entirely new banks and observations.

The one-pass mechanism generates true words through a genuine change of residual (83 correct IDs exclusive to the modified-residual comparison), but its frozen pool cannot match the wider receiver's decisions even with oracle selection. In progressive wide-list search, feedback after new discoveries and occasional reconsideration of weak accepted words work together. On the independent panel the latter saves 80 additional copies relative to the same 32-call progressive budget, or 0.3125 pp (95% interval 0.213–0.412). The upper endpoint is below the 0.5 pp threshold selected by the agent before the experiment. The benefit is concentrated on frames with a false cancellation. Posterior-tail allocation gives exactly the same outputs as the highest-weight retained multiset on the 128-frame readout ablation. Widening the list and changing the residual produce the measurable effect. Evidence for this fixed receiver is separate from global Bayes optimality or a published-curve improvement.

Use `rollback_progressive.run(scenario, mode="ungated")` for the selected rule. Here “ungated” removes the three-standard-deviation test. A stalled preceding batch still triggers rollback. Keep progressive SCL512 without rollback and the cheaper hard-commit adaptive SIC as controls. Preserve the encoder, count loss, complete timing and independent bank pairing in any later energy/load curve.

## 4 November — Prior-art positioning and the next discovery question

The user asked whether progressive rollback is a new SCL method and how it relates to DEC-14. Code inspection confirms that the SCL kernel is unchanged. The outer receiver supplies different residuals and retains a small conditional multiset decision. DEC-14 builds competing joint explanations from the empty state using full-alphabet child scans, then physically weights retained multisets and allocates their count tails. The new receiver trusts most initial SIC decisions, lets two weak native decisions be replaced, and enumerates at most ten candidate IDs and six residual copies; otherwise it uses the declared partial action. It shares the multiset target/readout but is not DEC-14's full beam made scalable.

The [experiment bank](../EXPERIMENT_BANK.md#b100-cancellation-rollback-and-wider-polar-lists) now records primary-source precedents for adaptive SCL, list-flip, multi-feedback SIC and recursive reliability checks, together with a post-hoc replay-free audit: 394 of the 743 unavailable true copies have no true-pattern query during the rescue stage, while 349 have such a query without a correct payload. This does not describe native-stage pattern coverage. Keep the current result as a bounded outer-receiver improvement; a general new-SCL or first-error-reconsideration claim is unsupported.

The next discriminator should replay frozen residuals with truth used only in diagnostics: record true-pattern rank, query history, true-payload survival and performance with the true pattern supplied at the same list width; then isolate unresolved-user interference with explicit genie controls. Prioritize cheap screening or list-budget allocation when pattern coverage dominates. For queried-pattern failures, compare established list-flip diversity against receiver-derived overlap/reliability changes to the SCL inputs, always retaining physical count rescoring. Data-conditioned coordinate reliability is a hypothesis; the balanced encoder's unconditional row variance already has no heterogeneity to exploit. Earlier small-B character/covariance screens and their limitations remain controls. Any new discovery arm must beat an equally budgeted wider-list/progressive control on fresh frames before promotion.


## 4 November — Restore joint multiset search as the main research objective

**User steering.** The user questioned whether prioritizing SIC plus a few rollback repairs abandons the inter-user dependence behind the successful multiset beam. Keep the completed rollback result as a comparator. The research objective is an implicit joint decoder that retains alternative multiuser explanations without full message-alphabet enumeration. The fixed-pool 743/757 diagnostic is specific to that receiver and pool; it is not evidence against a different joint proposal or continuation calculation.

**Algebraic distinction.** For IID counts a of total K, the exact physical score is, up to a constant,

\[
 \log\pi(a\mid y)=C+\frac{y^T\Phi a}{\sigma^2}
 -\frac{a^T G a}{2\sigma^2}-\sum_w\log(a_w!),\qquad G=\Phi^T\Phi.
\]

The Gram matrix is notation; entries for supplied words can be computed without constructing the full matrix. For r_a = y − Phi a and a unit word, adding it changes squared residual by 1 − 2 r_a^T phi_w. The residual correlation contains y^T phi_w minus every accepted-word cross correlation. SIC therefore retains interactions conditional on its committed words, while discarding uncertainty about those words and approximating the remaining interference. A multiset beam keeps several competing joint states, but DEC-14/25/26 still use an approximate Gaussian continuation to rank partial states. Exact final rescoring cannot recover states pruned earlier. A 100-case finite polar check including repeats verified the expanded physical score and residual increment to maximum absolute error 1.20e-14; this is an identity check, not a performance experiment.

**Costs and evidence.** DEC-25/26 already generate words procedurally and do not require 2^B columns. Their costs include up to 1+(K−1)W proposal contexts, full pattern-bank screens, local polar/basis searches and candidate waveform caches. For K100/W32 with all widths filled, the current screen visits 13,291,749,376 pattern-coordinate entries across 3,169 contexts before charging local candidate generation; this is an illustrative work count, not a measured B100 runtime. The existing Work cache stores dense waveforms for generated IDs, an additional implementation cost that can be reduced without solving proposal quality. B12/B14 retain six payload bits; moving to the B100 fixture changes them to 87/88. The eight-frame B100 pilot found zero true first-pass basis candidates even with true patterns supplied, while SCL supplied useful candidates. That is a specific proposal failure, not a full DEC-26 performance campaign or an impossibility result. The completed B14/K26 reference is also materially stronger than DEC-26 (6.030/0.341% versus 31.510/4.778% at 4/10 dB).

**Revised discriminator.** Preserve joint states and their physical weights. Start from the existing character-prefix guide expansion (Report 9 AE), which reproduced DEC-14 on 16 B14 frames, and the separate continuation/retention failures. Require a new implicit proposal or shared search calculation to demonstrate a concrete improvement over DEC-25/26 before a broad campaign. First establish whether useful joint branches are never generated, are generated then pruned, or require a changed continuation score. Candidate methods may use SCL as a local subroutine without committing the overall receiver to one SIC trajectory. Joint-prefix growth, work shared across residuals and summaries that retain future-coupled directions remain hypotheses to evaluate with explicit frontier, memory and completion costs; none is promoted as a tractable B100 solution merely by its representation. This supersedes the preceding recommendation to make outer-SIC refinement the main research construction.

## 4 November — Joint parity search: a structural plateau and pre-CRC discovery losses

**Objective.** Pursue the user's implicit joint-multiset direction, keeping SIC/rollback as a control. Start from the exact-guide branch search rather than claim a new receiver merely from sparse IDs. The existing production encoder, DEC catalogue and native SCL remain unchanged. All new implementations are isolated diagnostics under Job037.

**Exact algebra.** For F(v)=H0+sum H_g chi_g(v), fixing a raw bit leaves the triangle bound unchanged on both children whenever projected nonzero characters remain distinct and nonzero. This statement holds for every observation. In the actual b87/CRC16/Nc512 generator, the first ten raw-prefix decisions satisfy that condition; the first grouping occurs at depth11. Later groupings include depths28,51,72. Adaptive parity splitting q.v=t eliminates a pivot by mapping g to g+g_i q and multiplying its coefficient by (-1)^(g_i t). Both affine cells remain exhaustive and disjoint. The branch disagreeing with the chosen character loses at least twice that coefficient's magnitude from the bound. This is a coordinate improvement, not a changed continuation law, encoder or generic novelty claim.

**Fixed B14 check.** On four archived width32/K26 frames, all104 intermediate child rankings and physical guide scores agree between coordinate rules, and final actions match archived DEC-14. Aggregate nodes fall33.37%, local measured time18.30%. Misses stay0,18,1,0. Thus the existing hard-frame continuation failure survives even when candidate ranking is reproduced exactly.

**Large-payload query.** Two unpeeled B100/K100 frames on the separate synthetic balanced bank4501, .5dB, P8192, b87, Nc512, CRC16, n30000. Both coordinate rules hit the4,000-node cap with zero leaves on both observations. These are unresolved first extensions, not complete receiver decisions. Root arrays alone take32MiB per parent; simultaneous arrays for32 parents would take1GiB. Heap dictionaries, the64MiB geometry and other working arrays are extra. No polynomial scaling claim follows from avoiding a full payload dictionary.

**Exploratory constraints.** All length-three/four character checks comprise3 triples and381 quadruples, rank192 out of424 independent sign constraints. A disjoint violated-check penalty is a valid tightening; the tested greedy packing is not optimal. All8192 roots survive against the supplied32nd candidate score on both observations. A compact XOR-polytope for the entire polar/CRC network has1,654 variables and6,268 inequalities, but all nine selected-root optima are fractional and remain above the supplied threshold. This does not rule out adaptive cuts or a different factor formulation; it rejects treating these simple relaxations as already adequate. The known polar-LP and dynamic-frozen precedents are linked in Report9 and the experiment bank.

**Discovery before CRC.** SCL128 and order-one/budget32 basis proposals on105 receiver-selected patterns find19/18 true words, all from SCL; the generated top32 retain them all. Truth-only evaluation finds another71/74 missing true words above that supplied32nd score. Their global top32 membership remains unknown. For this encoder all payload bits precede appended CRC bits. A constrained SCL that forces the CRC as known payload functions therefore returns exactly the payload list present after the last payload decision, and contains the ordinary terminal-CRC survivors. Its13,440 valid words per frame contain exactly the same19/18 true words. The selected patterns cover77/86 true copies, so58/68 covered copies were lost before CRC processing and23/14 had unqueried patterns. This is a sharper diagnosis than saying CRC-empty lists alone explain failure. Always-valid CRC output cannot be used as an acceptance test. More legal words also increase physical scoring cost: measured discovery/scoring1.32/1.34s native versus3.32/3.55s constrained.

**Evidence and limits.** `results/polar_joint_prefix_2026-11-04/` preserves prospective designs, all source snapshots, input hashes, structural profiles, per-frame results and104-depth validation. The initial drivers encountered a NumPy-boolean JSON serialization error before writing a row; the initial source/design are saved and the output-only fix is explicit. Subsequent constraints/LP/CRC designs were fixed after seeing the preceding results and reuse these two frames: exploratory mechanism tests, not held-out receiver gains. Nine independent finite tests cover affine reconstruction/partitions, exhaustive multiset scores with repeats, caps, check-bound validity, generator plateaus, sparse factor encoding constrained-list likelihoods/containment, and exact occupancy-split source/likelihood weights with repeats.

**Decision and next experiment.** Keep adaptive parity coordinates as a useful exact-guide implementation result. Do not pursue a broad sweep of the tested cheap bounds or forced-CRC candidate expansion. Test coupled partial-payload hypotheses in a small group of receiver-hypothesized overlapping patterns, with physical user interactions acting before local prefix pruning. Use existing B14 first-loss cuts as the continuation discriminator and the B100 covered-pattern failures as the discovery discriminator. Include wrong-pattern alternatives and charge group selection, all partial hypotheses, continuation evaluations, memory and repeated contexts. Supplied-pattern controls are oracle-labelled. Compare with equally costed ordinary whole-word beams and larger SCL lists. This is an unresolved research direction; no useful B100 decoder or novel general SCL method has been established by this pass.

**Concrete algebra for the next state.** A disjoint affine-cell partition carries joint occupancy counts, with IID source mass K! product(p_C^m_C/m_C!). Splitting one fixed-pattern cell by an independent parity has m+1 count branches with binomial probabilities, resolving its aggregate character sign 2t−m before any full payload. Keep the expectation of the full physical sum likelihood conditional on those cells; independent conditional source draws do not make the posterior independent. Entries I/P supply the existing count foundations. A finite two-pattern/three-user check verifies source and likelihood consistency including repeats. This representation delays full-word commitments while preserving multiplicities, but the continuation expectation and unknown pattern occupancy remain the hard computation. No claim of a new generic representation or tractable provider follows.

**Final verification.** The nine new finite checks and 36 existing tractable checks pass (45 total). Reports9/10 compile successfully; their final TeX logs contain no undefined references/citations, errors or overfull boxes. All three structural coordinate profiles reproduce from the actual generator convention. The two B100 IID realizations each contain100 distinct IDs, so the reported ID counts equal realized copy counts without changing the IID source contract. Local links in the handover, experiment bank and tractability log resolve. The completion artifact records source/result hashes and explicitly labels the four large-root searches incomplete. No production receiver change or HPC submission was made.


## 5 November — Higher-order geometry with source-frequency accounting

The encoder follow-up now explicitly distinguishes worst-case ambiguity, its transmitted-source frequency and noisy decoder confusion. Report 8 extends the support-intersection formula to alternating affine cubes: r directions compare 2^(r-1) messages on each side, with distance determined by the r-way support intersection. This is a restatement of the existing coset-character algebra, not a new-code claim. A six-character three-bit example has unique pair/triple sums but one four-user alias; 108 identities were checked on the actual small and large generators.

For IID uniform patterns, the expected number of same-pattern j-subsets is choose(K,j)/P^(j-1). At B100/K100/P8192 any occupancy-four event has probability at most7.133e-6. This does not bound noisy false hypotheses or mixed-pattern failures. Report 7's exact pair-rank criterion also finds no ambiguous pair among4096 sampled differences in each large generator, despite the proved existence of some aliases. The result favours receiver-observed near-sum contrasts and useful early constraints as design targets, with the original balanced encoder retained as the control. No production receiver or encoder changed; the experiment bank owns commands, artifacts and limitations.

A further controlled encoder hypothesis includes the placement prefix in the CRC. Exact coset algebra preserves all within-pattern sum distances and permits native SCL after pattern-specific LLR sign adjustment, while changing cross-pattern interactions. The small exhaustive and large sampled encoding/metric checks pass. This does not fix terminal-check timing or same-pattern aliases; mixed-pattern performance and novelty of a URA construction are unestablished.

## 4 November — CRC design from sum geometry and constraint timing

The user requested a targeted higher-order encoder investigation and an explanation of discovery versus retention. Report 8 Section 6 now factors the complete encoder into CRC, frozen insertion, polar transform, energy and ODMA placement; no omitted 5G operation is silently included. Frozen positions belong to the polar input, independently of ODMA placement.

**New scoped finding.** The squared distance between translated quartet pairs is sixteen times the energy-weighted support intersection of their binary difference codewords. Exact same-pattern pair uniqueness is equivalent to the classical binary intersecting-code property. For the current 103/104-dimensional large polar parents, even-only and odd-only shortened subcodes each have dimension 42. Sixteen linear checks remove at most sixteen dimensions from each, so no CRC polynomial, full-rank linear outer map or input permutation within that fixed mask eliminates all pair aliases. The actual CRC leaves dimensions 26/27. This is a structural limitation of that parent and redundancy, not all polar designs or a measured PUPE floor.

**Search implication.** For any linear input map, t processed unfrozen bits expose t minus their generator-row rank independent checks. The systematic payload-then-CRC map exposes none before payload completion. Changing the polynomial alone cannot change that timing profile. Earlier distributed checks/dynamic frozen symbols are known approaches and remain potential controlled encoder/decoder trials; merely interleaving a global check does not make all of its dependencies known early. Better sum geometry, useful early constraints, candidate coverage and joint continuation are separate requirements.

**Verification and decision.** The experiment bank records independent rank algorithms, directly re-encoded witnesses, 96 weighted quartet checks and 13 exhaustive small pair censuses. No receiver or production encoder changed. Keep original balanced waveforms as the decoder control; target coupled partial-payload discovery and continuation at the recorded first-loss events. Encoder co-design should be a separately labelled arm with equal payload, energy, resources and total receiver work. Broad CRC sweeps are not justified as a route to universal pair uniqueness under the fixed mask.

## 5 November — Grouped occupancy search: exact source algebra, failed Gaussian scores

**Goal and implementation.** Continue the user's active goal of retaining joint combinations of candidate groups and refining them without a mandatory full payload dictionary. The unregistered `diagnose_cell_beam.py` implements that representation under the normal receiver contract. It uses affine payload cells, exact occupancy split factors, exact conditional moments and a diagonal-Gaussian likelihood approximation. It carries multiplicities throughout and physically re-encodes singleton completions before count-tail readout. Capped incomplete searches return an explicit failure to complete. No production receiver or encoder was changed.

**Algebra.** Report 9 Entry AM derives conditional moments from equal quotient-character classes, including the between-pattern mean variation. Two independent limitations are established. First, exact first/second moments do not preserve the mixture likelihood under a split; a scalar ±1 example already disproves this with full covariance. Second, even exact total group mass can prefer a diffuse group over the group containing the best word. A native polar/CRC fixture realizes the four-probability counterexample. Safe descendant pruning needs appropriate competing lower bounds or marked count-tail/omitted-mass accounting. Neither a fixed group width nor exact terminal rescoring certifies discarded branches.

**Initial failure and controls.** Four selected B14/K26 frames complete, but ordinary balanced grouping misses 22/25/23/23 copies versus DEC-14's 0/18/0/1. The true joint allocation is generated and pruned at pattern steps4/3/4/4. Rescoring those exact children with full covariance leaves its ranks110/66/188/101, all outside W32. True pattern occupancies improve the grouped decoder to0/3/1/1, but an equally oracle-aided whole-word beam makes no errors. Thus neither covariance alone nor favourable oracle grouping results establish a useful complete decoder. The B100 initial schedules reach cap64 without any payload refinement and return no receiver decision.

**Schedule follow-up.** The prospectively recorded follow-up refines cells by expected occupancy divided by cell size. Isolate grouping then first loses the truth at payload steps27/90/53 on three B14 frames, moving the failure from early pattern allocation, but still misses10/22/18/16 overall. On the same B100 probe it reaches255 payload splits within cap256 and loses the exact true joint state at payload step11. It remains incomplete. Different caps and exploratory reuse prohibit a matched-work or population-gain claim. The experiment bank records all28 completed/capped runs, full-covariance/oracle controls, wall time, coordinate work, array-memory estimates and provenance. The current isolate moment kernel can incur quadratic pattern-bank revisits; optimizing that redundancy would not repair the scoring approximation.

**Decision and next discriminator.** Park the tested Gaussian scoring rule as the primary construction, while retaining the grouped representation and conditional-moment identities. Freeze the first payload-loss cuts, particularly the B100 density-isolate step11, and compare the same children under a polar/CRC-aware within-cell likelihood query. Bounded discrete contributions or constrained local lists need explicit cell-source normalization, omitted-support accounting and all-context work. Compare descendant-decision bounds with group-mass ranking separately. Wrong-pattern alternatives, whole-word/larger-list work controls and held-out complete receivers remain necessary. The research goal stays active; this closes one scoring approximation, not grouped joint search.

**Verification.** All22 targeted cell-beam, joint-prefix and energy-geometry tests pass, including unpruned full-multiset posterior agreement under both refinement priorities. Reports9/10 contain the new derivation and diagnostic description. Their final build/render checks and hashes are recorded in the verification artifact linked from the experiment bank. Report8's checked CRC obstruction and early-constraint distinction remain the encoder-side guidance.

## 5 November — Affine-cell likelihood queries expose missing high-weight inner branches

**Progress audit.** The preceding goal turn made concrete progress by finishing the grouped Gaussian diagnostic, exact counterexamples and reproducible controls. The goal remains active. This pass executes its next frozen-cut query gate rather than treating the compact representation as a decoder.

**Verified operations.** `diagnose_cell_likelihood.py` imposes arbitrary affine payload cells as dynamic frozen constraints while preserving the actual CRC/polar encoder. It converts leaf probabilities into Gaussian-outside likelihoods using full cell volumes, tracks discarded-prefix cylinder mass, and extends the existing four-symbol/XOR-first primitives to two constrained copies. Projecting the pair cells onto their XOR difference has constant-sized affine fibers, giving an exact source decomposition. `diagnose_cell_partition.py` adds a full-support sequential proposal and an unbiased estimate of the exact-list complement. Report9 Entry AN derives these operations and their scope; Report10 records the local diagnostic. None is claimed as a new generic SCL/pair method or a complete receiver.

**Results that change the next action.** On three frozen B14 payload-loss cuts, exact one-copy ranks28/35/36 and two-copy ranks25/35/36 replace Gaussian33/36/38. Only one enters W32, leaving genuine continuation/group-size failures even with exact inner sums. On the B100 step11 cut, list-based scores appear to rescue the correct allocation, but rank bounds remain1–44. A truth-only evaluation proves that one missing true word outweighs the entire width512 list by exp(27.687894), and a missing pair outweighs the entire joint width128 list by exp(122.029280). XOR32-by32 also misses the true difference. Correct group retention therefore cannot be taken as useful descendant discovery. Four complement runs give the same approximate rank but median omitted-weight ESS1.01–1.19 out of1024; no inference precision follows.

**Next research gate.** Compare prefix-only inner discovery with whole polar/CRC constraint messages on these frozen affine cells, using messages only to propose and original physical likelihoods to score. First test recovery of the missing high-weight witnesses without truth entering the algorithm. Charge all graph iterations, query contexts, list volumes and normalization work. Separately improve outside continuation on the two exact-local B14 failures. No general impossibility or rejection of grouped search follows. Avoid a full-beam substitution of uncalibrated list masses before these gates.

**Verification.** Eight new independent finite tests and22 existing targeted tests pass. Historical executed source snapshots, result hashes, explicit budgets and post-hoc stages are preserved in the experiment bank. The new likelihood providers do not mutate production encoder/decoder code. Final PDF build and visual checks are in the linked verification artifact.

## 5 November — Whole-code discovery controls and exact CRC timing limits

The active grouped-decoder goal remains unresolved. The same frozen affine-cell contexts now have full XOR-graph BP guidance and encoder-equivalent permuted-input SCL controls. Every proposed leaf is checked against its affine cell and rescored with the original physical local channel; no BP belief normalization or modified-channel likelihood is promoted to group evidence. The small exact-local ranks remain 28/35/36. On the B100 cut, native SCL2048, BP50/200, one alternate exact BP graph, and ten polar-axis orders at SCL32 all miss the previously measured high-weight word. The ten-order pool alone also loses the true word present in SCL512. Union rank9 does not establish discovery or calibration.

Report 9 Entry AO proves the permuted input-subspace and physical-metric invariance, source-normalized union lower bounds and intersection of valid per-order upper bounds. The original encoder is fixed. It also connects the earliest completed CRC equation to the minimum weight in the input code's dual. Integer Gray-code and independent dense censuses agree on every nonzero CRC check: minimum support2 for b6/CRC8 versus30 for b87/b88/CRC16. Any ordering of the same large unfrozen coordinates exposes no completed CRC equation before30 inputs; the ten tested polar-axis orders actually first expose one at84 or later. Additional cell constraints and future-check soft inference are separate. This is an exact structural explanation of a small/large transfer limitation, not a generic decoding lower bound.

Report 10 describes both local providers as failed controls, without new DEC IDs. BP/CRC exchange, dynamic frozen symbols and permuted subcode decoding have established prior art. The next discriminator is a time-bounded integral-code optimization reference for the same local objective, with feasible incumbents, bounds and timeouts explicit. Better outside continuation remains separately necessary on the two small cuts failing even exact one/two-copy local sums. The experiment bank owns the completed panels, source hashes, full costs and exploratory truth-labelled observers. All34 focused tests pass. No production encoder/decoder or HPC job changed.

## 5 November — Integral-code and adaptive-output-cut references

**Progress audit.** The preceding goal turn completed equivalent-order/BP controls, the exact dual-check timing result and their report verification. This turn executes the proposed optimization reference rather than restating that plan. The broad grouped-decoder objective remains active.

The exact local code objective is now an integer XOR circuit with affine cell constraints and validated original-channel incumbents. All 95 small queries agree with exhaustive maxima. Two oracle-selected B100 true-child queries time out at ten seconds each under cutoff-only and direct feasible-start controls, with no improved word. Explicit warm starts and presolve-off controls separate absent initialization from useful search. Direct solver bounds remain loose; zero completed branch nodes and missing cutoff-only solver bounds are recorded.

An adaptive parity-cut follow-up derives full-code affine output equations, adds the nearest-forbidden-corner inequalities, and tightens both bounds. Eight rounds/ten seconds still leave fractional solutions and no new word. One initial Python/NumPy mask-width bug was corrected and regression-tested before accepted large results; the failed attempt remains labelled separately. Report 9 Entry AP states the exact linear objective, valid cuts and the maximum-to-partition boundary. Report 10 records the unregistered reference, not a new DEC or a complete receiver.

**Next gate.** Park these one-code solver schedules and couple two complete code graphs through the exact summed-channel factors. Compare joint proposals against the existing four-symbol and XOR controls on the same missing-pair witness, with finite exact validation, original physical scores, source normalization and explicit costs. Keep the two small exact-local retention failures independent. No general rejection of integer/LP decoding or grouped search follows from the capped queries. The experiment bank owns versions, commands, artifacts and final verification.

## 5 November — Coupled pair discovery succeeds locally, then fails a fresh two-copy cut

**Progress audit.** The previous turn completed the integer-code reference and adaptive parity controls. This turn executes its coupled-code gate, a bounded recombination intervention, a prospectively chosen four-frame check and a fixed-schedule BP follow-up. The broad grouped-decoder objective remains active.

Four-state messages retain paired bit dependence through the full polar/CRC graph. On the original B100 cut, both BP50-guided and ordinary joint512 lists discover the formerly missing word with an incorrect companion. The correct other word is first in single128. Recombining generated pair components with two single-query seeds recovers the actual pair at local rank 1 and moves its group from rank 13 to 1. The narrower joint128 pool plus the same seeds does not recover it. Joint512 is cheaper than BP in this local test; neither is a new generic decoder claim.

The prospectively selected four fresh frames prevent overinterpreting that success. Two eligible first-loss cuts have only one focus copy, so pair recombination does nothing; one of their retained groups still has no actual word in its single list. A new two-copy cut misses both true words in all measured pools. Joint128 rank 19 deteriorates to 47/48 after BP/wide-list recombination. The fourth frame has no compatibility loss by cap 256 but remains incomplete. These are diagnostic ranks, never complete-receiver PUPE or calibrated evidence.

**Algebraic localization.** Given the true XOR difference as oracle information, conditional SCL128 returns the true pair first in both inspected two-copy cases. Ordinary and BP-derived difference guides miss it even at width512. Exact sum-fiber ranks show only exchange ambiguity before cell conditioning and a unique ordered pair after conditioning. Report 9 AQ therefore motivates partial cross-user affine relations. Their exact character moments retain covariance/cancellation even when both user means remain unchanged, and their source volumes follow rank. Small exhaustive and large-mask tests validate the local operation.

**Next gate.** Compare individual-user and relational XOR-parity splits in a joint affine pair search, with original likelihoods or explicit bounds, exact source volumes and equal query budgets. Exact moments do not validate a Gaussian score; AM's warning remains. Full multiset association, repeated-message counts, unknown patterns and outside continuation are still required. Report 10 records only the implemented local providers and this open gate. The experiment bank owns raw costs, source snapshots, fresh-frame selection, labelled observers and final verification.

## 5 November — Partial relational search localizes a severe group-score error

**Progress audit.** The previous goal turn completed the coupled pair experiment, fresh limitation and PDF/artifact verification. This turn executes AQ's proposed partial relational search gate. The goal remains active; a local negative result does not settle the full grouped-decoder question.

The new local search retains affine equations in both payloads, exact four-state channel factors, exact equal-span merging and exact source splits. Its product-of-block-averages guide remains approximate across dependent spans. Valid Jensen/factor-maximum bounds cover the pruned and live source cells separately. Individual and mixed width32 runs score identical numbers of cells, but both lose the old/fresh true branches at28/rank47 and19/rank37; neither discovers either actual word. The cheap coordinate extension alone is insufficient.

A post-result XOR-only refinement control at widths32/128, followed by conditional SCL128 for each generated difference, also misses both actual words. The known true XOR from the earlier oracle study is never inserted. This avoids conflating easy conditional completion with tractable difference discovery.

**Algebraic diagnosis.** At the first matched losses, the true pair alone has more conditional mean weight than the guide assigns to its whole containing group, by factors at least exp(24.340)/exp(20.680). This is a lower bound on score underestimation under the fixed local surrogate, not an exact group-rank certificate. Valid mass bounds remain hundreds of log units wide. A separate low-SNR calculation gives first-order joint-symbol but second-order XOR information; frozen surrogate sums are about149/26 and146/27 bits. Full coded XOR information need not equal those symbolwise sums, and no physical URA capacity bound is claimed.

**Decision.** Park the tested block-product score and further width sweeps of its difference-first schedule. Keep relational cells and their exact bookkeeping. The next gate audits when partial cross-user constraints become visible in paired polar decoding, then tests code-conditioned continuation on identical children with a declared total work budget. Late checks cannot restore earlier pruning. Report9 AR and Report10 distinguish this implemented local control from the still-unresolved complete multiset decoder. The experiment bank owns full costs, executed snapshots, ten new finite checks and final report verification.

## 5 November — Exact early support exposes a candidate-association bottleneck

**Visibility and algebra.** Rightmost-pivot elimination gives all causal joint affine checks. In the old pair child its first additional check arrives at payload decision50, after causal SCL128 has lost the actual prefix at34. Projecting each output factor onto the cell's exact one/two/four-state support exposes some implications earlier. The product of normalization constants restores every original legal likelihood and the full source mass; affine rank still determines the denominator. This is the maximal per-coordinate hard support reduction preserving every legal pair, not an optimal soft or cross-coordinate inference rule. Full valid XOR conditioning reduces to the checked binary conditional channel.

**Frozen-cut result.** On the same64 children, causal SCL128 moves old/fresh true-group ranks39/60 to38/39; projected SCL128 moves both to2. Neither true-child list contains the actual pair. Report9 AS records the exact operation, prefix timing and this distinction between retention and pair discovery. Existing shortening/dynamic-freezing ideas prevent treating generic early constraint use as a novelty claim.

**Declared search and negative control.** Beam4/8, projected SCL128 and255 queries per root cost46.74–47.52s. Only the old beam4 returns the actual pair. A projected root32768 is cheaper and also returns only the old pair. Mass intervals remain hundreds of log units wide. At this point there is no demonstrated grouping-efficiency benefit.

**New failure localization and post-hoc test.** All four grouped pools nevertheless contain both actual messages, with best-companion ranks1/1,28/1,175/1,248/1. The original top8-by-top8 join misses three pairs. Joining all generated components against eight receiver-ranked companions in each direction recovers all four actual pairs first, adding0.32–0.47s. It uses the exact four-state expansion and retains the cross-user interaction. These are the same two selected contexts, and the wider association rule was designed after this inspection; it is not held-out evidence. A larger projected root65536, with the identical association operation, takes63.53–63.92s before association and still misses the fresh pair.

**Progress assessment.** This is a useful positive local mechanism after the failed cheap group scores. It does not establish a full B100 decoder or affordable full multiset inference: roughly47s is for a supplied two-user context with frozen Gaussian outside users. Next replicate fixed projection/search/association budgets on fresh contexts, then consider a full grouped-state ablation if the gain holds. Unknown patterns, outside continuation, group-mass calibration and the separate small-B retention failures remain open. The goal remains active.

**Verification.** All75 focused tests pass. Executed-source/input hashes and1,465,266 physical pair scores are audited, with maximum discrepancy1.933e-12; larger-root outputs are separately rescored. The experiment bank owns designs, detailed costs, snapshots, post-hoc labels and final PDF verification. Report10 describes the local construction without adding a DEC ID.

## 5 November — Fresh replication fails; conditional queries isolate two remaining barriers

**Progress audit and fixed gate.** The previous turn produced the exact support operation, selected-case recoveries and checked reports. This turn prospectively fixes twelve frames at seeds4510–4515, frames0/1. All source outcomes are reported: three two-copy first-loss cuts, five one-copy cuts, four compatible but incomplete capped frames. On the three eligible contexts, causal/projected group search and projected root32768/root65536 all miss the actual pair after identical eight-companion association. The grouped construction's transfer gate fails. Its47–48s local calls and loose mass intervals do not justify continued widening.

**Cheaper control corrects the interpretation of AS.** The earlier root128 lists already contain one correct component. Retaining eight possible companions per role and conditionally querying SCL128 recovers those two pairs in2.065–3.196s, with11/17 calls; thus the prior grouped success was not evidence that its expensive search was needed. This separately declared control misses all three fresh pairs. All alternative pairs retain the original joint interaction and full-root normalization; there is no global hard cancellation or new DEC family.

**Seed versus conditional failure.** Post-hoc completion from the saved root32768 pools repairs one fresh case, with the original root cost charged. On the other two, one direction still fails with the actual other word supplied. Their true pairs score23.259/35.550 log units above the returned lists' best pairs. Oracle completions are never inserted into receiver output. The next useful discriminator is the conditional code-query engine itself, not only more companion seeds.

**Algebra.** A fixed companion induces the exact field `2*(h+J*t)` in the original pair factor. Unioned conditional outputs require root-volume normalization and pair deduplication. A separate proof and48 finite checks show that all six invertible common user-basis changes merely relabel complete paired SCL branching, including output-support projection. An XOR relabelling alone cannot help. Known monotone-chain polar-MAC decoders genuinely change intermediate conditioning; they remain an unimplemented reference option, with no novelty or fixed-code performance claim.

**Decision.** Park the255-query difference-only group schedule as primary, retain the exact primitives, and compare an affine-compatible reliability-basis/flip query against SCL on the two failed conditional contexts. This uses the existing DEC-26-style idea in a matched, explicitly oracle-localized query; its candidate radius and encoding work must be charged. Source-pattern uncertainty, full joint continuation/retention and the independent small-B failures remain unresolved. Report9 AT and Report10 record this stronger negative evidence. The overall goal remains active.

**Validation.** All79 focused tests pass. Fresh input arrays, source snapshots and completion records are retained; physical query/association checks and final report verification are recorded in the experiment bank. No generated results are staged for git.

## 5 November — Affine-basis repair and local paths fail the conditional gate

**Progress audit.** The preceding user-requested status turn mainly restated verified findings; it did not complete a new receiver gate. This continuation executes the outstanding basis/physical-landscape controls and records their evidence. The full grouped multiset objective remains active.

The affine-compatible reliability basis produces only legal CRC/polar words and uses a complete-radius budget. All eighteen declared radius0/1/2 queries on the six oracle-companion contexts complete. Radius two repairs neither hard SCL128 failure: the actual words are9/11 selected-basis decisions away. Reaching those radii exhaustively needs20.8 billion/6.85 trillion candidates. Independent-basis tails give valid but94.86–129.94-log-unit-wide mass intervals.

Exact one/two-coordinate gains include every dependent parity term. All36 declared steepest ascents terminate at local optima within two moves; both hard cases remain missing. An oracle error-subcube census nevertheless finds improving two-coordinate paths to both answers. A separately declared width8/eight-round physical beam tests whether retaining competing local routes suffices. It preserves the four conditional SCL successes and adds none, at0.365–0.533s including the recorded seed/setup costs.

**Sharper algebraic diagnostic.** Over all strictly improving truth-directed one/two-coordinate correction paths, the minimum possible maximum local move rank is662/549. The entire local neighborhood is scored for those ranks. Thus a path can exist while its necessary intermediate steps look poor locally. This is a restriction to the chosen basis and monotone correction paths, not a universal decoding or beam-width impossibility result. The oracle error set is never supplied to the search.

Report9 AU records exact affine coordinates, the complete-ball envelope, physical flip gain and path-rank recurrence. Report10 records the unregistered local controls. Twelve new finite checks bring the focused suite to91 passes; independent audit verifies47,224 physical scores and315,992 affine checks to2.274e-13. The experiment bank owns designs, outcomes, costs, snapshots and report verification.

**Next gate.** Park radius enlargement and the tested local beam. Apply the already implemented whole-code BP guide to these exact six conditional contexts with fixed50 iterations/list128 checkpoints, original physical weights and complete setup/query costs. This isolates whether future-constraint messages help before adding new machinery. Non-oracle companion discovery, new-context transfer, group-mass calibration and full outside continuation remain separate requirements.

## 5 November — Matched whole-code BP and exact graph contraction add no hard-case discovery

**Progress audit.** The preceding goal turn completed the affine-basis/ascent/beam gate, restricted path-rank analysis and verified reports. This turn executes its fixed BP gate on all six oracle-companion contexts, resolves a support-comparison discrepancy, tests exact whole-graph contraction and runs a declared relaxed-cell proposal control. The broader grouped-decoder objective stays active.

The first binary SCL control omitted AS's early output support and lost two existing successes. It is preserved as a distinct artifact. A checked fixed-zero auxiliary-codeword adapter restores support and reproduces all six archived projected128 lists in exactly the same order. Fixed50-iteration BP with128-wide checkpoints adds no hard-case recovery; projected512 also misses both hard words.

**Algebraic result.** Restricting every internal CRC/polar character to its affine cell allows exact removal of constants and identification of phase-equivalent nodes. Substituted parity equations and phase-aware unary fields preserve the full legal code and likelihood; source volume remains2^r. Graph variables fall from1654 to1517–1615, with dimensions independently rank-checked. The same loopy BP schedule still adds no hard-case recovery. The missing actual pairs score20.475/19.010 log units above the best quotient-union candidates. Relaxing the extra cell constraints during128/512 discovery and filtering afterward also misses both.

Report9 AV records the exact contraction, matched-support normalization, negative results and the next marginal-likelihood identity. Report10 records the unregistered primitives. All98 focused tests pass; independent audit checks26,184 physical scores and382,653 affine constraints to5.685e-13. The experiment bank owns all four separately snapshotted panels, full costs and final report verification.

**Next gate.** Park tuning of these tested inner schedules and address the independent small-B retention wall. The exact one-coordinate cell characteristic function and occupancy product require no payload dictionary. Test Gaussian-smoothed Fourier evaluation with explicit truncation/periodization bounds on identical saved child sets, against diagonal/full-covariance scoring. Its coordinate product remains approximate joint evidence; marginal shape and cross-coordinate dependence must not be conflated. Useful rank improvement, cost and transfer to B100 remain unproved.

## 5 November — Exact scalar marginals fail retention; ODMA co-activity survives their projection

**Progress audit.** The previous turn completed the whole-code BP/contraction gate and proposed a separate scalar-marginal retention check. This turn implements and audits that check on all eight declared small-B first-loss cuts, preserving every unpruned child and source prior. The broad grouped-decoder goal remains active.

Cell characteristic functions and integer occupancy powers give exact single-coordinate interference laws without a payload dictionary. Gaussian periodization and Fourier-tail inequalities bound numerical truncation; the implementation explicitly adds a floating-point allowance, which is not formal directed rounding. A Jensen floor and unresolved-density flags keep cancellation visible. Multiplying these scalar likelihoods is still a joint-model approximation.

The correct-group ranks are121/68/186/83 for the early pattern cuts and34/36/37/58 for density-isolate cuts. None reaches width32. Full covariance rescues the first density cut at rank24, but no receiver trajectory is changed. All recorded rank intervals collapse under the numerical allowance; the last density cut has542 tiny child-coordinate densities with unresolved relative precision, without changing its correct-group rank interval.

**Exact structural finding.** A common four-pattern/two-bit-polar toy has two equal-volume groups with identical scalar marginals, zero means and covarianceI/4, yet their joint log likelihoods differ by18.614. Joint versus exclusive ODMA support activity changes a mixed fourth cumulant from+1/16 to−1/16. Thus neither accurate scalar marginals nor covariance alone generally retains the relevant grouping information. This is a finite counterexample, not proof of the cause of all eight practical failures.

Report9 AW derives the numerical bounds, records the failed gate and gives the pair-characteristic formula for a next block calculation. Report10 records the unregistered evaluator. All107 focused tests pass;587,264 refined scalar values preserve all ranks, and68 independent continuous quadratures agree within3.609e-14. The experiment bank owns designs, complete work/uncertainty accounting, snapshots and PDF verification.

**Next gate.** Replace eight disjoint coordinate pairs in the scalar score by exact pair marginals, selecting them from receiver-available parent covariance and mixed fourth-cumulant information. Keep the eight child sets/priors fixed; validate numerical two-dimensional bounds and finite exact pair laws. Charge the frequency area and pattern overlap work. This is a bounded test of cross-coordinate group information, not another claim that a local ingredient is a complete decoder.

## 5 November — Pair-marginal gate adds no new retention rescue

**Progress audit.** AW's prior turn completed the numerical/report verification. This turn executes its declared eight-disjoint-pair comparison on the identical saved children and priors. Receiver-only selection uses parent covariance and mixed fourth cumulants; exact affine-character pair laws avoid payload enumeration but cost a two-dimensional frequency grid.

**Results.** Correct ranks123/72/186/83 and31/36/40/59 rescue only the first density cut, already rescued by full covariance and Gaussian pair blocks. Truth-selected best subsets of the eight pairs add no other rescue. Pair selection costs0.032–0.042s and the evaluator0.175–2.753s per cut, plus reconstruction. All20,400 refined pair values preserve ranks;32 independent two-dimensional integrals agree within9.615e-14. An initial192-node audit grid failed convergence and is preserved;320/512-node checks pass. All116 focused tests pass.

**Exact boundary.** Two opposite four-bit output-parity cells of a full polar transform have identical every-pair laws but joint log-likelihood contrast48.614 in the finite example. Thus the successful co-activity toy does not make pair marginals generally sufficient. Report9 AX derives bounds and this obstruction; Report10 records the unregistered evaluator. The experiment bank owns all costs, controls, snapshots and report checks.

**Next gate.** Park the sparse eight-pair score. A common maximum-weight spanning tree selected from the same parent guide can test broad pair coverage with255 two-dimensional integrals per state, using repeated scalar divisors to form a normalized tree law. Implement/check the identity and uncertainty propagation before testing the same cuts; charge every edge. It remains blind to the exact parity example. No new DEC, full receiver or B100 tractability claim is made; the broad goal stays active.

## 5 November — Tree coverage fails; an orthogonal projection exposes parity

**Progress audit.** The previous turn completed AX. This turn implements its common255-edge tree on all256 coordinates of the eight fixed cuts. Shared scalar exponents1−degree propagate signed denominator uncertainty, and all AX pair controls replay after the extension.

**Negative gate.** Tree point ranks122/61/182/94 and35/37/37/61 retain none at width32. The last numerical interval is[61,549]; its lower endpoint already excludes retention. Gaussian marginals on the same edges retain the first density case at32. Evaluator times4.392–78.326s,0.895–14.916 billion edge power entries and dense selection costs do not support this tree as a primary fix. All650,250 refined edge values preserve ranks and intervals;32 independent integrals agree within6.995e-14. Fixed-tree normalization does not ensure source-split consistency or normalize observation-adaptive tree selection.

**Exact new direction.** A fixed orthogonal four-coordinate Hadamard transform preserves the physical likelihood and white noise, but exposes AX's even/odd output parity in scalar marginals: contrast0 becomes47.750659422, versus48.613705639 physically. A checked projected-character query needs at most16 local sign assignments per pattern; a b87/Nc512/CRC16 probe uses8. This is a finite example and local primitive, not a practical retention result. All127 focused tests pass, with11 final tree/projection checks rerun after the last test addition.

**Decision.** Park further widening of this tree. Next specify receiver-only disjoint code-aware orthogonal blocks and compare projected scalar scores against identity and code-unaware rotations on identical children/priors. Preserve transformed-noise correctness, source volumes, numerical bounds and total selection/query cost. The complete projected scorer and meaningful B100 decoding remain open. Report9 AY and Report10 record the work; the experiment bank owns artifacts, initial audit-output corrections and verification. The broad goal stays active.

## 5 November — Projected scalar gate fails; stop local-marginal escalation

**Implemented gate.** Eight receiver-selected disjoint affine-parity blocks and four common-coordinate rotation arms are complete on the same eight AW child sets. Parity-Hadamard ranks147/89/205/84 and33/36/39/59 retain none at width32. Same-block Haar and shuffled-Hadamard rescue only the first density cut, already rescued by full covariance. All primary rank intervals are singletons. A post-hoc oracle audit exhausts all256 subsets of each arm and adds no new rescue. No full receiver or B100 performance result follows.

**Checks and costs.** All136 focused tests pass. Refining2611200 scalar values preserves every rank;64 independently encoded continuous integrals agree within1.322e-13. Default scalar scores replay exactly after projection hooks. Block selection costs .677–.720s/cut and parity evaluation .148–1.099s, plus recorded reconstruction/radius work. The experiment bank owns complete operation/cache counts, source hashes, the corrected audit-only nonexistent-attribute reference, and the tightened subset interval comparisons.

**Exact limitation.** A checked five-resource, two-pattern polar example loses all pattern discrimination in its rotated scalar products despite preserving the full physical likelihood. Rotation moves information into or out of the dependencies that the product discards; it does not generally improve the representation. Normalization also does not repair source-refinement consistency.

**Assessment.** The user requested a frank progress update. There are useful algebraic findings but no convincing tractable DEC14 replacement. These negative results reduce confidence in local-marginal repairs, not establish impossibility of joint decoding. Park this score and stop tuning block counts/rotations/coverage. Before another implementation, identify a constraint/contraction schedule retaining a specific missing joint dependency and audit its source refinement plus frontier/separator cost against existing algebra. No affordable construction is yet established. Report9 AZ and Report10 are updated; the broad research goal remains active.

## 5 November — Exact multiset boundary states work, but inspected target widths are large

**Progress from the previous turn.** AZ completed the four-arm projection gate, independent audits and oracle subset controls. Its negative outcome changed the next action to an explicit joint-constraint representation, not another marginal score.

**New operation.** A common-pattern count trellis now retains histograms of the complete shared parity state. Multinomial transitions preserve the IID source and physical sum likelihood; a whole-word match flag yields a selected multiplicity law. The actual six-bit/CRC8 two-user calculation agrees with exhaustive ordered sums. A four-output parity code handles100 users with101 interior states and364101 allocation entries in .408s for evidence, independently checked through a110-digit generating-polynomial calculation. This is a conditional small-code reference, not B100 decoding.

**Width audit.** The best of26 inspected b87/CRC16 sequential orders still needs47 shared bits; its two-user histogram space is about9.90e27. A fixed bit-reversed binary tree has36-bit edges and a59-bit local constraint. All8192 sorted supports of the declared large placement bank cross its natural midpoint with rank87. Independent binary-array elimination verifies140 sequential maxima and both maxima of12 trees. These are representation/layout costs, not a proof of general decoding hardness.

**Useful algebra.** Imposing c independent equations changes a fixed cut rank by at most c in either direction; conditioning can increase width. In the inspected large bit-reversed codes, CRC16 raises maximum rank by15 relative to the same-mask free-input parents. Removing CRC changes rate and is not an adopted encoder change. At least37 independent constraints would be necessary to push the47-bit sequential maximum below11, before any guarantee of affordable discovery.

**Checks and record.** All148 focused tests pass, including12 new tests. The experiment bank records initial tuple-index/JSON-integer corrections, immutable successful v2 artifacts, final snapshots, underflow metadata and the independent high-precision evidence audit. Report9 BA and Report10 describe the operation and its limitations.

**Next action.** Keep the exact low-width reference; park complete target tables. Test whether observation-weighted joint boundary messages admit a compact approximation that preserves affine-cell likelihood contrasts and complete-word tails on the enumerable six-bit/two-user code. A small result must be accompanied by a way to construct its representation at large B without first building the full table. Unknown patterns and full multiuser continuation remain open. The broad goal stays active.

## 5 November — Procedural positive joint compression: proposal survives, evidence gate fails

**User clarification.** The preceding count was approximately10^28, not2^28. It counted unordered two-user boundary histograms after an exact regrouping; the best inspected sequential single-user boundary still has47 bits and the payload alphabet remains2^87. It was not a new tractable approximation. The user was told this explicitly before continuing the authorized goal.

**Construction.** BB implements a tensor train for the square root of the two-user payload likelihood. Each observation has an exact four-character expansion, allowing procedural multiplication and rank truncation. Squared amplitudes define positive joint laws, selected whole-word count tails use masked contractions, and right-canonical prefix masses produce paired candidates. This uses established TT/Born ideas, preserves explicit code and between-user factors before compression, and does not first enumerate the alphabet. It is conditional on known pair placement and is not a full multiset URA receiver.

**Evidence.** On32 favorable actual b6/CRC8, balanced, known-pattern two-user cases, rank8 gives32/32 truth-containing final lists and zero conditional count regret. Maximum log-evidence error is nevertheless5.526 and early unordered-law errors can be large. On32 matched controls with added Gaussian variance24/256, rank8/16/32 gives median unordered TV .568/.192/.0393 and mean conditional count regret .1213/.0198/.0040. Truth appears in29/30/31 lists versus31 for exact prefix search. The largest train stores4640 entries versus4096 in the tiny exhaustive table. This added noise is not a simulation of24 coded users. The result narrows the useful claim to a possible pair proposer; it does not support direct grouped-evidence scoring.

**Verification.** All155 focused tests pass, including seven new tests. An independent audit verifies all source/input hashes, reconstructs64 exact likelihoods, adds exact-prefix controls, and verifies full-rank64 endpoints. The experiment bank owns immutable panels, sources, costs and the optional variance-offset interface change between them. The exact-arithmetic accumulated error bound is vacuous in all final soft cases at ranks8/16/32; no floating-point certificate is claimed. Reports9/10 record the construction and both outcomes.

**Next action.** Keep the checked positive joint proposal, park direct group-evidence use, and make one bounded supplied-pair b87 comparison against joint/XOR SCL before receiver integration. Charge construction/search and avoid truth-guided rank/order choices. Full multiuser continuation and unknown pattern allocation remain open. The broad goal stays active.

## 5 November — Partial large train gate and a parity-spectrum explanation

The declared three-context b87 gate stopped after five first-context rows: both SCL controls and three completed train arms found neither true component, with higher cost for the train. The next arm failed in NumPy SVD; a separate reproduction captured a finite matrix. Retries of that run stopped. An explicit `gesvd` replacement is independently checked, and all163 focused tests pass, but the large panel has not been rerun. The experiment bank owns the partial results and numerical artifacts.

Report9 BC derives the exact singular spectrum of independent parity observations crossing a payload cut. The actual generator admits43 such rows. Their sharp posterior is compact as affine equations but requires large rank in this basis, even allowing signed amplitudes. This motivates informative parity coordinates with exact local likelihood factors before compressing the remaining evidence. It is a selected-observation result and a proposed preconditioner, not a completed decoder or proof of full-posterior hardness. Finish the declared numerical gate before integration.

The user requested periodic editorial and file cleanup while continuing the research. Recent report material was reviewed: Report10 now cross-references the derivation/results instead of repeating their numerical table, and obsolete render drafts were removed. Keep future additions concise, preserve the existing structure, and retain only useful implementations and reproducibility evidence. The broad goal remains active.

## 5 November — Parity coordinates improve small inference but still lose large-pair mass

The repaired 18-row train gate completed with no true component discovered on any of the three large contexts. The BC preconditioner is now implemented: informative independent output parities become paired coordinates, their local joint likelihoods are absorbed exactly, and the remaining factors are compressed. Matched order-only controls isolate a substantial small-law/evidence improvement on all 32 soft cases. Neither tested rank recovers a large pair.

The rank 16 observer audit localizes the problem beyond beam pruning. Every generated pair outranks truth under the approximate law, while truth has higher physical likelihood; approximate evidence is even below the contribution of that single legal pair. Retain the exact coordinate reference, park the single-pass guide, and test four fractional-likelihood passes at rank 8 against one rank 16 pass at charged work. The target must be unchanged and no truth may guide construction.

All 169 focused checks pass. Independent audits verify 26112 physical pair scores, 32 small-law replays and all three large failure diagnoses. Report 9 BC was updated in place, Report 10 keeps the implementation assessment, and the experiment bank owns the detailed results and source artifacts. No new report entry or decoder ID was added. The broad goal remains active.

## 5 November — Fractional compression fails; affine activation reveals a rank barrier

The fixed four-pass rank-8 gate is complete: small-law errors worsen and all three large pairs remain undiscovered. One-pass controls replay exactly; independent audits verify 4,608 physical pair scores and all 32 small fractional laws. All 173 focused tests pass. BC was updated in place, and both tested compression schedules are parked while their exact parity-coordinate reference is retained.

BD records a different exact representation: positive mixtures of affine parity groups, with source masses and subqueries computed by binary ranks. Its full-strength auxiliary activation leaves no free bit in any of 2,304 sampled large groups, including supplied-SCL and observer-only true starts. Exhaustive small checks verify the identity and detailed balance; independent binary-array elimination checks 27 large ranks. This is established auxiliary-variable methodology specialized to the present code, not a generic novelty claim or a new decoder.

Next test partial activation with an observation/source-fixed scale and an exact remaining-likelihood correction. Measure useful accepted movement as well as freed dimensions. Detailed contracts and failure metrics are in the experiment bank; Report 10 only updates the implementation assessment and coverage row. No new Markdown file or decoder ID was created. The broad goal remains active.

## 5 November — Corrected activation fails; keep groups before drawing endpoints

The fixed partial-activation/Metropolis gate completed all 128 small and 48 large rows. Partial activation frees many dimensions, but every proposal from the large SCL starts is rejected; source starts make 91 moves without discovering any true component. Full activation remains frozen. Seven new tests and the full 180-test focused set pass; independent audits verify 45,056 physical step scores/acceptance ratios and replay six large chains.

BD now proves a uniform point-proposal bound for the declared scale rule. With 135–144 free bits, 256 proposals from an incorrect start have probability below 1.22e-9 of generating a specified complete pair. This explains the scale failure without a temperature sweep; it does not cover marginal word discovery or recombination. Park the tested move.

The next construction retains affine groups while applying likelihood factors. Each exact group update has a constant branch and a parity-intersection branch, with rank-based integrated weights. A small exhaustive reference verifies every mixture prefix; bounded weighted particles and the large gate remain proposed. Record true-group extinction separately from endpoint discovery. Report 9 BD was updated in place, Report 10 updates only the role, and the experiment bank owns the full contract and costs. The broad goal stays active.

## 5 November — Forward groups lose joint explanations before code dependence arrives

The width512 forward filter completed128 small and12 large rows. It retains115 small true pairs but no large pair or component. Every large run loses all compatible groups after21–56 factors, before resampling, despite at least98 free bits in the surviving groups immediately before loss. The user's grouping question sharpened the observer: track complete multiset compatibility and represented point probability, not merely separate message coverage or group size. Every legal role assignment is included; truth never guides selection.

BD now gives an exact survival formula for the independent initial factors. Width512 survival through the134/132/143-factor prefixes is below4.80e-8 in all three contexts. Hard branch sampling discards alternatives that an exact soft product can retain compactly. This is a reason to change representation, not enlarge this filter. Biased affine groups remain a candidate, but their weighted query formula is exponential in added constraint rank; the remaining factors have median coordinate support37–38. Reuse BC's exact coordinate insight without reviving its failed truncation.

All187 focused tests pass. Independent audits reconstruct all128 small laws, verify1,621 physical pair scores, replay three large filters without truth observers, and check the survival/weighted-query identities. The bank owns detailed contracts, costs and artifacts. BD was updated in place, Report10 adds a concise control role without a DEC ID, and no new Markdown file was created. Park this filter; audit biased normalization and dependent-factor compression next. The broad goal remains active.

## 5 November — Soft groups preserve alternatives but exact intermediate masses remain costly

The biased-source query audit completed846 profiles and all78 declared query attempts. Exact fixed/duplicate contraction and standard direct-sum decomposition reduce the work, but intermediate groups still reach component exponents35/38/38. The exponent16 cap completes52 masses and refuses26 before enumeration. Two post-hoc layouts at the first worst-cost groups leave harder-block trellis widths30/34/32. These are costs for stated paths/layouts, not impossibility bounds, and the masses are under the soft reference rather than the complete likelihood.

Independent checks verify5,604 component ranks and reproduce all52 completed log masses within1.43e-14 using positive calculations. All55 focused pair/prefix tests pass, including seven new tests. Keep this affordable exact reference; do not integrate its expensive middle ranks into the decoder beam. BD was updated in place, Report10 only extends the existing control role, and the experiment bank owns the detailed contract and artifacts.

Next test a reliability-adapted parity-check guide for weighted joint queries, with explicit full-support proposal probabilities and exact importance weights. This is established code-decoding methodology; it must earn its role through exact mass/sampling controls before outer-search integration. BP probabilities and finite ESS are not automatically calibrated group evidence. The broad joint-decoder goal remains active, with all inter-user interactions retained in the target.

## 5 November — Guided products still miss mass; affine completion sometimes reaches it

The fixed basis/static/adaptive guide gate completed 576 rows across 48 soft-reference queries. Exact mixture densities and importance weights preserve the target, but median absolute log-mass errors remain about 0.25 and 11/88 adaptive exact rows miss by more than a factor of two. An exhaustive block witness shows a 59.7%-mass region is missed with 98.1% probability at 1024 draws. Park this guide as a calibrated scorer; retain it as a charged comparator, not a paper-faithful ABP result or full receiver.

A post-hoc test uses affine combinations of legal sampled configurations to generate unsampled members of a rank-eight flat, with exact local scores. Among 24 receiver-only fits, four add over 1% previously unsampled target mass. One fit raises covered mass from 39.6% to 94.0%, while three other fits on that block remain near 40%. This identifies a possible joint discovery mechanism and its instability. The half-original/half-flat proposal has full support and a checked second-moment bound; no fresh sampling or full-message gain is claimed.

All 67 focused tests pass. Independent audits validate 1,130,496 legal samples and 8,667,136 mixture-component density evaluations; exact small-block controls separate marginal guidance, joint dependence and rare-weight effects. BD was updated in place, Report 10 extends the existing control role, and the bank owns detailed data/costs. Next test bounded alternative-flat search against the same candidate bank without closure. The broad goal remains active.

## 5 November — Bounded flat search exposes direction and completion barriers

The declared 24-bank follow-up ranks four alternative flats through rank eight using sixteen candidate directions, with exact local mass and a deduplicated union. The 11-bit preferred block reaches 95–99% coverage in all four banks, but bank plus search inspects 60–86% of that full space. The 15/16-bit blocks remain unreliable. Matched extra ordinary draws beat the complete searched bank on three of twelve preferred rows; beam search has median cost 0.0190 s versus 0.00506 s. Fresh corrected evidence remains outside a factor of two in six of twelve preferred rows. These are reference-block diagnostics, not decoder gains.

Exact distance profiles separate excluded directions from failed continuation. One missed 54.4%-mass region first becomes reachable after four pool directions; another 20.3%-mass region needs ten and is excluded by the rank-eight construction regardless of width. BD adds the finite-rank reachable-set bound and a conditioned-product counterexample to diminishing returns of group mass. The likelihood basis still puts major omitted modes five to seven flips away, so a radius-two replacement is unsupported.

All 28 focused checks pass. Independent native-character evaluation checks 46,394 cached scores and replays 72 fresh estimates. Report 9 BD and the existing Report 10 role were updated in place. Retain the bounded comparator and park width-only expansion; next investigate likelihood-defined joint blocks with explicit construction, exact bounded local scoring and total-work controls. The broad goal remains active.

## 5 November — Exact block scores still search around incorrect anchors

The declared likelihood-parity gate completes 24 reference banks and all three original large contexts with guided/random controls. A restricted Walsh transform scores all 256 members exactly, including cross-user terms, after binary basis construction. Reference gains remain unreliable; all six large arms generate zero true components despite 65,759–86,316 new pairs per row. Every group excludes the actual pair. Closest guided groups retain 17/18/10 wrong independent parity anchors; deleting only violated equations requires at least 2^25/2^26/2^18 members even with oracle choices. This diagnoses the tested relaxation, not all grouping.

Negative individual Walsh contributions can occur at an optimal physical two-user symbol. Whole-factor regret removes that misleading cue, but its separately declared three-row gate still generates no true component and retains at least 18/18/11 wrong anchors. Local query costs across both gates are 2.14–2.61 seconds including initialization, observers and readout, with correction geometry added. All 29 focused tests and the correction's finite check pass. Independent audits verify 4,979 groups, 98,304 fresh reference draws and 685,809 original-channel pair scores within 4.55e-13.

The user's concentration question remains the right criterion: these groups collect alternative joint explanations, and observation-dependent likelihood supplies the link to plausible messages. A compact description or an exact local scorer does not guarantee that the constructed group contains the needed explanation. Retain the scorer and park these anchored searches. Next investigate full-cover bounds that retain uncertainty over complementary parity values, with measured tightness and total cost before pruning. BD and the existing Report 10 role record the result; no DEC ID or new Markdown file is added. The broad goal remains active.

## 5 November — Retrospective after the long exploration goal was cleared

The user requested a step back rather than another decoder variation. The audit distinguishes reusable exact algebra, positive local mechanisms, failed approximations and untested proposals. No new non-SCL complete receiver or useful large-payload scaling result was established. Early pair recoveries did not survive fresh replication, and later variants predominantly reuse three hard supplied-cell contexts. Their many rows must not be read as broad independent validation. The next full-cover-bound idea remained at preliminary literature/algebra review when exploration stopped.

The most useful retained material is joint-cell/source/support algebra; information-loss counterexamples; boundary and basis-dependent rank limits; exact soft parity initialization; and survival/anchor diagnostics. Generic trellis, exchangeability, tensor, auxiliary-variable and adaptive-basis methods are established prior art. Model-specific findings may support a theoretical contribution, but a novelty claim needs a focused priority review and a decoder contribution still needs matched held-out recovery evidence. Current failed schedules are parked without claiming whole families impossible.

The pre-goal 3 November restructure PDFs were 85/28 pages; before this review they were 133/37, with eighteen added entries AM–BD and no new DEC IDs. Ownership was preserved but presentation drifted: Report 9 repeated experiment chronology and Report 10's complete-receiver heading covered conditional components. The handover now leads with a thematic assessment, reports distinguish their evidence tiers, stale stage text is corrected, and BD's repeated experiment narrative is shortened. Mathematical identities, fixed contracts, earlier controls and reproduction artifacts remain. No automatic next research run is selected.

## 6 November — Reopened goal: dependent-support bound gate

The user resumed the goal after the retrospective. The interrupted first turn reviewed evidence but made no research edit or new finding. The fixed IID/count-PUPE contract and parked receiver schedules remain in force.

**Mechanism before implementation.** BD's last groups exclude useful pairs through wrong complementary anchors. Instead of fixing those values, project the entire legal pair cell onto small sets of output coordinates and maximize the complete four-state channel product over that exact image. For disjoint output blocks S, U(C) = sum_S max_{z in image_S(C)} ell_S(z) upper-bounds every legal complete-pair log weight. A parity split keeps both children; no uncertain value is discarded by the representation. Dependencies within each image, including cross-user channel terms and all supplied source equations, remain exact. Dependencies between blocks are relaxed. This is established local-consistency/bounded-inference methodology, not a novelty claim or a selected decoder.

**Reason for this gate.** Pair-XOR enumeration of the actual b87/Nc512/CRC16 generator finds 384 four-output relations of rank 192. Their connected supports have eight outputs each and projection rank at most five per role, so exact joint tables need at most 1024 entries. The previous disjoint-check penalty did not solve all overlapping checks inside these components. The proposed audit tests that stronger finite operation, not a larger check-packing or beam sweep. A compact component alone is not evidence that the bound will guide discovery.

**Object and costs.** This is a maximum-leaf upper bound under the frozen supplied-cell Gaussian-outside likelihood, not a group mass or calibrated continuation. With r free source bits, exp(U(C)) bounds the cell mean and 2^r exp(U(C)) its unnormalized sum; these may be loose. Ordered pairs retain repeats and complete message identity; a subsequent count-tail readout would still require normalized joint weights and discovery. No new readout or full receiver is implied. Charge generator encoding, pair-XOR enumeration/storage, component construction, affine-image elimination, all table entries and factor evaluations, repeated cells, comparisons and any reused candidate generation. All-pattern and outside-user work remains absent from this conditional gate.

**Bounded falsification.** Freeze all three archived hard pair contexts. Construct a complete depth-eight binary affine partition using the existing receiver-only relational split rule, with no pruning or truth-dependent choice. Evaluate exact component bounds, single-output support bounds and the existing equal-span bound on the identical 256 cells. Truth only measures containing-cell ranks and leaf-to-bound gaps; freshly rerun SCL512 candidates give charged legal lower witnesses. Independently enumerate small legal pair spaces to check projected images, upper-bound validity, refinement monotonicity, multiplicities and code consistency. If exact local closure still cannot discriminate the useful cells at its charged cost, do not integrate or enlarge it automatically. A favorable diagnostic would require a separately declared search comparison and fresh large contexts before any receiver claim. Primary prior art: Dechter and Rish, JACM2003, https://ics.uci.edu/~dechter/publications/r62.pdf; Santi, Hager and Pfister, ISIT2018, https://arxiv.org/abs/1804.10319.

**Completed gate and assessment.** All three old contexts completed with no search integration. Exact component bounds change containing-cell ranks 7/28/1 to 10/13/1: no new width 32 retention. Every one of 768 cells still bounds above the true leaf, by at least 79.57 log units. The exact product-image dimension exceeds the actual pair-cell dimension by 464 in every case. The unrestricted single-user gap is 319−87=232; this identifies the cross-component affine information missing from this relaxation, not a hardness or posterior-error bound. The small components solve overlapping checks correctly but leave their global association unresolved. We have narrowed a specific bound architecture, not advanced complete-message decoding.

All 47 focused tests pass. Independent elimination of payloads from augmented original-generator/output equations verifies 50,115 image ranks/maxima and 38,679,075 states with zero score discrepancy. The bank owns full costs, snapshots, reproduction and report verification. Extend Report9 BD and the existing Report10 conditional role, without a new letter/DEC ID. Park this standalone bound; no automatic block-size or best-first sweep is justified. The active research goal remains unresolved. A next proposal must provide a distinct way to use the missing cross-component constraints at affordable cost, including construction and readout; no such receiver is selected by this gate.

**Report verification.** Reports 9/10 rebuild to134/37 pages, with affected pages visually checked and final PDF/source hashes recorded in the result directory. The new algebra occupies one page; an orphan heading and nearly empty page were corrected. No unresolved references or overfull boxes remain. The dirty worktree and historical controls are preserved; no commit/reset was made.

## 6 November — Common-parity joining before any additional search

The previous goal turn is progress: a completed matched bound gate and an independently checked 232-per-user joining deficit changed the next question. The deficit is not an unstructured list of 232 hard decisions. Apply the existing polar transform across the eight high-index positions of each length-eight output component. The fixed mother code has active length64 constituents with dimensions11,1,16,23,52; all16 CRC coordinates lie in the last constituent. The dimension-one constituent is a repetition code. Independently intersecting the64 nonconstant component row spans gives exactly one common parity, payload bit75 (integer-key convention), per user. This is an algebraic property of the fixed code, not observation/truth selection or encoder redesign. Generalized-concatenation interpretations of polar codes are established; see Lee et al., Flexible soft-output decoding of polar codes, 2021, https://link.springer.com/article/10.1186/s13638-021-02042-x.

**Mechanism before implementation.** Let s be the two users' common parity values. For each component retain the whole four-entry function M_S(s) = max ell_S over its exact image with that parity. Join the components before maximizing: U_join = max_s sum_S M_S(s). This is no greater than sum_S max_s M_S(s), and still upper-bounds every legal complete pair. Both uncertain user parities and their dependence remain present in a four-state table; no anchor is fixed. Observation values weight these states collectively over64 components. Every local image is evaluated once and binned by s: no larger local exponential table is needed. This addresses the independent-block consistency loss by actually enforcing a global common variable, rather than enlarging blocks or repeating a failed pruning schedule.

**Scope and cost.** This remains a maximum-leaf bound under the same supplied-pair/Gaussian-outside target. It preserves the inclusion of every legal source pair, ordered identity and repeats; the relaxation still includes globally illegal configurations, so it is not a normalized posterior or count-tail provider. The exact shared-bit join can remove at most126 of the464 missing joining equations when both bits are free in all64 components; measure the actual rank. Charge common-span construction, affine reduction/expression, every local table and sector reduction, storage of the four-entry messages, identical frontier extraction and any reused SCL witnesses. Candidate discovery/readout and unknown-pattern work are still absent.

**Frozen discriminator.** Reuse exactly the existing768 cells and three roots, with all input/source hashes frozen before evaluation. Compare separate and shared maxima on identical local images, check every sector against independently constrained-cell bounds, and use exhaustive small pair spaces with contradictory block preferences, affine offsets and repeated words. Report same-cell ranks, upper-bound gaps, eliminated consistency rank and added cost. Truth only evaluates these frozen outputs. A useful result would require a separate search/fresh-context gate; a null result does not authorize a sector-width, block-size or iteration sweep.

**Completed gate.** The global join tightens all768 frontier bounds by8.382–15.046 log units, using identical local images and factor evaluations with13–16% extra scoring time. Containing-cell ranks10/13/1 become14/18/1; every control already retains these cells at width32. Smallest joined gaps above truth remain75.94/79.30/70.79. The join eliminates126 consistency equations, but338 remain in every sector. This is a valid affordable global dependence operation, without evidence of useful discovery/retention. Park its use as a standalone search bound; do not launch a beam search from bound tightness alone.

All50 focused tests pass. The independent augmented-equation audit verifies200,460 block images,38,681,388 states and3,084 sectors with zero score discrepancy. Shared setup, identical original frontier/SCL costs, cell reconstruction, source projections, expression work and sector reductions are charged separately in `results/polar_pair_dependency_bounds_2026-11-06/shared/`. Source snapshots preserve relative paths after a pre-run basename-collision correction; no result-driven change was made.

**Checkpoint and next question.** We are closer to an explicit description of the missing coupling and have implemented one small exact part of it. We are not closer in demonstrated complete-message accuracy. A structural-only audit finds bit-reversal trellis widths5,1,8,11,6 for the five length64 constituents, versus10,1,14,17,11 in natural order. This justifies an algebra/cost examination of exact whole-constituent joins, not an automatic iterative multistage decoder or posterior claim. The full code, CRC/source coupling, complete-word association, unknown patterns and other-user uncertainty remain. Extend BD and the existing Report10 role; keep the active goal unresolved.

The constructed first constituent trellis has1,580 single-user transitions and45,352 ordered-pair transitions with at most1,024 pair boundary states. Keeping the common parity would require four such sectors. This is a concrete finite computational lead, before any observation-weighted gate. `shared/structure_audit.py` reproduces the profiles and transition counts; no fresh receiver run has occurred.

Reports9/10 were consolidated in place and rebuilt to134/37 pages. The affected pages and bibliography were rendered and inspected; a mostly empty page was removed by restoring normal section flow. Final logs have no warnings or unresolved references. `shared/verification.json` preserves current PDF/source hashes, source-snapshot guards and the50-test/independent-audit result. No commit, reset or historical artifact deletion was performed.

## 6 November — Whole-constituent join gate, before implementation

The preceding turn is progress: an implemented shared-parity join, independently verified sector scores and a null retention result identify the remaining global coupling; the new structural trellis audit changes the available cost estimate. The distinct next mechanism enforces an entire length64 constituent code, not a wider local block, additional beam or iterative marginal schedule.

**Preserved information and observation link.** In each eight-output column, project the whole legal pair cell exactly and retain a16-entry function M_j(s,a,b): s is the shared repetition parity pair and a,b are the two users' constituent3 symbols. Maximize only over the other local outputs. Then U_3(C)=max_{s,c,d in C3} sum_j M_j(s,c_j,d_j), using the exact ordered-pair trellis of the dimension11 constituent. All constituent codewords and all four shared-parity values remain possible until the final maximization. This preserves code dependencies across64 columns that the previous independent maxima discard; the original four-state physical likelihood weights them. It is a standard exact trellis operation applied to this fixed-code relaxation, not generic-method novelty.

**Exact object and remaining limitation.** U_3 is the maximum of a specified affine relaxation, hence an upper bound on every legal complete-pair leaf and no greater than the shared-parity bound. Source-cell restrictions remain exact inside each projected column, but cross-column coupling to other constituents and CRC is relaxed. Ordered identity and repeats are permitted. A trellis path identifies two constituent sequences, not two complete messages. No normalized posterior, count-tail action or multiplicity gain is claimed; obtaining legal complete words and source-normalized decision quantities remains a separate requirement. The encoder, supplied pair cells and Gaussian outside likelihood stay fixed.

**Full charged cost.** Reuse and charge the frozen cell construction and SCL witnesses. Charge generator/coordinate construction, exact trellis preprocessing, every source projection and local image score,16-entry sector tables, four times45,352 pair transitions per query, dynamic-programming storage and backward path readout. At most1,024 pair boundary states are needed per sector. No observation-dependent codeword bank or full payload alphabet is constructed. Costs repeated over roots/cells are charged; an independent exhaustive projected-code audit is evaluation-only and separately timed. Unknown patterns and other-user inference are still outside this conditional gate.

**Falsifiable gate.** First verify finite pair trellises and affine-cell bounds independently, including ties, empty sectors, repeated words, affine phases and restricted source support. Freeze current sources before scoring exactly the same three roots and768 cells. Compare U_3 against the identical shared-parity control, report the full containing-cell rank/retention curve and total cost without choosing a favorable beam width after results. Independently enumerate the2^11 constituent codewords per role to check each root maximum and rank the transmitted partial pair under this relaxed score; truth selects no factors, layout or search. A tighter bound with no useful rank/discovery indication does not earn a beam run. Any positive indication needs a separately declared matched search and fresh contexts before integration.

**Completed gate and decision.** The containing-cell ranks change14/18/1 to3/25/2. Extra query time is6–7%; bounds tighten by20.86–33.92 additional log units. The exact global join enforces106 more equations, leaving232 cross-component constraints in all771 roots/cells. This proves an affordable whole-constituent operation and a mixed ranking effect, not transferable retention or complete-message discovery.

The independent exhaustive root audit ranks the transmitted partial pairs1428/723/37 among16,777,216 relaxed projected pairs per context. Role-swapped actual pairs are outside the supplied cells. Consequently a top32 partial-pair list from this exact score excludes all three, regardless of how accurately its later completion stage runs. This is the sharpest present boundary: affordable exact constituent dependence still admits incompatible omitted completions that over-rank the required partial words. It is not a claim that best-first search or every use of trellises fails.

All64 focused tests pass, including joint maxima/trace, ties, impossible sectors, repeated words, affine offsets and source restrictions. Independent equations verify all relaxation ranks and155,040 root-image states;50,331,648 projected-pair evaluations agree with the root optima within2.28e-13. The frozen declaration, sources, data, transition/storage accounting and reproduction driver are under `results/polar_pair_dependency_bounds_2026-11-06/constituent/`.

**Goal checkpoint.** We now have explicit, verified mechanisms for retaining some uncertain global parity information and a finite exclusion certificate for their direct partial readout. We still have no demonstrated useful complete-message mechanism or fresh-context transfer. Keep the operations, park direct search/readout use, and do not launch another constituent/beam escalation. No distinct next receiver is selected. Architectural reassessment is the next safe action; the user was asked whether to emphasize that algebra/literature reassessment or sharpen the scoped theoretical obstruction. The full research goal remains active.

**Association audit.** The independently enumerated top32 partial pairs contain true role components `(false,true)`, `(true,false)`, `(true,false)` in the three roots, including the correct shared-parity value. Thus each union lacks one required component: mere reassociation cannot repair the omission. This narrows the failure to component discovery/weighting as well as pair selection. A new component generator or broader uncertainty mechanism could still differ; no impossibility claim is made.

Reports9/10 were consolidated without new entry/DEC IDs, rebuilt to134/37 pages, and visually inspected on affected pages. Final logs are clean; `constituent/verification.json` records final PDF/source hashes and frozen source/input guards. All processes are terminal. The dirty worktree and historical controls are preserved, with no commit/reset.

## 6 November — Architectural reassessment: what must agree between exact factors?

The last completed scientific gate is progress; the subsequent paused/interrupted literature review produced no new experiment. The user delegated the strategic choice and resumed the goal. Choose algebra-first architectural reassessment rather than broadening the existing bound or claiming a general obstruction from three contexts.

A distinct candidate is dual agreement between exact constituent/source subproblems. Its observation terms are retained once, and reparameterization changes only where scores are paid. Exact local maximization supplies a global upper bound; agreement of maximizing assignments can certify a legal maximum. This is established LP/dual-decomposition methodology, not novelty. However, consistent low-order distributions need not come from one global law: graph-cover/pseudocodeword theory makes that a concrete concern. Primary references are Vontobel and Koetter, arXiv:cs/0512078; Sontag et al., UAI2008, https://proceedings.mlr.press/r6/sontag08a.html; Sontag, Globerson and Jaakkola, NIPS2008, https://proceedings.neurips.cc/paper/2008/hash/a1140a3d0df1c81e24ae954d935e8926-Abstract.html.

**Algebraic gate before a solver.** Test a stronger architecture than the affordable implementation would likely use: each full length64 constituent is exact, the entire CRC source factor is exact, and interfaces match the full four-state distribution of each two-user input/output bit. Seek an explicit two-point-mixture witness in the actual b87/Nc512/CRC16 code for which all such interfaces agree but the physical sum has no legal CRC-pair explanation. The polar parent is used only to construct a forbidden relaxation witness; the source encoder is not changed. Original balanced nonzero amplitudes preserve the support argument. This is a structural counterexample, not a typical-noise or PUPE experiment.

Write a,b=a+d for parent input words, with d CRC-valid and a,b having the same nonzero syndrome. If the only parent changes supported on the differing output coordinates are0 and d, their physical sum cannot be explained by a CRC-valid pair. If the CRC syndrome matrix restricted to differing input coordinates has full rank, another CRC-valid pair can match every input-bit pair marginal after symmetrizing the roles. Exact constituent and physical-column factors can independently symmetrize a,b. Verify all factor supports, full four-state marginal equalities, ranks and the no-global-pair argument independently. Then inspect whether a two-input parity exposes disagreement between a constituent's two-point law and the CRC factor's law, without fixing either uncertain bit. Charge construction and the extra interface/query width; a separating witness is not a decoder or a convergence guarantee.

The discriminator is architectural: either the proposed local agreement is enough for this construction (and no obstruction is claimed), or an explicit feasible but globally unrealizable law rules out treating it as exact. No LP/BP iteration schedule, heuristic cut sweep or fresh receiver run is authorized by the algebra alone. Legal support, joint association, normalized count decisions, unknown patterns and complete-message discovery remain the full objective.

**Completed certificate.** The first declared difference has input/output weights50/272, a one-dimensional parent subcode supported on its output differences, and full rank16 CRC syndromes on its input differences. A parent pair of common nonzero syndrome therefore has no CRC-valid pair with its physical sum, but a different CRC-valid pair matches every input-bit pair marginal. Symmetrized two-atom laws in the exact CRC, constituent and physical-column factors agree on all103 input and512 intermediate-output four-state marginals. The fractional law attains constant-free score0; every legal same-pattern pair has score≤-0.40723099 under the frozen conditional weights. This is a primal/dual relaxation-gap certificate, not a finite-iteration failure, and not a typical-noise/full-system claim.

**Preserved useful mechanism.** The constituent and CRC laws give opposite deterministic values to the same two-input parity (indices2,0 in constituent3), although both individual input-bit pair laws agree. A parity-distribution equality separates the witness without choosing either bit. For a symmetrized two-tuple law, singleton pair marginals plus relative parities along a tree on differing coordinates identify the unordered tuple. General mixtures still require additional information. The observed single-code marker raises boundary width5→6, while the natural full-CRC pair oracle already has2^32 states. Cheap evaluation of an explicit witness is not cheap repeated weighted optimization; no new solver is selected from this result.

The independent audit uses Kronecker encoding, integer polynomial division and dense binary elimination. It confirms feasibility ranks102/103, all marginal equalities,768 small output-support checks,768 input-support checks,602 separating-parity cases and728 tree-signature cases. Its first expected absolute rank was corrected: the valid difference leaves a one-dimensional nullspace, so the homogeneous rank is102, not103. The incompatibility rank gap is independently confirmed and no witness was changed. Artifacts are under `results/polar_pair_dependency_bounds_2026-11-06/consistency/`; no permanent decoder/test module was added.

**Goal checkpoint.** This narrows the architectural requirement: exact local code/source laws and complete single-coordinate two-user distributions still do not synchronize the dependent parity information needed for a complete message. Relative-parity separation is a concrete information-preserving operation, but discovery of useful separators, affordable weighted oracles, normalized count readout and fresh/full-system transfer remain unproved. Continue the user-delegated algebraic reassessment; do not turn the certificate into an automatic LP/BP variation or claim global impossibility. The full goal remains active.

Reports9/10 rebuild to135/37 pages. The new derivation, section transition, bibliography and updated assessment were rendered and visually inspected; final logs are clean. `consistency/verification.json` records report hashes and passing source/input/snapshot guards. No production code changed in this gate, and no unrelated tests were repeated. Historical controls and the dirty worktree remain preserved.

## 6 November — Separating an entire orientation face

The preceding turn made progress: a fixed-code consistency gap and a two-input separator were independently verified. The next algebraic check asks whether the separator rejects only the selected CRC belief or all source beliefs compatible with the same constituent laws. No iterative decoder is selected.

**Mechanism and scope before implementation.** Fix the symmetrized two-atom law of each complete constituent, with parent representatives a,b=a+d and d CRC-valid. A source pair with the same singleton marginals has form (a+delta,b+delta), where delta is supported on D=supp(d) and H delta=Ha. Matching a deterministic local parity h additionally imposes h delta=0. Thus feasibility and the number of compatible unordered pairs are exact binary-rank questions, not sampling estimates. The control is the previously selected two-input parity; the proposed refinement uses a CRC dual certificate, rather than another arbitrarily chosen parity.

For constituent blocks I_l, form f_l=H(d restricted to I_l). If s=Ha is outside span{f_l}, binary elimination supplies lambda with lambda^T f_l=0 for every l and lambda^T s=1. The local characters h_l=lambda^T H restricted to I_l are deterministic on each constituent's two atoms. Every legal word must satisfy XOR_l h_l(u_l)=0, but their local deterministic values have odd XOR. Matching these parity distributions therefore excludes every CRC belief on the fixed constituent face. If s belongs to the flip-syndrome span, constituent-wise role swaps give a CRC-valid input pair with those restrictions, and this source-consistency certificate must not exist; physical-column agreement is a separate condition. Neither orientation is fixed. For arbitrary weighted laws, the same derived check is legal but its usefulness and affordable factor queries remain separate questions.

This preserves association information lost by singleton interfaces; it is a support/cut certificate, not posterior mass, a new prior, or a complete-message bank. The IID source and multiplicities are unchanged: ordered alternatives are quotiented only by role exchange, with repeated words handled separately. No truth or exhaustive posterior selects a marker. The existing constructed witness is a structural diagnostic, not a received fresh frame.

Charge GF(2) elimination, marker construction and storage; compute exact boundary/transition counts for the original and marked constituent trellises without allocating large tables. A subsequent weighted join would retain all four parity-pair states per constituent and enforce their XOR, but exact weighted constituent oracles, normalization, repeated contexts and full-message readout are not supplied by this gate. The bounded falsifier is: enumerate small partitions/CRC systems independently; require the dual criterion to agree with exhaustive constituent-role flips, require the marker bundle to reject all singleton-compatible CRC alternatives, and independently recheck the actual fixed-code ranks. Also test whether the earlier one-marker control has a surviving source pair. No rank/beam/iteration escalation follows automatically.

**Completed family check.** The old marker leaves2^32 unordered CRC-valid alternatives; a replacement source pair is saved. The CRC-derived bundle rejects every such source belief with the original constituent two-atom laws fixed. Its flip-syndrome span has rank3; the combined feasibility ranks are19/20. Four markers carry new nonsingleton information, and a fifth is already a fixed bit. This is stronger than rejecting one chosen source atom, but it does not exclude all reoptimized constituent/physical laws.

The1,024-case finite audit includes8,192 exhaustive role flips,15,072 orientation checks and30 repeat cases. Independent CRC calculation and dense elimination agree. Explicit single-code trellises verify all pair transition counts;128 exhaustive weighted four-state XOR joins pass. Construction takes .0048s given the saved CRC matrix. The marked constituent6 has2^24 pair states and251,743,208 transitions; edge materialization in the current representation would need3.02GB, before scores/backpointers. These are inspected-layout counts, not runtime measurements or universal complexity bounds. All artifacts stay in the existing `consistency/` results location, with declarations and source snapshots. No production decoder changed.

**Goal checkpoint.** We now have a cheap, algebraically selected parity bundle that removes an entire incompatible orientation family while keeping a legal four-state soft interface. The weighted-factor workload remains unresolved and large on the inspected layout; this is not useful complete-message discovery or fresh-context validation. Do not promote the separator into another LP/BP receiver or optimize its nearby marker/order choices by default. The user-delegated architecture reassessment and full research goal remain active.

The frozen separator replay reproduces all non-timing scientific fields exactly and passes its independent audit. Its initial copy list omitted two scripts used only for hash bookkeeping; the corrected command is in the bank. Reports9/10 remain135/37 pages, with clean final logs and inspected affected pages. `separation_verification.json` preserves current source/PDF hashes and guards. Only the redundant replay directory created in this turn was removed; historical controls and the dirty worktree remain intact.

## 6 November — Dual-space joint CRC convolution: declared arithmetic gate

The preceding separator-family audit was progress. Its full-CRC weighted oracle is still unprovided. This gate checks a distinct algebraic mechanism, not another marker/order or LP iteration schedule. Report7 already owns primal same-pattern XOR contraction. Fourier/MacWilliams duality is established (Forney, https://arxiv.org/abs/0911.5508); no generic novelty claim is made.

Let C=ker H, rank(H)=r, and let phi_i(a,b) be a nonnegative four-state input-bit factor. Define hat(phi)_i(s,t)=1/4 sum_ab phi_i(a,b)(-1)^(sa+tb). The uniform ordered-pair source normalizer is Z_C=E_{C x C}[product_i phi_i]=sum_{u,v in F2^r} product_i hat(phi)_i((H^T u)_i,(H^T v)_i). This retains the entire legal CRC support and all pair dependence in those factors. Repeated words remain present; no division by two is applied. A queried bit/parity marginal does not identify complete messages.

Divide each Fourier factor by its positive00 coefficient. If its four entries are nonzero, its normalized matrix K admits a complex three-factor decomposition K_ab=A^a B^b C^(a XOR b), with log A=(log K10+log K11-log K01)/2, log B=(log K01+log K11-log K10)/2 and log C=(log K10+log K01-log K11)/2. Products over dual-code coordinates form three length2^r arrays. Their XOR contraction is a triple Walsh product, costing O((n+r)2^r), rather than4^r; marked derivatives require additional transforms at the same exponent. No parity value is fixed. Zero Fourier entries are explicitly outside this initial decomposition; they must be reported, not perturbed silently.

Floating Walsh cancellation may destroy an otherwise well-conditioned dual sum. The proposed arithmetic control rounds each complex array entry to a48-bit mantissa with a shared binary exponent per array, then performs the transforms/products in Gaussian integers exactly. This removes transform-roundoff cancellation, not local Fourier/log/exponential error or genuine cancellation in the original dual law. Charge the resulting integer bit lengths, array construction, preprocessing/cache, all forward/reverse transforms, marginal extraction, repeated queries and peak storage. The word-RAM exponent alone is not a total-cost claim. There is no reused SCL initialization.

Bounded falsification: compare partition and all four-state marginals with positive exhaustive sums on small legal codes; then compare full fixed CRC16 queries with independent analytic intervals derived from the enumerated dual minimum weight. Include weak positive and signed Fourier factors, and explicit positive input laws with small nonzero XOR coefficients that stress transform cancellation. A material disagreement or uncharged bit-growth defeats the claimed numerical/query advantage. Fixed-payload conditional references may be used only as labelled source-query controls. The gate is about weighted CRC queries, not a max-product oracle, a posterior approximation for the whole ODMA graph, fresh PUPE evidence, unknown patterns, or complete-message discovery. Extra incoming parity factors enlarge the extended code's dual rank and must be charged before receiver integration.

The initial arithmetic run passed its scientific checks but could not serialize the expected zero floating-control result as strict JSON. The retained amendment only records nonfinite controls explicitly, names the cap as an input-integer cap and stores narrow intervals as center/radius. Seeds, tolerances and arithmetic are unchanged. The corrected run completes. Before treating this as a general weighted oracle, the independent audit will also use exact integer polynomial sums for two strongly biased, CRC-incompatible separable inputs (bias denominators2^20 and2^26). This distinguishes transform cancellation, which integer Walsh removes, from cancellation already present in the dual law. Those diagnostic outcomes will be recorded even if they fail the query tolerance; they cannot be hidden by normalized-looking marginals.

**Completed query gate.** The nonzero-Fourier identity is implemented for partition values and every input-bit pair marginal. The actual CRC16 dual has minimum weight30. All32 small controls pass; nine full-dimension queries take .51–4.86s including marginal extraction. Three are explicitly pinned-source controls, six synthetic full-source factors. Floating transforms return zero on two positive-factor examples whose true normalizer is within3.47e-18 of one; integer transforms recover it. Peak process memory is390.61MB; source geometry uses6.75MB. Integer inputs reach2,111 bits and intermediates4,283 bits; the cap applies only to inputs, not all arithmetic.

Independent polynomial CRC construction, exact integer finite sums and rational large-code bounds verify the algebra and marginals. Twelve of32 integer-factor cases pass the nonzero-Fourier contract; the other20 explicitly test refusal. Genuine-cancellation controls with ratios about2^40 and2^52 pass the1e-8 tolerance, with worst observed error1.12e-9 and tiny negative marginal roundoff retained. Their absolute-dual queries cost an additional .156–.158s. These are finite numerical tests, not certified rounding or population evidence.

**Goal checkpoint.** This is a concrete advance in weighting: a complete CRC source normalizer and all joint input marginals are executable without the2^32-state pair table or full payload alphabet. It does not repair global factor consistency or discover messages. Important exact-zero Fourier cases and added parity-factor dimensions remain unhandled/unpriced for an integrated receiver. The next credible gate concerns those query requirements, not another BP/LP schedule or fresh PUPE claim. The full goal remains active.

The frozen gate and independent audit replay exactly apart from timing/process-memory fields. Reports9/10 rebuild to136/37 pages with clean final logs and inspected changed pages; the assessment was consolidated to avoid a reference-only spill page. `dual_convolution/verification.json` records source/PDF hashes and snapshot guards. Only redundant artifacts created by this gate were removed. The dirty worktree, historical controls and initial failed-serialization evidence remain preserved; no commit/reset.

## 6 November — Exact Fourier-zero support and marked source queries

The previous query gate was progress, but its nonzero-Fourier contract excludes uniform initialization and symmetric pair uncertainty. Extend the existing arithmetic mechanism only after an algebraic support check. A four-entry Fourier factor with support size1 or2 has affine support in F2^2. It factors into an A(s), B(t) and D(s XOR t) product with exact zeros retained as masks; the full-support logarithmic factorization is unchanged. Support size3 is not representable by one such product and must still be refused, not silently perturbed. This covers the important uniform/XOR-only zero cases without claiming every numerical table is covered.

**Marginal issue.** Differentiation cannot divide by a zero Fourier coefficient. The missing derivative is the contraction with that one Fourier factor replaced by a point mass at the absent state. Before contracting, solve the other affine dual-support equations together with the proposed state. An inconsistent system proves the derivative exactly zero; a consistent system receives a charged extra contraction. The base reverse contractions still give all derivatives at nonzero entries. For rank r, the affine support equations involve2r variables. The sum of rank losses on removing individual factor blocks is at most2r; a block with a rank loss d requires at most2d absent-state contractions. Thus at most4r such corrections can survive, not an automatic3n full rerun. Check this criterion by exhaustive small supports. Source-primal affine contradictions are also detected exactly before a zero normalizer could be mistaken for numerical cancellation.

The object remains the normalized uniform legal ordered-pair source average and all joint-bit marginals, with repeats present. Zeros are algebraic supports, not chosen parity anchors. Cache construction, support elimination, masks, integer widths, every extra query and readout are charged. A local parity factor is represented by extending each legal source word with its linear marker; m markers can raise dual rank from16 to16+m. This preserves complete source identity inside the sum but does not emit complete messages or handle unknown ODMA patterns.

**Bounded falsifier.** Check mixed full/affine-zero factors against positive exhaustive pair sums, including cases where a missing coefficient has a nonzero derivative, deterministic legal/repeated pairs and impossible supports. Verify uniform and XOR-only full CRC16 queries independently. Finally price all four previously selected nonsingleton markers using the fixed extended source code. A symmetric positive Fourier table with all three nonconstant entries1/16 gives three identical positive arrays A(s)=2^(-2 wt(H^T s)); an independent floating contraction has a standard Walsh forward-error bound because its l1 mass is close to one. Use that separately implemented reference to verify the dense marked query, and report the bit/memory/time costs. This is a source-query gate; it does not select a BP/LP schedule or establish fresh channel accuracy.

**Measured cost and exact reduction amendment.** The masked prototype passes48 small controls and all declared large queries. Eight uniform coordinates trigger24 derivative corrections and cost11.33s; the four-marker dense query costs19.40s. Before changing any factor or budget, exploit the point-supported Fourier factors: their equations constrain s and t to two affine cosets with the same nullspace L. Substitute s=s0+Lu, t=t0+Lv and rephase local factors. The contraction now has rank dim(L); all derivatives retain the correct phase and source normalization. This is an exact coordinate reduction, not pruning. A missing-coefficient replacement is itself a point-supported factor, so the same reduction applies to its correction. No-point dense queries retain the original rank. Run the same frozen panel against the saved unreduced control, and independently test affine offsets. The expected eight-uniform reduction is16→8. Add an explicit three-point-support guard before the affine-support rank accounting; the unsupported case must raise a clear model error rather than reach an assertion.

**Completed zero-support gate.** The unchanged eight-uniform query reduces every kernel from rank16 to8 and falls11.328→.134s;20/103 uniform coordinates reach rank0 and take .047/.043s. All48 finite controls pass. The XOR-only query takes .617s and proves all206 absent derivatives zero. These reductions are exact changes of coordinates on the same factors, not accuracy/beam tradeoffs. The four-marker dense query remains rank20 and costs19.001s plus .406s geometry; its cache is112.20MB and the whole process peaks at1.457GB. Thus the weighted source operation is executable, but repeated marked contexts are a substantial unresolved cost.

Independent audit:28 exact integer finite sums pass (worst1.60e-14);20 unsupported three-point Fourier supports are refused explicitly. Thirty-two affine-offset cases and242 enumerated support decisions verify rephasing and correction pruning. A two-input repetition code shows a5/12 marginal error if zero-coefficient derivatives are dropped. ActualCRC legal repeated/distinct deterministic pairs retain source mass2^-174; an invalid pinned repeat is proved impossible. A separately implemented marked reference uses exact dyadic inputs and a standard IEEE forward-error bound. Its normalizer/marginal radii are1.461e-13/1.204e-12; observed differences are3.31e-14/5.56e-17. The bound applies to this symmetric query, not arbitrary conditioned factors or the general integer implementation.

The frozen replay reproduces every scientific field and saved input/marginal array exactly, apart from timing/process memory. All declarations and both reduced/unreduced implementations remain under `dual_convolution/`. The source gate's original status string deliberately records that it awaited the audit; `zero_audit.json` and `zero_verification.json` record the completed verification. No source parameter, seed, tolerance or factor changed after observing the outcomes.

**Goal checkpoint.** This closes a practical gap in the weighted CRC operation: uncertain uniform/XOR-only factors and the selected marker bundle have verified normalizers and marginals without fixing source parity values. It does not close the demonstrated factor-consistency gap, deliver complete-message combinations, or validate fresh channel contexts. Three-point Fourier support, general numerical conditioning, other weighted constituent operations, observation-guided discovery/retention and unknown-pattern/count readout remain open. No iterative receiver or new decoder ID is selected. The full research goal remains active.

Reports9/10 rebuild to137/37 pages with clean final LaTeX logs. Report9 pages129–131/137 and Report10 page37 were rendered and visually inspected. System Poppler rendering was available; the optional repository pypdf import/text-extraction tool was unavailable, so layout verification used the rendered pages directly. `zero_verification.json` records guards and final hashes. Only the redundant fresh replay created for this gate was removed; its log and comparison result remain. Historical controls, failed attempts and the dirty worktree are preserved, with no commit/reset or unrelated test sweep.

## 6 November — Audit the complete weighted constituent interface

The affine-zero source query was progress. Before another implementation, inspect the remaining oracle contract. Earlier constituent profiles scored output symbols and one marker. Coupling a constituent to the full CRC factor also introduces arbitrary incoming four-state weights on its input bits. For a rank-k constituent encoder G, the required pair sum is over u,v in F2^k of input weights times output weights at uG,vG and marker weights. It is the weighted code generated by [I_k,G,h], with uniform factor4^-k if normalized as a local source average. Repeated inputs remain included; the marker is a deterministic output, not a fixed value or source change. This is a local variational/factor query, not the full channel posterior.

The omitted input factors cannot in general be absorbed into output-coordinate factors. On input space, logarithms of positive output factors contain only Walsh characters at the columns of G (and the marker). An input character e_i absent from that set is linearly independent of their span as real functions. This obstruction concerns unary factor substitution, not all auxiliary representations or algorithms. It applies already after fixing the second role. Verify the character claim on finite full spaces and count missing input forms for the actual constituents.

Bounded audit: construct all five fixed length64 constituents independently by Kronecker and butterfly transforms. Compare output-only/marked profiles with complete input/output/marker profiles for four prescribed layouts: inputs before bit-reversed outputs, the reverse concatenation, natural matched input/output positions, and bit-reversed matched positions. Markers are appended; no observation, truth, rank-based order search or post-hoc best-layout selection is used. Calculate exact cut ranks, pair-state/transition counts and both primal/dual convolution dimensions, without allocating exponentially large tables. Verify each rank by separate dense GF(2) elimination; check small weighted sums and explicit single-code transitions independently. This is a scoped oracle cost audit, not a new receiver or a universal width lower bound. If the full interface loses the earlier low-width advantage, do not extrapolate the cheap CRC query to a tractable coupled architecture.

**Completed interface audit.** The missing input factors are material: the bit-reversed matched full-interface widths are9/1/12/17/30, versus6/1/9/12/7 for output/marker-only queries. Before drawing a cost conclusion, the retained amendment adds exact multiplication of factors on identical forms and removal of constants. This reduces the repetition constituent to width0 and leaves the others unchanged. The initial profiles/sources remain preserved. No new layout or receiver heuristic was introduced.

For dimension52, the earlier output/marker dual rank13 becomes64 after adding and fusing all input factors; the full primal dimension is52. Its audited matched trellis requires2^60 explicit pair states, and the present primal/dual three-array method would use at least2^52 entries per array. The dimension23 matched frontier alone would require137.44GB at float64. These are scoped table/contraction counts, not allocated resources, measured runtimes or universal algorithmic lower bounds. All103 parent inputs remain part of the correct full factor interface.

Independent dense elimination checks every cut rank; Kronecker/butterfly transforms agree. Thirty-two finite positive-integer sums verify complete weighting, fusion, repeats, normalization and explicit transition counts. Thirty-seven finite character tests confirm that missing input weights cannot be replaced by unary output weights. The audit completes in1.96s and the frozen replay reproduces all scientific fields exactly. Existing Fourier/normal-graph duality and trellis state-space theory remain the prior art; no generic-method novelty is claimed.

**Goal checkpoint.** This narrows the actual architectural path: the verified CRC source query cannot simply be connected to the earlier output-only constituent trellises. The remaining factor interface is itself expensive on every inspected layout, before iteration, discovery or count readout. Keep the exact CRC operation, separator and special output-only queries, but do not build a coupled solver from an incomplete oracle-cost premise. A credible next mechanism must address full input/output weighting and useful complete-message construction together; no automatic order/rank/iteration sweep follows. The research goal remains active, with no fresh channel or full-receiver gain claimed.

Reports9/10 remain137/37 pages after extending BD's existing query discussion and consolidating the current assessment. Final LaTeX logs are clean; Report9 pages129–132/137 and Report10 page37 were rendered and visually inspected. `weighted_interface_verification.json` records source/input/snapshot guards, replay equality and final file hashes. Only the redundant replay created for this audit was removed; its log and both profile implementations remain. No production decoder changed, no unrelated test sweep ran, and the dirty worktree is preserved.

## 6 November — Test terminal sum-membership search before implementation

The full-interface audit was progress and rules out a direct assembly at the inspected costs. A different possible construction enumerates physical sum hypotheses by decreasing channel likelihood and tests complete source feasibility. GRAND and joint-detection variants are established prior art (Sarieddeen, Médard and Duffy, https://arxiv.org/abs/2207.10836; polar/NOMA joint CRC-SGRAND is also published, DOI10.1109/WCNC57260.2024.10571013). No generic novelty claim or transfer of their regimes is intended. The repository already supplies the same-pattern affine sum-fiber identity.

For normalized same-pattern two-user sums, zero coordinates determine the encoded XOR d; nonzero coordinates fix the first codeword sign. Solve L delta=d, then substitute v=u+delta into all supplied joint-cell equations and append the fixed-sign equations. Binary elimination yields exact feasibility, an affine family and its ordered cardinality2^f. Uncertain roles at zero sums remain free. Uniform source mass is2^f divided by the original ordered-cell volume, with equal-pair cases included; likelihood ordering alone targets individual-pair ML, not the count-PUPE action or posterior group mass. Complete-message extraction from a nonempty fiber needs its affine parametrization, and multiple surviving fibers/count readout would still need accounting. Unknown patterns and other users are not addressed by the conditional two-copy query.

Do not implement a guessing receiver unless its discovery workload is credible. Fix the same three archived hard contexts and all existing source cells/channels. Count distinct physical sum sequences, merging01/10 collisions. If each disjoint block has the actual sum plus b_j strictly better admissible sums, their product contains product_j(1+b_j)-1 sums strictly above the actual pair. Also derive a threshold U for ANY correct message: for each actual word and legal role, fix that word's bits and maximize the partner separately in every exact projected block; sum the maxima and maximize over word/role choices. Every globally legal pair containing either actual word has score<=U. Starting at blockwise best sums, choose a prescribed prefix of smallest runner-up losses whose total is strictly below the gap to U. All2^q combinations then outrank every pair containing a correct message.

Use both coordinate support and full eight-output blocks. For the stronger block count, restrict to the actual shared sector and complete dimension11 constituent pair only as an explicitly oracle-labelled observer: this family is a subset of the search space satisfying the earlier exact join. The receiver is not given these values. Scores and ordering are unchanged; truth supplies only evaluation thresholds/subsets. Compare all archived contexts, not selected favorable ones. Use exact dyadic arithmetic on stored float channel scores, independent forward/reverse projection checks, finite exhaustive product-rank tests, and exhaustive small sum-fiber counts including repeats. Charge preprocessing, projections and auditing; no SCL initialization or complete-message alphabet is needed.

This can reject only likelihood-ordered COMPLETE sum guessing with source membership used as a terminal test, even with the stated local joins. Constraint-guided skipping of whole families, different likelihoods, approximate early stopping, or discovery of useful messages through other constructions are outside the bound. A large workload is a reason not to build this receiver, not a universal decoding lower bound or a population result. No automatic queue/beam-budget escalation follows.

**Completed certificate and its limit.** Every archived context has2^64 distinct eight-output-block product sums above an upper bound on ANY pair containing either actual message. These blocks retain exact projected source support. The stronger family that also fixes the actual shared/whole-constituent pair has actual-pair rank lower bounds2^86.87/2^88.41/2^91.75, but its any-word bound is vacuous. The latter failure is retained explicitly: the2^64 any-word conclusion does not carry over to the joined family. These are observer bounds on complete-guess ordering, not evidence against early family elimination or all noise-guessing algorithms.

All three actual sums have ordered fiber size1 in their supplied cells. The finite audit checks3,618 sum fibers (104 repeated pairs included) and2,592 rank combinations. Independent forward/reverse projection checks agree on155,040 ordered states. The separate audit independently builds CRC/polar encoding and user-affine images, verifies exact dyadic role thresholds and saves two explicit physical sums per block. Even the worst combination of those choices exceeds the any-correct-word threshold; this certifies2^64 possibilities without enumerating them. Primary/audit work takes .766/.367s, including preparation and observers. Frozen replay matches all scientific fields exactly. No receiver was implemented, and no new data were presented as population validation.

**Status response and strategic closure recommendation.** The user asked how close we are to success or closure. The positive decoder objective is not close: exact source weighting is a real ingredient, but complete interfaces and useful joint discovery remain unresolved, with no fresh/full-system gain. We are closer to a defensible negative assessment. The full-interface and terminal-membership audits narrow two concrete assembly routes; they do not prove universal impossibility. There is currently no selected credible next construction. Recommend pausing this exploration with its exact primitives and scoped boundaries retained, rather than manufacturing another nearby variant. The goal remains active until explicit user direction; no completion or pause is inferred from the status question.

Reports9/10 rebuild to138/37 pages. The new proof and following section flow (Report9 pages131–133), final bibliography (138) and Report10 assessment (37) were rendered and visually inspected. Repetitive bibliography scope notes were condensed to remove a reference-only spill page, preserving citations and substantive caveats. Final LaTeX logs are clean. `sum_guessing_verification.json` records source/input/snapshot guards, exact replay equality and final file hashes. Only this gate's redundant replay and superseded spill-page image were removed. No production decoder or unrelated tests changed, and no commit/reset occurred.

**6 November, goal-status update.** The strategic impasse and unanswered direction request persisted through three consecutive goal turns, including the certificate/assessment turn. Read-only revalidation confirmed unchanged source/input guards, scientific certificates and report hashes. No additional implementation was justified. The goal was marked **blocked**, not complete or paused. The positive decoder objective remains unachieved. `CURRENT_STATE.md` reflects this status; the verification record's Markdown hashes remain the preceding assessment checkpoint, while its scientific and PDF artifacts are unchanged. Further research requires strategic direction or a distinct justified premise; no additional variant was started.


**6 November, explicit user pause.** The user selected “Pause the goal here”. The goal status was changed from blocked to **paused**, and research stopped. The decoder objective remains unachieved; all scientific evidence and reports are preserved. Only repository status text was updated.


## 6 November — Fresh B100 bounded-interference opportunity: prospective gate

The user has opened a new active goal: assess bounded multiuser explanations directly at B100, with the encoder fixed and every receiver cost charged. The previous grouped-decoder goal remains paused. Its final useful queries did not supply a receiver. The new question is narrower at its first gate, not a redefinition of the final objective: can correcting at most two physical interfering copies materially improve complete-message discovery, and are those corrections available without truth?

**Object and mechanism.** For a completed count action a, r=y-Phi a=noise+Phi(t-a)_+-Phi(a-t)_+. For a missed word w, an oracle correction either removes one other missing copy or restores one falsely cancelled copy. Rank corrections by their energy on w's placement support; this uses the true target pattern and truth-labelled error copies, but not target payload reliability or trial decoding outcomes. Prefixes of this ordering give fixed one/two-copy interventions. They preserve complete waveform identity, joint channel interaction and all legal source/CRC constraints inside the unchanged SCL512 query. No uncertain parity is fixed and no posterior normalizer is approximated. This is a list-discovery diagnostic, not a joint posterior law, multiset decision or deployable decoder. A corrected residual must eventually be supported by competing legal multiuser hypotheses; the oracle does not provide that construction.

**Controls and fresh population.** Freeze eight new placement seeds4601–4608, four frames0–3 each, before outcomes. Use the existing physical .5dB balanced B100/K100/b87/CRC16/Nc512/P8192/n30000 fixture, IID messages and known K/noise. Run native SIC once per frame, then the existing progressive and ungated-rollback four-by-eight SCL512 arms from that identical snapshot, alternating order. Preserve their returned count actions and candidate banks; do not alter historical controls. Use the ungated final action for the diagnostic, with no selection of the better arm by truth. Examine at most eight distinct missed IDs per frame, in increasing numeric ID order, recording all unexamined copies. Counts and duplicate-copy corrections are explicit.

**Six same-pattern queries.** For each examined missed ID, supply its true pattern to all six arms: unchanged final residual; top one/two oracle corrections; restoration of one/two accepted copies ranked by their observable residual correlation; and isolation by correcting all errors other than the target's missing copies. The last is an unrestricted oracle ceiling control, not a guaranteed decoding upper bound. All six use the same SCL512 kernel and the unchanged final effective noise variance, so LLR scaling does not confound waveform intervention. Rotate query order. A selected oracle prefix is not the best intervention over all size-two sets. Record newly discovered IDs absent from the entire native+rollback bank, lost hits, target multiplicity, correction identities/signs and availability in the candidate bank. The weak-release policy is truth-free conditional on the supplied target pattern; it is not an unknown-pattern receiver. A full final-residual pattern scan records target ranks and the already-executed rescue pattern queries. Native-stage query identities were not recorded by the historical control and cannot be reconstructed from rescue traces.

**Cost and falsification.** Charge geometry/balancing and code construction, native front end, each32-call continuation, full-bank pattern scans, candidate/count readout, every diagnostic SCL query, waveform reconstruction, correction selection/application, repeated contexts, hashes/serialization and process peak memory. Separate shared preprocessing and oracle observer work from each receiver total; sharing native execution cannot erase its cost from an arm. Frozen sources, inputs and strict JSON records live together under results/polar_bounded_opportunity_B100_2026-11-06. Independently check finite residual/correction algebra including duplicate copies before full frames. This32-frame pilot is descriptive, not a precise PUPE estimate or transfer validation. If the bounded oracle unlocks little beyond the unchanged list, bounded late residual correction lacks headroom at this operating point. If only corrections containing undiscovered words work, a candidate-only hypothesis beam is not justified. If weak releases already obtain the oracle gains, the evidence favours the existing simple mechanism rather than a new architecture. A promising gap warrants a separately frozen observation-driven construction and fresh validation, never truth-tuned selection or automatic width/iteration growth.


**Completed32-frame opportunity pilot.** Native/progressive/ungated controls miss246/189/181 of3200 copies. The ungated candidate-bank floor is178. Its two deep-stall frames miss80 and65; the cap leaves129 copies unexamined and examines52 missed IDs,49 absent from the full bank. Same supplied-pattern queries discover14 previously unavailable IDs unchanged,24 after one oracle correction,24 after two,14/16 after weak one/two releases and39 after correcting all other errors. Relative to unchanged, oracle1 gains10 and loses0; oracle2 gains11 and loses1. Seven of the10 one-correction gains require an absent message, while three use available false cancellations. Eight of10 involve the same pattern. Weak2 gains3 and loses1. These are list inclusions, not receiver gains. Whole-pilot input/source hashes, finite repeat/correction checks, controls and cost accounting pass. The initial source freeze failed on a synthetic imported-module filename before any frame; restricting snapshots to existing physical files fixed provenance without changing the declared design.

**Next bounded capability check, declared before queries.** The pilot reveals exactly three two-missing-message same-pattern contexts where one-oracle-waveform subtraction exposes the other: (4601,0,4418), (4601,2,6137), (4607,0,451) [the executable declaration will verify actual pattern IDs from records]. Select all such contexts by the previously declared oracle1 criterion, deduplicate by frame/pattern, and verify exactly two true copies at that pattern. On each, query the existing joint_four_symbol_scl at its existing width128 and the ordinary SCL512 control on (a) the actual ungated residual after restoring its accepted copies of this pattern and (b) the oracle isolated pair. Hold each context's two-user effective variance fixed in both arms. Preserve ordered pairs, canonical count identity, both terminal CRCs, exact physical rescoring and duplicates; do not supply payloads to the queries. This is a selected, supplied-pattern capability audit on development frames. It is not fresh validation or an unknown-pattern receiver. No widths/orders/restarts or alternate pair generator will be swept if this fails. The purpose is to determine whether the new collision opportunity can be served by the existing primitive or requires a genuinely different discovery mechanism. Charge source verification, geometry, residual construction, all pair/single calls and memory. The primitive retains joint parity/path dependence unlike independent single-user lists, but its future-frozen/CRC approximation and finite pruning remain known limitations. Passing would justify a separately frozen observation-only pattern-selection/integration gate; failing would specifically reject plugging this primitive into a candidate-hypothesis beam as the next step.


**Capability outcome and next question.** The existing joint128 primitive recovers both messages on two of the three selected actual residuals; ordinary512 recovers neither on all three. Isolating the pair gives the same2/3 outcome. This justifies one observation-only collision-discovery gate, not a revival of pair-MH or arbitrary grouped search. The frozen `receiver_gate_design.json` specifies top4 joint+single contexts versus24 ordinary contexts, fixed count readout, total costs and the conditional fresh64-frame panel. Mathematical assumptions remain those of Report9 EntryZ: exact local four-state channel, finite-prefix approximation, both CRCs and complete-message output. The new question is whether pattern selection and useful discovery survive the full frame and matched computational competition. This is closer to an executable component than the old oracle-only identities, but no full receiver advantage exists yet.

The independent audit initially tried to reproduce a floating residual hash from sorted serialized counts. Sorting changes summation order, even when the physical count action is identical. The audit now reruns the one native/rollback frame to recover its actual insertion order, checks its output/pool/batches, then verifies dense signed residual algebra and exact conditional replay. This does not change any experiment outcome. Future receiver traces should retain cancellation order explicitly alongside canonical count identity.


**Receiver gate interface correction before completion.** The original development run stopped at its baseline-action reproduction assertion after the first bank and one further frame. Passing the complete pool as `fresh` unintentionally admitted native accepted IDs into the repeated-candidate options. Restore the exact distinction between native valid IDs and the union of rescue `new_ids`; preserve the incomplete rows and initial frozen code. A separate all32-frame readout check precedes the corrected run. Also add the ordinary24-query unchanged-residual control, since restoring correctly cancelled words could handicap the original matched-context comparator. This strengthens the comparison without changing the joint method. `receiver_amendment.json` prospectively records both changes and requires beating both ordinary controls; repaired outputs live together in `receiver_repaired/`. No PUPE conclusion follows from the incomplete run.


**Matched gate completed and independently audited.** Correcting the native/fresh interface reproduces all32 original actions. The joint continuation misses175 copies versus171 for each24-call ordinary control, at mean total times9.313/9.331/9.330s including the original native+rollback receiver. Its four exclusive true IDs are useful: the same readout on the fully charged union bank misses167. The fixed joint allocation therefore fails on discovery opportunity cost, not because those pairs cannot be read out. All96 arm results and bank floors were independently rechecked, plus the complete joint path on4601/frame2. The128 joint and128 single calls are compared with768 single calls per ordinary arm; all add32 scans. The source/data guards pass. Stop this schedule at its declared gate; do not execute the conditional64-frame validation or tune its nearby budgets.

**Goal checkpoint.** We are closer in one narrow sense: simultaneous complete-message discovery now works on real full-frame B100 residuals and can survive the count decision. We have not established a useful matched cost/accuracy advantage or transfer. The dominant observed errors include a native trajectory with31 correct cancellations and no false cancellations that still leaves69 users unresolved. This makes further rollback-only work poorly justified. The next distinct research question concerns evidence from still-undecoded users before hard CRC acceptance, rather than a new top-pattern/beam/list tweak. No soft receiver is selected yet; review primary work and state the exact computational/approximation object before implementing one. The active goal remains active and unachieved. The old grouped-decoder exploration remains separately paused.

The next question is not a decision to implement soft BP/AMP. First distinguish unsearched true patterns from failed payload decoding on the correct-but-stalled residual. The eight-target pilot cap leaves that unresolved. A bounded, explicitly oracle-pattern diagnostic can establish whether soft multiuser evidence is even the relevant next requirement; it is not a new receiver or an excuse to restart the earlier approximation sequence.


## 6 November — Stalled-frame coverage versus payload diagnosis (prospective)

The previous turn made progress: a fresh32-frame pilot, a complete observation-only joint continuation and an independent matched-control audit. The fixed joint allocation failed and is parked. The next diagnostic addresses a different uncertainty left by the eight-target cap; it does not revise that receiver or launch its conditional fresh panel.

Select exactly the two already-observed deep stalls,4601/frame3 and4606/frame2. Recreate native SIC and verify its terminal residual, accepted words, candidate bank, round counts and physical observation against the archived records. Native stops on an empty round in both. Its terminal pattern screen therefore has remaining+5 entries. Compute that exact ranking once and annotate every missing copy's pattern coverage.

For every distinct true missing pattern, query the unchanged SCL128 and the already-established SCL512 comparator on the frozen terminal residual, without cancellation feedback. Truth supplies the patterns only to this explicitly oracle diagnostic. Separate unqueried-but-decodable targets from covered-but-undecodable targets and from targets still missing at512. Query each shared pattern once per residual/list size and preserve complete-message IDs and copy counts. These are finite legal lists, not a normalized posterior or an ML bound.

Two causal controls keep each frame's terminal effective variance fixed: restore every falsely cancelled copy; and isolate each missing word by removing every other true waveform and restoring false cancellations. The first uses at most two copies on these selected frames and is identical to the live residual on the all-correct trajectory, so reuse identical queries explicitly. The second preserves all missing copies of the target word and is an unrestricted oracle diagnostic. A gain under isolation only establishes waveform-interference sensitivity of this fixed list kernel; it is not a deployable repair or a guaranteed upper bound. All uncertain payload values remain free in the unchanged polar list query; no truth bits, CRC redesign or noisy-model changes are supplied.

Charge geometry, the full native replay, pattern ranking, source/waveform reconstruction, every unique query, source checks, output serialization and process memory. Freeze source and inputs before query outcomes under the existing bounded-opportunity results directory's `stall_diagnostic/`. Independently check copy/residual identities and terminal empty-round consistency. If covering every true pattern mainly reveals words outside the terminal screen, investigate screen/search allocation first. If most words remain absent even with supplied patterns but appear after isolation, a different interference-aware discovery mechanism is required before another receiver implementation. Neither outcome licenses a beam/list/iteration sweep or a claim about general decoding impossibility. These two selected reused frames are a cause diagnosis, not fresh transfer or a prevalence estimate.


**Stalled-pattern gate completed.** On4601/frame3, native leaves83 true copies and two false cancellations: its terminal screen covers67 copies; all supplied true patterns yield2/12 true IDs atSCL128/512, versus80/83 after isolation. Restoring the two false cancellations yields5/9, so this fixed list is not monotone under waveform correction. On4606/frame2, all31 native cancellations are correct: the terminal screen covers55/69 missing copies; supplying every true pattern yields4/10 at128/512, versus69/69 after isolation. Thus59/69 remain interference-sensitive at512 even with supplied patterns. There are65/59 empty CRC lists at128/512 on this correct trajectory. These are selected static-residual diagnostics; they do not rule out a hard-SIC cascade seeded by one of the few newly discoverable words. All native replays, residual hashes and empty-round checks pass. Unique diagnostic work is386 calls at each width; full in-process work33.525s, including13.537s native replay and1.944s geometry, with34.711s external wall time and476725248-byte peak RSS.

**Primary literature check and limits.** Ebada et al. demonstrate polar BP soft interference cancellation for identified/interleaved two/four-user GMAC settings; their model includes user-specific interleaving/phases and optional repetition, unlike this fixed unknown-pattern system (https://arxiv.org/html/2012.01075v1). Li et al. use soft polar outputs in ODMA pattern/data iterations, but with a three-segment MIMO/pilot architecture and reduced candidate sets; the reported gain is not transferable to our encoder/channel (https://arxiv.org/html/2608.28085v1). Yuan, Duffy and Medard provide a soft-output SCL codebook-mass approximation; its uniform-unvisited-leaf assumption is explicitly reported to mismatch some static-frozen codes (https://arxiv.org/html/2412.03623v1). None supports a new-method novelty claim or an unqualified calibrated soft-output assertion here.

For a channel-fallback soft list q_i(b) proportional to L_i(b)+U p_i(b), where L_i is listed legal mass and U is the estimated omitted mass, an empty CRC-valid list gives q_i=p_i and zero extrinsic LLR. This is an immediate algebraic limitation of that particular wrapper, not of all soft decoders. It applies to65/69 ordinary128 queries on the correct stalled frame. A nonempty legal constrained list or code-graph messages can avoid the empty-list identity, but their approximation/calibration and repeated-query costs require separate evidence. Do not transplant a literature receiver wholesale.

**Next lower-cost discriminator, declared before execution.** On the same correct stalled frame only, supply the full multiset of remaining patterns as an explicit oracle. Each other user's nonconstant code symbol is initially uniform in {+a,-a}; a zero generator row is a known +a contribution. A physical resource therefore has an exactly enumerable single-coordinate interference law under these incoming priors, with repeat patterns retained as independent source copies. Compare the original global-variance SCL128 query with (i) the known-support coordinate-specific mean/variance Gaussian query and (ii) the exact finite-mixture physical-resource query. Query each unique target pattern once, with no feedback, no truth payloads and unchanged SCL128/readout scope. This separates the value of interference-location information from new code-to-code soft feedback. The product of these coordinate messages is still not the full codeword likelihood; other users' cross-coordinate code dependence is omitted. Charge support construction, all mixture entries, code calls, native replay and geometry. Independently enumerate a small legal code's other-user messages to check the resource law, constants and duplicate patterns. If geometry alone supplies substantial discovery, unknown-pattern/occupancy inference is a prior requirement for any soft receiver; if it does not, code-driven feedback remains a distinct hypothesis. No new complete receiver or parked Gaussian group score is being proposed.


**Known-support initial-message control completed.** On4606/frame2's69 missing copies/68 distinct patterns, unchanged SCL128 returns4 true words with global Gaussian TIN,21 with coordinate-specific Gaussian means/variances from the supplied pattern multiset, and22 with exact initial physical-resource messages. The exact calculation uses112179 mixture entries, at most7 other unknown signs per target coordinate, and.068s message construction; each arm's68 SCL128 calls costs about.85s. Finite exhaustive other-message sums check constants, duplicate patterns and normalization. This oracle-support gain is mostly spatial interference information on this selected frame, not evidence that exact resource mixtures or soft code iterations are the dominant missing operation.

**Final causal check for this stall, declared before execution.** Static failure rates do not show whether the four globally-TIN-decodable messages could seed a normal hard-SIC cascade. Give only the remaining true pattern multiset to an oracle-pattern continuation at the existing width128, global remaining-count variance, parallel cancellations and30-round cap. Order those patterns by the existing observed residual screen; accept the first CRC-valid word for each queried pattern, without truth checks, one copy per pattern per round. Stop on no new decisions, cap or exhausted supplied pattern counts. Repeat words remain permitted if the supplied pattern count allows another copy. Truth payloads are evaluation only. Charge every query/scan, native replay, setup and continuation. If the cascade succeeds, this particular large stall does not establish that before-CRC soft feedback is necessary; unknown-pattern discovery/scheduling remains the first unresolved requirement. This is an oracle capability control, not a new ordinary receiver or a budget sweep.


**Oracle cascade completed and audited.** All69 remaining copies are recovered with zero false copies over10 rounds (4,4,6,8,9,7,9,13,8,1 acceptances),391 SCL128 calls and5.064s continuation. Total native replay/setup/continuation13.428s in process,15.319s external; peak447840256 bytes. This reverses the tempting conclusion from the static lists: a richer soft payload decoder is not demonstrated necessary for this stall. Unknown-pattern selection remains a genuine obstacle. The independent artifact audit passes all152 static target rows,68 support contexts, exact finite resource sums and391-query deterministic continuation, with7.107s additional audit work. Its first pass compared the insertion order of a remaining-count map; correcting that order-insensitive audit comparison leaves all query/acceptance traces unchanged.

### 6 November — Joint occupancy moment projection (prospective conditional gate)

**Failure addressed and distinct information.** The terminal independent absolute-residual screen misses every immediately decodable SCL128 seed on the correct stalled frame, while an oracle pattern multiset starts a complete cascade. Instead of fitting weighted payload groups or changing SCL, fit pattern occupancies together, so energy already explained by other patterns affects a pattern's score. This is a simultaneous activity surrogate, not a calibrated posterior or a revival of the failed Gaussian group likelihood. No payload parity is fixed. Zero fitted occupancy will not certify impossibility or remove legal messages permanently.

**Exact source identity and explicit approximation.** Let D[j,p]=amplitude[p,i]^2 on resource j=position[p,i]. The code has one constant output row. Mask every resource touched by that row under any of the8192 possible patterns; on all retained resources every user contribution has zero source mean. For independent uniform legal payloads conditioned on a pattern-count vector a, E[r_j^2|a]=noise_var+(Da)_j, including independently drawn repeated patterns and possible full-message repeats. Cross-resource code dependence remains in the noise of this moment equation. The identity is unconditional over source payloads; a data-selected SIC residual need not preserve that source law. Using it after SIC is explicitly a discovery surrogate, not a conditional-likelihood theorem. Discarding masked observations is a receiver choice, not an encoder/resource change.

Compute the convex projection min_(a>=0, sum a=R) 0.5*||D a-(r^2-noise_var)||^2 on retained resources, where R=K-number of accepted copies. Fractional a is a fitted mean count, not an integer action or a normalized joint source distribution; it supplies ranking only. Known-R is exact as a slot budget but false cancellations can bias the residual and fitted occupancy. Multiplicity is allowed up toR per pattern; complete IDs must still come from unchanged legal polar/CRC queries, with count readout/cancellations charged in any later receiver. No claim of posterior normalization or full joint parity preservation is made. The normalized IID source itself is unchanged.

**Construction and cost.** Form one sparse energy matrix from all P*Nc entries, mask constants from geometry alone, and solve by projected accelerated gradient with backtracking. A computable convex dual gap a^T grad-R*min(grad) certifies objective error; stop at gap1e-6*max(1,initial objective), maximum200 iterations, surfacing failure rather than raising the cap. Initialization is uniform R/P. Charge sparse construction, every forward/transpose multiply, backtracking, simplex sorting, memory and all query/readout work. Space O(P*Nc+n+P), arithmetic O((iterations+backtracks)*P*Nc+iterations*P log P), independent of2^87. Do not omit repeated fits if later incorporated in SIC.

**Bounded falsifier before a receiver.** Reuse only the two already diagnosed native residuals, freeze this script before outcomes, no parameter sweep. Compare descending fitted occupancy against (i) existing absolute-residual rank and (ii) the one-step negative gradient at uniform occupancy on the same masked data. This second control separates joint explanation from merely changing to an energy score. Use the unchanged native top(R+5) query count. Initially examine stored true-pattern SCL128 results only as evaluation: if the joint fit exposes no new immediately decodable seed, or fails to beat the matched marginal-energy guide, do not integrate it. Record all pattern ranks, coverage, solver gap/time/storage and source checks. A passing rank gate only licenses an explicitly cost-matched complete-message discovery experiment, not a receiver gain. Independent finite enumeration must check the source identity including repeats/constants, and an independent small constrained optimizer must check the projection and gap.

**Prior art.** NNLS/covariance activity estimation is established; Fengler, Haghighatshoar, Jung and Caire use it for massive-MIMO activity detection (https://arxiv.org/html/1910.11266v3). Their antenna averaging, pilot model and scaling results do not apply to this single observation of fixed polar-coded data. ODMA joint pattern/data inference also predates this work (https://ieeexplore.ieee.org/document/10105449/), with RA coding in that source; neither generic NNLS nor joint pattern inference is a novelty claim here. The only claim to test is useful discovery per total cost on this fixed system.


**Moment rank gate completed.** Both convex solves converge in24/26 iterations to certified objective gaps1.334e-6/1.197e-6, with.218/.233s fit time and about.024s matrix construction each. They retain29678/29671 resources; the constant code coordinate occupies only322/329 possible physical resources in these sorted placement banks. On4601/frame3 no guide exposes either of the two static SCL128 seeds within86 queries. On4606/frame2, native absolute rank exposes0/4 seeds within74 queries, the masked marginal-energy control2/4, and joint projection3/4. True-copy pattern coverage is55/57/57. This passes the declared conditional rank gate, but the gain over the inexpensive energy control is just one seed and may vanish after a cancellation cascade. No new SCL query or receiver gain is included in this rank result.

**Prospective complete discovery/readout gate.** Freeze one receiver and controls on all32 development frames (4601–4608, four frames each), then64 untouched frames at4801–4808/eight each only if the development criterion passes. Each arm starts from the same fully charged native SIC output and unknown-pattern observation. Joint projection queries the topR+5 fitted occupancies; the masked marginal-energy and original absolute-residual controls each queryR+25 patterns per round. Their20 additional SCL128 calls price the observed.24s fit/setup work at about.013s/call, conservatively; actual total times, not this conversion alone, decide cost comparability. All three use unchanged SCL128, global remaining-count interference variance, first-valid unique-ID acceptance, parallel cancellation and no truth-dependent gate. Stop on an empty round,30 rounds, K accepted unique IDs, or512 joint/768 control continuation calls. This fixed call allowance is a cost control, not a new SCL-width choice. Read out every arm's generated legal IDs with the same existing multiplicity-capable count action, including its native pool and correct fresh-candidate interface. Archive the pre-readout action too, so discovery, cancellation and count selection remain separable. Source repeats remain legal; the intermediate native-style cancellation action is explicitly one-copy per distinct word, while final readout permits multiplicities under the existing restricted candidate rule.

Charge native initialization, full sparse matrix construction for each applicable arm, each repeated fit/scan, all code calls, atom encoding, count readout, storage and setup. The absolute control needs no energy matrix. Rotate arm execution order across frames. Report the original SCL512 rollback control alongside these arms, including its full native cost; it has a different continuation allocation. No shared work is silently removed from a receiver's standalone time.

Development passes only if joint projection has strictly fewer count misses than both ordinary continuation controls and the archived rollback control, mean total cost no more than15% above either ordinary continuation, and at least one true complete ID absent from both ordinary banks. Otherwise park this fixed mechanism without an immediate score/tolerance/query-budget variation. The fresh panel, if triggered with unchanged frozen source, must independently show fewer misses at the same cost tolerance; report frame-level variability rather than treating64 frames as strong population validation. A successful stage would be a fixed-encoder multiuser activity-guided receiver gain, not a solution to the old joint-parity/posterior goal. No receiver outcome is available at this declaration.


**Readout contract correction before continuing.** The first eight completed receiver rows exposed no comparison conclusion, but source review caught a structural mismatch: the reused native-anchored count action considers at most ten fresh IDs while more than six slots remain. It can discard a long successful SIC cascade. Stop and preserve that partial run, whose full external cost is recorded, and freeze `activity_receiver_amendment.json` before further outcomes. Anchor the same existing count rule in every arm to its completed continuation action; pass the full paid bank but keep already accepted IDs out of the fresh set so repeated-candidate eligibility uses the established residual gate. Search, scores, budgets, controls, source model and outcome gates stay unchanged. Independent finite checks require retention of sixteen discovered legal IDs and a genuine full-message repeat. The original source and eight rows remain under `activity_receiver/`; the repaired full run uses `activity_receiver_repaired/`. This is an explicit readout correction, not a hidden replacement of the first comparison.


**Complete activity gate: negative.** All32 repaired rows completed. Joint/energy/absolute miss192/167/236 copies, with bank floors190/165/234 and full mean times7.585/7.941/7.536s including native. Archived rollback misses181. Joint beats energy on0 frames, ties26 and loses6; no correct complete ID is exclusive to joint discovery. Both effective energy guides start a cascade on4606/frame2, but fixed512/768 query budgets leave25/11 misses; ordinary absolute ranking leaves69. The cheap energy control's apparent aggregate gain over rollback is concentrated in this one frame and it loses20/32 individual comparisons. The promised fresh panel at4801–4808 is not triggered; no substitute winner is promoted post hoc.

Full study291.740s in process/293.218s external, peak468746240 bytes, plus preserved85.717s stopped-run cost. Native replay227.333s and bank setup7.865s are included; per-arm standalone times charge native plus its own continuation. Source AST comparison confirms only the final readout call changed within the continuation. Independent audit of96 completed arms and24 preserved partial-run searches passes; the hard-frame full wrapper replay and finite repeated-message/readout checks pass. Audit29.739s, peak441401344 bytes. The rank-only projection has a separate2.355s direct physical-moment audit. No LaTeX report or encoder source changed during these gates.

**Research checkpoint.** Closer to a causal description of the actual B100 error regime, but not to a validated joint-decoder accuracy gain. Oracle activity information can resolve a long stall; a moment fit is affordable and can rank a useful extra seed; neither implies better end-to-end discovery per cost. Park this fixed point-occupancy rank construction, preserving its source/moment algebra and all result artifacts. A distinct next question is whether uncertainty over pattern activity can supply target-conditioned interference messages before hard payload decisions. The known-support control motivates it, but replacing unknown activity by hard fitted counts or a normalized list wrapper is not a derivation. Any continuation must first state the source/count normalization, tagged-user conditioning, feedback information, repeated-context cost and falsifier. No new receiver is selected and the research goal remains active and unachieved.


### 6 November — Tagged activity conditioning and exterior interference estimates (prospective)

The previous goal turn is progress: a complete frozen32-frame receiver gate, independent audit and scoped negative boundary. The point-occupancy ranking receiver remains parked. The next question concerns interference messages, not its ranking, budget or optimization tolerance.

**Exact conditioning identity.** For an exchangeable R-slot count law Q(A), write mu_p=E[A_p]. Conditioning a tagged slot to patternp weights Q by A_p/mu_p, not by the indicator A_p>0. Therefore the remaining-pattern means are m_q^(-p)=E[A_p*A_q]/mu_p-1[q=p]=mu_q+Cov(A_p,A_q)/mu_p-1[q=p], and their sum isR-1. Equal unconditional means do not determine these conditioned means. WithR=2,P=2, counts(2,0),(1,1),(0,2) weighted(.1,.8,.1) or(.4,.2,.4) both have mean(1,1), while tagging pattern0 leaves means(.2,.8) or(.8,.2). All source-legal states have positive weight in both examples. This is a finite corollary of Report9 AI's existing size-bias identity, not a new source law or novelty claim.

For the explicit approximation that payloads remain independent uniform legal words conditional on pattern counts, and after masking every coordinate which can carry a constant code output, the nuisance source mean iszero and Var(U_j)=sum_q D[j,q]*m_q^(-p). Thus only *conditional* mean counts enter a diagonal Gaussian message. Count uncertainty still matters in computing them; the conclusion does not extend to the actual posterior's nonuniform/correlated payloads. A normalized count law with incorrect conditioning cannot solve this problem, while a direct conditional-mean estimate need not reconstruct the entire law. Richer count correlations also affect exact mixture likelihoods and cross-resource information, both omitted by this Gaussian control.

**Lower-cost construction to falsify first.** On the correct native stall4606/frame2 only, use the same68 supplied target patterns/69 missing copies as the earlier support control. This is an oracle-pattern query bank, not a receiver. For a queried patternp, erase its entire physical support from the activity estimation data, in addition to the global constant-symbol mask. The tagged waveform is identically zero outside that support for every legal payload, so the exterior observation is a nuisance-only observation. Estimate R-1 nuisance mean counts by the same certified convex source-moment projection on this exterior data, initialized uniformly and with the frozen tolerance/cap. Cold initialization prevents an approximate warm start from leaking the erased observations back into the result. Repeat patterns remain allowed, including the queried pattern as a possible nuisance; its exterior energy column is identicallyzero and must not be silently excluded. This is a moment estimator, not an exactly weighted posterior or a common normalized joint law across queried patterns. The IID source prior and encoder are unchanged. False-cancellation uncertainty is deliberately absent on this selected all-correct trajectory; transfer would have to address it.

Predict retained target-coordinate interference variance from these fitted nuisance counts, add known noise, and run unchanged SCL128 with LLR=2*a*r/variance. Set LLRzero on the global constant-symbol resource mask in every masked arm; no code or transmitted energy is changed. Compare against masked global-variance SCL128 and masked oracle-support Gaussian SCL128 on exactly the same pattern bank; reproduce the existing unmasked4/21 control counts for provenance. Truth supplies the query bank and the labelled oracle support only; it does not enter exterior fitting, weights or the nonoracle SCL queries. Complete CRC-valid IDs, not bit metrics, are the measured output. Include the existing unmasked SCL512 result as a separately timed ordinary-kernel control, with its different observation mask explicit.

**Cost and falsifier.** Construct the sparse energy matrix once, but charge each exterior submatrix, cold projection, full interference prediction, SCL query, native initialization/replay, setup, storage and serialization. Complexity is O(Q*I*P*Nc+Q*SCL128), plus sparse construction; no claim that absence of2^87 makes that cheap. At fixed Q=68, reject as a useful direct implementation if it supplies no new complete IDs over the matched masked-global arm, fails to recover at least half of the available masked oracle gain, or costs over four times the ordinary SCL512 queries on the same bank. This last permissive screening threshold is not a matched-cost receiver success criterion; any positive stage would still need an actual cost-matched discovery/continuation control and fresh frames. No tolerance, fit-iteration or list-width sweep follows failure automatically.

Independent finite checks must enumerate legal slot messages for the tag/covariance identity and source variances, show the two equal-mean laws give different tagged interference, verify repeated patterns and full-message repeats, and verify the exterior estimator/variance is bitwise unchanged after altering all observations on the queried support. Candidate support remains exact polar/CRC; fractional fitted occupancies are not a final count action or calibrated probabilities. Their zeros do not certify absence, and this conditional query is not a complete decoder.

Recipient-excluding messages and extrinsic information are established principles (Kschischang, Frey and Loeliger2001, https://www.isiweb.ee.ethz.ch/papers/arch/aloe-2001-1.pdf; Yuan, Duffy and Medard2025, https://arxiv.org/abs/2412.03623). Removing a whole queried support here is a concrete diagnostic construction, not an implementation of exact sum-product on the original loopy polar/multiuser graph. No novelty or literature-performance transfer is claimed.


**Exterior conditional-mean gate completed: useful IDs, direct cost failure.** On the fixed68-pattern bank, masked global/exterior/masked oracle SCL128 return4/14/20 true messages; unmasked provenance controls reproduce4/21, and ordinary unmasked SCL512 returns10. Exterior gains10 without losing any masked-global word, and has5 true IDs absent fromSCL512 while losing1 to that control. Its target variance MAE falls from.001654 to.000996 relative to supplied-support source moments. Those are source-moment diagnostics, not calibrated posterior errors. Direct query construction/fitting/decoding costs17.253s versus2.295s for the68 ordinary512 queries;15.281s is projection. The declared gate fails on cost. Full study32.101s in process/34.217s external including native7.521s and geometry1.094s; peak375996416 bytes. The direct serial per-pattern construction is parked; no receiver or fresh validation is triggered.

**A distinct computational question, declared before implementation.** The68 estimators all use the same sparse energy operatorD and target vectorz; only the binary exterior row maskM_p changes. Their objective is f_p(a)=0.5*||M_p(Da-z)||^2 on the same R-1 simplex. Therefore a batch can compute residuals M*(D A-z[:,None]) and gradients D^T residuals without constructing a new sparse matrix per query. Independent per-column simplex projections, line searches and objective-gap stopping retain exactly the same mathematical estimators and cold initialization. No column may borrow observations or coefficients from another query. This is ordinary batched sparse linear algebra, not a new statistical score or a novelty claim.

Freeze batches of eight queries, matching the existing bounded eight-query units; do not search batch sizes. Benchmark the same68 supplied patterns in consecutive sorted batches (last batch4) against the frozen serial results. Require independent full-dimensional moment/dual-gap audits and exact reproduction of all68 returned complete-message lists. Charge all preprocessing, masks, sparse squaring/Lipschitz preparation, repeated matrix products, array allocation, simplex sorts, variance prediction and code calls; report O(P*Nc+nQ+PQ) storage and O(I*P*Nc*Q+I*PQ log P) arithmetic, with shared sparse-data access rather than a changed exponent. Continue only if total query work is less than half the serial17.253s and <=four times the ordinary512 query time measured in the same process. Even a pass is a conditional cost result; a matched-cost unknown-pattern receiver and fresh frames remain required. If this fixed batch implementation fails, do not automatically raise its batch size or relax mathematical checks.


**Batch-eight computational gate passed.** All68 complete-message lists reproduce exactly; count coefficients differ from the serial projections by at most1.12e-15. Total query construction/fitting/decoding falls from17.253s to7.829s, including matrix setup and squared-operator preparation. Same-process ordinary512 queries cost2.295s. This meets the deliberately permissive computational screen (less than half serial and within4x ordinary512); it does not establish a matched-cost receiver gain. Actual new study11.204s in process, with native initialization explicitly reused and7.521s charged to each standalone path; geometry1.033s and peak425476096 bytes. The stored arrays and independent full-dimensional physical gradients verify every objective-gap certificate. Source constants/tagging checks and erased-observation invariance pass. This is a computational improvement for the same conditional estimator, not a new scoring rule.

**Next observation-only selection gate, prospectively fixed.** On the same4606/frame2 native residual, select eight patterns by the previously frozen masked marginal-energy ranking, using all8192 candidates without truth. Compute their batched exterior SCL128 queries. Compare24 unmasked ordinary SCL512 queries ranked by that energy guide and24 ranked by the original absolute-residual guide, reflecting the approximately3.4x per-query cost just measured. Every arm uses the same native anchor and existing restricted count action; record the whole generated bank separately so readout cannot hide a discovery failure. No cascade or fresh receiver integration yet. Freeze choices before inspecting where the14 supplied-pattern successes rank. Require strictly fewer missed copies than each matched ordinary arm, at least one true ID absent from both ordinary banks, and total native-plus-continuation time within15% of each control. Failure parks this fixed query allocation; do not change the ranking or increase its budget automatically. Passing only licenses a prospective complete receiver comparison and fresh validation.


**Observation-only selection gate completed: negative.** Eight exterior queries add2 true IDs and leave67 misses, versus4/65 and3/66 for the24-query energy/absolute SCL512 controls. Full native-plus-continuation times8.286/8.232/8.251s are matched; one exterior true ID is exclusive to both controls and retained. Whole-bank floors equal output misses in all arms. This is a search-allocation failure, not lost association/readout or absence of any useful local information. Actual study11.066s in process/13.739s external, geometry.980s, peak500088832 bytes; all three continuations and56 query lists reproduce in a3.634s independent audit. No full receiver or fresh panel is triggered. Park this fixed allocation, preserving the conditional estimator and batch primitive. The core objective remains unachieved.

**Report consolidation.** AI gains one subsection for tagged pattern-count means, the equal-mean counterexample, the conditional source-variance identity and the explicit cost/approximation of exterior estimation. No new lettered entry or DEC ID. The139-page Report9 PDF rebuild passes with no box warnings or undefined references; affected pages75–77 and terminal139 are visually clean. Detailed numbers and run sequence remain in this log/bank, not duplicated in the mathematical report.

**Possible distinct cost question, not an implemented successor.** For nonnegative count potentials psi_p(c), the fixed-h law Q(a) proportional to1[sum a=h]*product_p psi_p(a_p)/a_p! has normalizer [t^h] product_p sum_(c=0)^h psi_p(c)t^c/c!. It retains multiplicities and fixed-count dependence. A common exponential tilt is a numerical gauge that cancels exactly after conditioning on the total, unlike changing a statistical prior. Positive coefficient recursions can normalize this chosen law in O(P*h^2), or O(P*h*d) only if any degree truncation has a justified conditional-mass bound. Tagging must differentiate/size-bias the factors; exterior fixed-slot queries instead start withh=R-1. These facts do not construct valid observation weights: a diagonal Fisher/energy surrogate would discard couplings and would need independent calibration and a fresh cost gate. Shared exterior feature updates and all repeated normalizers must be priced. This is a potential algebraic change to construction cost, not permission to replace the failed allocation by another tuned heuristic. General cardinality-potential inference is established (Tarlow et al., UAI2012, https://proceedings.mlr.press/r10/tarlow12a.html); that binary-state result does not itself validate our count potentials or decoder. No new receiver is currently selected.


## 7 November — Normalized exterior count law: prospective construction gate

The preceding research turn was progress: exact tagging/source identities, verified batched conditional queries and a failed observation-only allocation gate. The user paused and then explicitly resumed the active goal; no process remains live. The next gate tests a different construction cost, not another ranking, list width or query-budget setting.

For exterior rows of queried patternp, leth=R-1, a0=h/P and v0_j=noise+a0*sum_q D[j,q]. Adopt the explicitly approximate independent Gaussian resource law with variance noise+(Da)_j. Its score at a0 is s_q=sum_j D[j,q]*(r_j^2-v0_j)/(2*v0_j^2), and its expected Fisher matrix is H_qt=sum_j D[j,q]*D[j,t]/(2*v0_j^2). Replace H by its diagonal d. This gives b_q=s_q+a0*d_q and the chosen positive law Q_p(a) proportional to1[sum a=h]*product_q exp(b_q*a_q-d_q*a_q^2/2)/a_q!. This is Fisher scoring, not the observed Hessian or an exact channel posterior. The 1/a! factors are the uniform IID pattern-count prior, with its common h!/P^h canceled. At h=0 return zero nuisance. The queried pattern remains in the law: its exterior column iszero, hence its potential is exactly1/c!, preserving possible same-pattern nuisance copies.

This replaces repeated sparse optimization by shared linear feature sums, sparse exterior corrections and a positive count-coefficient tree. The law retains fixed-count dependence and all integer multiplicities; it does not preserve pair-specific overlap interactions, posterior payload biases or cross-resource code parity. Payload support in the final unchanged SCL128 query remains exact polar/CRC. The exterior observation contains no tagged waveform for any legal target word. Query-local feature subtraction is mathematically identical to direct exclusion; finite checks compare direct construction and erased-observation perturbations with floating error stated. Approximate conditionals for different target patterns need not be compatible with one common posterior. No count-law sample or fractional mean is a final message decision.

For each query, normalize the chosen count law by positive polynomial products and reverse derivatives, producing every mean count without enumerating payloads. A common tilt only changes numerical conditioning. If degree d<h is used, bound omitted conditional probability by sum of independent tilted-factor tails divided by the retained coefficient of totalh; require the evaluated bound <=1e-8. Do not silently cap multiplicity. Check normalization/means against independent exhaustive count enumeration, including repeats and a zero exterior column. A finite four-pattern example must expose the off-diagonal interaction actually discarded; it is a scoped approximation error, not a universal decoder obstruction.

Freeze exactly the previous68 supplied target patterns on4606/frame2. This reused oracle query bank tests construction, not transfer or unknown-pattern selection. Require at least14 new true complete IDs (the verified exterior projection result), at least one ID absent from the ordinary512 bank, and total construction/normalization/field/SCL work no greater than same-process ordinary512 on the same bank. Masked global and masked oracle results remain diagnostic reference controls. Record all count means, complete CRC-valid lists, approximation checks and per-stage costs. Failure parks these Fisher-diagonal count potentials without another potential, tilt, rank or budget sweep. Passing only licenses a separately frozen observation-only comparison; it cannot establish full-system gain.

Charge geometry, native initialization (reused only with its original cost explicit), sparse energy/squared/row structures, full pattern feature scans, every query's exterior updates, factor construction/tilting/truncation, coefficient tree, gradients, variance readout, list queries, source/input checks, stored arrays and serialization. Straight coefficient inference is bounded by O(P*h^2) arithmetic and O(P*h) storage per query; support-truncated positive trees may cost less but measured work is required. Initialization is O(P*Nc), while exterior updates touch actual pattern overlaps, not a presumed constant. No full receiver or fresh panel is triggered before this gate and a matched observation-only gate pass.

**Completed construction gate: negative.** The frozen Fisher-diagonal law returns13 new true complete IDs versus10 for ordinary512, including four exclusive IDs. Total construction/normalization/field/SCL work3.663s exceeds the matched ordinary2.379s; it also falls below the required14 recoveries. Thus both the accuracy-retention and cost parts fail. Feature setup costs.058s, conditional construction2.707s (normalization2.647s), and SCL128 calls.898s. Positive coefficient work totals892611468 multiplications; actual sparse exterior corrections touch4851004 entries. Retained factor degrees7–9 are numerical truncations with evaluated conditional tail bounds at most8.53e-12, not occupancy caps. Stored tree/factor arrays peak at3.014/5.177MB per query; the two sparse row structures use99.799MB. Native initialization is explicitly reused and7.521s charged; geometry1.113s. Standalone conditional-path totals12.297/11.013s include these common costs, but still have oracle-supplied query patterns and no complete receiver readout. Actual new study7.316s in process/8.582s external, external peak568033280 bytes.

The small-law check enumerates20 count vectors and4096 legal full-message tuples, including repeated IDs; additional enumerations test actual degree truncation, non-power-of-two pattern counts, the zero-total case and numerical tilt invariance. The first finite-check invocation caught an integer-versus-bit-vector call to the existing word constructor; it was fixed before freezing or any large query. A four-pattern source example gives exact physical log cross-ratio1.24533 and Fisher cross-ratio.462963, whereas every unary-factor count law giveszero. This is an explicit information-loss witness, not evidence that all the large-query error comes from that one approximation.

The separate audit constructs features directly from physical placements/amplitudes and computes all68 count laws with full degrees0..68 using a different positive prefix/suffix recursion. Maximum mean difference5.37e-13 and variance difference1.36e-15; all68 complete-message lists reproduce. Normalizers differ by at most6.76e-15. All source/input hashes, copy totals and query-cost sums pass. Audit9.518s, peak591478784 bytes, separately charged. The negative gate is not a transform, truncation or readout bug. Preserve the exact coefficient operation and exterior exclusion; park the tested observation potentials and direct construction. Do not relax the14-message threshold, tune weights, change the query allocation or start fresh integration on the strength of this conditional result.

**Goal checkpoint.** This turn makes progress by testing the proposed count-law cost mechanism and independently resolving its numerical accuracy, then rejecting it at its prospective gate. It narrows the available routes but does not establish a scalable improved decoder. Multiuser context continues to reveal useful complete-message information; translating that information into affordable observation-driven discovery remains unresolved. No new receiver is selected and the goal remains active and unachieved.

Report9 AI now includes the count law, coefficient/truncation identities, Fisher assumptions and unary cross-ratio limitation; no new entry or DEC ID. The140-page PDF has no box warnings or undefined references. Final pages76–78 and139–140 were rendered and visually inspected, including the new formulas, section flow and citation. Build and verification artifacts stay under `stall_diagnostic/cavity_count_pdf_build/`. No unrelated tests were rerun, no historical artifact was discarded, and no commit/reset occurred.


## 7 November — Final mechanism review and negative-branch audit

The preceding turn was progress: the normalized count-law construction was implemented, independently checked and rejected at its frozen gate. A read-only review considered whether retained short checks or full code-to-activity feedback justified another receiver. AE's short-check bounds, BD's component joins and AW–AZ's marginal escalation already cover substantial nearby algebra; none supplies a new validated weighting/discovery mechanism for this phase. Their failures do not prove that every use of those features is useless. Reopening them requires a different observation-to-message construction, not a new ranking name.

Global soft code feedback is a genuinely different future architecture, but it is not an implemented successor. The identified/interleaved two/four-user polar SoIC paper (Ebada et al., https://arxiv.org/html/2012.01075v1) does not supply unknown-pattern activity evidence for8192 candidate patterns. The MIMO ODMA soft-polar paper (Li et al., https://arxiv.org/html/2608.28085v1) uses a different pilot/three-segment/channel-estimation architecture. No gains or scaling statements transfer to the fixed fixture. A normalized code-evidence provider, correct exclusion of recycled channel information, pattern multiplicities, all-pattern cost and full-message readout would have to be specified before integration. No new BP, short-check, width, budget or count-potential variant was launched.

The current goal explicitly allows a supported negative boundary when the proposed mechanism fails. The completion audit therefore examines that branch while treating positive decoder success as unproven. `phase_audit.py` checks39 original source hashes and historical artifact guards, then recomputes288 count actions, bank floors, copy budgets and native-plus-continuation timing sums. It confirms32 fresh initial frames, complete failed joint/activity receiver gates, failed exterior/count conditional advancement gates, and no triggered fresh validation. Initial source/physical/query/full-wrapper audits remain applicable; relevant scientific inputs are unchanged. The audit's first invocation misread the unexamined-copy list as an integer; the corrected sum reproduces129 unexamined copies. Completed audit.062s, no new empirical outcome. `phase_assessment.json` explicitly records positive decoder validation=false, fresh transfer=false and universal impossibility=false.

The requirement table and exact negative scope are consolidated in the experiment bank. A missing catalogue description of the actual complete continuations was found and added to Report10's existing diagnostic section, with state, initialization, query schedules, finite count readout, normalization limitations, all-context costs and gate outcomes. The conditional exterior/count providers are clearly separate. Report9 is unchanged in this turn. The final39-page Report10 build has zero box warnings or undefined references; pages1,24–25 and38–39 were visually inspected. No new receiver experiments or unrelated tests were run. The completed audit supports closing the goal through its explicitly allowed negative-result branch. This completes the requested assessment and failure boundary; the improved decoder and fresh positive transfer remain unachieved, and general infeasibility is not established. The previous grouped-decoder goal remains separately paused.


## 11 November — Remaining questions: prospective bounded investigation

The user authorizes autonomous pursuit and parallel agents until an evidence-backed direction is found or the specified constructions close. The fixed B100/b87/Nc512/CRC16/P8192/n30000, known-K/noise IID count-PUPE contract remains primary. Earlier source snapshots, gates and outcomes remain immutable. No new DEC identifier or broad encoder sweep is selected.

Three work packages are separated: (1) a representative failure-opportunity diagnostic including ordinary fresh frames and separately labelled supplied-pattern and isolated-word controls; (2) a concrete non-SCL code-factor evidence/extrinsic-message calculation, tested before integrating an all-pattern occupancy loop; (3) early exact affine consistency for partial physical sums, with all branches covered until a declared resource cap, tested against the prior terminal-membership obstruction. Source normalization, repeated patterns, omitted candidates and full input/output weights cannot be silently dropped. Code and gate declarations are stored beneath `results/polar_remaining_questions_2026-11-11/` before their outcomes.

A local gate licenses only the next operation. A strong receiver direction requires legal complete-message evidence, a distinct mechanism, bounded measured cost and fresh validation appropriate to its scope. Bit-marginal accuracy, compact storage, a tighter bound or an oracle cascade alone cannot establish it. Failure closes the specified construction/budget, not every algorithm in its family. Independent verification and reconciliation in existing records follow the tests.


## 11 November — Remaining constructions reach their scoped stopping gates

The representative16-frame fresh diagnostic and older256-frame audit separate rare pattern-driven cascades from ordinary mixed-pattern discovery errors. Pattern-oracle127→51 misses is dominated by one70→5 stall; ordinary nonzero-error frames57→46. Native terminal queries recover10/127 versus108/127 after oracle isolation. These are diagnostics, not receiver gains or Bayes-error bounds.

Two fixed-encoder mechanisms fail prospective gates: non-SCL cold-reset BP4×20 recovers0/400 even with supplied patterns (SCL128 SIC381/400), and early affine full-cover sum search completes no fiber in three reused hard roots at2048live cells,29.400s versus1.503s conditionalSCL512. A separate reviewer verifies the physical BP graph and all coupled replays, including zero correct hardpayloads before acceptance. Early consistency passes exhaustive cover/volume/likelihood and independent dense-support audits. Decision readout alone can repair at most14/757 archived rollback misses; this cannot supply the missing discovery mechanism.

One justified encoder-interface fallback was then frozen: eight length64 polar constituents with13×7+12parent bits joined by the existingCRC16, paired full messages/noise/placements/energies. IntegerWalsh syndrome convolution makes the formerly expensive full input/output source factor executable without signed floating-transform cancellation.128legal samples on eight prospectively supplied patterns include4targets versus1originalSCL target, but cost14.789s versus.10681s. The matched-cost gate fails; the encoder is not adopted. Independent source/syndrome/physical-pairing and finite conditional-law checks pass. Initial floating factors and sample-probability conversions remain declared numerical operations. No neighboring sweep or all-pattern integration follows.

The user-authorized bounded investigation therefore closes these specified constructions with a scoped negative outcome. No strong matched-cost receiver direction was validated, and no universal impossibility is claimed. General soft feedback, stronger global bounds and other encoder designs remain unproved rather than exhausted. The recommended project decision is to consolidate the finite-alphabet/count-decoding paper, reopening large-B work only with a distinct affordable weighted operation and complete unknown-pattern/multiplicity/readout account. Current status and experiment bank were updated; Reports9/10 retain the new algebra and correctly scoped conditional components. Artifacts remain together under results/polar_remaining_questions_2026-11-11/.

Final verification passes all five component/reviewer audits and independently reconciles the frozen counts and gates. The aggregate audit initially expected a generic `passed` field in the encoder review; it was corrected to require both `finite_passed` and `physical_pairing_verified`, with no experiment changes. Reports9/10 rebuild to141/40pages with zero box warnings or undefined references; final changed pages132–134/25–26 are visually checked. The phase assessment and source/output hash manifest are retained in `phase_assessment.json` and `phase_verification.json`.


## 11 November — Coordinate derivatives: exact small images, failed complete discovery

The user resumed large-B research as a separate workstream from the small-alphabet final experiments/paper. The evidence audit keeps the replicated progressive rollback gain distinct from conditional operations and repeated hard contexts. The new bounded phase independently verifies the actual b87/CRC16/Nc512 derivative lead before implementation: all36 second-coordinate images have dimension at most16 and jointly retain87 dimensions; third derivatives retain59. Independent polynomial CRC/direct polar encoding, finite exhaustive fibers and repeated-payload reconstruction pass.

The prospective declaration in results/polar_projection_2026-11-11/design.json selects exact projected-code weighting and a common-payload beam. Before channel outcomes, two algebraic amendments remove ancestor-redundant observations and replace a separable64×2^17 expansion by exact local top64/Cartesian selection. The final bank has23 leaves (first axes7/8 plus21 second pairs on0–6),270208 table entries and4245952 Walsh additions/query. Independent Gaussian coset parity likelihoods are exact for an isolated target; unknown ODMA nuisance and overlapping projection scores remain explicit approximations. This is a candidate-discovery surrogate, not normalized original evidence.

The frozen fresh panel uses5401–5404/frame0, source slots0–15, supplied target patterns and paired isolated/noisy-superposition observations. Projection discovery is0/64 in each mode; SCL128 gives13 mixed/63 isolated and SCL51218/63. Computational cost passes:1.445s projection versus1.646/4.319s SCL, plus.067s reusable projection setup and4.121s common geometry. All capability clauses fail, so no receiver integration, reserved fresh panel or neighboring beam/order/weight sweep is triggered.

Independent outcome verification rebuilds all source observations/LLRs, checks128 rows and all source snapshots/gates, and replays both modes. Original single-target scoring favors truth to every returned word in all128 cases (exact AWGN isolated, Gaussian exterior surrogate mixed). A returned legal word reverses this ordering under the composite score in122 cases; in the other six isolated cases truth exceeds every returned composite score but was pruned. First-axis8 nevertheless has64/64 isolated top8 hits: the partial capability is real and does not continue through this reconstruction. True prefixes are all gone by rank44 mixed/rank60 isolated. Nine focused tests and independent finite beam/channel audits pass.

The information audit derives per-projection/list-Fano bounds and checks exact rational channel examples, unequal amplitudes, deterministic reuse and correlated-nuisance counterexamples. Numerically evaluated balanced second-order information upper bounds are.950873–.956607bits isolated; these cannot be summed into a bound for jointly reused observations. Prior art includes RPA, subcode RPA and unique-projection reuse; no generic novelty is claimed. Retain the checked image/channel/Walsh primitives; park this23-leaf additive surrogate and width64 join. General dependence-aware projection decoding, unknown-pattern selection and multiplicity-aware complete decoding remain open. Report9 BE and Report10 preserve their existing structure and style; the experiment bank owns detailed work/cost records.

Final reconciliation passes in `results/polar_projection_2026-11-11/phase_verification.json`: frozen source and all primary rows are unchanged. The aggregate checker was corrected to read the finite-case flags, then refreshed a stale finite-audit hash from before a cost-counter edit against the actual executed source. All finite checks pass again; no scientific outcome changed. Reports 9/10 rebuild to 144/40 pages with zero box warnings or undefined references, and changed/adjacent pages are visually checked. The requested existing report structure and shared visual style are preserved. This completes the bounded phase with a construction-specific negative result, not an improved complete receiver.


## 11 November — Original observations, local syndromes and unknown-pattern evidence

The overarching large-B investigation remains **active**. The user clarified that failure of one bounded construction must not close the broader goal and allowed substantially higher computational cost for a useful repeatable capability. The separate small-alphabet paper is not this investigation's next task. A prospective declaration in `results/polar_continued_largeB_2026-11-11/design.json` therefore selects three distinct mechanisms under the unchanged original balanced B100/b87/CRC16/Nc512/P8192/n30000, K100, .5dB, IID known-K/noise contract. Sources and numerical/resource budgets are frozen before the new channel outcomes. No new DEC identifier or encoder is introduced.

**Conditional original-observation reconstruction.** The actual root Plotkin split has11 left payload bits and76 right payload bits; all CRC inputs are on the right. Independent finite tests verify the constituent information sets, CRC-only affine coset and equality of conditional/original likelihoods. The top64 of2048 exactly scored left words each receive a separate right SCL128 query; reconstructed complete words are ranked by the original channel. The prefix score allocates queries only, avoiding the earlier additive derivative score's data reuse. Finite parent allocation/right lists and scalar Gaussian mixed-user interference remain approximations.

**Locally constrained enumeration.** The actual generator supplies87 reliable independent original output coordinates and16 extra reliable nonconstant coordinates. Their exact check matrix `H=[R,I16]` constrains hard-decision error words before proposal generation. A104×65536 suffix-cost table and best-first enumeration return4096 locally cheapest complete legal payloads, then restore all512 physical observations for reranking. δ0 weighted guessing is the matched candidate-budget control. This changes the search ordering and uses dependent raw constraints before reconstruction, rather than enlarging the earlier Hamming-radius or local-ascent searches. The table occupies54,525,952bytes; two-million popped-node/live-heap limits explicitly preserve unresolved frontiers. Independent finite enumeration precedes implementation;11 implementation tests pass, including complete local support, ordering, cap behavior, zero/tied channels, observer invariance and legal repeated-waveform controls. Constant generator rows are excluded from local selection before outcomes because their costs cannot distinguish payloads.

Both query panels use the first eight source slots on fresh banks5601–5604/frame0,32 paired targets across four independent frames. Mixed LLRs use untouched observations with variance `noise+99/n`; isolated queries use one target plus the same physical noise and physical variance. All patterns are supplied only in these labelled diagnostics. SCL128/512/4096 see exactly the same LLRs. Before execution the driver was corrected to separate cheap post-search truth labels from query timing, count exclusive IDs once per `(seed,frame,target)`, evaluate δ0's own advancement gate, and record frame/noise/LLR preparation costs. These changes used no channel outcomes.

Conditional reconstruction finds7/32 mixed and32/32 isolated targets; localδ16 finds0/14 and δ0 finds0/7. SCL128/512/4096 find6/9/9 mixed and32/32 isolated. Every hit is first-ranked. Conditional/local mixed query costs14.308/16.826s and isolated costs14.203/16.922s; δ0 costs8.392/8.587s. SCL512 costs1.073/1.076s in the conditional run. Setup costs.013/.012s and common four-bank geometry4.046/4.092s are separate. Neither provider nor δ0 passes the frozen capability/distinctiveness gates; this is not a rejection solely on runtime.

The conditional true prefix survives28 mixed queries, leaving four prefix omissions and21 conditional right-query failures. Its two losses to SCL512 have true prefix ranks1/3, both retained. Thus more parent breadth does not explain those losses. All128 local/δ0 runs finish4096 candidates without a resource cap. Every missed target has4096 strictly better local-metric words. Mixedδ16 truth exceeds the remaining-frontier cost by3.773–29.599, median14.398; basis errors range5–16, median10. Restoring physical scores after enumeration cannot recover excluded words: missing truth beats all returnedδ16 candidates in30/32 mixed cases and all18 isolated misses. Local constraints do improve isolated recovery14 versus7, but do not supply useful mixed discovery at this allocation.

**Unknown-pattern supercode evidence.** The third mechanism exactly sums the uniform dimension266 supercode `C''={c:D8c in D8C,c0=0}` under independent Gaussian exterior noise. It retains245 derivative constraints beyond the fixed-bit independent model and relaxes179 further original-code constraints. The raw orientation variables are integrated once. Ranking subtracts `99*model.mean` and uses variance `noise+99/n`; subsequent SCL128 queries use the unchanged raw LLRs. Every8192-pattern bank is scored, then each arm queries105 patterns and forms a first-valid distinct-ID action capped atK. Multiplicity-aware evaluation and the all-candidates oracle bank floor remain explicit; no source labels affect selection or acceptance.

On the same four frames, code/independent-bit/absolute rankings match67/69/67 of400 copies, with one false output each. The code arm produces no true ID absent from both control banks, failing the four-new-ID and improved-match gates. Receiver work totals7.982/5.696/5.351s plus common4.057s geometry; the code scorer costs2.694s over the panel and184,549,376 Walsh additions per frame. This is a bounded observation-only first pass, not a completed iterative receiver. The repeated use of the same frames across providers and screening is shared evidence, not additional independent population replication.

**Independent reconciliation.** `audit/run.py` and `audit/result.json` verify32 source snapshots, regenerate four observations with an independently written CRC register/polar transform, re-encode524590 candidate IDs, check576 provider/control queries and1260 screen queries, and reconcile all count actions, gates and timing sums. Forty-six supercode pattern scores agree with direct raw-orientation sums without Walsh transforms; maximum score difference4.27e-14. Six fixed-index provider replays reproduce all IDs and truth-observer invariance; six fixed screen queries reproduce SCL outputs. Maximum original candidate-score difference1.14e-13. Audit cost15.743s and peak689.2MB are separate. Floating agreement is not a directed-rounding certificate.

Park these stated conditional, local-metric and supercode-ranking allocations. None triggers the reserved fresh end-to-end banks5701–5708, and no neighboring prefix/list/check/ranking sweep follows automatically. Their exact algebra remains reusable; higher-cost original-code discovery, different conditional constructions and complete unknown-pattern association/count readout remain open. Reports9 BF/10 separate these components from receiver claims; the experiment bank records commands using fresh output directories and retains all original evidence. These are construction-specific failures inside the continuing goal, not exhaustion of any entire decoding family or completion of the overarching objective.


### Same-day continuation — Exact single-projection extrinsic messages

The next distinct operation contracts each complete projected code instead of choosing hard projected words or adding overlapping leaf scores. `extrinsic_design.json` freezes directions128/256/384, image ranks17/11/17, one arithmetic-mean feedback pass and original SCL128 completion before new channel outcomes. With pair LLR `q_j=boxplus(L_x,L_partner)`, exact projected parity marginalization followed by subtraction of `q_j` gives the leave-one-pair LLR `E_j`. Then `boxplus(E_j,L_partner)` excludes the receiving observation and, added to `L_x`, equals its scalar posterior under the uniform-kernel supercode `{c:D_a c in D_a C}`. The original fixed bit is relaxed inside this calculation; completion restores the complete original CRC/polar code. The individual identities are exact for independent observations. Their arithmetic mean is an explicitly uncalibrated surrogate because directions reuse observations and constraints. Independent original-output check elimination verifies ranks239/245/239 and combined rank356 for both two and three directions:384 adds no new constraint, though its pair decomposition differs.

The fresh panel uses5801–5804/frame0, source slots0–7,32 paired targets in four independent frames. Supplied-pattern mixed and isolated queries use the established raw LLR contracts and identical ordinary128/512/4096 controls. Novelty requires feedback itself to find two IDs absent from both128/512 and one absent from all three controls; inherited128-only union gains cannot qualify. The union must retain90% of512 mixed hits and standalone feedback90% of128 isolated hits. This attribution rule, source hard guards, fixed construction assertions and separate preparation costs were checked before outcomes; no truth enters discovery.

Feedback finds2/32 mixed and31/32 isolated targets; the separately charged ordinary128 union finds4/32 and32/32. Ordinary128/512/4096 finds4/7/12 mixed and32 isolated targets each. All hits are first-ranked. Feedback returns3/31 valid words by mode, versus5/32 for the union; it supplies no new mixed target absent from either required control set. The union retains4/7 of512's mixed hits. Thus the isolated clause passes but novelty and mixed retention fail. Two ordinary128 mixed hits are lost by feedback, at5803/slots1,2; the isolated loss is5804/slot1. This is a supplied-pattern capability failure of the fixed three-direction pass, not a complete-receiver or count-PUPE result.

Feedback costs17.282/17.485s mixed/isolated; ordinary128 union and physical reranking bring these to17.695/17.903s. Ordinary128/512/4096 totals are.825/2.163/13.284s across64 queries. Reusable setup costs.097s and caches33,685,504bytes. Each query pays264192 score entries,4478976 Walsh additions,33685504 subgroup logsumexp terms,1536 lifted messages and original SCL128 reconstruction. Message calculations cost33.920s over the panel and modified SCL.835s. Four-bank geometry costs4.127s; frame/noise/LLR preparation is retained separately. Total study time55.411s and peak602.4MB include all arms. There is no runtime-ratio gate.

Independent `audit/extrinsic_audit.py` and `extrinsic_result.json` verify11 frozen sources, all four independently regenerated frames,320 arm records,199 physically re-encoded candidate records, gate attribution and timing sums. Two fixed feedback queries and their truth-observer variants reproduce candidates, as do six ordinary queries. Eighteen exhaustive small supercodes validate216 scalar marginals to4.45e-15; six independently enumerated large projected images validate72 cavity messages to1.17e-14. `extrinsic_constraint_audit.py` independently checks the exact redundant check space. Outcome audit costs8.948s and peak758.6MB separately. The identity is supported, while averaging exact messages does not acquire a calibration or useful-discovery claim from that identity.

Park this exact frozen one-pass arithmetic-mean allocation without a direction/strength/iteration/list sweep. It triggers no fresh complete-receiver integration. Reports9 BF/10 and the experiment bank now cover four bounded mechanism failures; the overarching large-B goal remains active, including better use of dependent constraints and original-channel complete-word search. No decoding family is declared exhausted, and the separate small-alphabet paper remains outside scope.


## 11 November — Complete finite-pattern continuation: one rescue, frozen gate failed

Report9 BG derives an exact omitted-source category before choosing its likelihood approximation. For J complete bank IDs and h unresolved copies, the IID source factor is proportional to `(M-J)^h/(h! product a_w!)`; its outside mean and covariance trace are exact. The receiver replaces the outside sum by an isotropic Gaussian, retaining its changing determinant, residual energy, category volume and factorial terms. At h=0 the objective is exact restricted-bank physical multiset MAP, but local ascent is neither a global solver nor the count-PUPE Bayes rule. Every bank ID is eligible for additions, deletions and replacements, including native words and repeated counts. Bank growth recomputes the outside law, and gains are compared only at fixed bank. The2000-move cap reports incomplete execution.

The prospectively frozen complete receiver retains the original balanced B100/b87/CRC16/Nc512/P8192/n30000, K100, .5dB, known-noise IID contract. Native plus ungated progressive rollback supplies initialization and all observed valid IDs. An initial-bank-only refit is a readout control. At most three full passes query every pattern with ordinary SCL128, adding a context that restores all fitted copies on occupied patterns. Both contexts share the same pre-query action; no truth, active pattern or companion is supplied. New IDs extend the complete bank before another count refit. Five implementation tests, an independent finite source/move audit and a complete tiny repeated-message integration check precede large outcomes. The small check validates the integration contract; rollback already recovers its three copies, so it is not a gain or part of the user's separate small-alphabet experiment workstream.

All fixed development frames5701–5704/frame0 complete two full passes and stop on no new IDs. Native/rollback/refit-only/full actions miss10/6/6/5 of400 transmitted copies, with2/2/1/0 false outputs and392/396/395/395 total outputs. Initial banks total397 IDs; final banks463. Of66 new IDs, one is true and retained. The final bank's count-miss floor is5, equal to the observed misses. The1.50%→1.25% count-PUPE change is one rescued copy across four frames. Both minimum-two clauses—fewer misses and novel true IDs—fail. False-copy, per-frame regression, retained-novelty, refit-only attribution and complete-execution clauses pass. Initial rollback's6 misses and6 bank-absent true IDs satisfy the opportunity rule; no development extension or reserved fresh validation is triggered. This is a bounded complete receiver result with a real single rescue, not repeatability or a performance–cost improvement.

The66,322 continuation SCL calls comprise65,536 raw and786 restored-pattern contexts. SCL costs848.661s; LLR preparation.665s, ranking.105s, bank construction.107s and70 refits1.094s. The only accepted moves are an initial-bank false-word deletion on5703 and a same-pattern replacement on5702. Common geometry costs4.115s. Receiver times including it are37.590/42.122/42.245/892.976s for native/rollback/refit-only/full; excluding it the full receiver costs888.861s against38.007s rollback. Frame generation, evaluation and.383s artifact serialization are recorded separately. Study time before summary serialization is893.571s, peak497.7MB. No runtime gate causes rejection, but the approximately21.2× charged receiver cost remains explicit.

The5702 witness occurs at zero-based query4, restoring pattern7392 immediately after raw query3 returns no payload. Initial refitting made no move. The discovered true ID was absent from the entire native-plus-rollback bank; the current canceled payload on that same pattern was false. A replacement increases the declared Gaussian-outside objective by55.763312295 at fixed h=3. The false native word has removal rank3, beyond the old readout's two reconsiderable native words. In the post-outcome diagnostic, however, the old anchored readout given the already-paid final bank also achieves97 matches; it outputs100 copies with3 false copies, versus97 outputs and0 false copies for the new action. The true ID is in its ten-word list. This supports false-output cleanup and recorded retention, not unique necessity of unrestricted replacement for the hit gain. The fifth-query discovery does not show that exhaustive8192-pattern coverage was essential.

Independent `full_coverage_audit/outcomes.py` and `outcomes_development.json` verify all10 frozen sources, four independently regenerated observations, native/rollback replay,463 encoded bank words, every query context/pass order,908 candidate records,70 refits and72 independently evaluated local objective states. Both move gains agree within1.08e-11, and21 selected SCL calls replay. All count actions, floors, novelty, gates and costs reconcile. Audit cost44.273s and peak556.9MB are separate. `causal_verified.json` records the additional9.316s witness/readout replay; correcting an audit-only Counter adapter leaves its diagnostic unchanged. These floating checks validate the implementation and recorded bounded result, not exact Bayesian optimality.

Park the frozen exhaustive allocation without weakening its minimum-two clauses or launching reserved validation. A cheaper allocation motivated by the early restored-context witness is under prospective consideration, with no outcome claim yet. The overarching large-B investigation remains active; no code/source family is exhausted and the separate small-alphabet paper is outside this work. Reports9 BG/10 preserve the exact/approximate/receiver boundaries, and the experiment bank includes fresh-directory commands without overwriting evidence.


## 11 November — Current-ID cavities pass development but fail fresh validation

A frozen original-encoder comparison follows the early full-pattern restoration witness. The physical identity is exact when one false cancellation u substitutes for a true w on the same pattern and all others are correct: adding phi(u) to the raw residual restores phi(w)+physical noise. Unknown companions or other errors prevent that isolated-channel interpretation. No truth or active pattern is supplied to the receiver. This is a specific allocation investigation, with weak-copy rollback, restored top24 patterns and random-slot cavities as prior operations; no generic cavity-decoder novelty is claimed.

All four policies share native plus ungated rollback initialization, its full valid-ID bank, and the same unrestricted CountBank refit. Per sweep, all_ids freezes sorted current distinct IDs, restores one copy for each still occupied ID, then fills a total105 SCL128-call budget with ranked raw queries. Ranked restoration queries105 raw-ranked patterns while restoring all fitted copies on each. Raw128 queries105 raw contexts; raw512 queries40 with SCL512. Contexts use the latest counts, every valid ID is retained, only new IDs trigger refit, and no-new-ID sweeps stop the run. Three-sweep and2000-move limits remain explicit. The exact source category and outside moments remain distinct from Gaussian-exterior and local-count-mode approximations.

The first development attempt fails at its first progress callback from a duplicate mode keyword, before any completed frame/outcome artifact. The failed directory/log are preserved. A pre-restart note records the callback-only correction; independent diff review confirms no numerical, construction, source, panel or gate change. The corrected development and fresh validation use identical frozen sources. The corrected driver rejects validation unless development selected an eligible restoration mode and its source/design hashes still agree.

All6101–6108/frame0 development cases complete. Native/rollback/refit-only/all_ids/ranked_restore/raw128/raw512 miss28/18/18/15/16/16/16 of800 copies; false counts are11/9/2/0/2/2/2. All_ids retains three new true IDs across6104/6107, two absent from both raw candidate banks, and passes every frozen gate. Ranked restoration fails strict superiority, two-frame novelty and exclusivity. Geometry-inclusive receiver times are65.600/74.659/74.900/92.817/88.636/88.669/91.354s. Selection of all_ids therefore follows the declaration rather than post-hoc policy substitution.

All untouched6201–6208/frame0 validation cases then run with all_ids and both raw controls, unchanged. Native/rollback/refit-only/all_ids/raw128/raw512 miss21/7/7/6/6/6 of800 copies; false counts are7/5/1/0/1/1. Only one new retained all_ids ID appears, on6208, and it is absent from both raw banks. The minimum-two improvement/novelty and two-frame clauses fail, as does strict superiority over both raw controls. Geometry-inclusive times are76.382/85.456/85.696/100.762/99.342/100.743s. Validation is not pooled with development to repair those failures. This preserves actual restoration repairs and false-output cleanup while rejecting the declared repeatable receiver-advantage claim.

Development query totals are1365/1050/1050/480 for all_ids/ranked_restore/raw128/raw512; validation has1155/1050/440 for all_ids/raw128/raw512. All executions stop after whole sweeps with no new IDs; no count cap is reached. All_ids SCL costs17.363/14.650s and total continuation18.157/15.306s across the two panels. Refit costs.280/.204s, initial banks.113/.114s, ranking.123/.103s and LLR preparation.207/.177s; hashing, conversion, updates and other overhead remain charged. Bank-construction counters overlap initial-bank/update times and are not counted twice. Geometry costs7.959/8.171s; complete all-arm study time137.961/130.381s and peak RSS572.2/507.8MB are recorded separately from the failed logging attempt.

Saved traces identify exclusive same-pattern false-to-true replacements at6104/p2452/query30,6107/p830/query8 and6208/p3711/query50, with zero-based indices. All corresponding controls never query the repaired patterns. Each pattern has one current and one true copy, so these witnesses support scheduling over current IDs rather than residual ranking, not superiority of one-copy over whole-pattern restoration. Only6104 realizes an isolated original physical-noise channel;6107 retains five unknown true companions and6208 one. The third development discovery comes from raw fill at6107/p5902/query95 and is shared by controls. In the other direction, all_ids never queries patterns4946 on6107 and4346 on6206 that raw controls decode. Its fixed105-call budget therefore makes current-ID coverage compete with raw discovery.

Most one-copy queries return their restored ID:1265/1277 development and1080/1093 validation; these counts may overlap returns of other IDs. Only9/5 such calls add any new bank ID. Development's sole all_ids gap above its bank floor14 is a correct6106 word deleted by the common initial refit at objective gain1.617123799; all continuation controls inherit that loss. A correct6103 initial-bank replacement offsets it in aggregate refit-only misses. Validation all_ids attains its bank floor6. The objective implementation is verified, but is not a count-PUPE decision certificate.

The independent outcome audits verify12 frozen sources per panel, all16 reconstructed waveforms, all3945/2645 query/action hashes and schedules,52/36 refits,93/51 local states,41/15 moves and1307/1103 candidate records. They replay81/63 selected SCL calls and initial baselines on each panel's first/last frames. All metrics, global distinct-ID counts, two-frame attribution, raw-bank exclusions, cost sums, selection and validation provenance reconcile. Maximum objective-increment differences are2.42e-11/2.58e-11. Audit costs30.005/37.154s and peak493.5/549.1MB are separate. `cavity_audit/panels_causal.json` annotates every novel retained arm/ID event from saved traces with no new channel or decode call. The experiment bank records fresh-directory reproduction and preserved logging provenance.

Park the declared cavity policies/budgets after fresh validation fails; do not reinterpret the development pass as a completed goal or lower the gate. The overarching large-B investigation remains active and no algorithmic family is exhausted. The previously defined section-code weighted interface, held unchanged, is a separate prospective lead under the user's higher cost tolerance. Its changed encoder and resource/energy costs remain separate from the original balanced reference, with no new outcome claimed here. The separate small-alphabet final experiments and paper remain outside scope.


## 11 November — Unchanged section-code replication fails observed capability against SCL4096

The user's higher cost tolerance licenses a separately frozen replication of the earlier changed-code weighted interface, not a revision of its historical1.15× cost gate. The same eight length64 polar parents with dimensions13×7+12 encode87 payload bits plus the existing globalCRC16. Precision remains128bits and each query draws exactly128 globally legal complete payloads. Exact integer syndrome convolution preserves the rounded local input/output factors and all CRC coupling; scalar Gaussian nuisance, physical exponentials and floating conditional sampling remain explicit approximations or numerical calculations. Original length512 polarization is changed, while rate, placements, amplitudes and unit waveform energy stay paired. The original balanced encoder remains the reference.

The declaration fixes all first16 source slots in new frame-zero seeds6001–6004. Same100 IID messages, placement/amplitude arrays and Gaussian noise are used for both encoders, but each transmits its own encoded waveforms. Supplied target patterns query untouched full observations, using each encoder's unconditional source mean and variance noise+99/n; no outside cancellation or isolated target is supplied. There are64 distinct frame/pattern query contexts in this realized panel, with one same-pattern companion elsewhere in its frame. These are64 conditional source-slot tests in four independent frames, not64 independent population observations. Each slot has one fixed sampling seed; labels are used only after lists and samples are fixed.

Original SCL128/512/4096 finds12/18/23 targets; changed-code sampling finds23 and independent local hard section decisions0. The exact rounded-law probabilities give nominal128-draw expected inclusion25.45091098. Eighteen sampled targets absent from all ordinary lists occur across all four frames. The expected-inclusion, exclusivity and complete-execution clauses pass, but realized hits tie SCL4096 instead of exceeding it by the required two. The frozen capability gate therefore fails. Nominal expectation is not actual recovery; no additional seed, sample budget or favorable target selection is used to repair it. The exclusive IDs belong to different transmitted-code observations and cannot be unioned into a receiver for either physical system.

Changed-code weighting/contraction costs47.062s, sampling81.956s, ID reconstruction.056s, reusable interface setup.203s and four changed models1.377s. Common geometry costs4.340s. Original query costs are.832/2.179/13.289s for128/512/4096. Conditional standalone totals including appropriate geometry/setup are5.174/6.520/17.631s for the original controls and134.996s for changed-code sampling. This approximately7.66× ratio toSCL4096 is descriptive, not the failure clause: no time-ratio gate applies. The complete study takes151.858s and peaks at739.0MB; source generation.158s and observer work.246s are separate. Rounded transforms reach1041-bit integers; the largest per-factor relative rounding bound is3.73e-16 against the computed binary floating factors, not against the exact physical inference law.

Five provider tests pass. Independent preflight checks three exhaustive small codes at three weight scales, exact rounded normalizers and target probabilities,273 prefix conditionals, identical archived/ported128-draw outputs and paired source/physical behavior. Maximum conditional discrepancy is1.11e-16 and original-floating logZ discrepancy2.85e-14. Seventeen synthetic tests exercise capability thresholds, missing controls, complete target order and source/design freshness. No6001 observations are generated before those checks and the source freeze.

The completed independent outcome audit verifies9 frozen sources, four paired observations,128LLR hashes, all8192 changed draws,58 ordinary candidate records, all64 target scores and rounded local-product/saved-denominator probabilities, gate attribution and costs. Full rounded integer normalizers and sample lists replay independently at the five predetermined indices: slot0 on every frame and6001/slot15. All15 ordinary SCL replays at those indices match. Maximum physical-score discrepancy is1.28e-13; audit18.265s and peak612.6MB are separately charged. `section_audit/outcomes.json` records the exact replay scope: five complete denominators are independently recomputed, while all64 numerators, saved-denominator ratios and metadata are checked. Floating sampling and Gaussian nuisance are not promoted to exact physical posterior claims.

The source and results are preserved in `section_conditional/`, with `section_design.json` and `section_audit/` beside it under the existing continued-results root. Report9 appends to EntryBD's changed-interface discussion immediately beforeBE; Report10 extends its corresponding paragraph. No new letter, decoder ID, encoder adoption or complete-receiver integration follows. Park this fixed construction at its declared budgets without dimension/precision/sample sweeps; retain the valid weighted operation and preserve the original eight-query cost-only failure. The overarching large-B goal continues.

For safe fresh-directory reproduction, the audit later gains an optional `--out` and exclusive output creation. Its executed primary source is preserved byte-for-byte as `section_audit/outcomes_initial.py`; `output_cli_amendment.json` records original/new source hashes and the unchanged primary audit-result hash. No main experiment, preflight or scientific check is rerun or altered by this output-only change. The experiment bank supplies commands that reuse the preserved preflight and write both replay results and audit output to a fresh destination.


## 11 November — Prospective complementary original-code branches after a paid-bank diagnostic

The completed cavity traces identify a concrete allocation conflict: current-ID restoration repairs patterns missed by raw ranking, while raw search discovers different patterns omitted by the105-call cavity allocation. A diagnostic using all16 already-paid frames takes each complete cavity/raw128 candidate-bank union and applies the unchanged CountBank refit from the common rollback action. Its14/5 development/validation misses compare with15/6 cavity and16/6 raw128. This is reused post-outcome evidence of complementary support and retention; it supplies no independent population replication and reverses no failed gate.

`complementary_design.json` freezes a new complete receiver under the original balanced B100/IID contract. Run unchanged all_ids and raw128 branches independently from identical rollback counts and the full initial bank. Keep every valid ID from both, including false candidates, and perform one final common-objective refit from rollback. Neither branch initializes the other; no componentwise maximum, truth filtering, duplicate-user interpretation or independent-observation likelihood product is used. Both full search/refit trajectories, the union and final refit are charged after one shared native/rollback/geometry initialization. Each branch retains105SCL128calls/sweep and3sweeps. A new raw210 control gets the same630-call maximum, with actual stopping/runtime recorded rather than assumed equal.

The fixed development panel is6301–6316/frame0, followed only after a complete gate pass by unchanged6401–6416 validation. Require at least4 fewer misses than rollback, strict improvement over refit-only and both standalone branches, and at least2 fewer than raw210. Novelty requires4 globally distinct initial-bank-absent retained true IDs across3 frames, including2 absent from raw210's bank across2 frames and1 absent from the cavity bank. At most2 extra false copies relative to every comparator, at most2 extra misses on any frame relative to rollback, and complete execution without count caps are also required. Validation must pass these gates independently; no pooling repairs failure. This prospective test separates complementary discovery from a same-maximum-budget ordinary search and common final count retention. No new panel outcome is recorded in this entry; the separate small-alphabet workstream remains untouched.


## 11 November — Complementary cavity/raw trajectories fail the strong-control gate

The prior current-ID policy's105-call budget made repair of accepted IDs compete with raw discovery on unknown patterns. An explicitly post-outcome all16-frame diagnostic on the already-paid development/validation banks unions every all_ids/raw128 candidate and fits counts once from common rollback. It yields14/5 misses and no false copies, versus15/6 all_ids and16/6 raw128, at bank floors13/5. Independent checks verify all16 refits and15 moves. No new decoding occurs. This supports an allocation hypothesis without reversing the failed cavity validation or supplying new population evidence.

Before fresh6301–6316 outcomes, complementary_design.json freezes two unchanged independent branches: all_ids and raw128 each start from common native-plus-rollback counts and bank, retain105 SCL128 calls per sweep, and keep at most three sweeps. Their complete candidate union, including false IDs, receives one CountBank refit from the original common rollback action. Branch actions are not merged as counts, and shared observations are not multiplied as independent likelihoods. Original balanced B100/b87/CRC16/Nc512/P8192/n30000, K100, .5dB, known noise and IID repeats are unchanged. The source category and outside moments remain exact fixed-bank quantities; the outside shape and local count mode remain approximations.

An independent raw210 control freezes210 ranked raw patterns per sweep and queries the latest state with the same SCL128/refit rules. Its maximum630-call budget equals both branches combined, without an equal-runtime assumption. Frozen advancement requires four fewer misses than rollback, strict improvement over refit and each branch, two fewer than raw210, four new retained IDs across three frames, two raw210-bank-exclusive retained IDs across two frames, one ID absent all_ids, and the declared false-copy/regression/completion clauses. Fresh6401–6416 validation is conditional on every development clause passing.

All16 fresh development frames complete their declared work. Native/rollback/refit-only/all_ids/raw128/raw210/complementary miss110/82/80/58/41/41/40 of1600 copies, with21/15/1/0/1/1/0 false outputs. Corresponding bank floors are110/80/80/57/41/41/40 and output counts1511/1533/1521/1542/1560/1560/1560. Geometry-inclusive receiver times are119.887/138.196/138.668/171.783/171.808/207.305/205.901s. The union retains40 initial-bank-absent true IDs on six frames, including17 absent all_ids. Only one is absent raw210, on6310. Its one-copy improvement over raw210 fails the required two-copy margin; one exclusive ID/frame fails both exclusivity clauses. All other gates pass. No reserved validation is triggered.

The aggregate rollback gain is highly concentrated:35 of42 net saved copies come from6303, where57 misses become22 under both raw controls and the union. Those35 related recoveries do not constitute35 independent population replications. The remaining15 frames contribute seven net saves, two already obtained by initial-bank refitting. Raw210 provides no additional recovered copy over raw128 anywhere in this panel. On6303 all three underlying policies reach their declared third sweep with new IDs still arriving; on the other15 they stop after a whole no-new-ID sweep. No count-move cap occurs. Completion means the frozen finite allocation was executed, not that discovery converged; the cap does not automatically authorize more sweeps or queries.

The exclusive6310/p4620 witness is a successful one-copy restoration at zero-based query61, replacing a current false word with the true payload. All other99 cancellations are correct, so the induced observation is exactly the single true waveform plus physical noise. Raw210 query145 visits the same pattern from the same count-state hash and returns no valid word; raw128 does not visit it. The full-count physical log-posterior replacement gain is17.427315086. This is direct evidence for changing the observation, beyond the older scheduling-only witnesses, but one ID/frame fails the repeated-capability gate. `complementary_audit/causal.json` records this saved-trace comparison without new decoding.

Underlying all_ids/raw128/raw210 call counts are2520/2520/5250, with SCL times32.087/32.352/67.660s and continuation33.586/33.611/69.107s. The complementary receiver pays67.704s beyond rollback, including.503s union construction/refit work; its16 final fits accept48 moves. There are10290 actually executed queries,180 refits and190 moves across the three branches and union fits. Repeated serialized branch records are references to already-paid executions. All4522 repeated calls among5768 distinct within-frame pattern/LLR contexts remain charged. Common geometry costs16.966s, source generation.255s, total study276.139s and peak RSS467.3MB. This is a capability/attribution failure, not a runtime-ratio rejection.

Independent preflight verifies13 sources,512 explicit IID samples/35 source categories/20 full-count physical endpoints,20 gate fixtures and six provenance fixtures, branch separation, multiplicities, complete false-candidate support and raw210 timing/context rules. `complementary_audit/outcomes.py` and `outcomes_development.json` verify all16 independently regenerated frames, all10290 action/LLR hashes,2351 candidate records,180 count refits,190 moves and370 local states. They replay118 predetermined SCL queries and baseline initialization on6301/6316, and verify every union readout starts from common rollback. All gates, global-ID counts, bank floors and costs reconcile; maximum physical gain discrepancy2.78e-11. Audit cost35.112s and peak555.8MB are separate. The experiment bank contains fresh-directory reproduction commands and explicit validation restrictions.

Park the declared complementary receiver without relaxing its strong-control gate or automatically escalating query/sweep budgets. Preserve the single restoration witness and substantial ordinary raw-continuation gains with their concentration and finite-budget limits. The overarching large-B goal remains active, no decoding family is exhausted, and the separate small-alphabet final experiments/paper remain outside scope.


## 11 November — Prospective fresh confirmation of the unchanged ordinary-query control

After the three cavity/complementary panels, select the already-fixed `raw128`+CountBank control for a separate confirmation. Across32 distinct earlier frames it has63 misses versus107 rollback and105 initial-refit-only. One frame supplies35 of44 net gains; the other31 supply nine. This is explicitly post-outcome control selection, not pooled confirmation and not a reversal of any failed primary gate. `raw_confirmation_design.json` (SHA256 `140f3991804edf183af7663a5d817989603d3959a6f0376ad20c3c32025004c7`) freezes all32 new seeds6501–6532/frame0 before their observations are generated. The original balanced B100/b87/CRC16/Nc512/P8192/n30000, K100, .5dB IID contract remains unchanged.

The primary directly calls the unchanged `continue_cavity(mode='raw128')`: common native/ungated-rollback initialization, full candidate bank, initial count refit, top105 raw patterns ranked at each sweep start, SCL128 on the latest count residual, all valid IDs retained, refit only after new bank IDs, at most three sweeps and2000 count moves, no-new-ID sweep stopping. The hypothesized capability combines ordinary discovery with unrestricted physical count updates; the Gaussian outside/local-mode approximations are still explicit. A matched legacy trajectory uses the same allocation and common rollback action but keeps fixed native preparation and valid IDs. Its fresh set contains actual progressive/query outputs, never an indiscriminate copy of the initial bank, and a separate seen bank triggers refits. This preserves trusted-native repeat eligibility and unchanged two-weak-word/native-anchor/ten-candidate count-action rules. Per-query timing differs from the old batches; contexts follow each trajectory's latest action. The comparison concerns complete readout-feedback policies, not just the Gaussian outside formula.

Overall confirmation requires four fewer misses than rollback, four improved frames, two net recoveries after removing the largest frame gain, and four globally distinct new retained IDs across three frames, alongside false-copy/regression/complete-execution bounds. The independent attribution gate requires two fewer misses than the matched legacy control. An overall pass with attribution failure remains a useful reference comparison without mechanistic credit to the new formula. No runtime-ratio gate applies: all standalone setup, shared initialization once, discovery and readout work are charged and control costs reported. Failure of the overall gate parks the fixed primary without widening queries, sweeps, lists or the confirmation panel. Three sweeps with newly arriving IDs is a bounded stop, not discovery convergence.

The independent preflight passes before main:13 sources and all prior-primary hashes agree;512 finite IID samples/35 categories/20 full-count endpoints, ten restricted conditional states,18 gate fixtures, five freeze fixtures and12 synthetic scheduled queries verify algebra, count readout, provenance, residual updates, gate separation and costs. Maximum finite objective discrepancy is1.78e-15, with zero restricted count-PUPE utility error. The source/design-matched preflight is preserved under `raw_confirmation_audit/`; the experiment bank gives fresh-output reproduction commands. The32-frame main has started, but this prospective entry contains no partial outcomes. Full physical/count/query/source auditing follows completion. Reports9/10 carry the same prospective distinction; no PDF rebuild runs during receiver timing, and the small-alphabet workstream remains separate.


## 11 November — Unchanged raw128 control passes independent confirmation

After the cavity/union gates fail, the unchanged raw128+CountBank control is explicitly selected from prior outcomes, not renamed as a novel algorithm or retuned. Its three earlier panels contain32 distinct frames:107 rollback misses versus63 raw128, with35 of44 saves concentrated on6303. This is selection evidence. raw_confirmation_design.json freezes a single new32-frame confirmation6501–6532, the original balanced B100/b87/CRC16/Nc512/P8192/n30000, K100, .5dB, known-noise IID contract, and the exact unchanged primary implementation. Previous frames are not pooled into its gates.

The primary shares native plus ungated progressive rollback initialization and the entire observed valid-ID bank. Its initial unrestricted CountBank refit is followed by at most three sweeps, each freezing105 raw absolute-residual patterns and querying SCL128 on the latest count residual. Every valid ID is retained and only a new bank ID triggers another refit; no-new-ID sweeps stop, and2000-move count caps remain explicit. The fixed-bank source category/mean/trace are exact, while the outside Gaussian shape and local count mode are approximate. Full original codewords, placements, explicit physical interactions and integer multiplicities are preserved. Partial output counts are evaluated directly; no normalized full posterior or count-PUPE-optimal action is claimed.

The attribution control uses the same query allocation but the unchanged original legacy readout. It prepares once from original native accepted IDs, fixes native-valid IDs, initializes fresh only from actual progressive discoveries, and keeps a separate complete seen bank. Every query ID enters fresh, including already-seen native IDs; only a new seen ID triggers count_action. Its two-weak-word/top-ten/native-anchor restrictions, partial mode and conditional count tails remain intact. This tests whole readout-feedback policies, not the Gaussian formula in isolation. The overall gate requires four net saves, four improved frames, two net saves after removing the best frame, four globally distinct new retained IDs across three frames, false-copy/regression bounds and complete execution. Attribution separately requires two fewer misses than legacy and cannot erase an overall positive result if it fails.

Both gates pass on the untouched32-frame confirmation. Native/rollback/refit-only/raw128/legacy miss174/115/117/79/109 of3200 copies; false copies23/19/5/5/18, outputs3049/3104/3088/3126/3109, and bank floors173/114/114/76/99. Geometry-inclusive times are245.653/281.860/282.802/343.027/342.368s. The primary's count-PUPE is2.46875% versus3.59375% rollback at approximately22% extra time, and its time is nearly equal to legacy. Eight frames improve, two regress and22 tie rollback;38 new true IDs survive across seven frames.

Concentration remains central:31 of36 net rollback saves are on6506, where77 misses become46 while legacy stays at77. The other31 frames net five saves versus rollback and one extra miss versus legacy. Thus the whole-policy attribution advantage is dominated by a severe stall rather than uniform per-frame superiority. The frozen spread gate passes, but31 users rescued in one frame do not supply31 independent population samples. At query18 on6506 both branches first discover the same true ID from the same count state; the primary adds it at objective gain9.860941458, whereas the old top-ten list excludes it and leaves the action unchanged. Initial CountBank refitting had made no move, so this distinguishes subsequent retention/feedback.

Native6506 has16 fixed IDs,15 true and one false. All nine legacy readouts are partial with h86. Two weak-native reservations consume two of ten candidate slots, leaving at most eight additional distinct identities, while all100 true messages are distinct. The legacy policy's true-match ceiling on this frame is therefore23, which it reaches. Its bank covers32 true messages, compared with54 covered and retained by the primary. The31-copy gap decomposes into22 extra true bank IDs and nine avoided readout exclusions. This establishes the limitation of that anchored/top-ten policy and a useful unrestricted continuation route; it does not establish that the Gaussian approximation uniquely causes the advantage.

Initial CountBank refitting alone harms count-PUPE:115 misses become117. Correct-word deletions on6507 and6517 produce the final primary's three in-bank misses and its +1/+2 regressions. An initial true replacement on6516 offsets one in the aggregate. These objective-increasing moves are correctly implemented, but not count-PUPE certificates. No outcome-selected hybrid removes them. The final bank floor76 is explicitly separated from79 observed misses.

Both paths execute4620 SCL calls and44 sweeps. Primary SCL costs59.178s and total continuation61.164s, including.837s count refits,.450s initial banks,.434s ranking and.063s LLR preparation. Legacy SCL costs59.199s, continuation60.506s, preparation.426s and readouts.028s; all construction, reconstruction, update/hash and other costs remain charged. Overlapping bank-construction counters are not summed twice. Geometry costs32.563s, frame generation.500s, total study405.300s, peak525.6MB. Primary6506 ends at its declared third sweep with new IDs; its other31 frames and every legacy path stop no-new-ID. No count-move cap occurs. The finite allocation is complete, but6506 discovery convergence is not established.

The independent audit verifies13 source copies and ten unchanged shared/primary sources, all32 regenerated observations,9240 action/LLR hashes,3162 encoded bank words,75 primary count refits,55 moves and130 local states. It replays148 predetermined SCL queries and native/rollback on6501/6532. All20 legacy readouts reproduce the old function and independently satisfy the selected weak/top-ten constraints plus14 partial-rule calculations and six conditional count-tail calculations over222 states. Maximum gain discrepancy is2.18e-11 and conditional-utility discrepancy zero. All global-ID, spread/concentration, false-copy, completion and attribution gates reconcile. Audit cost49.992s and peak513.1MB are separate. Audit-time library/platform versions and uv.lock/pyproject hashes are saved. `raw_confirmation_audit/causal.json` explains the stall/readout cap and regressions from saved traces, with no new decoding. The62-test phase suite passes; the experiment bank records API and fresh-directory reproduction commands.

Final report/PDF verification is complete. Reports9/10 contain159/46 pages with zero box warnings or undefined references; the added outcome pages were visually inspected and canonical PDFs synchronized. `results/polar_continued_largeB_2026-11-11/pdf_build/verification_raw_confirmation.json` records source/PDF hashes, the passed outcome/audit artifacts and all62 targeted tests. Existing report structure and prior evidence are preserved.

This completes the intended substantiated positive research outcome at the original encoder and declared operating point, with measured complete-receiver cost and explicit mechanism limitations. It does not close decoding families or claim universal performance, a full posterior, a count-PUPE optimum or the best cost frontier. Generalization beyond this code/load/SNR/source/known-parameter contract remains open. No further budget sweep or post-outcome hybrid is part of this confirmation, and the separate small-alphabet final experiments/paper remain outside scope.

## 11 November — DEC-35 registration and a new improvement goal

The user explicitly resumes goal mode for further concrete improvement on the successful sequential-discovery/count-feedback path. The unchanged raw128 provider is registered as DEC-35, with its partial sparse count output preserved. Nineteen focused registry and existing procedural/DEC-14 tests pass; all 13 prior confirmation source hashes remain unchanged. Report 10 adds the receiver in its established catalogue structure and distinguishes it from DEC-14's explicit-alphabet multiset beam and retained-law count-tail action. No empirical DEC-14/B100 comparison is inferred from those separate regimes.

Two bounded follow-ups are frozen before observations on 32 new seeds 6601–6632/frame 0. Exact byte-identical SCL memoization must preserve every logical state/query/output while earning a measured cost reduction. Terminal support completion preserves all cancellation counts and adds previously omitted complete bank IDs withinK only after discovery ends. The count-loss inequality is pointwise, including repeated true messages; it does not imply false-copy dominance or posterior calibration. The old confirmation is development evidence: 767 repeated queries/9.912 s and 79→76 misses with 5→18 false copies under capped completion. These observations are not pooled with the new panel, and the old false-copy gate is not reinterpreted.

`results/polar_count_feedback_2026-11-11/design.json` freezes separate gates, fixed budgets, alternating execution order, complete costs and independent verification. Memoization requires 10% fewer actual calls, 10% less continuation time and 1% less full receiver time, with exact semantic equivalence and an 8 MiB cache ceiling. Completion requires two saved copies across two frames without a miss regression or output-cap violation; all false copies remain reported. Neither construction changes the encoder or requests new channel measurements. Independent finite algebra checks precede implementation/main validation; the experiment bank owns commands and final outcomes. The overarching improvement goal remains active, and the small-alphabet work stays separate.

The first finite-algebra artifact write stopped on a NumPy integer that JSON could not serialize, after its mathematical checks had completed. The partial file is preserved as `audit/finite_algebra_failed_serialization.json`. Converting the counter to a Python integer and serializing before opening the file corrected artifact output; all checks reran successfully before preflight. No identity, tolerance, experiment setting or population outcome changed.

## 11 November — DEC-35 extensions pass the fresh paired test and independent audit

All 32 declared frames 6601–6632 complete. Exact query reuse preserves the entire logical trajectory: 4830 queries become 3780 physical SCL calls plus 1050 exact-byte hits across 12 frames. Peak cache storage is 1,406,219 bytes. Continuation time falls 64.086570→50.665145 s and total time including geometry 382.595596→369.174171 s, reductions 20.94% and 3.508%. Both paths miss 66 copies with six false outputs. Every frozen computation gate passes.

Terminal support completion adds 23 copies, three true and 20 false, on unused output capacity. It gives 63 misses/26 false outputs/3163 total copies versus 66/6/3140 before completion, at .135698 s added cost. The saves occur on 6602/6606/6623, with no per-frame loss orK-cap violation. This passes its new count-PUPE gate and fails the old +2 false-copy gate; the latter is not reinterpreted. The construction is explicitly optional, does not feed cancellation and makes no new-discovery or probability-calibration claim. Its final action reaches this panel's 63-copy bank floor.

The shared rollback control misses 106 copies. Unchanged DEC-35 saves 40 across seven improved, one regressed and 24 tied frames. Stall 6624 contributes 32, leaving eight net gains on the other 31; it alone reaches the three-sweep limit with new IDs. This is another fresh bounded receiver result, not a pooled population curve or uniform per-frame advantage. The study takes 435.150 s with 516.0 MB peak resident memory.

The independent audit passes 12 source freezes/ten unchanged shared sources, 32 physical regenerations, 3198 independently encoded bank IDs, 78 refits/67 moves/145 local states, 9660 action–LLR contexts and all 4830 full-byte reuse inputs. It reconciles 1050 cache hits, 3780 actual calls, storage accounting, all 32 completions and 12 independently ranked F increments. There are 116 selected SCL replays and two complete endpoint baseline replays. Maximum physical gain discrepancy is 3.70e-11 and completion discrepancy 1.72e-11. Audit 53.974 s/513.1 MB is separate from receiver cost; all 75 targeted tests pass. Sources/results remain under `results/polar_count_feedback_2026-11-11/`.

DEC-35 defaults still invoke the original frozen receiver. Explicit `memoize=True` and `complete_support=True` options select the tested extensions without introducing a new number or silently changing prior evidence. Report 10 now compares the architecture with ODMA–polar, soft-output MIMO ODMA, CCS-AMP/BP and dynamic CS; these are structural comparisons, not reproduced published curves. Report 9 records the exact reuse/count-loss algebra and the next untested persistent-count and rate-zero questions. Final Reports 9/10 contain 161/48 pages with zero box warnings or undefined references; changed pages were visually inspected and canonical PDFs synchronized. `pdf_build/verification.json` records report/source hashes, unchanged current and prior confirmation sources, and the 75-test result. This completes the resumed concrete-improvement goal, without closing the research direction. No small-alphabet experiment or paper work is included.

## 11 November — reopen the full DEC-35 pathway

The user now asks to fan out within this path and continue while credible distinct directions remain. The new active goal supersedes the preceding bounded stopping criterion: a single cost gain or scoped failure is insufficient to close it. The initial algebraic branches concern exact frozen-subtree compression, persistent count constraints, coordinated count changes and conditional count probabilities. Prior negative gates remain scoped to their actual constructions; old frames are development contexts and are not counted again as fresh population evidence.

The rate-zero subtree identity is established fast-SCL machinery, not a novelty claim. A separately implemented exact-log provider passes finite ordering checks and all630 saved SCL128 queries from6501–6504, repeated three times per provider under a frozen timing protocol. Ordered candidates agree throughout; maximum metric discrepancy is2.84e-13 and the setup-plus-decode time ratio is.618774. The change accumulates floating metrics differently, so these checks do not prove universal tie equivalence. A fresh complete-receiver comparison is the next gate.

The lower-count construction keeps the original knownK and physical observation. In coordinates a=q+u, its source factor is(q+u)!, not u!; subtracting a pinned waveform and silently reducingK would change the model. Independent finite checks cover165 constrained domains,900 legal increments and576 masked forbidden moves. The observation-only historical selection finds27 eligible frames among64 previously completed cases; four selected pins are true, and only two also leave undiscovered true IDs. This limits the obvious opportunity without bounding false-context usefulness. A fixed32-query window and historical, one-query, terminal128 and terminal512 controls are declared before testing new branch outcomes in `results/polar_dec35_exploration_2026-11-11/persistent/development/design.json`.

## 12 November — native rate-zero saving passes; fixed count branches stop

The separately frozen16-frame fresh comparison6701–6716 passes every native-only computation gate. Both complete receivers enable memoization and terminal completion; only native SCL128 changes, while rollback512/continuation128 keep their original constructors. Geometry-inclusive total time181.111860→138.426283s is a23.57% saving, with identical74/1600 misses,19 false outputs and74-copy bank floor. Native ordered lists/input bytes, full receiver banks/count moves/actions/stops and original caller inputs all agree. Maximum native metric discrepancy6.82e-13 is within the declared tolerance. Separate native replays cost189.171s; total study494.440s/552.0MB includes these scientific audits. All19 frozen sources remain unchanged. Independent saved-row review reconciles8936 native query pairs and every frame's time ratio(.72624–.81696), without rerunning the receiver.

The explicit registered call is `run("DEC-35", scenario, memoize=True, complete_support=True, native_rate_zero=True)`. The new option requires both tested accompanying options; default dispatch and previous decision metadata are preserved. All76 focused tests pass in1.719s, and `integration/verification.json` binds the integration to source hashes and the fresh outcome. This is an implementation improvement from established polar algebra, not new decoding capability, generic novelty or a comparison with optimized published SCL. The overarching goal remains active.

The persistent lower-pin test fails both scientific gates on the64 development frames. Baseline/persistent/one-query/historical all have139 misses and44 false outputs. Of864 persistent queries,853 yield no CRC-valid payload and all returned IDs are already in the primary bank;836 local contexts differ from prior inputs. Its13.553s supplemental cost buys no new full ID. The independent audit verifies13 sources,64 primary histories,43 eligible threshold crossings,6384 independently encoded bank IDs,365 fits,166 moves/531 states,3780 branch contexts,432 SCL replays and384 completions. Maximum gain error3.70e-11; audit83.099s/597.7MB is separate diagnostic work. The fixed selector/domain/window stops without closing all persistent-count methods.

Terminal controls show distinct development headroom: terminal128 has120 misses/44 false outputs at13.747s supplemental cost, and terminal512129/43 at13.321s. Terminal128's19 gains are all6624, whose last primary sweep was still finding and accepting12 true IDs before its cap. Terminal512 starts new discoveries on6526/6618 at byte-identical inputs already queried by128; changed cancellation then exposes a second6526 ID. These three are absent from the terminal128 bank; seven other gains are in6624. The earlier informal6619 identifier is corrected to6618 by saved-trace attribution. None of this is fresh population evidence or a rescue of the failed pin construction.

The separate pair/covariance opportunity pass evaluates153 chronological refit endpoints. Its fixed least-bad-entry two-step rule has104 eligible endpoints on49frames; the best second move always undoes the first exactly, so no positive bridge or continuation window is licensed. Across1,017,761 covariance-corrected legal neighbors, none is positive beyond its error envelope; best corrected gain−.268610 versus maximum envelope1.79e-6. The actual current-state correction reaches.09211, so it is not identically zero. These results close this search rule and the specified covariance-only escape at these states, not arbitrary block moves or conditioned/non-Gaussian interference. Its74.888s is concurrent diagnostic work, not a receiver benchmark.

## 12 November — code-tail and one-interferer gates remain active

The CRC-tail checkpoint test reconstructs all9450 logical queries from the64 old frames. There are281 supplied-target occurrences,270 distinct LLR inputs and275 input/target units. Six final-bank-omitted true IDs retain their72-bit prefix: four6506, one6521 and one6527; none survives in the second panel. All270 instrumented candidate lists and metric arrays exactly match ordinary SCL. The frozen necessary-headroom gate passes, but this is not a tail decoder result. A separately declared fixed top-four legal-tail computation will compare same-context512/4096 controls and charge fresh prefix decoding, affine construction, Walsh scores, selection and complete-message reconstruction before any receiver decision.

The one-interferer source-law census has1938 logical h2 queries across17 frames, with1347 unique old Gaussian pattern/LLR contexts. Twenty-one target IDs remain absent from the primary banks across13 frames. Tiny204 density/LLR checks with actual code characters, constant symbols and bank exclusion agree with full source enumeration to1.78e-15; a joint/product log-density discrepancy.45448 exposes the discarded nuisance dependence. Its next test includes every logical h2 context and deduplicates only complete new-provider inputs, including raw residual bytes and the historical bank law. Old Gaussian LLR identity alone is insufficient for that cache. Neither these targets nor correct-cancellation labels enter the receiver allocation. Provider tests and fixed ordinary128/512 controls precede altered-metric outcomes. Conditional source averages are not posterior interference distributions after adaptive cancellation.

## 12 November — h2 mixture fails; CRC capability and cost gates separate

The h2 test now completes all1938 logical contexts on17 saved frames under the prospective `one_outside/design.json`. Each scalar density averages the actual balanced ODMA waveform over the full historical source complement, including the constant positive polar character and exact removal of each distinct bank ID once. The LLR uses raw residual minus/plus the target amplitude, with no second mean subtraction. The scalar law permits an identical nuisance/target message; its product approximation drops the nuisance word's shared pattern/code constraints. It is not the observation-conditioned nuisance posterior. This is a different computational role from the earlier AW/AX group-evidence scores and remains separate from the older supplied-pattern mixture oracle.

The scientific gates fail. Baseline, ordinary128 and marginal128 each finish at26 misses/22 false copies; same-context Gaussian512 has25/23. Marginal128 returns exactly the same ordered complete-ID list as ordinary128 on all1938 logical queries, so there is no new candidate of any kind to attribute to final readout. Private caches produce1347/1538/1347 actual calls: marginal equality requires the raw residual bytes, pattern and entire historical bank law. Supplemental costs including common chronological reconstruction are19.156/44.990/47.851s; geometry/source regeneration17.119s is separate. Marginal arithmetic costs15.759s, reverse-index construction7.148s and SCL20.262s. Total study128.362s/624.2MB; every fit and count cap passes and sources remain unchanged. No fresh receiver phase or parameter enlargement follows this fixed scalar-bit-metric failure.

`one_outside/audit/outcomes.json` independently verifies13 sources,1719 full bank encodings,83 fits/37 moves,5814 input contexts,1582 cache hits and4232 unique private contexts. It replays177 selected SCL calls, verifies177 actual-resource source histograms and checks68 terminal completions. Maximum scalar-LLR error1.42e-14 and physical gain discrepancy3.70e-11; audit49.407s/664.2MB is separate diagnostic work. Reproduction uses `jobs/037_polar_tractable/diagnose_one_outside.py --out <fresh-directory>` with the source-matched declaration/preflight copied into that directory. The experiment bank records the complete command; do not overwrite retained outputs or treat repeated contexts as fresh population evidence.

The CRC-tail stage2 passes its narrower conditional gate on all270 supplied-target inputs. Fresh ordinary128 prefixes feed exact dimension15 legal-tail scores; four complete messages are selected globally with the prefix-dependent metric constant retained. Tail/512/4096 return6/21/59 distinct omitted true IDs. Tail's six lie on6506/6521/6527; two on6521/6527 are absent from each frame's complete512 context union, but none is absent from4096. Charged costs52.527/9.401/56.846s give a tail/4096 ratio.924028; selected full-code metrics agree within6.25e-13. Thus the pass establishes conditional completion capability, not competitive recovery, unknown-pattern allocation, CountBank admission or a complete receiver improvement. Sources and all270 rows are retained in `crc_tail/stage2_main/`.

The separately declared exact parent-bound opportunity then fails. Equal-character grouping and the maximum of17 individual frozen/CRC parity bounds, with a rationally evaluated floating-error guard, can skip only125/34560 parent transforms(.3617%), against a50% gate. Grouping alone skips none. All checkpoints and selected-parent inclusion checks pass; the independent review reconciles nine sources,275 inputs and270 contexts. `crc_tail/bound_opportunity/summary.json` and `audit_review.json` preserve this distinction between a correct bound and an ineffective computational saving. Its15.289s census is diagnostic; no optimized bound implementation, stronger-check sweep or receiver promotion is licensed. The `stage2.py` and `bound_census.py` scripts accept fresh `--out` directories and enforce the preserved preflights/source/input hashes.

## 12 November — pin coverage qualification and terminal-union containment

The saved `persistent/audit/pin_queue_coverage.json` makes the lower-pin conclusion more precise. At6507/pattern4058 and6623/pattern3167, the missing target is queried at index0 under the correct pin and the list is empty. The other6507 target, pattern6817, is absent from both persistent and one-query queues, so that pinned conditional decoding opportunity was never exercised. No new SCL query was made for this audit. The fixed selector/window still fails, but the evidence does not show that every missing true-pin target fails under a supplied conditional query.

The subsequent proposed independent terminal union is rejected structurally before any fresh6801–6832 frame is generated. A32-query128 window and12-query512 window, each independently starting at the same terminal state, are prefixes of their64-query128 and24-query512 controls. Deterministic LLR/SCL/new-ID/refit transitions preserve that prefix relation. Their complete candidate union is therefore contained in the two larger control banks' union; final fitting and support completion cannot create IDs outside it. The proposed requirement of two new IDs absent from both control banks is impossible for this architecture. Five finite tests confirm the prefix relation, unchanged old32/12 traces and original-y union reconciliation; independent review agrees. `terminal_union/structural_obstruction.json` retains the proof and draft hashes. No design or main is frozen and all32 reserved seeds remain unused. A later proposal from a reconciled state would be a different construction requiring a new prospective gate, not a rescue of this impossible one. The overarching goal remains active; none of these scoped conclusions exhausts the corresponding algorithmic family.

## 12 November — exterior-magnitude h2 fails; audit and all-context profile complete

A distinct construction uses observation information absent from the source-only h2 mixture. For fixed queried patternp, the tagged waveform is zero outside its support. With a correct full-bank count hypothesis and exactly one nuisance word, these exterior magnitudes are independent folded normals conditional on nuisance patternq, regardless of the nuisance payload signs or constant characters. Correctness includes every zero fitted bank count: correct accepted cancellations alone are insufficient if a true remaining word lies in the excluded bank. Its exact conditional pattern weight is proportional to the remaining payload count onq times the exterior likelihood; payload stays uniform within that pattern's bank complement. Same-patternq=p has exactlyzero exterior score and remains legal, including a full-message repeat. Inside-support scalar mixtures retain these weights and exact bank sign counts, but their product still drops common nuisance pattern/code dependence. A wrong full-bank hypothesis is outside the ideal posterior claim.

Finite review in `algebra/exterior_magnitude_review.json` verifies48 conditional cases/1152 scalar densities to8.89e-16 and exhibits a1.90736 joint/product log gap and a wrong-cancellation sign-law counterexample. Full-score-minus-overlap can lose4.78163 under changed recipient values; summing only recipient-disjoint dyadic nodes remains bitwise invariant. A second positive log tree computes inactive-pattern mass without subtracting from1, preserving a finite logmass−999.592 where naive subtraction rounds tozero. Eleven finite provider/driver tests pass, including exact bank exclusions, all component masses, same-pattern repeats, global byte interning and signed-zero guards. Parent and independent read-review pass before the14-source/64-input/four-finite-artifact freeze. Earlier failed mixture sources remain unchanged.

The declared test retains all1938 historical h2 contexts on17 frames and compares original128, exterior128 and original512. Each arm unions every complete candidate with the full primary terminal bank, freely refits from the identical original-y terminal counts and applies common support completion. The strict gates require two globally distinct retained true IDs absent from both primary and512 banks across two frames, plus two fewer completed misses than each baseline/512 arm. No runtime-ratio gate is imposed, and no labels select contexts or enter pattern weights.

`exterior_magnitude/summary.json` records a clean completed main and failed scientific gates: baseline/128/exterior128 each26 misses/22 false copies, versus25/23 for512. Nine ordered lists change; one new bank ID is false, so the true bank floor stays26 and there is no new retained true ID. Actual calls1347/1538/1347 respect the full global-byte/pattern/bank cache law. Supplemental costs19.304/117.816/47.650s include common chronological reconstruction; geometry/source regeneration17.506s is separate. There is one global raw state per frame, so17 field/tree builds cost1.507s. Exterior exclusion/normalization26.220s and positive inactive sums42.570s are nested inside86.742s total mixture work; SCL costs20.101s. Tree storage67,043,328 bytes and interned residual240,000 bytes/frame remain explicit; total study200.905s/702.4MB. Main integrity guards, fits and count caps all pass. No extra contexts, tuning or new decoder calls follow this fixed construction's failure; the broader research goal remains active.

The independent `exterior_magnitude/audit/outcomes.json` passes14 sources/64 saved inputs, all5814 arm contexts/global-state/bank/cache/LLR hashes,1719 encodings,83 fits/37 moves and68 completions. It replays177 selected SCL calls and checks59 directly summed all-pattern posteriors plus177 positive actual-source mixtures. Maximum weighted-LLR discrepancy is2.22e-15. Audit cost126.133s/806.5MB is diagnostic and separate from controlled receiver timing.

Only after that audit and all comparative timing finish, the frozen `profile_design.json`/`profile.py` observes every logical context without another SCL call. `profile.json` splits1938 contexts into551 accepted-incorrect,360 accepted-correct but true remainder in the historical bank, and1027 complete-bank-counts-correct. Exact global bytes/pattern/bank dedup gives1538 contexts, split402/352/784. All42 remaining-target occurrences give40 distinct target-law contexts, split11/7/22; the22 valid contexts span10 frames. No label selects a query or changes a decoder. Valid true-companion posterior mass is.002405/.997114/.999999991 minimum/median/maximum, rank1 in15/22 and worst rank20; support overlap is4/9/13. LLR-change L2 norm is.656/1.316/1.588 with zero sign changes, and target inclusion stays5/22 under both128 metrics versus6/22 under512. The artifact also retains complete true-codeword scalar channel metrics, not normalized word posteriors. The9 changed lists split5/2/2 across the three validity categories; the sole new false bank ID occurs on6602. Useful exterior pattern information therefore does exist in many valid cases, but the fixed product metric fails to convert it into new discovery. These are dependent reused contexts, not independent population evidence. Profile cost28.154s/699.6MB is separate, and no new h2 method is licensed automatically.

Reproduction uses `jobs/037_polar_tractable/diagnose_exterior_magnitude.py --out <fresh-directory>` after copying its frozen `design.json`/`preflight.json` and retaining the matching sources,64 saved frames and four finite artifacts. The experiment bank records the complete command. These are reused development histories, not another independent population panel.

## 12 November — repetition compression passes development and fresh native-only receiver gates

The next computational operation collapses only repetition constituents: every SC input except the final one is frozen. Its two completed metrics are `PM + sum_i log(1+exp(-(1-2b)*alpha_i))`. All preceding leaves are unbranched, so preserving incoming-parent order and bit0/bit1 order gives the original single stable prune in real arithmetic. Reconstruct the complete input/output vectors and keep the unchanged terminal CRC check; no rate1 or SPC operation is included. This is established SSCL machinery, Eq.10a in https://arxiv.org/html/1701.08126, not a new decoding method. `repetition/algebra.py/.json` verifies98 exact rational metric identities and972 stable-pruning cases, including85 tied parent sets. The actual original b87/CRC16/N512 tree has19 maximal repetition nodes; beyond rate-zero, calls311→227, path-row visits34585→26335 and logaddexp entries247861→234216, with all103 sorts unchanged. Operation reductions alone are not timing evidence.

The separate provider `framework/polar_repetition_scl.py` preserves frozen rate-zero sources. Nine provider/wrapper tests and the repeated-message complete smoke pass. `repetition/finite_full.json` retains all17 ordered candidate discrepancies from1275 synthetic cases, including two changes to the first candidate; support is unchanged and maximum same-word metric shift is3.55e-15. No reordering or fallback hides them. These counterexamples rule out universal floating output equivalence despite the exact real-arithmetic identity.

The prospective development gate uses all630 already-paid6501–6504 LLRs, including repeats, for three alternating paired rounds against rate-zero. It requires zero ordered differences and at least5% setup-plus-query saving. All gates pass:14.981617→13.606984s, ratio.908245, zero ordered or first-candidate differences, maximum metric discrepancy2.84e-13. The independent stored audit reconciles ten source hashes,12 input hashes,12 frame-round records and1890 timings. These are reused computational contexts, not new population replication. Declaration, preflight, source snapshots, outcomes and audit remain under `results/polar_dec35_exploration_2026-11-11/repetition/`.

The separately frozen fresh16-frame panel6901–6916/frame0 keeps the original balanced B100/K100/.5dB IID known-K/noise contract. Its reference already has native rate-zero, memoization and terminal completion. `framework/polar_native_repetition.py` shallow-copies the original model and replaces only the native128 code; rollback512 and continuation128 are unchanged. Complete arms execute independently, order alternates by seed, geometry is charged to both and all replacement/model/scenario preparation is inside wrapper time. The advance gate is at least3% pooled geometry-inclusive saving, candidate faster on at least12/16 frames, exact full semantic/native-input/list agreement, and metrics within the declared tolerance. All16 frames must complete regardless of interim outcomes.

All gates pass. Geometry-inclusive time is131.729936→125.664072s, a4.60477% incremental saving, with candidate faster on16/16 frames. Both outputs have1581/1600 matched copies,19 misses,13 false copies,1594 total copies and a19-copy bank floor. Banks, count fits/moves, actions, stops, cache behavior, terminal additions and original caller inputs agree exactly. Separate native replays compare actual LLR bytes and ordered payloads and reproduce each timed native aggregate; maximum metric difference4.55e-13. These replays cost137.512s separately from receiver time; total study380.034s/527.1MB includes the audit work.

`repetition/receiver/audit_review.py/.json` independently reconciles24 frozen sources,21 evidence files,8829 native pairs,2205 continuation pairs, full semantic signatures, multiplicity metrics and all timing gates, without geometry or SCL reruns; this stored-record review costs.083s. It preserves the17 finite ordering/two first-candidate counterexamples. This establishes a bounded cost improvement beyond the verified rate-zero reference, not new recovery capability, a universal floating equivalence theorem or a comparison with optimized published software. Terminal completion and its false-copy consequences are identical in both arms. The earlier23.57% and current4.60477% savings belong to different panels and are not compounded into a measured combined gain.

The explicit registered call is `run("DEC-35", scenario, memoize=True, complete_support=True, native_repetition=True)`. It requires both accompanying options and is an alternative to `native_rate_zero=True`; requesting both native flags is rejected because repetition already includes rate-zero collapse. Default dispatch is unchanged. All77 focused post-integration tests pass in1.562s.

```bash
uv run python -m unittest tests.polar_repetition_scl_test tests.polar_native_repetition_test
uv run python results/polar_dec35_exploration_2026-11-11/repetition/replay.py --out results/polar_repetition_query_reproduction
uv run python jobs/037_polar_tractable/diagnose_native_repetition.py --out results/polar_native_repetition_reproduction
```

Both replay drivers require fresh output directories, the preserved source-matched preflight and unchanged input evidence. Comparative timing runs sequentially; reproduction of these seeds is not additional independent evidence. The algebra/finite scripts exclusively create their outputs, so preserve their initial records when reproducing them in a fresh sibling directory. The broader research goal remains active and further receiver operations retain separate prospective gates; the small-alphabet work remains outside this investigation.

## 12 November — current-residual scheduling fails its frozen concentration gates

The next operation refreshes DEC-35's original absolute-residual pattern score after an actual CountBank action change, keeping the same three105-query blocks and one pattern visit per block. It changes allocation, not the score, SCL128, source/noise approximation, bank retention, count fit or completion. The exact placement identity updates scores through changed resource incidences. Two hundred finite dyadic cases verify it, including repeated counts; nearly all patterns overlap one word, so a sparse residual update is not a small affected-pattern set. Earlier progressive rollback already refreshed each eight-query batch. The first implementation therefore uses direct all-pattern recomputation instead of introducing an incremental heap.

The saved64 shadow gate verifies9450 physical/action/LLR contexts without SCL calls. There are79 within-block count changes on15 frames,63 on6506/6624. Current allocation first diverges on15 frames;1430 later comparisons remain observations along the old path, not adaptive simulations. The169 scans/sorts cost1.550s within76.613s diagnostic work. `scheduling/development_design.json` then freezes all64 frames, static and dynamic fresh continuations from their common paid rollback/bank, common completion and observation-only policy. Gates require two retained true IDs outside the static bank across two frames, at least two net saved copies and at least one net after removing the best frame, with all fits/count caps complete. No runtime or false-output gate is imposed.

The first main attempt stops at the post-timing static comparison because live count-pair tuples differ from saved JSON lists despite equal values. No frame outcome is saved or used to change the algorithm. The source/preflight/error remain under `scheduling/development/`. `serialization_correction.json` records a comparison-only normalization, unchanged provider/scientific design, finite equivalence and genuine-mismatch tests, and a corrected source/input preflight before rerunning all64 cases. Eleven tests pass. The stopped attempt's aggregate time was not separately saved; it is not silently counted as zero scientific cost.

`scheduling/development_corrected/summary.json` completes cleanly in272.325s, but the fixed scientific gate fails. Static/dynamic miss139/136 and emit44/46 false copies. The aggregate three-copy gain consists of+12 on6506 and−9 on6624; the other62 frames tie. All13 retained true IDs absent from static's bank occur on6506. Removing that frame leaves−9, so both the two-frame discovery and concentration criteria fail. No fresh panel, changed ranking score, per-update visited reset or larger budget is triggered. This is a scoped failure of immediate greedy allocation, not closure of adaptive scheduling.

Both arms make9450 logical queries. Exact-cache effects reduce actual calls7633→7438. Newly executed continuation/completion time is102.251664→100.615422s; direct ranking increases.872397→1.639589s. Geometry is measured separately and charged to each standalone accounting estimate. Native/rollback preparation is reused from the paid artifacts; sums mixing its old time with new continuation are labelled mixed-time estimates, never a newly measured full-receiver comparison.

The independent `scheduling/audit/outcomes.py/.json` regenerates64 physical frames and6373 complete waveforms, checks18900 full-LLR contexts and every9450 dynamic current-score maximum among unvisited patterns. It verifies263 full ranking scans,310 fits/248 moves,180 visited-once blocks, private byte caches,128 completions, all source/input and failed-attempt provenance, and743 deterministic SCL replays. Maximum direct physical-objective error is3.70e-11. All frozen gates and cost totals independently reproduce. Audit84.924s, including9.604s of selected code replays, is concurrent diagnostic work and excluded from receiver timing. The experiment bank owns reproduction commands and corrected preflight paths. The broader goal remains active.

## 12 November — repetition extends to all stages and passes fresh complete-cost confirmation

The explicit constructor interface now permits repetition compression in progressive rollback512 and continuation128, while retaining original `PolarCode` defaults. `framework/polar_all_stage_repetition.py` uses repetition at native, rollback and continuation stages, with the same three-block policy, exact private memoization and terminal completion. This is a deliberately versioned source revision, not a claim that the earlier source bytes remain current: `repetition/stage_extension/source_before/`, `interface_before.json` and `interface_review.json` preserve the old functions and verify default behavior. The prior feedback source `145ab8da…`, intermediate factory-only source `43740607…` and combined factory/default-false progress interface `bc7a47c8…` are distinct. The optional fourth block is disabled throughout the all-stage study. Earlier manifests are unchanged.

The separate list512 finite pass checks 255 cases and retains 18 ordered differences, including three first-candidate changes; support is unchanged and maximum direct metric discrepancy is 1.36e-12. These are additional finite counterexamples, not replacements for the earlier 17 ordered/two first-candidate differences. No hidden ordering repair or fallback is introduced. Universal floating output equivalence remains false.

All saved 6901–6916 histories are reconstructed with the original query providers before the fixed development benchmark: 512 rollback and 1876 actual continuation calls, with 2205 logical continuation queries and 329 cache hits. Capture costs 127.155 s separately. Three alternating paired rounds over all 2388 contexts give zero ordered differences, maximum metric error 6.25e-13 and setup-plus-kernel time 124.587354→77.000163 s, ratio .618042. Rollback/continuation ratios are .690647/.565917. The 15% pooled saving and neither-stage-slower gates pass. `stage_extension/audit/outcomes.json` independently reconciles 25 sources, 96 stage/frame/round records, 7164 paired calls, all saved candidates/metrics and cost sums. Repeated timing rounds are computational measurements on old data, not new population observations.

The separate fresh panel 7001–7016/frame0 compares complete independent native-only repetition and all-stage repetition receivers under the unchanged original balanced B100/K100/.5dB IID known-K/noise contract. Both retain three blocks, the original CountBank, complete candidate banks, memoization and terminal completion. Every wrapper, constructor, model copy, association and readout cost is inside its timed invocation; geometry is charged once to each standalone arm. All prospective gates pass: geometry-inclusive time 123.482799→106.815055 s, **13.4980% saving**, faster on 16/16 frames against the fixed 3% and 12/16 thresholds. Both outputs have 1508 matched copies, 92 misses, 12 false copies, 1520 output copies and bank floor 92.

Separate full instrumented replays verify actual bytes, ordered lists and metrics at all stages, plus correspondence to each uninstrumented timed receiver. There are 8244 native, 512 rollback and 2048 actual continuation pairs; full logical traces, banks, count fits/moves, actions and stops also agree. Maximum metric discrepancy is 4.55e-13. Replay work costs 197.709 s separately; total study time is 415.431 s. The parent independent stored audit `stage_extension/receiver/audit_review.json` verifies 27 sources, 146 evidence files, all stage records, 56 fits/50 moves and all cost/count gates in .197 s, without new geometry or SCL execution. These savings concern the repository implementation on this panel; they are not compounded with earlier panels or presented as new recovery capability.

The verified explicit registry call is `run("DEC-35", scenario, memoize=True, complete_support=True, all_stage_repetition=True)`. The Boolean option requires memoization and terminal completion and is mutually exclusive with either native-only flag. Defaults remain unchanged. The subsequent 77 focused integration tests pass in 2.440 s. Frozen source versions, capture/development/fresh declarations, preflights and audits remain under `repetition/stage_extension/`; the experiment bank records reproduction commands. No discovery-budget change follows this cost result automatically.

## 12 November — cheap CRC-only completion and max-log128 fail conditional capability gates

The CRC-only transfer uses the existing `diagnose_crc_constraints.constrained_list` provider at list128. After ordinary payload decisions it forces the appended CRC bits, ranks complete exact scalar metrics and retains top4 together with ordinary CRC-valid outputs. A finite eight-word check verifies legality and scores, and the actual CRC occupies the final16 node. This is an old operation applied to newer count-feedback residuals, not new algebra or a new receiver.

`crc_tail/crc_only/summary.json` includes all 270 saved unique inputs and 275 supplied-target units. No omitted target retains its full 87-bit payload prefix; therefore none is recovered and both exclusive-discovery gates fail. The six earlier exact-N32-tail hits were pruned during the last fifteen payload decisions, before this cheap operation can act. The 34,560 generated legal candidate rows are not independent CRC detections and would require separate observation-driven admission. Existing-provider work costs 3.686 s and checkpoint verification 3.578 s; no comparative runtime claim is made. The parent `crc_only/stored_audit.json` reconciles ten sources, 67 inputs, all candidate memberships and gates in .075 s without new decoding. The construction is parked; earlier-use CRC approaches remain outside this negative conclusion.

The distinct max-log test replaces relaxed future log sums by exact minimum channel energy over the same unconstrained future cells. Consistent min-plus recursion includes frozen and repetition constituents; a common scalar-channel constant restores full-word metrics. It preserves visited constraints and final CRC legality but discards completion multiplicity, while future frozen/CRC constraints remain relaxed. Finite algebra verifies 2229 prefix/entropy identities and 828 complete energies, and explicitly exhibits both improved and worsened legal decisions. This gives a specific approximation, not a dominance or normalized-evidence claim.

`maxlog/development/summary.json` compares ordinary128, exact repetition128, max-log128 and ordinary512 on every same saved input, cycling all 24 provider orders. Only one ordered list changes. Max-log recovers one omitted true ID on 6506, which is already in the full per-frame512 control union;512 recovers 21. Zero exclusive IDs/frames fails the two-ID/two-frame capability gate. Setup/query/association time 1.296314 s versus repetition128's 1.960143 s, ratio .661336, passes the separate cost clause; cheap computation does not rescue the failed capability gate. `maxlog/stored_audit.json` independently checks 17 sources, 67 inputs, 272 control artifacts and all 28 saved candidate rows by full CRC/polar encoding and scalar scoring, maximum error 5.12e-13, in 2.264 s. No new SCL or physical frame is used by that audit.

Both tests reuse truth-selected conditional contexts from the same earlier 64-frame histories. They neither estimate complete-receiver PUPE nor create independent population replications. The existing exact-tail capability result and its failed parent-bound cost gate remain intact. No width, temperature, scale or rate-one follow-up is licensed by these failures. Source-matched preflights, complete artifacts and reproduction commands remain in the experiment bank.

## 12 November — one progress-triggered fourth block passes audited reused development

The retained distinction is a cap-interrupted physical cancellation cascade. If a complete original fixed queue changes no count action at any query, repeating it gives identical patterns, LLRs and lists. Its terminal bank already contains every response; the policy then inserts no new ID and invokes no refit. Bank-dependent source terms may have changed during the preceding block, but no later fit is triggered. This is an absorbing state of this particular policy, not a certificate of impossibility. Net equality at the block endpoints alone is insufficient; actual swaps and drops must count as moves.

`progress_continuation/design.json` freezes exactly one fourth 105-query block after actual third-block moves, retaining the original rule of freezing each block's queue and the same ordinary128 decoder, CountBank, full candidate bank, cache, complete-message association and terminal completion. The same loop implements an optional `progress_extra_sweep=False` flag; no separate restart, boundary refit, within-block reranking or fifth block is added. Finite tests verify default equivalence, repeated messages, swap/drop triggers without count growth, no trigger from a new zero-count bank word alone, and the absorbing-state argument. Old source bytes remain preserved and the new default is checked against historical traces.

All 96 previously inspected frames from 6501–6532, 6601–6632, 6701–6716 and 6901–6916 are included. Both arms freshly execute ordinary128 continuations and completion from physically verified paid rollback/actions and full banks. Their older native providers differ and are not rerun. The fixed gates require two new retained true IDs absent from the original bank across two frames, two net saved copies and at least one net after removing the best frame, with all fits/count caps/prefix checks complete.

The completed 423.256 s development passes every gate: **232→177 misses out of 9600**, with 76 false copies in both arms. All 55 new true IDs are retained, split 18/22/15 across 6506/6624/6706; 93 other frames tie exactly and none regresses. Removing the best frame leaves 33. Final bank floors equal misses. All 315 additional queries are new exact-byte cache contexts. Fourth-block moves comprise 17 additions plus one false-to-true swap on 6506, 22 additions on 6624 and 15 on 6706. Completion preserves the previous final false-copy totals. Each fourth block still makes moves, but the declared cap stops execution: no automatic fifth block is licensed.

New continuation/completion costs are 157.881695→162.424653 s. Geometry 94.036993 s and historical initialization 709.918411 s remain separate. The combined 961.837098→966.380056 s sums are mixed-time estimates, not fresh complete-receiver timings. All three trigger frames happen to use candidate-first order under the fixed alternating schedule; the three-trigger timing is not a separate balanced cost study. `progress_continuation/audit/outcomes.json` independently regenerates all 96 observations and verifies 9583 encoded bank words, 29,505 contexts, 519 fits/433 moves, 281 queues, 192 completions and every private cache/prefix/trigger. All 315 fourth queries and 439 baseline samples are replayed. Maximum direct objective error is 3.70e-11; audit 119.848 s is separate diagnostic work. The original manifests and the revised optional-interface source are explicitly distinguished.

At this development checkpoint, fresh confirmation remained pending. `progress_continuation/confirmation/design.json` fixes 128 unused seeds 7101–7228/frame0 and three complete independent arms: original native/three blocks (A), native repetition/three blocks (B), and native repetition/conditional fourth (C), with original rollback/continuation providers throughout. Six arm orders cycle; no initialization or candidate outputs are shared. Capability requires C versus B to save at least four copies on net, improve two frames, retain at least one net gain after removing the best frame and never worsen a frame by more than two, together with complete fit/count/input/initial-prefix checks. Reinvestment additionally requires newly measured C geometry-inclusive cost and total misses no greater than A. A/B empirical semantic identity is a separate acceleration-attribution gate; false copies and C/B overhead are reported. The design does not multiply past savings or silently use the all-stage profile. Independent preflight and CPU release precede any fresh frame. The development result does not include the subsequent fresh confirmation below; the broader research goal remains active.

## 12 November — fresh128 confirms fourth-block capability and measured cost reinvestment

All128 prospectively fixed seeds7101–7228/frame0 execute once under the original balanced b87/CRC16/Nc512/P8192/n30000, K100, .5dB, IID and known-K/noise contract. Before generation, the independent preflight passes27 tests and18 finite complete repeated-message calls covering all six whole-arm orders. Each A/B/C arm independently performs native decoding, rollback512, initial count fitting, its continuation, private exact-byte memoization and terminal completion. Only B/C native decoding uses repetition; every rollback/continuation query remains original `PolarCode`. This is not the separate all-stage acceleration profile.

`progress_continuation/confirmation/main/summary.json` passes every capability, reinvestment and separate A/B attribution gate. A and B both have343 missed copies,107 false copies,12,564 outputs and bank floor343. C has290 misses,110 false copies,12,620 outputs and bank floor290, out of12,800 source copies. The53-copy improvement is spread over7108:8→6,7147:34→11,7169:45→31 and7209:50→36 misses. The other124 frames tie and none regresses; removing the best23-copy frame leaves30. All53 added true IDs are absent from B's full final bank and retained. Three added false bank IDs—one7147 and two7209—explain the final false-copy increase. On7209 one false copy also enters cancellation, whose count grows50→65 while matched copies grow50→64. This verifies why more cancellation counts are not themselves correctness evidence.

The four trigger cases each execute exactly105 additional actual SCL128 calls. Their original three-block prefixes and initial states agree with B; the same cache and bank continue across the boundary. A/B/C have20,160/20,160/20,580 logical queries,15,576/15,576/15,996 actual continuation calls and4584 cache hits each. No fifth block is run. Terminal support completion stays outside the cancellation trajectory, with partial output counts bounded byK. Both completed receiver outputs attain their bank miss floors; final readout alone cannot recover the remaining bank-absent messages.

Fresh geometry-inclusive complete times are 1393.681135 s for A, 1008.920086 s for B and 1015.962375 s for C. Thus C uses 27.1022% less time than A and 0.6980% more than B, an additional 7.042290 s for the 53-copy gain. Geometry 131.774953 s is fully charged to each standalone arm. Source generation, post-output observers and later audit replay are separate. These are complete measured calls with all constructor/cache/count/association/completion work; no historical initialization or compounded earlier percentages enter them. A/B recorded native aggregates, complete semantic signatures and outputs agree on all 128, passing the empirical acceleration-attribution gate. Universal floating equivalence remains disproved by earlier finite cases.

`confirmation/audit/outcomes.json` independently regenerates all128 physical observations and verifies27 frozen sources,12,753 complete CRC/polar bank encodings,60,900 physical LLR-byte/association contexts,1022 count fits/828 accepted moves,1850 local-maximum checks,580 all-pattern rankings,384 terminal completions and all private cache keys. It replays all420 fourth queries plus1204 predeclared baseline samples. Native/rollback verification is deliberately limited to endpoint seeds7101/7228:1924 native and128 rollback calls. The remaining native stages are checked through bound sources, recorded aggregates and bank provenance; there is no claim that their unrecorded native ordered lists were independently replayed. Maximum direct physical objective increment error is2.97e-11. The audit passes all reconstructed gates and costs; SHA `bc73a961884ca88a92df25c55eb33f4452b1dfb15a41c6334cad3312f854c542` binds the result. Its196.185s/649.7MB is diagnostic, with overlap explicitly recorded in `audit/execution_note.json` for later finite tests and capture-only reconstruction.

The128 source frames contain84 repeated-pattern copies and no repeated-message copies. Unknown pattern discovery, full-message identities and multiplicity-capable count operations remain in the receiver, but repeated-message robustness is supported here only by finite tests, not this population panel. This is a bounded fresh complete-system performance–cost improvement with three additional false outputs at one SNR/load and knownK/noise. It does not establish full-posterior inference, universal dominance, broader scaling or superiority to published implementations. The overarching research goal remains active; a count-growth termination rule or any fifth block requires a separate declaration and evidence.

Reproduce with unchanged source-matched declarations/preflight/prerequisite artifacts and fresh output paths:

```bash
uv run python jobs/037_polar_tractable/diagnose_progress_confirmation.py --out results/polar_progress_confirmation_reproduction
uv run python results/polar_dec35_exploration_2026-11-11/progress_continuation/confirmation/audit/outcomes.py --folder results/polar_progress_confirmation_reproduction --out results/polar_progress_confirmation_reproduction/audit.json
```

The first command reruns the same128 complete frames; the second adds independent diagnostic verification. Neither overwrites retained evidence or turns repeated seeds into an independent confirmation. The original default and historical source snapshots remain preserved.

## 12 November — cheap exact c0 support conditioning fails its repeated-discovery gate

The CRC16 polynomial has root1, so every legal appended word has even parity and the first polar output is fixed to zero. In a fixed pattern's scalar channel, the observed first-chip factor is common to all legal words. Replacing its LLR by zero discards that factor but also relaxes the known support in early prefix sums. Exact shortening instead uses weights `(1,0)`, propagates a hard-bit flag, excludes zero-mass branches and restores `logaddexp(0,-lambda0)` to the returned original-channel metric. Remaining future frozen/CRC constraints stay relaxed, and the ordinary terminal CRC remains. The physical observation is retained for activity and nuisance inference; this is a proposal calculation, not a changed encoder or exact multiuser posterior.

AS already implements this early physical support operation in `project_channels` and the four-state `projected_affine_scl` binary embedding. The new `framework/polar_shortened_scl.py` specializes it to a cheap binary right-spine recursion for the ordinary-query role, retaining rate-zero/repetition compression elsewhere. The prior finite artifact verifies 72 exact-rational prefix cases, actual generator structure, original metric restoration and a counterexample to finite-beam dominance. Its original advisory bytes remain preserved beside an explicit text-revision note; the old source manifest is not rewritten. Independent implementation preflight passes 19 tests and additional exhaustive positive-prefix/full-occurrence checks in .699 s, before any saved large query.

`shortening/design.json` freezes all 2048 actual continuation calls and all 2625 logical pattern occurrences from the paid original7001–7016 trajectories. There is no truth-selected pattern or omitted-message filter. Ordinary128/repetition128/erasure128/shortening128/ordinary512 each receive the same captured bytes; full-message association covers every occurrence, including cache reuse under another pattern. Full frame unions are compared against the original complete final banks. The gates require two globally distinct new true IDs across two frames, one absent from the complete erasure union, and shortening setup/query/association cost at most twice repetition128. Wider512 capability is descriptive, not an exclusivity gate.

The completed140.740 s study fails the two-ID/two-frame gates. Exact shortening adds one true ID on7010; it is absent from erasure but already recovered by512. Erasure adds zero and512 adds nine. Primary-plus-query bank miss floors are92/92/92/91/83 in provider order; these are multiplicity-capable candidate-bank bounds, not decoded count-PUPE. The true/false ID totals, counted once per frame, are12/1,12/1,12/1,14/3 and21/15. Setup plus complete query/association costs are26.292678/14.986390/14.936352/14.989146/69.085618 s. The shortening/repetition ratio1.000184 passes the cost gate, and the erasure-exclusion gate passes, but neither overrides the failed repeatability clauses. No new count readout, adaptive cancellation trajectory or fresh complete receiver is run.

Capture-only reconstruction costs18.816 s separately and may overlap diagnostic audit work. The initial main invocation raises a relative-path `.relative_to` error before creating its output directory or running candidate queries. `main.log` and `invocation_error.json` preserve that attempt; its elapsed time was not separately recorded. The same frozen31 sources, controls, inputs and gates then complete using absolute capture/output paths in `main_corrected.log`. Complete provider-invocation timers include input transformations and return metadata; nested decode/association fields are not double-counted.

`shortening/audit/outcomes.json` passes31 live/two-snapshot source bindings, all2048 raw-byte inputs against both original/repetition anchors,2625 logical cache occurrences,10,240 provider lists,13,125 complete-message associations,28 stored count fits/25 moves and all96 returned candidate rows through independent CRC16/polar encoding. Original scalar metric error is at most5.12e-13; new ordinary/repetition results exactly match their recorded anchors. Frame unions, global ID deduplication, whole-frame erasure/512 exclusion, repeated-copy bank floors and all costs/gates reconcile. Audit.523 s/64.75 MB is diagnostic and may overlap separate finite/registry checks. It performs zero independent physical regenerations and zero SCL replays: the capture producer regenerated frames and matched old input snapshots, while earlier live byte replays and their independent stored reconciliation remain bound evidence. No stronger physical-audit claim is inferred from hashes alone.

Park this fixed c0-only specialization and query role at its failed gate, retaining the one conditional witness. It does not close all support conditioning or a distinct nonlocal-parity operation. No wider list, added constraint, new decoder profile or fresh receiver is automatically licensed. The broader research goal and original system remain unchanged.

```bash
uv run python jobs/037_polar_tractable/diagnose_shortening.py --mode capture --out "$PWD/results/polar_shortening_capture_reproduction"
uv run python jobs/037_polar_tractable/diagnose_shortening.py --mode run --capture "$PWD/results/polar_shortening_capture_reproduction" --out "$PWD/results/polar_shortening_query_reproduction"
uv run python results/polar_dec35_exploration_2026-11-11/shortening/audit/outcomes.py --folder "$PWD/results/polar_shortening_query_reproduction" --capture "$PWD/results/polar_shortening_capture_reproduction" --out "$PWD/results/polar_shortening_query_reproduction/audit.json" --cpu-released
```

These commands require the repository root, fresh absolute output paths, source-matched passing preflight and all retained old16 inputs. Run comparative timing separately from capture/audit. Reusing these contexts does not create independent population evidence.

## 12 November — fixed payload rate-one boundary policy returns no new support

`rate_one_boundary/design.json` prospectively selects all19 maximal payload-bearing rate-one nodes of the actual87/CRC16/512 code, covering68 free inputs; the final CRC-only496/16 node is excluded. At each selected boundary the global top128 completed local words are selected across incoming parents by `PM+sum softplus(-abs(alpha))+sum flipped abs(alpha)`. Parent constants, local inverse transform and ancestry/history gathering are retained. The unique subset heap orders computed scores by parent and subset mask, adds nonnegative reliabilities canonically, and rejects nonfinite arithmetic. Elsewhere the recursion remains exact-sum SCL with existing rate-zero/repetition compression and ordinary terminal CRC. This changes finite-beam pruning and is not a claim of ordinary-SCL equivalence or exact full-code evidence.

Established constituent list decoding is the nearest prior operation. The earlier exact finite artifact checks769 heap cases,12,104 complete parent reconstructions and two reachable strict examples showing both possible improvement and harm to terminal parity survival. Independent preflight passes22 finite tests, the actual19-node profile and original generator,37 source bindings and39 evidence artifacts. An initial synthetic gate-test failure arose because control and union fixture lists aliased; the corrected test assigns an independent control list. `driver_test_revision.json` preserves that pre-main correction; no scientific code, design or gate changed.

Every2048 actual continuation call and2625 logical pattern occurrence from the paid7001–7016 capture is used. Providers are repetition128, ordinary512, existing global-maxlog128 and boundary128. All full-message pattern occurrences are retained; candidate union cost includes both128 providers and explicit union construction. The mechanism gate requires two globally distinct primary-final-bank-absent true IDs across two frames, one absent from the entire maxlog frame bank, and total union cost no greater than512. The separate competitive gate requires either at least512's discovery rate per total paid second or two whole-frame512-exclusive IDs on two frames. Truth is only a post-output observer.

The114.186 s main fails both scientific gates. The boundary and repetition providers have exactly identical ordered CRC-valid payload lists on all2048 calls, not merely equal hit counts. Both return13 payload rows and identical complete frame banks:12 true and1 false ID-frame occurrences, zero primary-bank-absent true IDs. The paid union adds no ID. No claim is made about equality of intermediate beams. Maxlog differs from boundary on three returned lists and supplies one new true ID already in512;512 supplies nine. Primary-plus-query bank floors are92 for repetition/boundary/union,91 for maxlog and83 for512. These are multiplicity-aware discovery bounds, not completed count-PUPE outputs.

Complete setup/query/association costs are15.185846 s repetition128,17.756520 s boundary128,9.889616 s maxlog128 and70.478053 s512. The paid union costs32.949308 s, including.006942 s additional union work. Its cost gate passes but capability/rate gates fail. Peak main RSS281.3 MB is reported. The38,912 selected node calls use9,841,299 pushes,4,751,360 pops,6,099,636 canonical score additions and18,120,704 inverse-transform XORs, with a maximum heap of211. Boundary top-L has affordable bounded construction here but no demonstrated new candidate capability.

`rate_one_boundary/audit/outcomes.py/.json` independently verifies37 live/snapshot sources, all2048 captured raw-byte inputs and both original/repetition anchors,2625 logical cache occurrences,8192 provider lists,10,500 full-ID associations,28 stored fits/25 moves and every node work bound. Eighty returned rows are independently CRC16/polar encoded and scored on the original LLR; maximum metric discrepancy5.12e-13. All whole-frame/global-ID exclusions, repeated-copy floors, paid costs and gates reproduce. `audit/descriptive.json` preserves exact ordered-list/bank identity counts. Audit.589 s is diagnostic and may overlap finite checks, never receiver timing. It reuses bound producer physical reconstruction/live-byte evidence and performs zero independent physical regenerations or SCL replays; hashes alone are not described as stronger physical validation.

The fixed19-node/list128 union is parked. Zero new returned support on this reused panel does not establish a universal identity between boundary and sequential SCL, nor close all constituent decoding. No larger list, alternate subset, hybrid enumeration or adjacent sweep is authorized by the failure. The complete-receiver goal remains active. Reproduce with the source-matched preflight/capture and fresh absolute output paths, with diagnostic work outside comparative timing:

```bash
uv run python jobs/037_polar_tractable/diagnose_rate_one_boundary.py --out "$PWD/results/polar_rate_one_boundary_reproduction"
uv run python results/polar_dec35_exploration_2026-11-11/rate_one_boundary/audit/outcomes.py --folder "$PWD/results/polar_rate_one_boundary_reproduction" --capture "$PWD/results/polar_dec35_exploration_2026-11-11/shortening/capture" --out "$PWD/results/polar_rate_one_boundary_reproduction/audit.json" --cpu-released
```

## 12 November — one exact nonlocal prefix constraint changes local rankings but adds no full ID

`algebra/selected_parity/design.json` prospectively selects the legal output check for frozen inputu399, support399/415/431/447/463/479/495/511. Selection minimizes weight among frozen inputs after the first width128 truncation, breaking ties by latest index. The original87/CRC16/512 generator independently satisfies it. The dense positive two-grade sum-product provider conditions relaxed prefix sums on that one future check, retaining both grades through f/g and exact graded rate-zero/repetition updates. Parent-dependent denominators and root check-mass restoration retain original scalar metrics. Other future frozen/CRC constraints remain relaxed and terminal CRC stays unchanged. This is one exact nonlocal constraint, not full legal-code evidence or an encoder change.

The fixed panel contains all2048 actual paid calls and2625 logical occurrences from7001–7016, with no target or difficulty filter. Controls are ordinary128, hard-c0 shortening128, ordinary512 and ordinary4096. The proposed union pays original128 plus guided128 and explicit full-ID union work. Separate mechanism and competitive gates use complete frame banks: two new true IDs on two frames, exclusion from the shortening/512 banks, cost at most4096, and either4096's new-ID rate per paid second or two4096-exclusive IDs on two frames. The competitive rate counts distinct(frame,ID), not repeated calls; every candidate remains eligible for full-message association.

All frozen inputs complete in606.358 s, but both scientific gates fail. Parity128 returns exactly the same ordered payload lists, sets and first candidates as original128 on all2048 calls:13 returned rows,2035 empty lists,12 true/1 false ID-frame occurrences andzero primary-bank-absent true IDs. The paid union therefore adds nothing. Hard-c0 adds one new true ID;512 adds nine;4096 adds36. Corresponding primary-plus-query bank floors are92/91/83/56. Ordinary4096 also returns113 false ID-frame occurrences; none of these bank statistics is a decoded count-PUPE action.

Setup/query/all-occurrence-association costs are26.666517 s ordinary128,15.256244 s hard-c0,70.190277 s512,430.044933 s4096 and63.554473 s parity128. The paid union90.232559 s satisfies the ceiling but fails discovery and competitive rate/exclusivity. Peak main RSS426.1 MB is reported. `algebra/selected_parity/audit/outcomes.json` independently passes35 source and76 evidence bindings, all2048 captured bytes/both old anchors,10,240 provider lists,13,125 full-ID associations, direct encoded metrics, whole-frame/global gates and costs. Maximum original metric discrepancy6.26e-13. Its.697 s is a stored diagnostic with zero independent physical regenerations and zero SCL replays; older capture/live comparisons are bound at their actual provenance scope.

The separately declared `selected_parity/observer_main/summary.json` reproduces all2048 saved parity outputs and observes6144 cuts at252/319/383. Median log-guide ranges.024323/.174153/.372377 are nonzero; zero queries are flat at1e-10. On each conditional candidate pool, replacing conditional ranking by ordinary scoring changes the top128 set on428/1325/0 queries, with no cutoff ties. Direct versus accumulated guide error is at most5.76e-13, and root check mass ranges.468081–.532777. This confirms nonflat local guidance and some actual local selection changes despite identical final returned messages. It does not establish useful true-path retention followed by later loss: no truth path or complete counterfactual ordinary trajectory was traced. Observer66.281 s is concurrent diagnostic work, excluded from receiver cost and unavailable to proposal/gate selection.

Stop this fixed check399/list128/dense-grade paid union. Do not automatically add checks, change index, widen lists or optimize storage to repair its failed capability. The result does not exhaust exact single-check conditioning or establish all posterior information useless. The overarching complete-decoder goal remains active. Reproduction requires the preserved35-source version, source-matched preflight/capture/evidence and a fresh absolute directory:

```bash
uv run python jobs/037_polar_tractable/diagnose_selected_parity.py --out "$PWD/results/polar_selected_parity_reproduction"
```

The independent audit and post-outcome observer are separate diagnostics under `algebra/selected_parity/`; later interfaces retain the original snapshots rather than rewriting them. These are reused16-frame contexts, not2048 independent population observations.

## 12 November — minimum-group algebra and prior prefix-moment checkpoint pass; allocation remains untested

Sorted ODMA placements put the actual code's sole constant outputc0 at each pattern's minimum physical resource. The groupG_t has exact meanabar_t*e_t. Distinct actual output characters imply zero off-diagonal conditional second moments, so its full-source covariance is diagonal even with balanced amplitudes; amplitude variation contributes variance on rowt. Given IID group countsC, means/covariances add with totalh and multinomial factorials. This is not coordinate independence or Gaussianity. Exact finite-bank removal can bias other means and correlations; correct accepted cancellations alone do not certify zero counts for other bank IDs.

The parent-approved `algebra/minimum_groups/design.json` freezes only a finite/model-error phase. Its cumulative surrogate derives from equal-amplitude random placements: replace(n-t-1) byn in the conditional later-coordinate energy to obtainkappa=(Nc-1)/(Nc*n), mean a*C_j and variance noise+kappa*sum_{t<j}C_t. Positive forward/backward retains totalh, repeats and factorials inO(T*h²), with explicit Gaussian gap and evidence constants. The target is the observed prefix through the largest pattern minimum. The surrogate's later tail is constant at finalh; this is not an assertion that the original physical tail is uninformative.

Code-only inspection selects7/16/CRC8 as the firstb4..8 fixture with16 distinct characters and exactly one zero output; b4/5/6 have duplicate characters and an extra zero row. PhaseA uses four fixed patterns and all512 complete legal words/all262144 ordered h2 pairs, including exact repeats, with equal and original-balanced amplitudes. All72 fixed likelihood cases pass independently encoded source/moment identities, ordered-source versus grouped conditional densities, source removal, weighted row0 compound likelihood, h0, h! normalization, positive gap DP and all marginal totals. The4.335 s run evaluates9,455,616 ordered likelihood terms. A separate source/result read-review binds the passing finite artifact before sparse geometry work. Dense-fixture discrepancies describe approximation loss; they do not decide B100 capability.

PhaseB uses exactly the already-paid geometries7001–7004 and16 independently seeded multinomial prior count vectors at eachh2/20/100, totaling192. Only geometry is regenerated and checked against old hashes; no noisy observation, actual payload truth, selected hard case, query allocation or SCL is generated. Group-dependent exact diagonal moments are compared with the common-kappa/equal-amplitude approximation. Every one of12 fixed strata must have used-prefix mean conditional-Gaussian KL<=1nat, max<=4 and mean error<=onequarter of conditional-moment contrast. All192 cases complete and every frozen gate passes.

Mean prefix error ranges across banks are.01397–.02381 at h2,.13392–.19052 at h20 and.37517–.45150 at h100. Corresponding mean contrasts are.43574–.45248,4.03216–4.24545 and14.18026–15.02826. The largest individual prefix KL is.64339nat. Each geometry has312–321 groups and450–551 used resources. Full-domain mean errors at h100 are27.25–32.66nats, chiefly in the discarded tail. Thus a narrow prefix moment approximation survives; a full-data Gaussian approximation does not follow. Dense balanced-source posterior TV reaches.2110prefix/.5851full for the cumulative surrogate, and.0895/.4830 even with exact moments. Gaussianization and observation-driven allocation remain unresolved.

PhaseB costs6.763s, including3.606s geometry,.949s grouped construction and.645s evaluation, with582.9MB peakRSS and61.6–62.3MB retained grouped matrices per bank. One bank is held at a time; no n-by-n covariance or2^87 dictionary appears. These diagnostic timings may overlap audits and are not allocator/receiver costs. `minimum_groups/independent_finite_review.json` verifies PhaseA sources/results. The independent PhaseB saved-gate/direct-scatter audit is still pending; retain that qualification when citing `moment_results.json`.

The existing fixed-bit BF already uses the deterministic chip per pattern, and the existing source mean contains its first moment. Earlier Nov6 occupancy fits explicitly erased such resources; earlier fixed-total unary laws already implement related normalization machinery. The candidate's potential distinction is joint group information retaining cumulative interference, used only to allocate unknown-pattern queries. No posterior-calibration, decoded count-PUPE, complete-message gain or population inference follows from this checkpoint. A future allocation operation and controls require a separate declaration; none has run or been implemented. The overarching goal stays active. The experiment bank records fresh-directory reproduction commands for source freeze, finite checks and the independently gated geometry diagnostic.

**Independent group audit and exact prefix compression, completed.** The pending audit above is now resolved by `minimum_groups/phase_b_audit.json`: all192 stored vectors/12 gates and deterministic prior draws reconcile, with12 fixed direct physical-scatter checks independent of the grouped matrix. Maximum KL discrepancy3.55e-15; diagnostic4.556s, no noisy observations or SCL. The same four geometry builds collect prefix lengths, avoiding duplicate geometry. Independent elimination verifies full rank of nonconstant actual generator outputs1..30; the first dependent prefix has32 total outputs/rank30. Maximum actual prefix lengths are20/24/21/21 for7001–7004, so all32768 pattern projections have full nonconstant rank.

Consequently, conditional on a pattern, the retained nonconstant signs are exactly independent under the uniform full payload source. WithR_p the physical prefix support, the exact one-user group characteristic function is `Psi_t(omega)=mean_(p inG_t) exp(i*a_p0*omega_t)*product_(j inR_p exceptt) cos(a_pj*omega_j)`. Given group countsC, multiply `Psi_t^C_t` and the AWGN factor `exp(-noise*||omega||²/2)`. IID slot multiplication includes repeated patterns/messages; it does not condition on distinct words. `prefix_rank_structure.json` and independently matched `prefix_geometry_counts.json` preserve the structural evidence.

Unknown-pattern support indicators remain dependent across coordinates, so this exact compression is not a factorized observation posterior or a justification of Gaussianization. Multivariate inversion and complete-message discovery remain unresolved. A positive ternary-compound scalar-factor model under the same approximate placement ensemble and a proper prior-predictive group-count information test are only advisory next questions; neither new noisy samples nor allocation code was run. The original narrow prefix moment success and large full-domain limitation remain unchanged.

## 12 November — strict endpoint count growth passes audited reused128 development

`count_growth/design.json` freezes the same first three blocks and conditional fourth, then allows a later block only after strictly positive endpoint cancellation-count growth in the just-completed block. The existing no-new-ID and incomplete-refit stops retain priority. Bank/cache/live residual are continued, not restarted; every block retains its fixed top105 absolute-residual queue, original SCL128, full-ID insertion and unrestricted CountBank fit. Terminal support completion occurs once after discovery and never triggers continuation. A growing block reachingK still permits one last block under the declared policy.

The integer potential bounds later blocks byK−c4+1, including the last nongrowing/incomplete block, and all blocks byK+4=104 atK100. This gives at most10,920 logical queries, but no accuracy or affordable-memory guarantee. Growth can include false copies; same-count useful corrections may be excluded. The new optional interface preserves archived defaults/conditional-fourth behavior and earlier scientific source snapshots. No other encoder, probability model or kernel budget changes.

All128 reused7101–7228 frames execute both continuations and support completion from the saved native/rollback action and complete base bank, with private cold banks/caches and alternating arm order. Neither arm starts from the former terminal bank. Producer input/reference and original-first-four trace checks pass. The completed601.245 s development passes every frozen capability/completeness/bound gate:290→214 misses out of12,800,110→106 false copies and12,620→12,692 outputs. Bank floors equal misses. Four frames improve:7108:6→5,7147:11→1,7169:31→1,7209:36→1;124 tie and none regresses. Removing the best35-copy gain leaves41. False-copy changes are+1/−2/−1/−2 across those frames, so the aggregate decrease is not per-frame false-output dominance.

The four trigger cases add2/3/4/6 blocks,15 total. Logical queries20,580→22,155, actual calls15,996→17,210 andcache hits4584→4945 account for all1575 extra queries as1214 actual calls plus361 hits. On7108 the last block gains a zero-count bank ID but no fitted count and stops for no endpoint growth. The other cases stop on no new ID;7209 first reaches cancellation count100 and executes the permitted final block. No numerical sweep cap was widened retrospectively, and no resource cap is silently reclassified as successful termination.

Fresh paired continuation-plus-completion costs are216.590638→233.557251 s, an additional16.966614 s. Geometry134.362524 s, source reconstruction1.898436 s andverification12.488027 s remain separate. Historical initialization524.137397 s native+145.054152 s rollback+.046799 s preparation is retained as historical work, not rerun receiver timing. Peak mainRSS577.1 MB and whole-study601.245 s include botharms and all diagnostic/serialization work. This panel therefore establishes a development capability result with newly measured continuation cost, not a fresh complete-system performance–cost comparison.

Implementation/driver preflight passed before any fifth-block query. The independent outcome audit now passes:all128 source/provenance, archived-prefix, query chronology, completion, metric, gate and cost checks; six prospectively selected physical regenerations, including every extended trajectory;5565 exact LLR comparisons;437 refits/428 moves;865 local maxima;607 independent bank-word encodings; every1575 post-fourth logical-query SCL replay plus12 fixed reference replays. The other122 physical histories inherit the bound prior all128 audit and exact prefix/action/completion agreement, rather than being regenerated again. `count_growth/audit/outcomes.json` has SHA256 `791fc11c58a2af66fb727f4c6ede72f442a32553cafc8349935e2f182134f22d`;31.754 s diagnostic audit cost is excluded from receiver timing. A separately frozen fresh128 comparison on7301–7428 is being prepared; no fresh result or current-registry promotion is claimed. The broader research goal remains active. Reproduction uses source-matched preflight/128 original records and a fresh absolute destination:

```bash
uv run python jobs/037_polar_tractable/diagnose_count_growth.py --out "$PWD/results/polar_count_growth_reproduction"
```

This reruns reused development observations; audit and historical initialization must not be mixed into a claim of newly measured full receiver cost.

## 12 November — finite normalized group-information models verified; no noisy information phase selected

`algebra/minimum_groups/information/finite_design.json` declares only finite implementation and zero-input smoke. Strong unary U preserves exact group means with fixed variance equal to the prior expectation of within-group conditional variance; it does not include between-group pilot uncertainty twice. This fixed variance minimizes conditional Gaussian density cross-entropy, not necessarily posterior KL. G retains the earlier cumulative Gaussian law. C uses an exact positive ternary scalar factor under the same common-q/equal-amplitude ensemble, with a shrinking log recurrence costingJ*(h+1)^2 cells and explicit per-resource gap sums. Unknown-pattern support dependence remains omitted by G/C's product law; no full-posterior or adaptive-cancellation calibration is implied.

The finite source is the previously frozen actual b7/N16/CRC8 fixture, with both original-balanced and equal amplitudes. Independent payload encoding/image-preimage enumeration verifies full nonconstant prefix rank and rejects the deliberately dependent full projection. h0..4, q0/511/30000/1, extreme finite residuals and complete count compositions check positive scalar mixtures, h! evidence constants, IID repeats, full joint-count scores, marginals and expected total. The proper-score identity is checked on a normalized finite joint distribution, explicitly rejecting a product of count marginals as the complete posterior.

Attempt01 completed every assertion and all12 U/G/C zero-input7001 cases at h0/2/20/100, then failed while JSON serialized a NumPy integer counter. Its original source freeze, independent review, logs and both invalid partial JSON files remain unchanged. `serialization_correction.json` records the explicit integer cast and fresh `--out/--review` plumbing; no model, fixture, threshold or declaration changed. Independent retry review binds that instrumentation-only delta. `information/attempt02/finite_results.json` passes330 shrinking-row checks,360 complete count-DP cases,3240 explicit gaps and all12 target smoke cases; no source/noise draws or decoder calls occur. Maximum scalar log-factor discrepancy7.28e-12 and complete-count log-posterior discrepancy5.33e-14 remain within the prospective arithmetic gates.

The retry takes2.359s, including.988s old-geometry regeneration and.022s setup, with peak525.5MB. At h100 U/G/C zero-input calculation costs are.216/.215/.286s; factor arrays52.9MB and DP arrays.780MB, with4,590,450 C base/recurrence cells. Gap and marginal counters are nested and not added twice. These are diagnostic arithmetic costs, not receiver comparisons; the first attempt's complete elapsed time was not serialized. Independent `information/stored_review.json` passes14 source/11 evidence bindings, all declared row/counter/cost checks and preservation hashes, without executing the mathematical helper or regenerating geometry. The successful result SHA256 is `7cdc2fce205c06bc0c89ea85fbe7c11c4f440d6d27ee45abb3624483af9c79b5`.

The same already-declared geometry build records62651 prefix incidences, maximum degree178 andsum degree²8,784,665. Separate h1/h2 exact-prefix algebra advisories use verified rank to identify possible exact small-h calibration references; no pair enumeration, noisy information sample or query allocation was run. Finite correctness and moment agreement do not establish useful posterior information or count-PUPE gains. The broader goal remains active. Source-matched reproduction uses a new absolute destination and bound independent source review:

```bash
info_root="$PWD/results/polar_dec35_exploration_2026-11-11/algebra/minimum_groups/information"
info_out="$PWD/results/polar_group_information_finite_reproduction"
uv run python "$info_root/finite.py" freeze --out "$info_out" --review "$info_root/independent_source_review_retry.json" --cpu-released
uv run python "$info_root/finite.py" run --out "$info_out" --cpu-released
```

Run only in a released diagnostic slot; preserve all failures and do not treat repeated deterministic smoke as population evidence.

## 18 November — native comparator and continued DEC-35 exploration

The exact common signed-prefix phase used four audited original geometries, each with 16 fresh observations at each of one and two correctly uncancelled messages. Twenty-four complete-code finite cases passed, including all 262,144 ordered word pairs on each tiny two-slot case. The strongest standalone top105 prefix queue captured 24/192 transmitted copies, versus 192/192 for the production full-resource magnitude ranking. G and C both failed the predeclared regret gates relative to U. Independent review regenerated all 128 observations and full-resource queues and re-summed 64 one-slot and two preselected two-slot exact laws. The separate outward-rounded genie bounds close the 50% standalone target on every common contiguous independent prefix of these four geometries, at any unresolved load. The benchmark and audit are under `algebra/minimum_groups/exact_prefix/run/`. These controlled observations are separate from the K100 complete-receiver confirmation.

The interrupted fresh count-growth run retained ten complete frame records and one partial timing line. Restarted every pair with the original source, evidence and declaration. The interrupted rows have separate provenance and count zero additional frames. The independent audit binds both runs and checks their common non-timing histories.

A retrospective aggregate calculation on all 7101–7228 frames bounds native SIC at 725–763 misses, versus 516 for rollback, 290 for conditional fourth and 214 for count-growth development. An exhaustive subset calculation verifies the sharp aggregate limits. The comparison uses the original balanced encoder and the repository native architecture. Separately froze a terminal one-slot test with equal-budget SCL4096 controls and a common signed-prefix/all-magnitude coarsening; exhaustive finite original-code likelihood and repeated-message checks pass. The full-magnitude relative-sign image also agrees with complete tuple enumeration on 60 finite cases. Neither mechanism uses fresh confirmation outputs for design.

The complete fresh128 run and independent physical audit pass. Misses 270→258, false copies 125→125, two improved frames and 126 ties. Four frames start nine later blocks, requiring 615 new SCL calls; the complete times are 1107.542→1108.339 s while the continuation stage increases 6.100 s. All 41,265 continuation contexts, 851 fits and 256 completions are checked, with every later query and both native/rollback endpoints replayed. Register the tested `count_growth=True` option on DEC-35 with native repetition, memoization, completion and the conditional fourth block. The focused registry/provider suite passes 31 tests. Local native SIC misses 785–828 on this panel, rollback 545.

## 18 November — residual feedback restores payload paths and native readout compression passes its kernel gate

Replayed all later queries with fourth-endpoint/live numerators crossed with fourth-endpoint/live variances. Both fixed-numerator lists miss 49 of 76 retained development discoveries and seven of twelve fresh discoveries even when supplied the later schedules. The live numerator with fixed variance recovers all 76 and all twelve. All twelve fresh patterns had been queried within the first four blocks. At the first recovery of each affected fresh word, the ordinary fixed input drops its true prefix before CRC at polar positions 365–466 (median 411). Its rank in the expanded candidate pool has median 157, versus 52 at that bit with live input. Six of seven share one frame. The 108 exhaustive tiny target traces and all selected full-ID and LLR checks pass. The four-way counterfactuals and post-hoc truth tracing have separate diagnostic costs. [Fresh crossed lists](../../results/polar_dec35_exploration_2026-11-11/count_growth/feedback_attribution/fresh/summary.json) [Fresh pruning](../../results/polar_dec35_exploration_2026-11-11/count_growth/feedback_attribution/pruning/fresh/summary.json)

Added a separate native query provider with CRC readout from the coded partial sums. The first finite test observer tried to re-encode an empty result with the original encoder. The preserved test correction skips that vacuous full-word score calculation after checking empty shape, type and ordered output. All nine focused tests pass. On the 1736 real archived native inputs from 6901–6904, two counterbalanced rounds cost 26.306→23.448 s including constructors and complete-ID association. The 10.87% saving passes the declared 5% gate, with 4/4 faster frames and byte-identical candidates and metrics. Source and archival checks pass. [Kernel result](../../results/polar_dec35_exploration_2026-11-11/algebra/serial_next/main/summary.json) [Stored verification](../../results/polar_dec35_exploration_2026-11-11/algebra/serial_next/stored_review.json)

On 23 November, the separately frozen complete-receiver test on 7701–7716 passes both cost gates. Alternating the two cold count-growth receivers gives geometry-inclusive totals of 150.880→144.977 s, a 3.91% saving, with 15/16 faster and a 0.500 s median saving per frame. The native stage accounts for 78.260→71.173 s. All 10,125 native input and ordered list pairs agree byte-for-byte, as do the complete count actions, with 15/1600 misses and twelve false copies in both arms. The 152.274 s native replay and checks are separate from receiver time. Stored verification reconciles the 40 source digests, 16 frame records, paired costs and uncertainty. [Frozen comparison](../../results/polar_dec35_exploration_2026-11-11/algebra/serial_next/receiver/design.json) [Receiver result](../../results/polar_dec35_exploration_2026-11-11/algebra/serial_next/receiver/main/summary.json) [Stored verification](../../results/polar_dec35_exploration_2026-11-11/algebra/serial_next/receiver/stored_review.json)

## 18 November — terminal development result and HPC checkpoint

One SCL4096 call at a fitted count of 99 gives a reproducible development gain. Across all 128 saved endpoints, magnitude allocation reduces missed copies 214→191 and the folded likelihood gives 189. False outputs fall 106→89 for both. The folded selector's two exclusive recoveries are on 7166 and 7214. Both controls pass the frozen development gates. The 13.451/18.159 s are additional terminal work. Independent review checks all stored actions and physically replays both wide queries on four eligible frames. [Outcome and costs](../../results/polar_dec35_exploration_2026-11-11/algebra/folded_terminal/main/summary.json) · [Audit](../../results/polar_dec35_exploration_2026-11-11/algebra/folded_terminal/audit/outcomes.json)

The separate relative-sign cost screen passes at unresolved loads 2, 4, 8, 12 and 20 on the required number of supplied multisets in every geometry. At load 100 all 64 fail. All 384 physical occupancies and the four exact diagonal ranks have independent readback. Unknown-pattern discovery and complete payload reconstruction remain open. [Geometry readback](../../results/polar_dec35_exploration_2026-11-11/algebra/folded_terminal/overlap_geometry_readback.json)

Paused at the user's request with the fresh 7501–7628 panel still untouched. A single Job 037 PBS bundle contains the frozen sources and required ignored evidence. A clean extraction verifies 219 input digests and passes all six finite tests. From a separate clean extraction, the ordinary cold receiver and both terminal variants reproduce the prior input, final actions and metrics on archived eligible frame 7166. The cluster run and its fresh outcome audit are pending. A separate 51-test focused run, compilation and the repository single-scenario smoke pass. Reports 9 and 10 were rebuilt and the changed pages inspected. [Job and return instructions](../../jobs/037_polar_tractable/README.md#fresh-b100-terminal-confirmation) · [Archived-frame check](../../results/polar_dec35_exploration_2026-11-11/algebra/folded_terminal/confirmation/hpc/archived_frame_smoke.json) · [Report verification](../../results/polar_dec35_exploration_2026-11-11/pdf_build/verified_2026-11-18_checkpoint.json)

## 23 November — irreversible count fits and a single-power GMAC pilot

Rechecked the paper-scale comparisons and prior art. The archived 7301–7428 complete receiver saves 287 copies over rollback on 41 frames with no regression. Its extra count-growth rule saves 12 copies on two frames. A new intervention on the same panel restricts all count fits after rollback to additions. On 59 frames the original winning moves certify equality; 69 altered branches were executed. The reversible receiver saves 44 copies (302→258) and 29 false outputs (154→125), using 1105 extra continuation SCL calls. The audit verifies 11,025 altered-branch query occurrences and 203 fits. A separate exact enumeration on two nonpolar waveform dictionaries checks the generic count prior and physical replacement algebra. These are mechanism and structural results respectively. [Ablation audit](../../results/polar_dec35_exploration_2026-11-11/paper_position/add_only/audit.json) · [Transfer check](../../results/polar_dec35_exploration_2026-11-11/paper_position/transfer_check.json)

Six fresh physical draws then compared ordinary native SIC and registered DEC-35 on both constant and balanced unit-energy mappings at 0, .5 and 1 dB. At .5 dB the constant-amplitude result is 36→16 misses with 8→6 false outputs; the balanced result is 23→15 with three false outputs in both arms. Counts and list membership agree for these messages. The audit reconstructs all 36 observations, verifies 72 actions and checks the native receiver directly at the two declared endpoints. The operating points share their six source/noise draws. A 5% energy crossing, matched optimized runtime and results for terminal Job 037 remain open. [Complete pilot](../../results/polar_dec35_exploration_2026-11-11/paper_position/benchmark_pilot/main/summary.json) · [Independent audit](../../results/polar_dec35_exploration_2026-11-11/paper_position/benchmark_pilot/audit_result.json)

## 23 November: fixed-support energy balancing across three B100 receiver outputs

First audited the original-signature small-B comparisons. The Job035 native SIC receiver improves in 26/32 B12 cells and 30/32 B14 cells, with several reversals at low load. The Job038 original-signature D2 subset reproduces the corresponding Job035 decisions. For the same unit-energy packets, bank load variation tracks the mean number of stored patterns per resource, which increases from 8 and 32 to 139.81 at B100. On six existing B100 banks balancing improves the mean squared waveform inner product by about 0.70% and raises the fourth-power sum by about 0.72%. The geometry check also verifies an amplitude-factor representation and the minimum support changes for a separate near-regular, constant-amplitude control. The two energy margins have a close sparse-uplink precedent in Asgharimoghaddam et al., Eqs. (16a,b). [Geometry and literature](../reports/08_polar_energy_geometry.pdf)

A frozen 64-frame paired test then ran the original flat and balanced physical waveforms, with native, rollback and registered count-growth actions recorded on each. B100/K100 at .5 dB gives 292→226, 163→120 and 86→91 misses out of 6,400 per arm. Each of the three frame-paired intervals crosses zero. On one frame initial correct accepts favor flat 15→14 but the subsequent SIC stalls; 57 of the net 66 native recoveries are on this frame. Flat DEC-35 recovers 56 of its 59 rollback misses. Across the panel, the native-to-DEC-35 gain is 206 copies flat and 135 balanced. The balancing effect at the final output is small on this panel, with differences of either sign across frames. The 5% crossing on a constant-amplitude mapping remains a competitive receiver question. [Paired results](../../results/polar_dec35_exploration_2026-11-11/paper_position/energy_balance_64/main/summary.json) · [Physical, decision and first-pass audit](../../results/polar_dec35_exploration_2026-11-11/paper_position/energy_balance_64/audit_result.json)

## 23 November — terminal confirmation and residual-aware retries

The prescribed 128 fresh balanced Job 037 frames confirm the simpler terminal option. At a fitted count of K−1, allocate one ordinary SCL4096 query by residual magnitude, union any new IDs, refit and complete. This saved 12 of 198 missed copies on 12 different frames with zero losses and reduced false copies 117→110. The geometry-inclusive total rose by 8.023 s (0.71%). Folded evidence saved one further copy and missed its specificity gate. The 31 eligible states include five with erroneous fitted cancellations. Job 039 now evaluates the magnitude option at both flat loads separately from the primary energy curves. [Terminal comparison](../../jobs/039_polar_paper/README.md) · [Paired curve design](../../jobs/039_polar_paper/terminal_design.md)

Two certified empty-list shortcuts failed on the physical LLR changes: the smallest archived polar pruning margin was typically orders of magnitude below the perturbation even after removing the common temperature change. On 414 changed previously empty inputs neither bound certified reuse. Directional likelihood transport through old CRC-legal signs did prioritize two earlier discoveries under an eight-query cap. In the fresh 32-frame complete trial, the seven changed queues contained identical pattern sets and the fit stayed fixed across each block. The calls therefore commuted. Both banks and final actions agreed on all frames. Further research needs an operation that changes coverage, reduces paid work or changes the fitted action while competing patterns remain. Another reordering of these same late queries lacks that mechanism. [Certificate](../../jobs/039_polar_paper/retry_stability.md) · [Complete trial and per-query audit](../../jobs/039_polar_paper/retry_results.md)

## 23 November — reopen a fitted word or an SCL branch

A suspect fitted waveform can mask a missing payload on its own placement. After terminal magnitude recovery on the balanced K100 receiver, restore one fitted copy and query its placement once with SCL4096. On 128 development frames the signed word score saved five copies on five frames compared with terminal magnitude alone. Suppressing only the restoration on the same placement at the same variance lost all five. On the disjoint 128-frame panel, occupied-word restoration saved two copies on two frames, reduced false copies 110→108, and cost another 7.85 s over the 1,132.03 s incumbent. Weakest-copy restoration had the same missed and false counts. The specific advantage of the signed selector failed its confirmation gate. A fully saturated-state alarm issued zero calls on its 52 eligible development cases. [Research designs, reproduction and controls](../../jobs/040_polar_repair/README.md)

Bitwise pruning can lose information at a forced-bit run or discard the only prefixes through which a new suffix is reachable. On 2,048 actually paid historical inputs, grouping two free decisions and reopening one selected common-prefix sibling each recovered one additional true frame/ID. Only the restarted sibling reached an ID outside both the incumbent bank and ordinary512. Its 658 extra calls added five false candidates. Both cost more than ordinary256 and neither met the advancement gates. On a different conditional two-user panel, even exact true companion subtraction changed none of the 22 tagged target decisions at width 128. These observations distinguish the position of the list cut, search breadth and residual quality, and do not exhaust other branching policies. [Branch readback](../../jobs/040_polar_repair/branch_readback.py) · [Private-chip design](../../jobs/040_polar_repair/overlap_design.md)

The old SCL leaves define an affine space, and their CRC-valid section can be enforced causally by row-reducing its equations. On the 49 predeclared development searches, this second pass admitted six correct missing packets. A control with only the unanimously fixed bits and the CRC admitted zero. The median additional independent noncoordinate rank was 32.5 in the 48 nonempty CRC sections. On 64 fresh complete frames, the learned pass saved two copies against CRC-only, one against ordinary256, and tied the ordinary512 miss total (one more false). Augmenting ordinary4096 recovered a different true packet on 961002, on a single frame. Both advancement gates failed. Keep the demonstrated branching mechanism distinct from evidence for a new catalogue default. [Matched relation attribution](../../jobs/040_polar_repair/guide_hull_attribution_results.md) · [Fresh confirmation](../../jobs/040_polar_repair/README.md#fresh-complete-receiver)

## 23 November — DEC-36, per-chip interference in native discovery

Conditioning on interfering placements and uniform independent payloads, the 512 distinct generator rows make the nuisance covariance diagonal: each nonconstant overlapping chip contributes its squared amplitude; one chip has deterministic sign. With unknown placements, estimate their power from a shared set of folded-Gaussian magnitude scores. The tagged calculation keeps a second user on the target placement at probability 1/P. Earlier decisions and pattern ranking use the same observation. The original scalar demapper, alternate variance assignments, simpler occurrence estimates and a discrete collision law isolate which information the SCL128 input uses. The aligned/rotated comparisons gave 278/144 correct first choices on the same 12 development frames. A streamed two-pass construction reduced traced estimator allocation 160.86→4.59 MiB and reproduced 49,152 dense LLR vectors bit for bit. [Derivation and controls](../../jobs/041_polar_search/fold_results.md)

On 96 fresh complete B100/K100 balanced frames at .5 dB, DEC-36 missed 107 copies versus 192 for terminal-magnitude DEC-35 and 193 for its high-load ordinary256 control. Against the incumbent it won 16 frames, lost seven and tied 73, with 37 versus 61 false copies and 6.0% less measured complete time. Removing frame 973030 leaves 15 saved copies. The unsplit soft-weight control missed 110, beating DEC-36 in the second cohort. At .4 dB the separate 12-frame feasibility screen missed its breadth criterion. The confirmed claim concerns estimating nuisance power before native discovery at the tested point. Both terminal refinements and any change in required energy at target PUPE require their own comparisons. [Frozen panels](../../jobs/041_polar_search/chip_receiver_design.md) · [Complete verification](../../results/dec35_search_study/held_audit.json) · [Report 10](../reports/10_polar_decoder_designs.pdf#page=29)

Two real-list hulls, physical parity covers and parent-dependent polar shortening each gave a testable legal search. Earlier enforcement within the same support recovered one additional word, but its 207 misses on the 128 shared development frames compared with 208 for ordinary512, 206 for ordinary1024 and 191 for ordinary4096. None added a true message beyond the wide list. Rejected 4096-mask basis searches left five in-section missing words as an open reconstruction question. [Constraint results](../../jobs/041_polar_search/hull_results.md)

## 23 November — DEC-37 and a bounded DEC-35 terminal scan

The rate-based repair compares a specific fitted word with the surrogate expected aggregate of the other payloads on its placement. Under the conditional Gaussian channel, the exact polar-code ratio is $M\exp(-S_w)D-1$ with $D$ the dual-code sign-product sum. DEC-37 uses the fair-sign competitor expression $(M-1)\exp(-S_w)$ to decide whether a restored-placement query is worth spending. On two fresh 128-frame cohorts it spent 56 calls, saving 12 and 13 copies against the terminal-magnitude incumbent. No frame lost a copy versus the incumbent. Always paying for signed restoration saved eight further copies and required 200 more searches. The same-trigger raw and weakest controls saved fewer overall. A batch scheduler selecting across historical frames supplied another accuracy/cost tradeoff; those decisions require a group of frames. [Study and controls](../../jobs/041_polar_search/provisional_results.md) · [DEC-37 implementation](../../framework/polar_rate_challenge.py)

Another fresh 64-frame comparison exposed the benefit of revisiting outstanding placements even with ordinary search. A bounded magnitude scan at SCL4096 missed 41 copies against the corresponding incumbent's 61 (35→31 false, 13 frames improved, none regressed). All 64 normal-entry count outputs agreed. CRC-valid odd sums of three/five failed list survivors missed 52 versus 58 for SCL512 on the same placements, but added seven false outputs for six net savings. This closes the tested sparse readout. The cached one-placement variant's positive development evidence remains unconfirmed. The complete receiver, false-count gate and original-channel reconstruction distinguish this from a noiseless closure property. [Reproduction and true costs](../../jobs/041_polar_search/alternative_results.md)

On DEC-37’s exact 256 frames the sequential two-raw control saved 79 copies relative to terminal magnitude, improved 53 frames with no regressions and used 2.26% more complete time, including geometry. The total was 195/149 missed/false, compared with 249/157 at +0.74% for DEC-37. The occupied-versus-raw routing candidate failed its predeclared comparison with that control. These measurements distinguish the gain from paying for more ordinary discovery from the algebraic gain in choosing a particular occupied word at lower duty.

## 24 November — serial discovery and a code-dependent occupied challenge

Study 042 returned two complete catalogue receivers. DEC-38 conditions the queue on a tagged chip channel, refreshes held-out placement weights once and updates physical cancellation and interference moments after each accepted high-load word. On 48 fresh balanced B100/K100 frames at 0.25 dB, with identical two-raw repair, it reduced misses 542→218, false copies 70→45, native lists 30,934→20,506 and all-in time 2,134→1,712 s. Of the 324 net saves, 247 remain after removing the best frame. The separate nominated scan/rate ending gave 199 misses and 48 false. A 24-frame K50 flat transfer gave 26→14 misses versus original DEC-35, with two versus eight false.

DEC-39 ranks restored fitted words using a dimension-203 relaxation of the true CRC/polar difference code. It retains one common constituent and repetition bit across the 64 column images. At equal paid SCL4096 count on three fresh balanced K100 0.5 dB cohorts it changed 142→133 misses and 89→80 false, nine winning frames and none lost, at +0.62% charged time. On a separate 128-frame scalar-prefix confirmation, equivalent code-aware and independent paid scoring gave 194/79 and 200/83. The stronger 171-dimensional relaxation changed 18 of 128 donor choices on development with zero further recoveries. Report 9 BK–BM records the moment optimum, collision limit and normalized code projection. Report 10 separates the working receivers from their scoped negative continuations. The flat 5% crossings are deferred to Job 042. [Evidence and scope](../../jobs/042_polar_combinations/results.md) · [Paper controls](../../jobs/042_polar_combinations/paper_comparison.md) · [HPC release](../../jobs/042_polar_combinations/curve_design.md)

On the 192-frame DEC-39 error audit only one of 133 misses was banked. Of 111 on wholly unbanked placements, 86 had reached the last wide raw scan. Oracle retries on those 86, using the final residual, found zero of 43 at identical LLRs and 14 of 43 at changed LLRs. On 25 unissued copies they found 21. At 0.25 dB all 199 DEC-38 misses were absent from the bank, and 135 of 186 on wholly unbanked placements had not reached the last scan. Re-ranking existing output words addresses a different failure. The K/2 deficit-triggered second trajectory bought no extra query on 24 new geometries at either energy and remains a development-only recovery. In a separate soft-output test, retaining a polar left-partial-sum relation raised correct full packets by 19 and 11 per sixteen new geometries. Every development output was already returned by DEC-39; the eleven-copy confirmation gain fell one below the frozen requirement. [Error and speed evidence](../../jobs/042_polar_combinations/results.md) · [Soft-output relation](../../jobs/042_polar_combinations/paper_soft_results.md)

The final two-trajectory check paid for both registered full receivers. On 24 fresh geometries at paired energies, either the restricted count box or selecting the physically stronger whole action recovered seven copies versus DEC-38 at 0.25 dB (four and three across the twelve-frame cohorts). The simpler selection gave 15 false versus 20 for the box. At 0.5 dB neither improved on 12 misses for DEC-39. The box met its lower-energy gate at 1.93–1.95 times cost and failed the requirement to advance at both energies. [Complete record](../../jobs/042_polar_combinations/results.md#complete-receivers-on-matched-observations)

## 25 November 2026 — constant-amplitude DEC-35 confirmation

The returned Job 039 release establishes a paired reduction in the energy required for 5% PUPE over matched native SIC at both loads. The first ordinary rollback batches account for 0.155 of the 0.183 dB saving at K50 and 0.025 of 0.087 dB at K100. Further count growth contributes more at the higher load. The separate 128-frame controls establish a complete-receiver gain against both conventional runtime neighbours. The live-versus-frozen replay on the actual query schedule identifies residual feedback as one source of new complete IDs. The optional final magnitude query adds 0.011/0.003 dB. [Frozen comparison and timing contract](../../jobs/039_polar_paper/README.md) · [Paired energy contrasts](../../jobs/039_polar_paper/results/energy_gain.csv)

## 25 November 2026 — matched flat DEC-38/39 return

The Job 042 return places the DEC-38 gain over native SIC at 0.278/0.273 dB at 5% PUPE for 50/100 users. Across the common Job 039 observations all native outputs agree. The DEC-35 configurations differ, so the comparison to the stronger count-growth endpoint used pairwise resampling on the shared geometries. DEC-38 retained a 0.095/0.187 dB gain. At K100 DEC-39 slightly improved the 0.50 dB count while DEC-38 reached the target 0.022 dB sooner, with a paired 95% interval [0.010, 0.037] dB. The balanced/flat K100 controls did not resolve a PUPE difference at the three tested energies. [Returned production curves and controls](../../results/dec42_paper_curve/summary.json)

## 25 November 2026 — balanced load curve and pilot failure

All four completed production panels preserved the paired source contract across their declared energy grid. The K50 receivers tie within resolution. DEC-38 has a smaller interpolated K100 threshold and clear K200/K250 advantages over DEC-39 after retaining the tested grid brackets. At these last two loads the fixed-encoder DEC-38 thresholds exceed the published load-adapted points. On K150/K300, failure of the serial conditional-variance computation in four pilot tasks blocked the two planned confirmation grids. The missing experiments carry no receiver threshold. [Validated observations and load figure](../../results/dec43_balanced_load/partial_load_return.pdf) · [Job and numerical recovery](../../jobs/043_polar_balanced_load/README.md)

## 26 November 2026 — where the high-load curve loses copies

At K250 and 5.15 dB, 12 of 256 DEC-38 frames missed at least half their transmissions. They accounted for 2,771 of the 2,777 missed copies. At K200 and 2.65 dB the corresponding figures were seven frames and 1,257 of 1,264 misses. At K250, nine of the twelve severe frames fell to at most five misses on the same geometries at 5.30 dB. To check how one such transition happens, replay the lowest-numbered of those nine seeds (1051183). At 5.15 dB the native rounds accepted 13, 6, 1, 1, 0 packets and the final count action missed 230 copies. At 5.30 dB the rounds accepted 13, 6, 4, 8, 16, 100, 102, 1 and the final action recovered all 250. Both cold runs reproduced the stored source fingerprints and complete count actions. These are paired observations from the existing confirmation grid. They locate the failure in sustaining cancellation on this frame. Attribution of the published gap to power levels, polar length, placement split or receiver requires an encoder-matched study. [5.15 dB receipt](../../results/dec43_balanced_load/confirm/k250/s1051183_e515.json) · [5.30 dB receipt](../../results/dec43_balanced_load/confirm/k250/s1051183_e530.json) · [Published GMAC settings](../../jobs/043_polar_balanced_load/figure_notes.md)

## 29 November 2026 — physical URA research directions after the load comparison

The proposed service is a single gateway receiving short, sporadic sensor reports from devices that share a codebook and have no dedicated transmission grants. A useful outcome is extra reports delivered by their deadline for the same bandwidth, terminal energy and receiver budget. The existing 100-bit, 30,000-use Gaussian MAC remains the calibration experiment. This review proposes studies. The additional empirical readback below uses the existing Job 043 confirmations.

### What the matched curve leaves open

For each completed load, take the measured energy whose DEC-38 mean missed-copy PUPE is closest to 5%. The table counts a severe frame when at least half the transmitted copies are missed. There are 256 independent frames per row. The tested K200 energy is appreciably above its interpolated threshold.

| Users | Measured dB | Missed-copy PUPE | Frames with all copies recovered | Severe frames | Misses on severe frames / all misses |
|---:|---:|---:|---:|---:|---:|
| 50 | −0.05 | 4.83% | 42 | 0 | 0 / 618 |
| 100 | 0.25 | 4.29% | 63 | 4 | 283 / 1,097 |
| 200 | 2.65 | 2.47% | 243 | 7 | 1,257 / 1,264 |
| 250 | 5.15 | 4.34% | 239 | 12 | 2,771 / 2,777 |

A gateway can see similar average PUPE at 50 and 250 users and experience quite different losses across reporting intervals. The previous entry shows one matched replay where early SIC stopped. Job 043 supplies no corresponding stall probability for the published receiver. The distribution of losses is an engineering question worth carrying into a matched deployment comparison. [Original observations](../../results/dec43_balanced_load/confirm/) · [Release and load readback](../../jobs/043_polar_balanced_load/README.md)

### Literature relevant to the next decision

| Setting | Demonstrated operation and scope |
|---|---|
| Synchronous scalar Gaussian MAC | Özates, Kazemi and Duman combine pattern detection, CRC-polar decoding and SIC. They select placement bits, code length and packet-power classes for the load. Yan et al. use an alternative ODMA construction with pilot-free pattern collision detection and joint graph decoding. Zhang et al. derive power division for slotted sparse access. Check payload, real or complex uses, error definition, code and power budget before comparing absolute dB. [Özates Fig. 3 and Table I](https://spiral.imperial.ac.uk/server/api/core/bitstreams/284d4dc9-4e39-4086-a7eb-c50813dfe01a/content#page=4) · [Yan et al., ISIT](https://cmsworkshops.com/ISIT2024/view_paper.php?PaperNum=1989) · [Extended collision-resolution study](https://doi.org/10.1109/TCOMM.2025.3571353) · [Zhang et al., 2026](https://discovery.ucl.ac.uk/id/eprint/10229820/) |
| Asynchronous single-antenna access | The preamble-free Özates scheme finds packet starts on a common symbol grid using two sliding windows. The fading sequel uses pilots, joint start and channel estimation, and gain refinement from decoded data. Each packet has a constant complex gain and the receiver knows the mean arrival load. The numerical fading study uses 10,000 uses and a 10% target. Karami and Trukhachev give another asynchronous construction using a small acquisition-preamble pool. [Asynchronous ODMA](https://arxiv.org/html/2504.11131v1) · [Fading extension](https://arxiv.org/html/2512.19468v1) · [2026 preamble alternative](https://arxiv.org/abs/2609.00236) |
| Synchronization, fading and multiple antennas | Li et al. simulate timing and carrier offsets, multipath and codeword collisions using MIMO-OFDM. Their separate soft-output polar study feeds decoder information back into pattern detection in MIMO. Yan et al. also study pilot-free ODMA with scrambling over fading. These change the architecture or resources available to the receiver. [MIMO-OFDM](https://arxiv.org/html/2405.11883v1) · [Soft-output polar](https://arxiv.org/abs/2608.28085) · [Scrambling-aided ODMA](https://doi.org/10.1109/TWC.2026.3722625) |
| Random traffic and engineering comparisons | Ngo et al. treat random unknown activity using separate miss and false-alarm criteria. A related study treats common alarms. Agostini et al. compare unsourced access with a grant-free interpretation of NR two-step random access. E-SSA satellite messaging has field trials of asynchronous random access with interference cancellation. The latter is an engineering comparator under its own payload, traffic and radio contract. [Random activity](https://arxiv.org/abs/2202.06365) · [Common alarms](https://arxiv.org/abs/2302.11026) · [NR comparison](https://arxiv.org/abs/2405.03348) · [Satellite field trial](https://elib.dlr.de/77266/1/1569587191.pdf) |

Public implementations can supply independent checks. Cao et al. release CRC-aided sparse-regression simulation code. Ngo et al. release their random-activity bound calculations. The local Özates-style native receiver is a reconstruction. Its power classes and code length can be configured. The current DEC-38 model requires unit norm on each packet, so transfer to the published transmitter entails checking pattern-dependent waveform norms, nuisance moments and count-refit scores. [Cao et al. code](https://github.com/caohaiwen/CRC-aided_SPARCs_for_URA) · [Bound code](https://github.com/khachoang1412/UMA_random_user_activity) · [Local native implementation](../../baselines/odma_polar.py) · [Polar model](../../framework/polar_tractable.py)

### Experiments ranked by the decision they support

1. **Calibrate the comparison.** Reproduce the K250 published setup (14 placement bits, 256 coded chips, three packet-power classes), observation convention and 5% membership crossing. Charge geometry, acquisition and all decoder calls. Use the same observations to compare native SIC with a class-aware DEC-38. Record misses by power class, false reports, early cancellations and severe frames. Freeze acceptable reproduction uncertainty before seeing results, using both the digitization resolution and sampling interval. A baseline discrepancy calls for diagnosis before interpreting a relative gain. A convincing same-model result needs a reproducible shift or cost reduction against a competitive receiver on fresh frames.
2. **Test imperfect received power first.** Retain alignment, known noise, known K and a single coherent receive channel. Each terminal transmits its specified class energy. Give each packet an independent positive gain error unknown to the receiver. Keep the expected linear received power fixed across conditions and pair the gains across receivers. With independent Gaussian errors of standard deviation 2 dB in received log-power, the 1.58 and 1.95 dB gaps between adjacent K250 classes reverse order in 29% and 25% of random adjacent-class pairs. This is an illustrative sensitivity calculation. Its formula is Φ(−Δ/(√2 σ)), with Δ the nominal dB gap. Power spread can aid capture while making weak devices unreliable. Calibrate the eventual error range to the intended radio and control loop. Start with nominal SIC, conventional gain-refitted SIC, and a gain oracle. One diagnostic construction draws an independent table of possible gains for each placement and successive occurrence before drawing activity. Reveal the same number of entries for every placement, including empty placements. This preserves the IID user-gain law and avoids revealing the active set or its multiplicities. Charge the same pattern discovery and list budget. If useful headroom survives the cheap control, evaluate an activity score integrating one gain per whole candidate packet across its chips before CRC acceptance. Compare against a nominal receiver with the same extra search budget. Hold out channel draws and assess weak-user loss, severe frames, false reports, energy and computation.
3. **Test dependence on timely load configuration.** The published profiles can be configured for a nominal deployment load. On bursty traffic, compare the strongest fixed profile against a profile selected from earlier observations with any beacon cost and delay included. Give neither terminal nor receiver the current number of arrivals. Include an estimate-once receiver, an oracle profile, idle intervals and traffic transitions. The test is whether stale configuration causes enough lost timely reports to justify adaptation. Unknown activity by itself already has bounds and inference baselines.
4. **Build one complete operating case.** Specify the radio band, report duration and deadline, bandwidth, device peak power, offered traffic and gateway antenna count. Drive the simulator from packet arrivals through pulse-shaped complex samples, independently offset oscillators and per-device channels into blind acquisition, decoding, stopping, de-duplication, and any feedback/retries required by the service. Expose only implementable information at each endpoint. Calibrate physical ranges, model idle periods and window boundaries, and compare to a simple pilot-based receiver and a service-matched access protocol. Report on-time useful bits per Hz·s, energy per delivered report including retries, false reports per idle hour, weak-device reliability and receiver real-time factor. If the application requires a device identifier, charge it to the payload. Identical coincident packets through unknown flat gains give (h₁+h₂)x; a service that needs their multiplicity must specify a means of resolving it and pay its cost.

One cheap check precedes a larger waveform study. For equal-magnitude active chips, 256 occupied chips in 30,000 uses means 20.69 dB active-chip power above the packet average, compared with 17.68 dB for 512 chips. The strongest K250 power class adds 1.58 dB relative to the population-average power. These are discrete-waveform ratios. A device's absolute peak limit, pulse-shaping crest factor, amplifier efficiency and ability to sleep between chips determine whether that concentration matters. Comparing two waveforms at an equal peak limit is justified when the chosen device actually reaches it.

The short research phase is baseline reproduction followed by a matched test for lost performance and oracle headroom under received-power error. A cost-matched native control that absorbs the headroom closes that particular intervention. A full-stream study earns its cost once a chosen physical or access assumption materially changes service performance.

## 30 November 2026 — transfer DEC-38 to the K250 Gaussian-MAC waveform

Job 044 asks whether the DEC-38 queue, serial cancellation and count repair help on the 14-bit placement, 256-chip waveform used for the published K250 point. Both transmitters carry 100 information bits over 30,000 uses. For a tagged transmitted chip, the random-dictionary probability of having no interfering user rises from 1.42% to 11.85% under the change in geometry. The number of polar input bits per chip rises from 103/512 to 102/256. A placement scan visits the same number of dictionary entries in each design (8,192 × 512 = 16,384 × 256). Three packet power levels additionally change which packets may seed cancellation. These facts motivate the transfer. Their separate contributions to PUPE require separate interventions.

For a proposed packet waveform x and real residual r, adding a copy reduces half the squared residual by ⟨r,x⟩ − ‖x‖²/2. The unit-energy rollback used 1/2 at this step. The transfer uses each pattern's known physical energy, including in the repeated-copy screen and the cost of releasing a packet. The Gaussian approximation to interference in the native reference and its detector slack remain reconstruction choices. The original Job 043 and the DEC-38 catalogue entry retain their own receiver contracts. [Reference](../../jobs/044_polar_matched/reference.md) · [Prospective comparison](../../jobs/044_polar_matched/README.md)

The first 12 scout geometries gave 64/3,000 membership misses with the transfer at 2.70 dB and 2,771 with the complex native scalar-variance reconstruction. To investigate the reproduction discrepancy, an independent 16-geometry test used the same blind shortlist to estimate the sum of interfering chip powers before ordinary batch SIC. This reduced misses from 3,749 to 2,182 of 4,000; it raised false copies from 36 to 94. DEC-38 returned 132 misses and 44 false copies. The new control passed its declared five-percentage-point criterion and enters the independent confirmation. The secondary panel neither selects the primary grid nor enters its estimated crossings. [Supplemental method and measured costs](../../jobs/044_polar_matched/tin_threshold.md)

At the user's pause, the local coordinators stopped after 144 matched confirmation geometries across all 14 energies and six further saved primary rows. At 2.70 dB, the DEC-38 transfer missed 1,625 of 36,000 reports and had no frame with half the reports missed. The shortlisted-power native missed 16,756 and had 77 such frames. These are descriptive results on the first 144 fresh geometries. The 256-geometry completion gate and frozen grid carry forward. [Checkpoint and restart](../../jobs/044_polar_matched/README.md) · [Raw counts and release](../../results/dec44_matched/pause_2026-11-30.json)

## 3 December 2026 — Figure 3 reproduction gap

The complete K250 three-power comparison gives a 3.24 dB shortlist-power crossing against the published 2.70 dB point. Most losses on the overlapping 144 local confirmation traces occur in frames that stop on an empty round. On the prior 16 pilot frames the receiver recovered 244 true messages in the first round. Supplying actual overlap powers to its demapper, holding the shortlist fixed, raised this to 595. Using real magnitudes for the complete blind shortlist-power receiver reduced its final misses from 2,182 to 1,687 of 4,000. These are interventions on the reconstruction; identifying the authors' implementation requires their driver or a matched iteration trace. [Replication audit](../../jobs/044_polar_matched/reference.md#figure-3-replication-diagnostic) · [Job 045 comparison](../../results/dec45_power/analysis.md)
