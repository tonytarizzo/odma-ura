# Test And Experiment Scripts

This folder contains algebraic regression tests and historical experiment drivers. Run modules from the repository
root with `uv run python -m tests.<script_name>`. Generated results are not versioned.

`uv run python -m unittest tests.polar_projected_code_test` checks nine coordinate-derivative properties: exact image scores, parity-channel likelihoods, binary basis reconstruction, exhaustive finite composite beams, original-channel reranking, truth-observer invariance, separable top-k joins, zero-channel ties and explicit resource caps. Report9 BE and the experiment bank separately record the failed fresh b87 discovery gate. Exact leaf calculations and legal outputs do not establish noisy complete-message recovery.

`uv run python -m tests.polar_sum_geometry_checks --higher-order-only` verifies the alternating-cube support-intersection identity, a pair/triple-unique but four-user-ambiguous toy, the source frequency of equal-pattern groups, a finite large-generator pair-rank audit, and the exact coset/LLR equivalence when the CRC includes placement bits. `--crc-geometry-only` retains the fixed-parent CRC obstruction and constraint-timing checks. Neither targeted audit is a noisy receiver or PUPE benchmark; Report 8 and the experiment bank state their scope.

## Active Report-10 decoder harness

Run the module tests.polar_decoder_benchmark with --profile smoke and a fresh --out-dir.
The smoke default selects REF, DEC-01 through DEC-13 and D2/ODMA; choose a subset with --decoders,
inspect the catalogue with --list-decoders,
or load a resolved JSON configuration with --config. The shared scorer, saved inputs/count outputs,
PUPE/runtime/learning plots, source restrictions and CPU array commands are described in
[035](../jobs/035_polar_decoders/README.md). DEC-02/03/10/11/13 are IID-only; the other paths support both sources.
The unittest module tests.polar_decoder_bank_test checks posterior/proposal/source/readout,
training-checkpoint, baseline-equivalence and decoder/load-sharded job pairing behavior.
The module tests.polar_decoder_families_test checks all thirteen algorithms against independent identities,
exact endpoints, finite-state bounds and sampling controls; it does not assert every default is accurate.
The module tests.polar_decoder_cost measures B12/B14 inference/training cost separately from PUPE evaluation.

## Procedural tractability checks and decoders

DEC-25–34 can be selected through the same benchmark CLI. These IID-only variants use procedural
waveforms and sparse count decisions; the common small-B benchmark still constructs an explicit encoder.
Run `uv run python -m unittest tests.polar_tractable_test tests.polar_tractable_execution_test tests.polar_tractable_harness_test tests.polar_pair_proposals_test tests.polar_tractable_importance_test tests.polar_tractable_jobs_test`.

`uv run python -m unittest tests.polar_joint_prefix_test` checks the isolated joint-prefix diagnostics: exhaustive affine-cell and multiset ranking, cap reporting, short parity-check upper bounds, the B100 raw-prefix plateau, exact integral polar/CRC factor encoding, and dynamic-CRC SCL list containment and physical likelihoods. It does not establish B100 beam completion or population PUPE.

`uv run python -m unittest tests.polar_cell_beam_test` checks the grouped occupancy diagnostic: exact affine-cell moments, binomial source splits, unpruned count posteriors including repeats, declared caps and supplied-pattern controls. It also verifies that Gaussian moments need not preserve refinement likelihoods and exact group-mass ranking need not preserve the best descendant word. The finite tests do not establish an effective B100 decoder; [the matched diagnostic](../docs/EXPERIMENT_BANK.md#grouped-occupancy-beam-and-likelihood-failure-5-november) records the negative results.

`uv run python -m unittest tests.polar_cell_likelihood_test` independently checks affine-constrained polar lists, exact leaf probabilities and discarded-prefix mass bounds, full-cell likelihood normalization, joint/XOR two-copy queries with repeats, affine difference fibers, and sequential-proposal complement identities. Large-payload execution is a bounded primitive check. [The frozen-cut experiments](../docs/EXPERIMENT_BANK.md#affine-cell-likelihoods-and-inner-discovery-failures-5-november) distinguish local score changes from missing inner-list mass and complete decoding.
`uv run python -m unittest tests.polar_cell_bp_test tests.polar_cell_permuted_test` checks exact parity/tree messages, equivalent CRC/polar factor graphs, affine subspace reconstruction in permuted input orders, original-channel metrics, native-list replay, discarded-prefix bounds and the dual-check timing bound. These are local primitives; the fixed BP and permutation schedules fail the recorded B100 missing-word discovery gate. Report 9 Entry AO and the experiment bank distinguish that failure from general impossibility.

`uv run --with highspy==1.15.1 python -m unittest tests.polar_cell_integer_test` checks eight integral-reference cases: exhaustive code/cell feasibility, exact optima and exclusions, empty complements, original-code large execution, explicit feasible starts, valid affine output cuts and a large bit-mask regression. Without the explicit temporary dependency, the warm-start test is skipped; the production environment and lockfile are unchanged. Finite primitive correctness does not imply large-query tractability. Report 9 Entry AP and the experiment bank record the capped results.

`uv run python -m unittest tests.polar_cell_pair_bp_test` checks ten pair primitives: masked four-state XOR messages, tree marginals, retained inter-user dependence, exact two-code/affine assignments, tiny exhaustive lists and repeats, large repeated-pair execution, component recombination, relational affine moments and noiseless sum-fiber ranks. This verifies local operations; the experiment bank separately records one recovered large-pair witness and its fresh-frame limitation. Report 9 AQ and Report 10 keep these distinct from a complete decoder.

`uv run python -m unittest tests.polar_cell_relational_test` checks ten joint-cell operations: canonical factor spans, exact affine volumes, Jensen/maximum bounds, exhaustive ordered-pair likelihoods, pruned-source accounting, a factor-product counterexample, observer independence, large-mask cancellation/capped execution, conditional XOR-list normalization and symbol-information limits. Report 9 AR records the failed large-context scoring/discovery gate separately; passing these tests does not validate its heuristic group scores.

`uv run python -m unittest tests.polar_cell_joint_constraints_test` checks sixteen joint-query/search properties, including causal prefix dimensions, general affine equations, exact support/likelihood preservation, exhaustive mass bounds, full-XOR conditioning, observer independence, empty lists, large-mask execution, source-cover bounds and both component-association rules. Conditional-companion lists preserve full-root weights and bounds. Report9 AS/AT and the experiment bank distinguish the earlier recoveries from the failed fresh gate; these are local operations, not a registered decoder.

`uv run python -m unittest tests.polar_cell_basis_invariance_test` checks all six invertible binary user bases at widths1/3/8/64, with output projection on/off. Transforming channel labels and affine equations preserves the finite paired SCL lists, physical scores and bounds. This verifies AT's invariance for complete paired branching; it does not test changed inter-user decoding schedules.

`uv run python -m unittest tests.polar_cell_affine_basis_test tests.polar_cell_basis_landscape_test` checks twelve affine-basis and physical-search properties: full-ball containment, exact encoding and source-mass bounds, rare-event tail stability, observer independence, all one/two-coordinate gains, local maxima, beam deduplication, oracle correction paths and their minimum possible worst local rank against complete tiny path enumeration. Large-radius-two execution is a primitive check. Report9 AU records failed discovery on both hard conditional queries; no oracle error coordinates enter the search.

`uv run python -m unittest tests.polar_cell_conditional_bp_test tests.polar_cell_graph_quotient_test` checks seven conditional-guide/contraction properties: original physical metrics and union normalization, additive channel constants, the exact-support auxiliary adapter, quotient code images and dimensions, phase-aware observation folding, large GF(2) rank and fully fixed cells. Report9 AV records the matched negative discovery gate; exact graph contraction does not make loopy BP exact.

`uv run python -m unittest tests.polar_cell_marginals_test` checks nine scalar/geometry properties: exact affine characteristic functions, repeated-user marginal laws, coarse Fourier-tail and alias envelopes, scalar source splitting, deterministic endpoints, explicit tiny-density uncertainty, large-payload execution, invalid controls and a same-bank ODMA co-activity counterexample. The numerical implementation declares a floating-point allowance rather than formal directed rounding. Report9 AW records zero width32 rescues on eight frozen cuts; scalar exactness does not establish exact joint evidence.

`uv run python -m unittest tests.polar_cell_pair_marginals_test` checks nine pair/geometry properties: every small affine cell's pair characteristics and centered fourth cumulants, cumulant addition, repeated-user pair densities, two-dimensional alias/tail bounds, source-mixture identities and block-product failure, deterministic/tiny-density endpoints, receiver-selected co-activity discrimination, dictionary-free large-payload primitives and invalid pairs, and a four-bit polar parity invisible to every pair marginal. Report9 AX records one existing-control rescue on eight frozen cuts, no additional rescue, and an unimplemented tree-coverage control.

`uv run python -m unittest tests.polar_cell_tree_marginals_test` checks eleven properties: finite fixed-tree normalization and edge marginals, exhaustive small maximum-tree selection, observation-adaptive normalization failure, physical forest scores with repeats, signed interval propagation, deterministic/tiny-divisor endpoints, source-split inconsistency despite normalization, receiver-only tree selection/cycle rejection, fixed orthogonal exposure of a pair-invisible polar parity, every small affine cell's projected characteristic, and a b87 local projection without payload enumeration. Report9 AY records zero tree rescues and the exact rotation example; AZ executes the practical projected-scalar comparison.

`uv run python -m unittest tests.polar_cell_projected_marginals_test` checks nine projected-score properties: exhaustive minimal four-character circuits, all small affine-cell atom laws, repeated-user projected densities, a common rotation-independent numerical grid, physical likelihood/deterministic endpoints, receiver selection of the parity toy, source-refinement inconsistency, an exact ODMA pattern distinction erased from every rotated scalar marginal, and explicit invalid-transform/block-count failures. Report9 AZ records zero new retention rescues on eight saved cuts, including the oracle subset diagnostic. Local law exactness does not validate the product as joint evidence or establish B100 tractability.

`uv run python -m unittest tests.polar_cell_trellis_test` checks twelve exact-boundary properties: exhaustive GF(2) intersections, minimal future-extension classes, uniform legal trellis paths, evidence and whole-word count distributions including repeats, affine-cell source splitting, a zero-signal binomial source control, the actual six-bit/CRC8 two-user fixture, failure of separate boundary-bit counts, independently ranked b87 cuts, explicit caps, joint tree constraint images, and the effect of conditioning on boundary width. The operation conditions on a common pattern; it is not an unknown-pattern URA receiver. Report9 BA records the successful low-width control and the prohibitive state counts in the inspected large-code layouts.

`uv run python -m unittest tests.polar_pair_amplitude_test` checks nine positive joint-train properties, including arbitrary/zero characters, actual CRC likelihoods, transported errors, joint-prefix masses, count queries, source refinement and procedural b87 queries. It also verifies the crossing-parity singular spectrum and the signed-amplitude sharp-law bound. These checks do not establish large-payload decoding performance.

`uv run python -m unittest tests.polar_pair_amplitude_large_test` checks six affine-coordinate/list properties: bijective source parameterization, exact likelihoods with unequal free dimensions, full-list physical ranking, XOR coverage, fixed-role normalization, and bounded-list legality/invalid schedules. Report9 BC and the experiment bank distinguish the initial numerical failure from the completed negative large gate.

`uv run python -m unittest tests.polar_pair_coordinates_test` checks ten parity-coordinate properties: source bijections and code symbols, exact local rank-one laws/evidence, full-rank original-channel agreement, fixed-role constants, removal of the selected-cross-parity rank obstruction, deterministic legal candidates, and fractional-pass target/prior/error accounting with invalid-schedule rejection. BC records small-law gains and failures of both tested large compression schedules; the unit checks do not establish scalable decoding.

`uv run python -m unittest tests.polar_pair_activation_test` checks seven affine-activation properties: exact conditioned physical scores and source bijections, uniform nullspace sampling, state-independent activation budgets, corrected detailed balance by exhaustive transitions, fixed-source constants, legal bounded chains and invalid inputs. BD records the failed large gate and the calibrated rule's complete-pair proposal bound. These are conditional operations, not a full receiver.

`uv run python -m unittest tests.polar_pair_groups_test` checks seven forward-group properties: affine subqueries and uniform draws, joint versus separate-role membership, exact local and untruncated prefix laws, observer-independent choices and prefix mass tracking, independent/fixed-source evidence, and legal bounded pair readout. BD records the completed negative large gate and premature restriction mechanism; exact group algebra does not guarantee finite-particle retention.

`uv run python -m unittest tests.polar_pair_soft_groups_test` checks seven weighted-group properties: binary coordinate/circuit identities, direct-sum invariance, exhaustive masses and source refinement, primal/dual agreement with explicit cancellation, fixed/merged/zero fields, pre-enumeration caps and the unchanged conditioned code likelihood. The exact reference concerns soft-source group masses; the large cost audit does not establish a practical receiver.

`uv run python -m unittest tests.polar_pair_guided_groups_test` checks seven guided-query properties: invariant legal supports, normalized mixtures and exact importance targets, legal reproducible draws, positive exact marginal controls, original-likelihood resets, proposal-only clipping and invalid inputs. BD records remaining mass omissions and a separate post-hoc affine-completion diagnostic; these are not full-receiver tests.

`uv run python -m unittest tests.polar_pair_flat_search_test` checks seven affine-search properties: canonical groups, independent character scores, exhaustive small direction-subset controls, unsampled joint completion, normalized full-support correction, saved-guide replay and degenerate inputs. The fixed reference-block experiment charges candidate-bank, search and readout work; it does not establish B100 recovery.

`uv run python -m unittest tests.polar_pair_parity_blocks_test` checks eight bounded-group properties: native dual bases beyond 64 bits, exact Walsh restrictions, free/anchor equations, dense coordinated moves, original polar/CRC channel agreement, reproducible search/accounting, multiplicity-aware observers and invalid bases. BD records the failed large discovery gate and incorrect-anchor diagnosis; exact local scoring does not establish useful group selection.

The tests cover proposal laws, exact tiny endpoints, pair recursion, adapter equivalence and bounded B100
execution (not B100 performance). The [experiment bank](../docs/EXPERIMENT_BANK.md) records smoke commands,
budgets and results; the [tractability log](../docs/logs/POLAR_TRACTABILITY_LOG.md) records the research decisions.
DEC-33 adds a whole-configuration importance envelope and expected decision-regret bound; DEC-34 combines
candidate rules. [Job037](../jobs/037_polar_tractable/README.md) owns the matched CPU array and historical-control audit.

The terminal B100 rollback and wider-list study has separate finite checks in `tests.polar_rollback_test`. They compare the restricted multiset readout with ordered-IID enumeration, exercise the partial action with a repeated word, and check the physical removal ranking. [Experiment and replay commands](../docs/EXPERIMENT_BANK.md#b100-cancellation-rollback-and-wider-polar-lists)

`uv run python -m unittest tests.polar_signature_job_test` checks Job038's fixed-resource signature repair,
physical operators, independent oracle pair posterior/count decisions, compatible DEC-26 execution,
paired-arm audits, archived encoder normalization/replay and the nine-encoder common-D2 manifest.
The isolated `jobs/037_polar_tractable/diagnose_beam.py` keeps campaign runtime fixed while testing
character bounds, truth-only prefix traces and excluded-self MH. The extra cases in
`tests.polar_tractable_test` independently check exhaustive physical bounds, beam replay, finite-state
MH balance/dominance and native CRC8 two-user counterexamples at b8/Nc32 and b12/Nc64.
The [experiment index](../docs/EXPERIMENT_BANK.md#external-synthesis-controls-screen-mh-and-payload-generator-gate)
records its four-frame scope, explicit-oracle cost and scaling census; no larger-payload PUPE claim follows.
Its `--study discovery --frames 4` continuation compares raw/character screening with adaptive exact-guide
ranking on 16 paired frames from seeds3202/3203. `--study retention` audits those saved failures using
explicit single-slot conditionals and truth-directed pair witnesses. Added tests exhaustively verify
restricted-character bounds, count-factorial/duplicate-child rankings, complete sparse count readout,
the exhaustive-tie counterexample and a physical single-slot barrier. These are guide/diagnostic checks,
not posterior-coverage or scalable-performance certificates; see the experiment index for costs and results.
Its `--study covariance` control reuses those 16 frames with exact prior covariance and an explicitly
enumerated alphabet. `--study decisions` separates retained-law mean/tail readout from one-pass Gaussian
mean estimation. The additional tests check zero/repeated-character covariance, direct quadratic child
rankings, exhaustive posterior tails, the averaged excess-copy risk bound and its pointwise limitation.
`--study screen_validation` uses 48 separate observations on the three known codebook seeds;
`--study pool` compares the unique physical-posterior union of two screen beams with raw width64 on
that same panel. This pool is a post-hoc control. Its independent test checks deduplication, physical
multiset weights, repeated-count tails and charging both searches; the index records panel provenance.
No campaign runtime, decoder registration or encoder reference changes in these diagnostic controls.
The continuation studies check positive discrete/Gaussian convolution endpoints, prior normalization,
nonmonotone rankings, the source-mixture derivative and its negative-likelihood counterexample,
character cumulants with zero/repeated rows, exponential change-of-measure bounds, and full-width
fixed-tilt count recovery. The fixed-cut runs are oracle-labelled diagnostics; `--study root_tilt`
is a complete explicit-alphabet control. Neither is a validated tractable receiver; commands and
provenance are in the existing experiment index.
`--study partition_collision` checks three selected residual queries, with full-cover character
partition intervals and explicit tilted repeat probabilities. New tests independently enumerate
nonuniform injective tuples, verify nonuniform mean/conditioned-target regret bounds on a finite
stochastic channel, the distinct-tilt partition identity and known-set dependence
counterexample, check cell/refinement bounds and unfinished caps, and contract100 independent
character keys exactly. These are query/algebra checks, not B100 decoding or complete-receiver tests.

The existing [experiment index](../docs/EXPERIMENT_BANK.md#common-d2-encoder-comparison-job038)
owns its smoke/probe/HPC commands and validation; these checks do not establish a PUPE improvement.

`uv run python -m unittest tests.polar_decision_contrast_checks` includes seven exact checks of
continuation/mean ranking, midpoint odd-part cancellation, path and moment bounds, exchange/count/
shortlist regret and character support ranges. The same module with `--output <fresh-path>.json`
runs a tiny paired B4/K3 audit and saves its source snapshot. It explicitly enumerates conditioned
multiuser laws; no uncharged posterior-mean oracle or scalable decoder is supplied. Commands, hashes,
the same-moment counterexample and sign-reversal/certificate counts are in the
[decision-contrast index](../docs/EXPERIMENT_BANK.md#decision-contrast-algebra-and-exact-checks-2-november).
The module now also includes ten tagged-user checks (17 total). `--study tagged --output <fresh-path>.json`
audits shared mean ratios, the reciprocal-count correction restoring the posterior given any candidate
hit, exact conditional count tails, matched marginal/refreshed MH ordering and a surviving three-user
barrier. Nuisance users retain the entire alphabet. It constructs tiny transition matrices explicitly;
the [tagged-law index](../docs/EXPERIMENT_BANK.md#shared-tagged-user-law-and-exact-count-correction-2-november)
records its cost, source snapshot and the absence of a complete-receiver claim.

`uv run python -m unittest tests.polar_tagged_barrier_checks` adds five independent checks of
marginal/refreshed flow cancellation, exact aggregation over nuisance permutations, surviving tag
rotations, repeated-count witness weights and the confined count-tail decision. With `--out <fresh-dir>`,
the module runs the saved hard-frame local-flow discriminator, explicitly enumerating the full B14
alphabet. The [hard-frame index](../docs/EXPERIMENT_BANK.md#tagged-hard-frame-exit-discriminator-3-november)
records the frozen receiver-generated candidates, common full-support proposal, computational costs
and the distinction between accepted movement and exits to different explanations.

## Multiplicity-aware PUPE

Run `uv run python -m unittest tests.pupe_metrics_test tests.polar_posterior_test` for cross-scorer agreement,
collision and output-budget cases, candidate-index readout, historical-result isolation and exact Bayes decisions.
The primary metric changed on 11 October 2026; read [the correction in Report 7](../docs/reports/07_polar_decoding_from_posterior.tex) before reusing IID scores.

## Current published comparison (job 032)

Run `uv run python -m unittest tests.published_baselines_test tests.published_bounds_test tests.published_comparison_manifest_test`.
These check native chains, candidate/metric contracts, manifest completeness and the p_t+q_1 bound. Bound checks include
an exact Laplace case, shared-noise Monte Carlo, quadrature refinement and collision-limited target reporting.
`uv run python -m benchmarks.ura_bound_analysis` prepares the independent reference curves; see the job-032 README.
Older scripts using `src.ura_bound` retain historical approximate overlays, not the current numerical evaluation.

## Coordinate-wise amplitude generation (job 031)

Coordinate-amplitude checks: `framework_coordinate_amplitude_test.py` certifies maps, operators, gradients and energy;
`framework_coordinate_amplitude_learning.py` runs 12 smoke paths or four short learning cases with `--mini`;
`framework_coordinate_amplitude_merge.py` audits and plots the completed job-031 batch. Its manifest and commands are
in `jobs/031_coordinate_amplitude_frontier_B14/README.md`. None tests a scalable inverse proposer.

## `__init__.py`

Marks `tests/` as a Python package so the scripts can be run with `python -m tests.<name>` and can import shared helpers from one another.

## `single_test.py`

Runs one ODMA+URA scenario with one or more decoders from `src.decoders.registry`. It prints a decoder comparison table, writes per-decoder count/metric plots under `results/single/`, and appends the metrics to the JSONL cache.

## `sweep_test.py`

Runs cached parameter sweeps over settings defined in `src.config.SWEEP_CONFIGS`, such as active-user load, SNR, antenna count, or codeword count. It can run new decoder trials or regenerate plots from the cache with `--plot-only`.

## `threshold_test.py`

Estimates required `Eb/N0` for URA recovery at target PUPE values. It supports either a fixed `Eb/N0` grid or adaptive bisection, runs selected decoders directly without using the cache, and writes threshold summaries/plots under `results/threshold/`.

## `arrangement_threshold_test.py`

Compares one ODMA resource arrangement against a dense global-codebook arrangement using the same payload, frame length, active-user loads, seeds, decoder, and threshold targets. This is an older paired dense-vs-ODMA threshold wrapper around `threshold_test.py`.

## `arrangement_sweep_threshold_test.py`

Runs the main multi-arrangement dense-vs-ODMA threshold sweeps used for HPC jobs. It accepts labelled arrangement specs such as `dense:2048:1` or `d512_b8:512:8`, checkpoints after every `(arrangement, K)` point, supports resume, optional bootstrap confidence intervals, and optional Polyanskiy-bound overlays.

## `plot_arrangement_sweep.py`

Provides plotting and bootstrap-confidence-interval helpers for `arrangement_sweep_threshold_test.py`. It is a helper module, not a standalone CLI script.

## `framework_odma_test.py`

Runs a framework-side inference sanity check for dense or ODMA presets. It verifies the known algebraic construction, runs oracle-K OMP over a grid of `K` and `Eb/N0` values, writes summary plots/JSON, and produces encoder morphology analysis for the representative framework encoder.

## `framework_equivalence_curve.py`

Checks exact equivalence between the legacy `src.scenario` dictionary and the new framework `(R, C, U, T)`
construction. For dense and/or ODMA presets, it asserts that both dictionaries match exactly and that a shared oracle-K
NNOMP decoder gives identical counts on the same observation. Default outputs go under
`results/framework_equivalence_odma/` and include Polyanskiy canonical/count/strict bound references plus empirical
required-Eb/N0 curves overlaid with those bounds.

## `framework_ccs_test.py`

Runs a direct CCS/tree-coded compressed sensing construction against the same global codebook represented through the
framework. It builds a shared section-level Gaussian sensing matrix, preceding-fragment random linear parity checks,
section-wise NNLS candidate lists, and root-wise tree stitching, then asserts exact direct/framework `Phi` equality and identical decoded counts before
writing Eb/N0/K comparison plots.
Default outputs go under `results/framework_equivalence_ccs/`; the dense baseline is included by default when using the
same `(B, n, K, Eb/N0, seeds)` grid. The required-Eb/N0 output is grid-threshold based, so use a fine enough
`--ebn0-grid` for meaningful curves.

## `framework_sectioned_refactor_test.py`

Certifies the scalable section-domain backend against the explicit global-message backend. It checks exact `L>1`
signal synthesis and adjoint reconstruction, then proves at `K_a=1` that the one-section Binomial D0 decoder has the same
layer logits, soft/hard counts, balanced loss, and parameter gradients as global Bernoulli D0. The sectioned D0 always
uses the exact `Binomial(K_a,1/N_l)` marginal count prior, so local collisions need no separate decoder branch. A
multi-section learning check verifies that this count-aware loss reaches every learned `C_l` and the decoder.
A separate `B=100,L=10,N_l=1024` construction
runs channel generation and one decoder layer with 10,240 local states and asserts that no `num_codewords`,
`msg_to_atom`, global count vector, or global codebook is present. This test deliberately isolates the physical and D0
layers; outer BP and full-message association are certified separately below.

## `framework_outer_code_test.py`

Certifies the procedural payload-to-path layer without an `M=2^B` table. It covers unrestricted identity splitting,
generic systematic sparse-linear checks modulo `2^J`, and cyclic triadic CCS-AMP checks; verifies modular
arithmetic, `Hx=0`, exact bit/path round trips, and corrupted-parity rejection; and proves exact signal equivalence to a
small explicit `M=256` framework encoder. A `B=100,J=10` case encodes batched messages into 14 bounded sections while
explicitly refusing global enumeration. BP/path association is not part of this particular test. The modular triadic
mapping is also checked against a known CCS-AMP parity example.

## `framework_sectioned_energy_test.py`

Certifies both energy modes. The exact mode places unit-norm local columns in mutually orthogonal subspaces, optionally
spreads them with an implicit fixed orthogonal mixer, and proves that every procedural message combination has unit
energy after projected training updates. The sampled overlapping-mode penalty remains differentiable but is explicitly
not treated as an all-message guarantee. It also checks a dense-free subsampled-Hadamard atom bank and constructs a
`B=128,J=16` physical encoder with 1,048,576 local states and no stored `d x 2^J` codebook. The corresponding
`build_default_scalable_setup()` uses `n=38400` unless overridden; its paper match is only the outer dimensions, not the
inner physical construction.

## `framework_outer_decoder_test.py`

Checks full-alphabet differentiable modular BP against exact exhaustive marginals on a tree, verifies gradients through
the combined D0, BP marginal, valid-path contrastive, and sampled-power losses, and exercises evaluation-only beam
association. Complete-path multiplicities are fitted for `B<=20`; the negligible-global-collision route returns unique
paths above that threshold while retaining local counts. A `B=128,J=16,L=16` test executes BP directly over all 65,536
symbols per section without top-list pruning.

## `framework_sectioned_learning.py`

Runs the complete scalable `L>1` learning path: procedural outer encoding, local physical synthesis, structured D0,
full-alphabet modular BP, and valid-path beam extraction. `--preset scale_smoke` executes the `B=128,J=16` dimensions
without an `M=2^B` object. `--preset laptop` is the longer CPU sanity run; it trains D0 and the exact-power local banks
first, freezes the encoder, then ramps in the outer marginal/path losses. Summaries report BP-assisted and D0-only PUPE
separately so outer BP is credited only when it helps.

## `framework_sectioned_bridge.py`

Runs the small-`B` causal bridge between jobs `021/022` and the scalable section-domain experiments. In `l1` mode it
keeps a dense, sparse-global, or ODMA codebook fixed, trains the old global Bernoulli D0, and requires the section
backend's explicit Bernoulli-compatibility mode to reproduce its logits, soft/hard counts, and PUPE on the same
multi-user observations. The preferred Binomial section prior is trained and reported separately. In `lgt` mode it
freezes one procedural `L>1` encoder, materialises its induced `Phi` only at small `B`, and compares materialised-global
D0, local D0 plus association, and local D0 plus BP plus association on paired batches. The identity outer-code row is a
labelled association-ambiguity control; its physical section count differs from the redundant triadic construction and
is not a one-factor BP ablation. Jobs `025` and `026` use this driver.

## `framework_sectioned_bridge_merge.py`

Combines returned job-`025/026` summaries across seeds, writes JSON/TSV tables including the exact `L=1` equivalence
errors, and plots all bridge routes on common `B=12,n=256` PUPE-versus-`Eb/N0` panels for each evaluated load.

## `framework_product_experiment.py`

Trains and evaluates the job-`021/022` L=1 dense, product, sparse-global, and ODMA families with D0, D1, or the
analytic effective-channel D2. Optional
bounded-memory sparsity diagnostics materialise `Phi` after evaluation but never its full Gram matrix. `--sparse-nested`
couples otherwise identically distributed sparse-global codebooks across support sizes for controlled density sweeps.
The same runner now accepts the four job-`028` support families. Their compact rule is generated separately, then
materialised only for the `B=14` common-decoder certification. `--learn-encoder --joint-train` jointly optimizes the
selected decoder and codeword amplitudes; generated sparse supports remain fixed and every column is re-normalized.
It also supports compact hash prototypes through `--encoder hash_prototype`. Epoch-based training uses a fixed
validation stream, patience five by default, and restores the best validation checkpoint including the epoch-zero
initialisation. D2 rows sample distinct messages because its Bernoulli state cannot represent multiplicity; the output
records this collision-free large-`B` approximation explicitly.

## `framework_candidate_decoder_test.py` and `framework_candidate_geometry_test.py`

Certify the candidate-local D3/D4 path. The checks prove exhaustive small-`B` D3 equals D2, generate only bounded
selected columns at `B=100`, expose candidate misses through recall/targets, and verify D4 is exactly D3 at its
zero-correction initialization. They also check real and complex nonorthogonal D2/D3 equivalence, decoder/amplitude
gradients, centred D4 corrections, and D4 permutation equivariance.

## `framework_decoder_ladder_learning.py`

Runs paired smoke or laptop-scale learning checks for D0--D4 on one fixed generated hash/prototype encoder. D0--D2 see
the full small-`B` alphabet; D3--D4 receive explicitly oracle-complete candidate lists, so their PUPE is conditional and
does not test candidate search. The laptop preset has a 200-epoch ceiling, patience ten, and restores the best state
including the untrained epoch-zero checkpoint.

## `framework_sparsity_diagnostics.py` and `framework_sparsity_diagnostics_test.py`

Measure exact support size, support/sign-pattern repetition, unit energy, row balance, sampled pair correlations, and
sampled active-set row occupancy. Optional bounded-size diagnostics add active Gram spectra and disjoint `K`-sum
separation without forming an `M x M` Gram matrix. The deterministic test checks the `s=1` real-unit-direction limit and
nesting across support sizes.

## `framework_hash_skeleton_test.py`

Certifies the job-`028` construction at small dimensions: exact support and energy, one row per table, GF(2) block and
stacked ranks, injective support tuples, shared amplitude draws, deterministic offline selection, procedural versus
materialised support equality, and encoder forward equality. It also checks that learning changes only allowed support
entries and that projection restores exact unit-column energy.

## `framework_hash_skeleton_merge.py`

Enforces the 36-row job-`028` manifest, paired D0/D1 construction and diagnostic equality, and required high-SNR cells.
It writes run/aggregate/construction tables and separate PUPE and geometry plots. An incomplete tree is rejected unless
explicitly marked diagnostic-only.

## `framework_prototype_amplitude_test.py` and `framework_early_stopping_test.py`

Certify nested binary projections, the unrestricted `J=B` endpoint, fixed/learned pairing, gradients only into `V`,
exact unit energy, implicit forward/adjoint equality, and selected-column generation at `B=100` without a global
message tensor. The stopping test checks the current patience-ten default, explicit historical patience-five runs,
epoch-zero candidacy, and best-state
restoration.

## `framework_prototype_amplitude_merge.py`

Requires all 48 job-`030` outputs, validates their training mode, early-stopping record, and energy invariant, then
writes per-run/aggregate tables plus PUPE-frontier and epochs-used plots.

## `framework_joint_learning_merge.py`

Enforces the 20-row job-`029` manifest, optionally loads the matching job-`028` controls, and writes direct
fixed-versus-joint PUPE and training-curve plots. Per-run tables retain tail loss change and initial/final geometry so a
performance difference is not reported without checking optimization behaviour.

## `framework_sparsity_sweep_merge.py`

Validates density-sweep manifest completion, averages the old high-SNR PUPE summary across seeds, and writes run,
aggregate, and codebook-diagnostic JSON/TSV outputs. Its performance plot uses the nonzero fraction `p=s/n` on a reversed
base-two log axis and overlays dense and ODMA controls. Job `027` uses this merger.

## `framework_sectioned_merge.py`

Merges a completed sectioned manifest result tree across seeds and writes a compact JSON/TSV table plus a paired-dot
plot comparing D0-only versus BP-assisted PUPE and initial versus trained performance.

## `ccs_bound_curve.py`

Runs an implicit paper-scale NNLS/tree CCS experiment without forming the `2^B` global dictionary. Its defaults match the
original paper's `B=75`, `N=22517`, `L=11`, `J=14` dimensions and physical real-AWGN Eb/N0 convention. Full NNLS and
the original `K_a+10` list rule are available. The current sensing matrix is Gaussian rather than BCH-derived, and the
default parity profile is uniform rather than the paper's load-dependent optimised profile; generated validation reports
surface both mismatches. A positive `--nnls-pool` enables a faster correlation-preselected approximation, but that mode is
not a paper-faithful NNLS reproduction.

## `ccs_amp_author_curve.py`

Runs the original factor-graph and AMP classes from a pinned checkout of the authors' `CCS-AMP-Code` repository. The
checkout is not vendored because upstream declares no software licence. The `paper_b128` preset matches the published
one-pass core dimensions (`B=128`, `n=38400`, 16-bit sections); the paper curve additionally used a two-pass SIC extension
whose empirical delta schedule is not present in the public code. The separately labelled `adapted_b100` preset uses a
Triadic10 graph with ten-bit sections and must not be compared directly with the paper's `B=128` points.

## Published receiver benchmark checks

`tests.polar_mapping_test` certifies the 034/033 contract, identical initialization, unit-energy parameterizations,
factorized matrix products and D2 geometry/gradient equivalence. `tests.polar_mapping_learning` runs fixed and learned
energy paths at smoke/B8-mini/B14-execution sizes; mixer training is retired. See [034](../jobs/034_polar_mapping/README.md).
The B100 check is procedural generation only; no tractable decoder is claimed.

`tests.polar_energy_geometry_test` checks the Report 8 moment/interference identities, analytic gradient, row balancing
and its failure conditions, known-K covariance, and a tight-frame counterexample. The read-only
`benchmarks.polar_energy_geometry` audit compares uniform/balanced/learned polar and fixed dense without new training.

### Polar decoder research

The exact/approximation algebra now feeds the active Report-10 harness described above. Implementations
cover REF and all thirteen families, with D2/ODMA controls. See the active harness above for finite variants and limitations.
[Report 7](../docs/reports/07_polar_decoding_from_posterior.pdf) contains exact Bayesian foundations;
[Report 9](../docs/reports/09_polar_bayesian_approximations.pdf) owns assumptions and error/cost derivations.

Use the [experiment bank](../docs/EXPERIMENT_BANK.md#exact-foundations) for historical exact modules E1–E8,
their questions, fixtures and algebra. The [parked-script index](../docs/EXPERIMENT_BANK.md#parked-approximation-scripts)
maps the pre-reset approximation drivers to their historical setups. These scripts are preserved without
carrying their branch rankings or assumptions into the new study. This index is not an instruction to rerun them.

The [exact log](../docs/logs/POLAR_DECODING_RESEARCH_LOG.md) retains deductions and computational limits;
the [approximation log](../docs/logs/POLAR_APPROXIMATION_LOG.md) records the reset and subsequent working algebra.

`uv run python -m tests.published_baselines_test -v` checks polar SCL against tiny exhaustive ML, CRC arithmetic,
native receiver execution, exact-energy invariants, CCS/author waveform equivalence (including both embedding options),
dynamic-CS ordering/operators, D0–D4 gradients, D2/full-list D3 equality, collision metrics and the new bound references.
Noiseless AMP is not assumed universally successful; the original CCS shared-constant-column failure is documented.

`tests.published_baselines_learning` runs the B=6 smoke/mini suite with native chains, matched learned receivers,
fixed/joint references and observation-only D3/D4 lists. It checks best-state restoration and writes learning/PUPE
plots. See [`job 032`](../jobs/032_published_baselines/README.md) for commands, budgets and interpretation limits.

`tests.published_comparison_manifest_test` verifies array coverage, frozen budgets, complete pilot selection and
native/learned profile matching. `tests.published_bounds_test` independently checks the Gallager equations, bound
components, collision enumeration and an exactly solved single-user example. The main plots show one achievable-error
upper bound, not an error floor. `--joint-ladder-only --preset mini` checks the six joint D2/D3/D4 paths.

`tests.published_native_resume_test` interrupts a native run across cell/batch boundaries, resumes it, checks exact
per-frame metric agreement and rejects changed source/configuration. Baseline tests also verify float32/float64 cache
operator and decoded-list equivalence. Job 032's separate checks array tests native ODMA/CCS budgets and dynamic-CS cost.

## Large-B algebraic query checks

`uv run python -m unittest tests.polar_projected_code_test tests.polar_conditional_projection_test tests.polar_local_syndrome_test tests.polar_pattern_evidence_test tests.polar_projection_extrinsic_test`
checks exact projection images/channels, conditional CRC cosets and original likelihoods, locally constrained error ordering and reconstruction, relaxed-code pattern evidence, and exact individual projection extrinsics against finite enumeration. These are algebra/implementation checks; the frozen capability outcomes and their limitations are in the experiment bank. No passing unit check establishes a receiver gain.

`uv run python -m unittest tests.polar_full_pattern_test tests.polar_count_cavity_test`
checks the IID outside-source category, finite count-objective moves, one-copy restoration with repeated messages, changing query contexts after a replacement, and complete small unknown-pattern receivers. Report9 BG distinguishes the exact category and physical identities from the Gaussian outside approximation and local count mode. The small receiver fixture is already solved by the baseline; fresh large-B improvement requires the separately frozen receiver comparisons.

`uv run python -m unittest tests.polar_complementary_cavity_test`
checks independent branch states, full candidate unions without count duplication, one final common-rollback count fit, repeated messages, and the stronger raw-query control. The fresh complementary receiver fails its specificity gate; finite correctness and already-paid bank unions do not reverse that result.

`uv run python -m unittest tests.polar_legacy_continuation_test`
checks actual native/progressive discovery provenance, distinct seen/fresh sets, new-ID readout triggers and repeated-copy continuation. This is the equal-query attribution control for the unchanged raw128 receiver's independent confirmation; passing finite checks does not determine either receiver's empirical gain.

`uv run python -m unittest tests.polar_count_feedback_registry_test tests.polar_count_feedback_test`
checks DEC-35 registration and its explicit partial-count contract, unchanged default dispatch, complete repeated-message receivers, exact byte-keyed SCL reuse and near-miss inputs, cross-pattern payload reconstruction, and separate terminal support completion. Exhaustive finite count-loss checks include repeated truth, while direct objective differences verify capacity-limited ranking. The final decision preserves cancellation counts but can add false outputs. The independently frozen fresh receiver and cost outcomes remain in the experiment bank.

`uv run python -m unittest tests.polar_fast_scl_test tests.polar_native_rate_zero_test`
checks rate-zero subtree classification, exhaustive small-code likelihoods, bounded-list ties and input validation, then the complete native-only wrapper on repeated messages and immutable caller geometry. The registered variant requires explicit query reuse and terminal completion. Its fresh16-frame cost/list-equivalence test is separate from finite correctness and does not prove universal floating tie equivalence.

`uv run python -m unittest tests.polar_persistent_count_test`
checks full-count factorials under lower bounds, all legal finite moves, release, chronological banks without future IDs, fixed query windows, the constrained first response before one-query release, common free reconciliation and count completion. Its scoped development gate can fail despite these mathematical and implementation checks passing.

`uv run python -m unittest tests.polar_repetition_scl_test tests.polar_native_repetition_test`
checks sole-last-free constituent classification, full-channel metrics, parent ancestry and stable branching, while explicitly retaining finite floating-order counterexamples. The native-only wrapper preserves repeated messages and caller inputs. The separately frozen saved-query and fresh receiver comparisons measure the scoped computation savings; passing these tests alone does not imply universal output equivalence or a complete-receiver improvement.

`uv run python -m unittest tests.polar_all_stage_repetition_test tests.polar_all_stage_receiver_test`
checks explicit rollback/continuation code factories, unchanged default constructors, the all-stage wrapper, immutable repeated-message scenarios and fresh-driver equivalence/cost gates. Ordered-list and complete-receiver agreement on the frozen fresh panel remain empirical results; finite list512 floating-order counterexamples are preserved.

`uv run python -m unittest tests.polar_progress_continuation_test tests.polar_progress_continuation_driver_test tests.polar_progress_receiver_test tests.polar_progress_confirmation_test`
checks the same-loop fourth-block trigger, intermediate swaps/removals, absorbing no-action sweeps, unchanged original prefix and private cache, complete repeated-message wrappers, all six whole-arm orders, and separate capability/reinvestment gates. The 96-frame positive development result reuses old contexts; the fresh complete confirmation is separate.

`uv run python -m unittest tests.polar_count_feedback_registry_test tests.polar_progress_continuation_test`
also verifies the registered `progress_extra_sweep=True` option with its tested native-repetition, memoization and terminal-completion profile. The unchanged default, unsupported combinations, repeated-message output, cancellation state and caller immutability are explicit. The fresh 128-frame performance–cost result is empirical and separate from these integration checks.

`uv run python -m unittest tests.polar_shortened_scl_test tests.polar_shortening_driver_test`
checks exact hard-coordinate prefix conditioning, exhaustive small CRC8 lists, original complete-metric restoration, the actual constant output coordinate, ties, invalid inputs and all fixed-context association/cost/gate plumbing. Its independently audited 2048-query test fails the repeated-discovery gate; finite algebra and cheap queries do not establish a receiver improvement.

`uv run python -m unittest tests.polar_count_growth_test tests.polar_count_growth_driver_test`
checks strict endpoint cancellation-count growth after the unchanged first-four policy, the sharp integer stopping bound, priority stops, count-neutral and temporary-growth paths, persistent exact cache, repeated-message wrapper and one terminal completion. Driver checks preserve all saved initialization inputs, archived reference and first-four metadata, paired costs and the frozen reused128 gates. These finite tests do not establish discovery or authorize a registered count-growth option.

`uv run python -m unittest tests.polar_count_growth_confirmation_test`
checks the separately frozen fresh128 comparison: independent complete wrappers, private caches, repeated-message recovery, both arm orders, full first-four metadata, literal capability gates and complete cost accounting. Missing or stale preflight stops before geometry generation. The independently audited reused128 gain is separate from this fresh protocol and from finite correctness.

`uv run python -m unittest tests.polar_rate_one_boundary_test tests.polar_rate_one_boundary_driver_test`
checks exact completed-node selection against exhaustive word enumeration, canonical floating heap order, parent constants and ancestry, full relaxed-prefix sums, helpful and harmful finite CRC examples, original metrics and paid union gates. All 2048 saved query outputs match the repetition128 control, so this fixed policy fails discovery despite its finite correctness and bounded computation.

`uv run python -m unittest tests.polar_parity_scl_test tests.polar_selected_parity_driver_test`
checks positive two-grade prefix sums against exact small enumeration, normalization and parent constants, rare parity mass, impossible branches, original metric restoration and full legal support. Driver checks cover every cached pattern occurrence, paid ordinary-plus-guided union costs and the separately frozen mechanism/competitive gates. Finite correctness does not establish noisy-query capability or a complete receiver gain.

`uv run python -m unittest tests.polar_maxlog_test`
compares min-plus prefix pruning against exhaustive future minima, full legal-word metrics, noiseless reconstruction and invalid inputs. Exact relaxed-energy algebra is not a probability or a discovery guarantee; the fixed saved-context proposal fails its repeated-discovery gate.

`uv run python -m unittest tests.polar_one_outside_test tests.polar_crc_tail_test`
checks exact scalar source mixtures and bank exclusion, the lost common-interferer dependence, chronological contexts, and legal CRC/polar suffix scoring with full parent metric constants. The source-only mixture fails its discovery gate. Legal-tail decoding has a conditional capability but no justified receiver integration after its parent-bound cost gate fails.

`uv run python -m unittest tests.polar_terminal_rescue_test`
checks independent query branches, prefix containment under larger budgets, common-bank reconciliation and count caps. The containment identity rejects the proposed bank-exclusive discovery gate before fresh frames; these tests do not establish a new receiver.

`uv run python -m unittest tests.polar_exterior_magnitude_test`
checks exact exterior folded-normal pattern laws, bank-aware conditional scalar channels, strict recipient-erasure invariance, positive inactive mass and full global-byte cache identity. The independently audited candidate test fails despite informative pattern weights in selected valid contexts; this is not a complete posterior or receiver improvement.

`uv run python -m unittest tests.polar_dynamic_schedule_test tests.polar_dynamic_schedule_driver_test`
checks current-residual selection only after actual count changes, visited-once block budgets, stable ties, count/call caps, gate concentration and saved/live serialization comparison. The full development gate fails despite a three-copy aggregate gain; its single-frame concentration and nine-copy regression are retained.

`uv run python -m unittest tests.polar_sectioned_test`
checks exhaustive rounded CRC-source normalizers, prefix conditionals, exact rational target masses, physical source means and repeated-message superposition for the separate sectioned encoder. Sampling still uses floating-point probabilities and explicit support checks. The fixed fresh 128-sample comparison and its failed advancement gate remain separate from these implementation checks and from original-encoder receiver evidence.

## `framework_ccs_amp_test.py`

Builds the authors' reduced `Triadic4(2)` CCS-AMP construction at `B=8`, extracts its exact seeded subsampled-Hadamard
inner operator, and represents the resulting global message dictionary with explicit framework components. It requires
machine-precision dictionary agreement and identical author-AMP estimates and decoded lists on shared observations.

## `ccs_amp_merge.py`

Merges per-load CCS-AMP author-code summaries produced in parallel by the HPC job into one required-Eb/N0 and PUPE plot.

## `framework_codebook_morphology.py`

Builds small explicit global codebooks for several framework-style families, including dense, slotted, ODMA, spreading, CCS, SPARC, and coded-pattern constructions. It does not run a decoder; it analyses codebook geometry through coherence, support overlap, row load, active-set conditioning, and related morphology plots.

## `framework_geometry_optimisation.py`

Runs decoder-free optimisation of framework codebook factors against global recovery-geometry objectives. It keeps the message plumbing fixed, learns `C` by default, optionally learns values on a fixed `R` mask, and writes before/after encoder analysis plus optimisation curves for AMP-style active-set Gram loss, VAMP-style spectral loss, or support-margin loss.

## `framework_geometry_decoder_eval.py`

Loads the `encoder_before.pt` and `encoder_after.pt` checkpoints from a geometry-optimisation run and evaluates them with the same sampled active messages and noise realisations. It reports paired before/after decoder metrics over an `Eb/N0` grid so geometry improvements can be checked against actual sparse-recovery performance.

## `framework_unrolled_decoder_test.py`

Trains the unrolled nonnegative ISTA decoder on a frozen dense or ODMA framework encoder. It compares the learned decoder against matched filtering and oracle-K NNOMP, writes a training summary and progress plot, and is mainly used to test whether the learned decoder is a credible training surrogate.

The fresh count-growth outcome and independent audit subsequently passed. The count-growth profile is exposed by the DEC-35 registry with `memoize=True, complete_support=True, native_repetition=True, progress_extra_sweep=True, count_growth=True`. Run `uv run python -m unittest tests.polar_count_feedback_registry_test tests.polar_count_growth_test tests.polar_count_growth_confirmation_test tests.polar_progress_receiver_test` for dispatch, finite count behavior and the driver contract.

`uv run python -m unittest tests.polar_folded_terminal_test tests.polar_terminal_query_test`
checks the one-slot coarsened likelihood by finite enumeration and verifies the terminal provider's eligibility, multiplicity-aware output and use of the original cancellation state. The fresh three-policy PBS confirmation and frozen gates are in the [Job 037 instructions](../jobs/037_polar_tractable/README.md#fresh-b100-terminal-confirmation).

`uv run python -m unittest tests.polar_deferred_readout_test tests.polar_deferred_readout_driver_test`
checks CRC syndromes from native polar partial sums, complete-word readout, ordered list and metric comparisons, and the matched timing gate. Whole-receiver timing for this provider is still open.
