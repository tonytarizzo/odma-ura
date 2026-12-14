# Research documentation

Start with the [current state](CURRENT_STATE.md) for the fixed problem, latest evidence and suggested research decision. The [experiment bank](EXPERIMENT_BANK.md) maps questions to configurations, reproducible commands and results. The dated [tractability log](logs/POLAR_TRACTABILITY_LOG.md) records the investigation as it happened; older entries can contain superseded plans.

At research checkpoints, review recent additions for clarity, concision and consistency with the existing report structure. Keep derivations in Report 9, implemented receiver roles in Report 10, detailed runs in the experiment bank, and brief decisions in the log. Remove obsolete temporary files and unused implementations while preserving evidence needed to interpret retained results.

| Report | What to use it for |
|---|---|
| [7. Exact Bayesian decoding](reports/07_polar_decoding_from_posterior.pdf) ([source](reports/07_polar_decoding_from_posterior.tex)) | The physical model, exact posterior, multiplicity-aware loss, Bayes count decision and exact computational resources. |
| [8. Encoder geometry](reports/08_polar_energy_geometry.pdf) ([source](reports/08_polar_energy_geometry.tex)) | Energy balancing, the selected six-bit repair, finite comparisons and the larger-generator boundary. |
| [9. Approximation and tractability algebra](reports/09_polar_bayesian_approximations.pdf) ([source](reports/09_polar_bayesian_approximations.tex)) | The full lettered observations, including exact identities, approximations, procedural operations, their assumptions and costs. The original A–T material is retained; U–BM cover later tractability observations. BK–BM derive serial chip weighting, collision reconstruction and the shared-constituent challenge. |
| [10. Decoder catalogue](reports/10_polar_decoder_designs.pdf) ([source](reports/10_polar_decoder_designs.tex)) | REF, DEC-01–39 and complete diagnostic variants, with tables mapping decoders to Report 9's lettered observations. Results and experiment contracts remain in the experiment bank. |


The earlier [Report 11](archive/polar_reference/11_tractable_polar_decoding_full_2026-11-03.pdf) ([source](archive/polar_reference/11_tractable_polar_decoding_full_2026-11-03.tex)) is archived. Its algebra now appears in Report 9 and its decoder variants in Report 10; its experiment history remains available.

The exact, approximation and decoder-design logs are historical working records: [exact foundations](logs/POLAR_DECODING_RESEARCH_LOG.md), [approximation algebra](logs/POLAR_APPROXIMATION_LOG.md), and [decoder design](logs/POLAR_DECODER_DESIGN_LOG.md). Their dated directions describe the stage when they were written. The later [tractability log](logs/POLAR_TRACTABILITY_LOG.md) records subsequent evidence and decisions.

The [Job 035 harness](../jobs/035_polar_decoders/README.md) contains finite decoder variants and controls. [Job 036](../jobs/036_polar_combinations/README.md) adds explicit-alphabet combinations; [Job 037](../jobs/037_polar_tractable/README.md) evaluates procedural variants; and Job 038 compares encoder choices under matched D2 calibration. The [exact report](reports/07_polar_decoding_from_posterior.tex) explains the corrected count metric and historical-score boundary. No small-payload or K=1/2 execution result establishes useful B100 multiuser recovery.

The completed [B100 cancellation rollback study](EXPERIMENT_BANK.md#b100-cancellation-rollback-and-wider-polar-lists) adds independent K100 performance evidence at 0.5 dB on balanced synthetic banks. It records the selected bounded receiver, wider-list controls, candidate-coverage limits and the separate publication-comparison boundary.

The later [large-B confirmation](CURRENT_STATE.md#overarching-large-b-investigation-independently-confirmed-receiver-improvement) establishes a bounded original-encoder improvement: 115→79 misses in 3200 transmitted copies at about 22% extra time versus rollback, with independent readout-feedback controls and complete audits. Report 9 BG and Report 10 retain the concentration of gains in a deep stall, ordinary-frame regressions and remaining discovery/readout limits; earlier failed gates are unchanged.

That receiver is now [DEC-35](CURRENT_STATE.md#dec-35-continuation-verified-computation-and-count-decision-improvements). A further fresh panel verifies exact query reuse with 3.5% lower complete-receiver time and identical decisions. Optional terminal support completion saves three additional copies while increasing false outputs; the separate tradeoff, DEC-14 comparison and four published receiver architectures are documented explicitly.

## Earlier technical history

| Report | Scope |
|---|---|
| [1. Initial ODMA decoding](reports/01_initial_odma_decoding.pdf) | Signal model, BP/EP and the transition to global recovery. |
| [2. Support-recovery bottleneck](reports/02_support_recovery_bottleneck.pdf) | Global posterior, classical decoders and dense/ODMA oracle-support evidence. |
| [3. Factorised encoder framework](reports/03_factorised_encoder_framework.pdf) | Explicit M=2^B algebra, implicit operators, gradients and jobs 018–022. |
| [4. Sectioned framework](reports/04_scalable_sectioned_framework.pdf) | Outer code, energy, local inference, association and jobs 023–026 failures. |
| [5. Generated sparse codebooks](reports/05_hash_skeleton_generator.pdf) | Hash supports, coordinate amplitudes and the original 031 design. |
| [6. Decoder ladder](reports/06_decoder_ladder.pdf) | D0–D4, uncertainty approximations and the candidate-search boundary. |

Reports 1–6 retain their historical assumptions and proposed experiments. Report 7 replaced the old D2-first
report on 11 October; Report 8 followed Job 034. The September restoration recovered derivations from retained
code/ledgers/passages, not byte-for-byte original documents. Each numbered report has adjacent LaTeX source
in `reports/` and uses the shared `report_style.tex`.

Detailed evidence remains in [Results 03](../results/03_results.md) (jobs 001–017),
[Results 04](../results/04_results.md) (framework/sectioned/hash studies), individual job READMEs/manifests and
the local [HPC notes](../jobs/README.md). The [conditioned-inference brief](archive/conditioned_inference_brief.md)
is a historical proposal. Older research is retained for reproduction, without competing current plans.

The 15–16 October cleanup consolidated overlapping companions, separated exact and approximate reports,
and reset the approximation study to algebra. Historical scripts, codebooks and existing outputs are unchanged;
pre-reset approximation drivers have a short parked index in the experiment bank.
