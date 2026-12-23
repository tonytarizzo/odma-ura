# Research guide

| Looking for | Start here |
|---|---|
| Current assumptions, conclusions and gaps | [Current state](CURRENT_STATE.md) |
| Current tasks and deferred ideas | [Research tasks](TODO.md) |
| Findings and limits by direction | [Rayleigh arrays](../jobs/054_fading/array.md#research-map) · [Unit gains](../jobs/051_stalls/contributions.tex) |
| The original list of open questions | [Unknown-load study design](explorations/unknown_load/README.md#what-to-fix-and-what-to-open) |
| Experiments, configurations and reproduction | [Experiment bank](EXPERIMENT_BANK.md) and the README beside each job |
| Detailed history and corrections | [Tractability log](logs/POLAR_TRACTABILITY_LOG.md) |

## Keeping the record current

At the end of each research pass, update the handover, experiment bank and task list together. Replace stale conclusions, cut repetition and keep the existing format.

- Keep decisions and assumptions in the handover. Put results and commands beside the job and link them once from the bank.
- In [TODO.md](TODO.md), use only **To do** and **Later**. Write one short action per bullet on one source line. Move or remove it when priorities change or the work is complete.

## Mathematical references

[Polar ODMA from first principles](../output/pdf/polar-odma-guide.pdf) ([LaTeX](../output/pdf/polar-odma-guide.tex)) explains the receivers through Job 058, their assumptions and derivations, and how to replay one complete frame.

| Report | What to use it for |
|---|---|
| [7. Exact Bayesian decoding](reports/07_polar_decoding_from_posterior.pdf) ([source](reports/07_polar_decoding_from_posterior.tex)) | The physical model, exact posterior, multiplicity-aware loss, Bayes count decision and exact computational resources. |
| [8. Encoder geometry](reports/08_polar_energy_geometry.pdf) ([source](reports/08_polar_energy_geometry.tex)) | Energy balancing, the selected six-bit repair, finite comparisons and the larger-generator boundary. |
| [9. Approximation and tractability algebra](reports/09_polar_bayesian_approximations.pdf) ([source](reports/09_polar_bayesian_approximations.tex)) | The full lettered observations, including exact identities, approximations, procedural operations, their assumptions and costs. The original A–T material is retained; U–BM cover later tractability observations. BK–BM derive serial chip weighting, collision reconstruction and the shared-constituent challenge. |
| [10. Decoder catalogue](reports/10_polar_decoder_designs.pdf) ([source](reports/10_polar_decoder_designs.tex)) | REF, DEC-01–39 and complete diagnostic variants, with tables mapping decoders to Report 9's lettered observations. Results and experiment contracts remain in the experiment bank. |


The earlier [Report 11](archive/polar_reference/11_tractable_polar_decoding_full_2026-11-03.pdf) ([source](archive/polar_reference/11_tractable_polar_decoding_full_2026-11-03.tex)) is archived. Its algebra now appears in Report 9 and its decoder variants in Report 10; its experiment history remains available.

The exact, approximation and decoder-design logs are historical working records: [exact foundations](logs/POLAR_DECODING_RESEARCH_LOG.md), [approximation algebra](logs/POLAR_APPROXIMATION_LOG.md), and [decoder design](logs/POLAR_DECODER_DESIGN_LOG.md). Their dated directions describe the stage when they were written. The later [tractability log](logs/POLAR_TRACTABILITY_LOG.md) records subsequent evidence and decisions.

The [Job 035 harness](../jobs/035_polar_decoders/README.md) contains finite decoder variants and controls. [Job 036](../jobs/036_polar_combinations/README.md) adds explicit-alphabet combinations; [Job 037](../jobs/037_polar_tractable/README.md) evaluates procedural variants; and Job 038 compares encoder choices under matched D2 calibration. The [exact report](reports/07_polar_decoding_from_posterior.tex) explains the corrected count metric and historical-score boundary. No small-payload or K=1/2 execution result establishes useful B100 multiuser recovery.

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

[Results 03](../results/03_results.md) covers jobs 001–017. [Results 04](../results/04_results.md) covers the early framework and sectioned experiments. The [conditioned-inference brief](archive/conditioned_inference_brief.md) records a historical proposal. Scheduler credentials and machine-specific notes remain local.
