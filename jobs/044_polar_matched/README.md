# Job 044 — matched 250-user ODMA–polar comparison

## Checkpoint — 30 November 2026

The local run is paused at 144 of 256 complete confirmation geometries (seeds 1144100–1144243). Every one has all four receivers at all 14 fixed energies. Six additional primary rows are saved for the next two seeds. The [checkpoint receipt](../../results/dec44_matched/pause_2026-11-30.json) records the source hashes, retained rows and a descriptive readout at the published 2.70 dB point. The independent energy crossings, calibration verdict and performance–cost claims await the full panel.

To resume this local panel, use the same working tree and results directory. In two terminals at the repository root run `uv run python jobs/044_polar_matched/local.py` and `uv run python jobs/044_polar_matched/local_tin.py`. Both validate existing rows and continue from the first missing work. After both exit successfully run `uv run python jobs/044_polar_matched/readback.py`. The v3 source bundle contains the HPC confirmation code. The later serial-cancellation diagnostic and final report renderer live in this working tree.

## What both radios do

A 100-bit report has an address into a public placement dictionary and a payload. The address tells a terminal which channel samples to use; the selected locations carry information themselves. The signs at those locations encode the rest of the report plus 16 CRC bits. Several terminals can use the same location or even the same pattern. The gateway sees their sum and noise; it knows the load and noise variance and must reconstruct complete reports. The CRC helps it decide which candidate packets to subtract before the next round.

| K250 transmitter | Job 043 | Özates Fig. 3 |
|---|---:|---:|
| Address bits / patterns | 13 / 8,192 | 14 / 16,384 |
| Payload bits / CRC bits | 87 / 16 | 86 / 16 |
| Active samples out of 30,000 | 512 | 256 |
| Polar input bits per coded bit | 103/512 | 102/256 |
| Packet energy | One for every report, chip amplitudes balanced | Three pattern-indexed powers, 0.64, 0.92 and 1.44 times average, equal-magnitude chips within a packet |

For two independently selected reports, the probability of sharing their full pattern is 1/P. At 250 users the expected number of pairs sharing a pattern falls from 3.80 to 1.90. Even distinct patterns overlap: the expected intersection of two independent supports falls from 8.74 to 2.18 samples. The shorter block carries nearly twice as many information-plus-CRC bits per active sample. Its stronger active chips and fewer overlaps come at the price of less redundancy. Power classes retain roughly unit average packet energy while allowing some reports to arrive stronger and help SIC start. These changes interact. An observed whole-system energy gap alone does not apportion it among the changes. The two receivers below use exactly the same transmitter, same iid reports and same complex observation. Pattern collisions and repeated reports are legal.

## Prospective comparison

Frozen before reading research trials. Primary load 250; published target 5% transmitted-user list membership misses at 2.70 dB. Secondary outcomes are missed copies, false copies, per-class misses, severe frames (at least half the users missed), mean and 95th percentile time including one geometry construction per receiver, and native list calls. Record arms on the same observation: the paper reconstruction with the complex-magnitude screen, its real-magnitude control, and the complete adapted DEC-38 using the real signal quadrature. Thermal quadrature samples carry no transmitted signal but can change the magnitude ranking. Report independently against both controls.

Scout on 12 independent geometries, seeds 1144000–1144011, common messages and standardized noise across energies. Start at 1.70, 2.70, 3.70 dB; for an unbracketed receiver extend once on the relevant side to 0.70 or 5.70. Take two bisections of each bracket using the union of requested energies. Freeze the independent confirmation grid from those scouts. Include 2.50, 2.70, 2.90 dB and the interpolated scouting crossing for each arm rounded to 0.05 dB, plus offsets of −0.15, 0 and +0.15 dB and its measured scout bracket. For an open crossing retain the observed edge and the adjacent measured energy. Use 256 fresh geometries (1144100–1144355) per confirmation energy, matched across arms and energies. Do not substitute scouting observations.

Bootstrap entire geometries across arms and energies (5,000 paired draws). Give crossing brackets, interpolated and grid-aware uncertainty, with open and nonmonotone cases explicit. Calibration tolerance is ±0.20 dB about the digitized published point; require the full interpolated 95% interval of the complex native crossing inside that band to call it reproduced, and report grid sensitivity. No statistical uncertainty from the authors is available. For a competitive energy claim require a lower 95% paired gain bound above zero against both native controls, native calibration, and disclose any cost increase. Separately report whether the point saving exceeds 0.10 dB and whether charged runtime stays within 2×. A cost-only result requires a measurable cost reduction and a prespecified noninferiority margin of 0.10 dB. Overlapping or censored intervals limit the conclusion. Diagnose baseline discrepancies from implementation evidence before considering another release.

The initial receiver hypothesis is that class-conditioned placement search and refitting using actual packet energies buy useful early cancellations. Check physical waveforms and exact small examples before the scout. Counts from supplied true patterns are restricted to implementation tests. HPC allocation or a partial panel is intermediate work. Final interpretation requires validating the returned complete actions, cost and pairing. [Original paper](https://spiral.imperial.ac.uk/server/api/core/bitstreams/284d4dc9-4e39-4086-a7eb-c50813dfe01a/content#page=4)

## Execution and readback

From the repository root, `uv run python -m unittest discover -s jobs/044_polar_matched` runs the physical, transfer, grid and analysis checks. `uv run python jobs/044_polar_matched/local.py` resumes the whole experiment on two workers. The coordinator waits for each complete scout stage before selecting the next grid. It then runs the 256 fresh geometries and calls the analysis. Use one local coordinator per result directory.

For PBS, extract the source bundle in a fresh directory, activate the project's locked environment with `uv sync --frozen`, and run `bash jobs/044_polar_matched/submit.sh` there. The script submits the four scout stages, confirmation and final merge with dependencies. Each array task handles one geometry across its assigned energy grid. Split local and cluster releases/results across different directories. The merge replays input hashes and uses the paired wall times on the machine population that ran the experiment.

The three receivers and their actions are stored together in each small per-seed, per-energy JSON. The independent confirmation summary is `results/dec44_matched/analysis.json`. Required energy is the first observed persistent downward 5% crossing; the analysis includes ambiguous and open crossings when forming intervals. One geometry, including its source and standardized noise, is the independent replication unit. The two native detectors have identical polar, CRC and cancellation code. Public settings and reconstruction choices are documented in the [paper audit](reference.md).

## Supplemental control and submission

The 32-geometry [first-placement diagnostic](placement_diagnostic.md) measures which reports reach the initial shortlist when the address, chip count and power levels are changed. A separate 16-geometry [native receiver control](tin_threshold.md) improved on the scalar variance approximation and qualified for the full-grid comparison. All primary receiver choices, samples and decisions above remain in force.

The complete v3 bundle is `results/dec44_delivery/odma044-source-v3.tar.gz`. From a fresh extracted directory with the locked environment, `bash jobs/044_polar_matched/submit.sh --with-tin` submits the primary study and the qualified control. For an already queued primary v2 run use `bash jobs/044_polar_matched/submit.sh --tin-after PRIMARY_MERGE_ID "$HOME/odma044-v2"` from the new v3 directory, or `--tin-complete "$HOME/odma044-v2"` after its successful merge. For the local study, run `local.py` and, when the saved supplemental pilot is complete, `local_tin.py`; the latter waits for each seed's paired confirmation rows and writes its own merge. The two merged summaries are `results/dec44_matched/analysis.json` and `results/dec44_matched/tin_confirm/analysis.json`.

After both merges, `uv run python jobs/044_polar_matched/readback.py` writes the matched comparison table and `matched_pupe.pdf` in the results directory. The plot shows each measured energy and, at the published point, the membership miss rate for each power class. The star is the digitized Figure 3 reference. Uncertainty in the required energies is reported in the table.
