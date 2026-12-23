# Job 059 · Confirmation of the 058 service choices

One PBS array and a dependent integrity check. The receivers and public transmitters come from [058](../058_capacity/findings.md). A device never sees realised load or noise. Measured load determines the evaluation grid only. No link adaptation, new fitting or per-frame selection between power tables.

| Question | Paired measurements |
|---|---|
| Do both eight-antenna policies transfer? | Fill missing adaptive wide and equal points at 10–300 on exactly the 057/058 frames. Reuse both 320 points and the equal 100/200 points. Check silence and a singleton separately. |
| Does the 320-device trade-off replicate? | Compare equal and wide on 24 new books, with a common energy grid. Keep this panel separate from the deployment curve. |
| Which part of adaptive search helps? | On the 057 wide ablation frames, compare the original receiver, profile scoring with ordering and caching, and selective two-direction search. Also widen every eligible round around 10% to assess cost. |
| Does the forecast rank designs correctly? | At 200 and 320 use 16 new installations per service. Compare the previous split to the asymmetric proposal. Four antennas use adaptive search for both. The 128-bit system keeps its 512-sign receiver and adds the previous four powers at 320. |
| Where does the Gaussian choice change? | Half spread at 10 and 50 against 058, equal and half against the 512-sign design with and without restart at 175, half against archived full at 225. |

At 320, test the predictions that wide needs less energy at 10% and equal needs less at 2%. Report both margins even if their signs change. For the Gaussian study use 5% membership misses, also checking 5% copies missed and 2% false returns separately. For fading use the mean of per-frame missed plus false fractions. Report severe failures, false returns and runtime alongside interpolated thresholds. Leave open thresholds open. The always-wide search is a 10% diagnostic.

## Running on PBS

From the repository root on the cluster with the existing environment, use the wrapper once. No prior results are needed on the cluster. The array has 194 uncapped single-CPU tasks, 8 GB and a two-hour limit per task. The planning estimate is 38.5 CPU hours. The checker validates the expected 404 records and 5,248 complete decisions. Logs stay under the result directory. Resubmitting the same release skips validated records.

```bash
git pull --ff-only origin main
bash jobs/059_confirmation/curves.sh submit
```

After completion run locally with the earlier archives in place.

```bash
rsync -avP --exclude logs/ at5424@login.cx3.hpc.ic.ac.uk:/rds/general/user/at5424/home/odma-ura/results/dec59_confirmation/cluster/ results/dec59_confirmation/cluster/
bash jobs/059_confirmation/curves.sh merge
```

`plan` prints the release and design cells. `audit` validates paired controls before any new outputs exist. `check` verifies only the returned array. `merge` rescans the array, joins full decisions by public book and draw, and writes nodes, thresholds and paired savings under the release's `analysis/` directory using 2,000 whole-book resamples. A positive saving favours the candidate. The 320 deployment row comes entirely from prior runs. Use `peak8` for independent confirmation. The 24 ladder frames share eight books.

For a reduced end-to-end check use `bash jobs/059_confirmation/curves.sh smoke` and `uv run --no-sync python -m unittest discover -s jobs/059_confirmation`. No submission occurs in either check.
