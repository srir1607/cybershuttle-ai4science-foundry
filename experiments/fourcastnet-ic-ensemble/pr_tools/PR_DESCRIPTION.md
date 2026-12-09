## Summary

This pull request contains the research I did on top of my FourCastNet inference recipe. It is separate from the recipe PR (#48) and does not modify it. The recipe's Z500 ACC at 192 hours is 0.443, while the paper's control curve is near 0.71 by my reading of Figure 7(a). I tested possible explanations with the 2018 demo bundle on PACE-ICE (Tesla V100). The related issue is #24.

Everything is under `registry/models/climate/fourcastnet/ic-ensemble-research/`. The conda environment and the artifact download script come from PR #48 and are referenced by relative path under `../ice-v100-rollout/`, so those links resolve once that PR is merged.

## Primary implementation files

| File | What it does |
|---|---|
| `scripts/ensemble_inference.py` | Seeded initial-condition ensemble around NVlabs `inference.py`, with online Z500 and T850 statistics |
| `scripts/ens_stats.py` | Latitude-weighted RMSE, ACC, spread and spread/skill ratio, matching upstream weights |
| `scripts/multi_ic_inference.py` | Unperturbed rollout from every usable start in the 2018 file |
| `scripts/a6_stats.py`, `scripts/a6_diagnostics.py` | ACC definition ablation, persistence baseline, statistics pairing check |
| `scripts/a6_shift_test.py` | Channel 15 re-normalization test (E4) |
| `scripts/analyze_ensemble.py` | Control check, figures and tables for the ensemble runs |
| `slurm/run_ensemble.sbatch`, `slurm/run_a6.sbatch`, `slurm/run_a6_shift.sbatch` | Slurm jobs, pinned to V100 with an early CUDA check |
| `tests/` | Statistics and mock-pipeline tests, no GPU needed |

## Where the results are

| What | Where |
|---|---|
| Ensemble tables and figures (Slurm job 7247582) | `outputs/ensemble_summary.md`, `outputs/*.png` |
| Start-time, ACC-definition and statistics checks (E1 to E3) | `outputs_a6/a6_summary.md`, `outputs_a6/a6_acc_by_start.png`, `outputs_a6/a6_acc_definitions.png` |
| Channel 15 re-normalization test (E4) | `outputs_a6/a6_shift_summary.md`, `outputs_a6/a6_shift.png` |
| Slurm logs, GPU memory samples, the failed first array | `logs/` |
| Full write-up, dependencies, run instructions, limitations | `README.md` |

## Evidence of execution

The control run reproduces job 6205007 over all 40 steps (max ACC difference 4.96e-07, max RMSE difference 4.88e-07), and my statistics agree with upstream's torch functions to 1.0e-04 (Z500 RMSE) and 9.1e-08 (Z500 ACC). The ensembles ran as job 7247582 on a V100 (about 21 s per member, peak 10,470 MiB). The multi-start run (E1 to E3) is job 7655329 and E4 is job 7656152, both on a Tesla V100-PCIE-16GB, and the E4 control reproduces the multi-start run exactly. The first array, 7246805, failed because an unpinned GPU request landed on AMD MI210 nodes. Its logs are kept in `logs/`.

## Findings and status

Z500 ACC at 192 hours is 0.443 from the first start of the 2018 file. Across 8 starts that can reach 192 hours the mean is 0.540 and the best is 0.648, so the start explains part of the gap to the paper's approximate 0.71 and not all of it. Seeded noise in the initial state, four ACC definitions and a re-normalization of the one input channel whose statistics disagree with the data (channel 15) do not close the gap. That channel is built into the released weights, since any shift I tried removes the forecast skill. The gap is still unexplained, and the main untested cause is averaging over many dates and seasons, which needs more ERA5 data than the demo bundle holds.

## Known limitations

There is one initial date and one 234-hour window, so these results say how sensitive this one trajectory is and nothing about FourCastNet's average skill. The paper values were read by eye from a figure. The README lists the limitations and the next experiments for a future contributor.
