## Summary

This pull request contains the research I did on top of my FourCastNet inference recipe. It is separate from the recipe PR (#48) and does not modify it. The recipe's Z500 ACC at 192 hours is 0.443, while the paper's control curve is near 0.71 by my reading of Figure 7(a). I tested possible explanations with the 2018 demo bundle on PACE-ICE (Tesla V100). The related issue is #24.

Everything is under `registry/models/climate/fourcastnet/ic-ensemble-research/`.

## Primary implementation files

| File | What it does |
|---|---|
| `scripts/ensemble_inference.py` | Seeded initial-condition ensemble around NVlabs `inference.py`, with online Z500 and T850 statistics |
| `scripts/ens_stats.py` | Latitude-weighted RMSE, ACC, spread and spread/skill ratio, matching upstream weights |
| `scripts/multi_ic_inference.py` | Unperturbed rollout from every usable start in the 2018 file |
| `scripts/a6_stats.py`, `scripts/a6_diagnostics.py` | ACC definition ablation, persistence baseline, statistics pairing check |
| `scripts/analyze_ensemble.py` | Control check, figures and tables for the ensemble runs |
| `slurm/run_ensemble.sbatch`, `slurm/run_a6.sbatch` | Slurm jobs, pinned to V100 with an early CUDA check |
| `tests/` | Statistics and mock-pipeline tests, no GPU needed |

## Where the results are

| What | Where |
|---|---|
| Ensemble tables and figures (Slurm job 7247582) | `outputs/ensemble_summary.md`, `outputs/*.png` |
| Start-time, ACC-definition and statistics checks | `outputs_a6/a6_summary.md`, `outputs_a6/*.png` |
| Slurm logs, GPU memory samples, the failed first array | `logs/` |
| Full write-up, dependencies, run instructions, limitations | `README.md` |

## Evidence of execution

The control run reproduces job 6205007 over all 40 steps (max ACC difference 4.96e-07, max RMSE difference 4.88e-07), and my statistics agree with upstream's torch functions to 1.0e-04 (Z500 RMSE) and 9.1e-08 (Z500 ACC). The ensembles ran as job 7247582 on a V100 (about 21 s per member, peak 10,470 MiB). The first array, 7246805, failed because an unpinned GPU request landed on AMD MI210 nodes. Its logs are kept in `logs/`.

## Findings and status

MANUAL INPUT: paste the 3 to 4 sentence findings summary here.

## Known limitations

There is one initial date and one 234-hour window, so these results say how sensitive this one trajectory is and nothing about FourCastNet's average skill. The paper values were read by eye from a figure. The README lists the limitations and the next experiments for a future contributor.
