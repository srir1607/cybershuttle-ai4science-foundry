---
title: "FourCastNet Initial-Condition Perturbation Ensemble on PACE-ICE"
subtitle: "Assignment 5: Research Proof of Concept"
author: "Sri Ravela (sravela6), Georgia Tech"
geometry: margin=1in
fontsize: 11pt
colorlinks: true
---

| | |
|---|---|
| GitHub repository | **[MANUAL INPUT 1: URL of your branch or PR containing this folder]** |
| Prior CyberShuttle contribution | [PR #48, FourCastNet 10-day Z500 rollout recipe](https://github.com/cyber-shuttle/cybershuttle-ai4science-foundry/pull/48) |
| Presentation recording (unlisted YouTube) | **[MANUAL INPUT 2: YouTube link]** |
| Collaboration | **[MANUAL INPUT 3: "None, individual work" or names of collaborators and what each of you did]** |

# 1. Research Objective

My earlier CyberShuttle contribution is a reproducible FourCastNet inference recipe for PACE-ICE. It loads the pretrained AFNO backbone from NVIDIA's demo bundle and rolls it forward 39 six-hour steps from the first state of the 2018 out-of-sample ERA5 file. It scores 20 channels against ERA5 with RMSE and ACC. Z500 ACC is 0.995 at 24 hours and 0.981 at 48 hours, and it first falls below 0.6 at 174 hours. At 192 hours it is 0.443, while the paper's control curve in its Figure 7(a) is near 0.71 by my reading of the figure. In my validation record I listed three possible causes: a single initial condition that happens to be a hard case, a difference between this checkpoint and the paper's, and a difference in how ACC is computed. I could test none of them, because the bundled evaluation file holds one 234-hour window.

This proof of concept tests the first cause as far as the available data allow, and adds a second question about the model's usefulness as an uncertainty tool. I perturb the initial state with seeded Gaussian noise and run ensembles at several amplitudes. The two questions are these.

1. **Sensitivity.** Does the spread of single-member Z500 ACC at 192 hours, across noise levels, include the paper's approximate 0.71? If it does, initial-state sensitivity is a plausible part of the explanation. If it does not, the gap needs another explanation, and the next experiment should target checkpoint and statistics pairing or the ACC computation.
2. **Calibration.** Is the ensemble spread comparable to the error of the ensemble mean? FourCastNet is deterministic and my noise is not flow-dependent, so I expect underdispersion (spread smaller than error), most strongly at small amplitudes. I state this as a hypothesis that the data can contradict.

The model is the FourCastNet AFNO backbone (NVlabs/FourCastNet, commit 93360c1) and the data are the ERA5 2018 file from the same demo bundle, so the scientific domain is medium-range global weather forecasting. The approach is useful because it turns a single-trajectory reproduction into a statement about how much that trajectory can be trusted, at the cost of a few GPU-hours. I anticipated four technical challenges. The noise amplitude is arbitrary, so I sweep it. One initial date limits what any result can say about the model in general. Each rollout holds about 6.6 GB of fields, so saving all members is impractical and statistics must be computed online. Upstream draws its noise without a seed, so reproducibility needs added seeding.

# 2. Implementation

The experiment lives in `experiments/fourcastnet-ic-ensemble/` of my branch (link above). I wrote four components and reused NVIDIA's code without modification.

`scripts/ensemble_inference.py` imports NVlabs `inference/inference.py` from its file path and calls its own `setup`, `autoregressive_inference` and `gaussian_perturb`. It adds a loop over members with the generator seeded to `1000 + member` before each one, and it keeps a running sum and sum of squares of the Z500 and T850 fields, so no member's fields are ever stored. For the first member of every run it recomputes RMSE and ACC independently and records the largest difference from upstream's own values. A noise level of 0 runs the unperturbed rollout.

`scripts/ens_stats.py` implements latitude-weighted RMSE and ACC with the same weights as upstream, plus ensemble spread (the square root of the area-weighted ensemble variance) and the spread to ensemble-mean-RMSE ratio with the standard finite-size correction factor $\sqrt{1+1/N}$. A reliable ensemble gives an adjusted ratio near 1.

`slurm/run_ensemble.sbatch` is a five-task array, one noise level per task: 0 (control, one member), then 0.01, 0.05, 0.1 and 0.3 in units of each channel's standard deviation, with 20 members each. `scripts/analyze_ensemble.py` checks the control against my earlier job, draws the figures and writes the summary tables. It refuses any result file marked synthetic.

# 3. Environment and Procedure

The environment is the one from PR #48: PACE-ICE with a Slurm GPU job on the `ice-gpu` partition (account `coc`), Python 3.10, torch 2.2.2+cu121, numpy 1.26.4, installed from `environment.yml` into the conda environment `fourcastnet-inference`, and the NVlabs FourCastNet clone pinned to commit `93360c1720a9f97aabf970689f21c9fad8737788`. The data and checkpoint come from the checksummed NVIDIA demo bundle (about 4 GB). The experiment adds no new dependency. The full command sequence is in the folder's `README.md`, and in short it is: patch `config/AFNO.yaml` once with `scripts/configure_paths.py`, submit `sbatch --account=<acct> slurm/run_ensemble.sbatch` from the experiment folder, copy back `outputs/` and `logs/`, and run `python scripts/analyze_ensemble.py`.

**[MANUAL INPUT 4: replace this bracket with the actual Slurm array job ID, the GPU model each task ran on (from the log header), and the date you ran it.]**

# 4. Experimental Evidence

## 4.1 Software tests (run before the cluster jobs)

I tested the code on a laptop without the model. `tests/test_ens_stats.py` checks the statistics against known answers: zero error and ACC of 1 for identical fields, ACC of -1 for opposite fields, a constant offset of 1 giving RMSE of exactly 1, agreement of the online mean and variance with numpy, and adjusted spread to skill ratios near 1 for a constructed reliable ensemble and below 0.5 for a constructed underdispersive one. `tests/test_pipeline_mock.py` replaces the model with a fake that returns arrays in upstream's layout at the real 720 by 1440 grid size, runs the full ensemble loop at three noise levels, confirms the internal cross-check differences are below 1e-9, saves the output, and runs the analysis script. It also confirms that the analysis refuses files marked synthetic without an explicit flag. All six tests passed. These tests show that the code runs and that the arithmetic is right. They are not experimental evidence about FourCastNet.

## 4.2 Control run versus the earlier result

**[MANUAL INPUT 5: paste the "Control vs job 6205007" line printed by `analyze_ensemble.py` (from `outputs/ensemble_summary.md`), and the two `Internal cross-check` lines. State whether the control passed. If it failed, report the differences and say what you think caused it, for example a different GPU type.]**

## 4.3 Spread of members and comparison with the paper

![Z500 ACC for each member (thin lines), the ensemble mean (thick line), the unperturbed control (dashed) and the approximate paper values (red dots).](outputs/ens_z500_acc_members.png)

**[MANUAL INPUT 6: paste the two tables from `outputs/ensemble_summary.md`: "ACC across members" (Z500 part only, leads 24, 120, 192 and 234 are enough) and "Is the paper's approximate Z500 ACC inside the member range?".]**

## 4.4 Spread and skill

![Left: ensemble-mean RMSE (solid) and spread (dashed) for Z500. Right: finite-size-adjusted spread to RMSE ratio.](outputs/ens_z500_spread_skill.png)

**[MANUAL INPUT 7: paste the Z500 rows of the spread/skill table at leads 72, 192 and 234 for every noise level. The T850 figures `outputs/ens_t850_*.png` and its table are optional here and can go in a short appendix.]**

## 4.5 Resources, logs and problems encountered

**[MANUAL INPUT 8: fill from `logs/` and `outputs/*.json`. Include per-task wall time, peak GPU memory (`peak_gpu_mem_MiB` in the JSON or the maximum in `logs/gpu_usage_*.csv`), seconds per member, and any errors or job failures with how you resolved them. Failures are valid evidence, so keep them in.]**

# 5. Observations and Next Steps

**[MANUAL INPUT 9: write 2 to 3 short paragraphs in your own words. Cover (a) whether 0.71 at 192 h lies inside the member range at each noise level and what that implies for the single-initial-condition explanation; (b) whether the adjusted spread to skill ratio is below 1 as hypothesized, and how it changes with noise level; (c) what surprised you. MANUAL_STEPS.md has a guide to reading each possible outcome.]**

Limitations that hold whatever the numbers show. There is one initial date, so the experiment says how sensitive this trajectory is to this kind of perturbation and nothing about average skill. The noise is spatially white and not flow-dependent, which an ensemble system would normally avoid. The amplitude is a free parameter. ERA5 initial states are better than operational analyses, so skill is optimistic. The paper values are approximate, read by eye from a figure.

Next steps for Assignment 6. If the paper's value lies outside every member range, I will test the remaining two explanations directly: confirm that the statistics files match the checkpoint release, and recompute ACC with the climatology the paper used. If it lies inside, I will obtain more ERA5 dates (the NVIDIA bundle holds only one 234-hour window) and run the same ensemble from several initial states to separate date-to-date variability from perturbation sensitivity. In either case I would replace white noise with perturbations drawn from a flow-dependent source, for example differences between ERA5 states at nearby times, and add CRPS as a proper ensemble score.

# 6. Presentation

The 3 to 5 minute recording is linked in the table at the top. It covers the model, the PR #48 workflow and its outputs, the technical observations including peer-review feedback, and the future direction above.
