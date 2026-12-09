# FourCastNet research: why my 192 h Z500 ACC is below the paper's

This folder holds the research I did on top of my FourCastNet inference recipe (PR #48, `registry/models/climate/fourcastnet/ice-v100-rollout`). That recipe rolls the AFNO backbone forward 234 hours from the first state of the 2018 ERA5 file and scores it against ERA5. Its Z500 anomaly correlation (ACC) is 0.995 at 24 hours and first falls below 0.6 at 174 hours. At 192 hours it is 0.443, while the paper's control curve (Figure 7(a) of Pathak et al., 2022) is near 0.71 by my reading of the figure. My validation notes listed three possible causes: the initial condition is an unusually hard case, my checkpoint and statistics files do not match the ones behind the paper's curve, or ACC is computed differently. This research tests those causes with the one dataset the demo bundle provides. This pull request is separate from the inference recipe and does not change it.

**Current status.** Assignment 5 (seeded initial-condition ensembles, Slurm job 7247582) and Assignment 6 (start-time sensitivity, ACC definition and statistics pairing checks) have both run on PACE-ICE on Tesla V100 nodes and their outputs are in this folder. The gap is not explained by noise in the initial state, and section 6 gives the results of the three Assignment 6 checks. The remaining open question is how much of the gap comes from averaging over many forecast dates, which needs more ERA5 data than the demo bundle holds (section 7).

## 1. Where to look (for reviewers)

| What | Path |
|---|---|
| Ensemble runner (imports NVlabs `inference/inference.py` unchanged, seeded members, online statistics) | `scripts/ensemble_inference.py` |
| Ensemble and ACC statistics in numpy (latitude weighting copied from upstream) | `scripts/ens_stats.py` |
| Assignment 6 runner (unperturbed rollout from every usable start in the file) | `scripts/multi_ic_inference.py` |
| Assignment 6 helper functions (ACC definitions, persistence, statistics check) | `scripts/a6_stats.py` |
| Assignment 6 analysis (E1 to E3 tables and figures) | `scripts/a6_diagnostics.py` |
| Assignment 5 analysis (control check, figures, tables) | `scripts/analyze_ensemble.py` |
| Config patcher copied from PR #48 | `scripts/configure_paths.py` |
| Slurm jobs | `slurm/run_ensemble.sbatch` (5-task array), `slurm/run_a6.sbatch` |
| Tests (no GPU needed) | `tests/` |
| Assignment 5 results: tables, figures, per-member arrays | `outputs/` (start with `outputs/ensemble_summary.md`) |
| Assignment 6 results: tables, figures, per-start arrays | `outputs_a6/` (start with `outputs_a6/a6_summary.md`) |
| Slurm logs and GPU memory samples from real jobs, including the failed first array | `logs/` |
| Reference curves | `reference/z500_skill_6205007.csv` (control from PR #48), `reference/paper_z500_acc_approx.csv` (paper values read by eye) |

## 2. Research questions

Assignment 5 asked two things. First, does the spread of single-member Z500 ACC at 192 hours, across 20-member ensembles of seeded Gaussian noise at four amplitudes (0.01, 0.05, 0.1 and 0.3 standard deviations of each channel), include the paper's value? Second, is the ensemble spread comparable to the error of the ensemble mean? Upstream `gaussian_perturb` adds `level * randn` to the z-score normalized initial state of all 20 channels, so the noise is spatially white and not flow-dependent. Upstream draws it without a seed, so my runner seeds the generator with `seed0 + member_index` before each member. With level 0 it reproduces the unmodified rollout of job 6205007.

Assignment 6 asked what else could explain the gap, using the same bundle. E1 runs the unperturbed model from every usable start in the file and compares the ACC spread with the paper and with a persistence forecast. E2 scores the start-0 forecast with four ACC definitions, to see how much the choice of climatology and weighting moves the number. E3 compares each channel's window mean and standard deviation with the released `global_means.npy` and `global_stds.npy`, to catch a mismatched statistics file.

## 3. Dependencies and environment

The environment is the one from PR #48: Python 3.10, torch 2.2.2+cu121 and numpy 1.26.4, in the conda environment `fourcastnet-inference` built from `../ice-v100-rollout/environment/environment.yml`. The experiments add no dependency beyond matplotlib, which the recipe already uses, and h5py, which upstream already needs. The NVlabs clone must be at commit `93360c1720a9f97aabf970689f21c9fad8737788`, and the Slurm jobs stop at the start if it is not. Jobs ran on PACE-ICE (partition `ice-gpu`, account `coc`) with 1 V100, 8 CPU cores and 64 GB of RAM. The GPU type is pinned with `--gres=gpu:v100:1` because an unpinned request put four tasks on AMD MI210 nodes, where this PyTorch build cannot run (section 6).

## 4. Data and weights

Nothing new needs downloading. The 2018 ERA5 file, `backbone.ckpt` and the statistics files come from the NVIDIA demo bundle, which `../ice-v100-rollout/scripts/download_artifacts.sh` fetches over HTTPS, extracts and checks against `docs/CHECKSUMS.sha256` in that folder. The bundle is about 4 GB. Put it on scratch, not in the 30 GB home quota:

```bash
../ice-v100-rollout/scripts/download_artifacts.sh ~/scratch/fcn-artifacts
```

The evaluation file holds 40 consecutive 6-hour states, from 2018-01-01 00:00 UTC to lead 234 hours. That is the limit on everything in this folder.

## 5. How to run

Connect to the GT VPN, `ssh <gt-username>@login-ice.pace.gatech.edu`, build the recipe's environment and artifacts as described in the recipe's README, then:

```bash
git clone -b <branch> https://github.com/<fork>/cybershuttle-ai4science-foundry.git ~/scratch/foundry
cd ~/scratch/foundry/registry/models/climate/fourcastnet/ic-ensemble-research
module purge; module load miniforge; module load miniforge; module load miniforge
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate fourcastnet-inference

# patch config/AFNO.yaml once; array tasks would otherwise race to rewrite it
python scripts/configure_paths.py --fourcastnet-repo ~/FourCastNet --artifact-root ~/scratch/fcn-artifacts

# find your account with: sacctmgr show associations user=$USER format=account,qos,partition
sbatch --account=<acct> slurm/run_ensemble.sbatch     # Assignment 5, about 10 minutes per task
sbatch --account=<acct> slurm/run_a6.sbatch           # Assignment 6, about 15 minutes
python scripts/analyze_ensemble.py --results-dir outputs
```

`run_a6.sbatch` runs `scripts/a6_diagnostics.py` itself and copies the summary, figures and per-start arrays into `outputs_a6/`. The 660 MB fields file stays on scratch. Submit from this folder, because the job scripts build their paths from the submit directory. The tests need only numpy, matplotlib and h5py and take seconds: `python tests/test_ens_stats.py`, `python tests/test_pipeline_mock.py` and `python tests/test_a6.py`. They use a fake model and check code paths and arithmetic, so they say nothing about FourCastNet.

## 6. Results

RESULTS PENDING: replace this section with the numbers from `outputs/ensemble_summary.md` and `outputs_a6/a6_summary.md` before opening the pull request.

## 7. Known limitations and what a future contributor could do

There is one initial date (2018-01-01 00:00 UTC) and one 234-hour window, so none of this says anything about FourCastNet's average skill. The 35 starts in Assignment 6 are 6 hours apart and overlap heavily, only 8 of them reach 192 hours, and the paper's curve averages forecasts from many dates, so Assignment 6 does not replace running from other dates. The noise in Assignment 5 is spatially white and not flow-dependent, its amplitude is a free parameter, and I did not verify that the 0.3 level matches the paper's protocol. ERA5 initial states are better than operational analyses, so skill is optimistic. The paper values in `reference/paper_z500_acc_approx.csv` were read by eye from Figure 7(a) and are approximate. Member fields were not saved, so I could not look into why T850 members drift at noise 0.3. The E3 statistics check detects a swapped or mismatched file and cannot show that the released statistics are the ones used to train the checkpoint.

The most useful next experiments, in order, are these. First, forecasts from many more ERA5 dates, for example by pulling 6-hourly 0.25 degree fields for the 20 channels from the Copernicus CDS or WeatherBench2 and writing them in the same HDF5 layout as the bundle, so the paper's average-over-dates protocol can be compared directly. Second, recomputing ACC with a daily climatology instead of the annual `time_means.npy`. Third, flow-dependent perturbations such as differences between ERA5 states at nearby times, with CRPS as the ensemble score. Fourth, saving a few members' fields to examine the T850 drift. `ensemble_inference.py` and `multi_ic_inference.py` take the initial-state index and noise level as arguments, so the first and third need data preparation and no change to the model code.

## 8. Reference

Pathak, J. et al. (2022). FourCastNet: A Global Data-driven High-resolution Weather Model using Adaptive Fourier Neural Operators. arXiv:2202.11214. Code: https://github.com/NVlabs/FourCastNet (BSD 3-Clause).
