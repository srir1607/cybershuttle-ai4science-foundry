# FourCastNet initial-condition perturbation ensemble on PACE-ICE

This folder extends my FourCastNet inference recipe (PR #48, `registry/models/climate/fourcastnet/ice-v100-rollout`) with one experiment. That recipe rolls the AFNO backbone forward 234 hours from a single ERA5 state and scores it against ERA5. Its Z500 anomaly correlation (ACC) at 192 hours is 0.44, while the paper's control curve sits near 0.71 by my reading of its figure. I could not tell whether that gap comes from the single initial condition, because the demo bundle only holds one 234-hour window. Here I perturb the initial state with seeded Gaussian noise, run ensembles at several noise amplitudes, and ask two questions. Does the paper's value fall inside the spread of my members at 192 hours? And is the ensemble spread calibrated against the ensemble-mean error?

Status: the code is written and its plumbing is tested on synthetic data (see `tests/`). Results from PACE-ICE are in `outputs/` once the jobs below have been run. `REPORT.md` holds the write-up.

## 1. What is in this folder

| Path | Purpose |
|---|---|
| `scripts/ensemble_inference.py` | Imports NVlabs `inference/inference.py` unchanged and runs N seeded perturbed rollouts. Keeps online ensemble statistics for Z500 and T850 so the 3.3 GB per-member arrays are never saved. |
| `scripts/ens_stats.py` | Numpy latitude-weighted RMSE, ACC, spread, and spread/skill ratios, mirroring the upstream weighting. |
| `scripts/analyze_ensemble.py` | Control check against job 6205007, figures, and summary tables. Refuses files marked synthetic unless told otherwise. |
| `scripts/configure_paths.py` | Copy of the config patcher from PR #48. Run once on the login node. |
| `slurm/run_ensemble.sbatch` | Slurm array, one noise level per task: 0 (control, 1 member), 0.01, 0.05, 0.1 and 0.3 (20 members each). |
| `reference/z500_skill_6205007.csv` | The unperturbed Z500 skill curve from PR #48, used as the control reference. |
| `reference/paper_z500_acc_approx.csv` | Four approximate points I read by eye from Figure 7(a) of Pathak et al. (2022). Re-check them against the paper. |
| `tests/` | Unit tests for the statistics and a mock-model test of the whole pipeline. |
| `outputs/`, `logs/` | Results and Slurm logs from real runs. |
| `REPORT.md`, `PRESENTATION_SCRIPT.md` | Report source and presentation outline. |

## 2. How the noise is applied

Upstream `gaussian_perturb` adds `level * randn` to the z-score normalized initial state of all 20 channels, so `level` is in units of each channel's standard deviation. The noise is spatially white and independent per channel. It is not flow-dependent, which is a known simplification. The repository's own `perturbations` config block uses level 0.3, and I include 0.3 in the sweep for that reason. I did not verify that this matches the protocol of the paper's ensemble. Upstream draws the noise without a seed, so my script seeds the generator with `seed0 + member_index` before each member. With `--level 0` the script runs the unmodified rollout, which must reproduce job 6205007.

## 3. Reproducing the experiment

Prerequisites are the ones from PR #48: GT VPN, an account on PACE-ICE, the conda environment `fourcastnet-inference`, the artifact bundle in `~/scratch/fcn-artifacts`, and the NVlabs clone at commit `93360c1720a9f97aabf970689f21c9fad8737788`. The recipe's README explains how to build each of these. This experiment needs no new dependencies beyond matplotlib, which the recipe's validation plot already uses.

```bash
ssh <gt-username>@login-ice.pace.gatech.edu
git clone -b <branch> https://github.com/srir1607/cybershuttle-ai4science-foundry.git ~/scratch/foundry
cd ~/scratch/foundry/experiments/fourcastnet-ic-ensemble

module purge; module load miniforge; module load miniforge; module load miniforge
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate fourcastnet-inference

# patch config/AFNO.yaml once; five array tasks would otherwise race to rewrite it
python scripts/configure_paths.py --fourcastnet-repo ~/FourCastNet --artifact-root ~/scratch/fcn-artifacts

# submit from this folder; find your account with: sacctmgr show associations user=$USER format=account,qos,partition
sbatch --account=<acct> slurm/run_ensemble.sbatch
squeue -u $USER
```

Each array task needs one GPU for roughly 30 to 45 minutes (20 members at 80 to 115 seconds each on a V100, plus model load), and the control task takes about two minutes. Five tasks use well under the PACE-ICE limits of 50 jobs and 32 GPU-hours. When all five finish, `outputs/` holds five `ensemble_L*_N*.npz` files and `logs/` holds the Slurm output and GPU memory samples. Then run the analysis, either on the cluster or after copying `outputs/` to a laptop:

```bash
python scripts/analyze_ensemble.py --results-dir outputs
```

## 4. Local tests

These need only numpy and matplotlib and run in seconds. They check the statistics against known answers and run the full pipeline on a fake model. They say nothing about FourCastNet itself.

```bash
python tests/test_ens_stats.py
python tests/test_pipeline_mock.py
```

## 5. Known limitations

There is one initial date (2018-01-01 00:00 UTC), so no claim about FourCastNet's average skill can follow from this experiment. The result shows how sensitive this one trajectory is to small perturbations of one kind. The noise amplitude is a free parameter, which is why the sweep has four levels. The ERA5 initial state is a reanalysis, which is better than what an operational forecast would start from. The statistics script was checked against known answers but has not been compared with the torch functions in upstream `utils/weighted_acc_rmse.py` in my local setup. `ensemble_inference.py` does that comparison on the cluster for the first member of every run and stores the result as `xcheck_max_abs_diff_*` in each output file.
