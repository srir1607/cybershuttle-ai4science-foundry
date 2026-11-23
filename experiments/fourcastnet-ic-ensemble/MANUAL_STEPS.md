# What only you can do

Everything below needs your accounts, your cluster access, your voice, or your judgment. I could not run the model, so no result in this folder comes from FourCastNet yet.

## A. Before the jobs

1. **Put this folder on a branch of your fork.** Copy it to `experiments/fourcastnet-ic-ensemble/` in `srir1607/cybershuttle-ai4science-foundry`, on a new branch (for example `exp-fcn-ic-ensemble`), commit, and push. I have no access to your GitHub credentials. The branch URL becomes MANUAL INPUT 1 in `REPORT.md`.
2. **Re-read the paper points.** Open Figure 7(a) of Pathak et al. (2022) and check the four values in `reference/paper_z500_acc_approx.csv` (leads 96, 144, 192, 234 h). I copied them from the by-eye numbers in your `VALIDATION.md`. If your reading was off, fix the CSV before analyzing, because the main comparison depends on it.

## B. On PACE-ICE

3. Connect to the GT VPN and SSH to `login-ice.pace.gatech.edu`. Pull the branch onto scratch, activate `fourcastnet-inference`, run `scripts/configure_paths.py` once, and submit `sbatch --account=coc slurm/run_ensemble.sbatch` from the experiment folder. The exact commands are in `README.md` section 3. Confirm that `~/FourCastNet` is still at commit 93360c1 and that `~/scratch/fcn-artifacts` still exists, since scratch can be purged.
4. Watch `squeue -u $USER`. Look at the first lines of `logs/slurm-*_1.out` as soon as task 1 starts. You should see a `meta:` line, an `[xcheck]` line with differences near zero, and one `member k/20` line per member. If it errors, paste me the `.err` file and I will fix the script.
5. Copy `outputs/` and `logs/` back into the repo folder, run `python scripts/analyze_ensemble.py --results-dir outputs`, and commit the results. Do not commit anything from `/tmp/synth`; the test files are marked synthetic and the analysis refuses them anyway.

## C. Filling the report

6. Fill MANUAL INPUT 4 to 9 in `REPORT.md` from `outputs/ensemble_summary.md`, the JSON files and the logs. Inputs 1 to 3 are the repo link, the YouTube link and the collaboration statement. Write input 9 in your own words. The guide below tells you how to read each outcome.
7. Build the PDF with `bash scripts/build_report.sh`. It refuses to build while any MANUAL INPUT marker remains. Open the PDF and check that both figures show and nothing is cut off.

## D. Presentation and submission

8. Fill the bracketed parts of `PRESENTATION_SCRIPT.md`, especially the peer-review feedback sentence, which I cannot see. Record 3 to 5 minutes, upload to YouTube as **Unlisted**, test the link in a private window, and paste it into `REPORT.md` input 2. Rebuild the PDF.
9. Submit the single PDF to Canvas. It must contain the GitHub link, the report, and the YouTube link.

## Reading the outcomes (for MANUAL INPUT 9)

If the control check fails (max ACC difference above 0.01), stop and report that first. It means a different GPU type or a code path difference, and every ensemble comparison against job 6205007 needs that caveat.

If the paper's 0.71 at 192 h falls inside the member range for the larger noise levels, initial-state sensitivity is a plausible contributor, and you can say your single trajectory is within the range of perturbed neighbors. Say clearly that this does not prove it is the cause.

If it falls outside every member range, the gap is probably not an initial-state effect. Say that the other two explanations from your validation record, checkpoint and statistics pairing and the ACC computation, are the next candidates. That is a good result for this assignment.

If the adjusted spread to skill ratio is below 1, the ensemble is underdispersive, as hypothesized. If the spread barely grows with lead time or stays tiny even at 0.3, the network is smoothing the white noise away, which is also worth reporting. If the ratio exceeds 1 at some leads, say so and do not force the hypothesis.

If a job fails or the noise levels give identical members, document the exact error and what you tried. The grading note says documented failures with evidence are valid.
