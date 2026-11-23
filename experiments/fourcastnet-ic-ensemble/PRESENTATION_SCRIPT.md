# Presentation script (target 4 minutes, about 520 words)

Record your screen with slides, upload to YouTube as Unlisted, and paste the link into REPORT.md. Items in [brackets] are for you to fill from your real results before recording. Suggested slides are in bold.

**Slide 1: Model overview (about 40 s).**
FourCastNet is NVIDIA's data-driven global weather model. It uses an Adaptive Fourier Neural Operator backbone, which mixes information across the whole globe in Fourier space. It is trained on ERA5 reanalysis and predicts 20 atmospheric variables at quarter-degree resolution, six hours at a time. Rolled out autoregressively, it produces forecasts out to ten days in seconds on one GPU, where a physics-based model needs a supercomputer. It is used for medium-range forecasting, extreme-event studies, and as a fast emulator for uncertainty experiments.

**Slide 2: My CyberShuttle contribution (about 60 s).**
My contribution is a reproducible inference recipe for PACE-ICE, merged as PR 48. One Slurm job downloads and checksums the NVIDIA bundle, builds the environment, and rolls the model forward 234 hours from January first, 2018. It scores all 20 channels against ERA5. Z500 anomaly correlation is 0.995 at one day and falls below 0.6 at about seven days. The job takes 95 seconds on a V100 and peaks at about 11 gigabytes of GPU memory. A second job gave identical numbers, and a rerun from a fresh clone matched too. Show the skill plot here.

**Slide 3: Technical observations (about 60 s).**
Three things went wrong while building it: an invalid conda config file, a large download killed by the login node, and my home directory hitting its quota. Each is documented in the troubleshooting file. My GPU memory estimate was off by a factor of three, because the script keeps full predicted and true fields. The most important observation is that my skill curve falls faster than the paper's after about four days. [Add one sentence of feedback you received from a peer reviewer on your PR or on your peer reproduction, and what you changed because of it.]

**Slide 4: Proof of concept (about 50 s).**
To test whether one unlucky initial state explains the gap, I perturbed the initial state with seeded Gaussian noise and ran ensembles of 20 members at four noise amplitudes. Show the member-spread figure. [Say what you found: whether the paper's value at 192 hours falls inside the member range, and whether the spread was larger or smaller than the ensemble-mean error.] [If a job failed, say what failed and what you learned. That is a valid result.]

**Slide 5: Where this goes next (about 30 s).**
First, run from many initial dates, which needs more ERA5 data than the demo bundle contains. Second, replace white noise with flow-dependent perturbations and score with CRPS. Third, use the same adapter-style pipeline to compare FourCastNet against another weather model on identical initial states, which would be a real cross-model experiment on the same Foundry infrastructure.
