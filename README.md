# GP-VAE for endoscopic videos

Code for *"Gaussian Process Prior Variational Autoencoder for Endoscopic Videos"* (De Boi et al.,
arXiv 2606.19908).

The model learns one endoscopy video at a time. A VAE compresses each 336 × 336 frame into a latent vector.
A Gaussian-process (GP) prior over the frame number ties the latents of nearby frames together, so the
model can decode a frame from its frame number alone. That is how it fills in frames it never saw
(missing, held-out or corrupted ones), while a valid-pixel mask keeps specular highlights out of the
reconstruction loss.

<p align="center">
  <img src="docs/figures/overview.jpg" alt="Pipeline: endoscopic video with DUCK-Net mask and missing frames, encoder (EndoVAE CNN or GastroNet ViT), GP prior over each latent dimension with imputed points and uncertainty in the gap, decoder, restored frames with per-frame uncertainty and camera path estimation" width="900">
</p>

*Overview (graphical abstract of the paper). Masked or missing frames are encoded where available; the GP
prior over each latent dimension fills the gap from the frame numbers, with an uncertainty band; the decoder
turns the latents back into frames.*

---

## Quick start

These steps train and evaluate the models on one video. You need an NVIDIA GPU. To reproduce a specific
table or figure of the paper, see [Reproducing the paper](#reproducing-the-paper) after steps 1 to 4.

### 1. Set up the environment (once)

Install [`uv`](https://docs.astral.sh/uv/), which installs Python 3.12 and every library in the pinned
versions:

```bash
# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
# Linux / macOS
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Then, in the folder that contains this README:

```bash
uv sync                                                            # creates .venv (PyTorch 2.7.1 + CUDA 12.6)
uv run python -c "import torch; print(torch.cuda.is_available())"  # True = the GPU is found
```

### 2. Pretrained weights

All pretrained weights are public. Put them in the folder `weights/` next to this README. The download links
are also saved in a text file in `weights/`.

| File | Needed for | Source |
|---|---|---|
| `weights/dinov2_base.pth` | `GastroEnc`, `GaLoRaEnc` | The ViT-B/14 pretrained on GastroNet-5M by [Boers et al. (2024)](https://doi.org/10.1016/j.media.2024.103298). Its page on Hugging Face, [`tgwboers/GastroNet-5M_Pretrained_Weights`](https://huggingface.co/tgwboers/GastroNet-5M_Pretrained_Weights), links to the download on [Theta Vision Cortex](https://cortex.thetavision.nl/dataset-provider/listing/2/). Download the ViT-B checkpoint and save it under this name |
| `weights/Duck16mod_Spec_99_new.pt` | making a data file (step 3) | The DUCK-Net specular-highlight checkpoint of the official implementation of [Yu et al. (2026)](https://github.com/Raven-July/Endoscopic-Artifact-Inpainting); its README links the Google Drive download |

- The ViT loader accepts the backbone's `state_dict` as it is, or inside a `"model"` key. Without the file,
  `GastroEnc` and `GaLoRaEnc` stop with a `FileNotFoundError`.
- `EndoVAEEnc` is trained from scratch and needs neither file. The only other networks are VGG (for LPIPS) and
  Inception (for FID), which their libraries download automatically. So without `dinov2_base.pth` you can still
  run every model with `EndoVAEEnc`: add `'experiment.encoders=[EndoVAEEnc]'` in steps 4 and 5.

**Trained models are not released**, because of their size (about 0.4 TB for all experiments). They can be
retrained with the configs in [Reproducing the paper](#reproducing-the-paper) and seed 42.

### 3. Get the data

The experiments use 9 videos of C3VDv2 (paper, Table 2), 9 videos of Kvasir-Capsule (paper, Appendix E) and
9 videos of HyperKvasir.
`Data/` already holds one data file per dataset, stored with Git LFS (run `git lfs pull` after cloning):

| File | Video |
|---|---|
| `Data/c3vd/c1_descending_t1_v2 336 X Ym01sGM.npz` | C3VDv2 `c1_descending_t1_v2` |
| `Data/kvasir/kvasir_7ad22d50ebaf4596 336 X Ym01sGM.npz` | Kvasir-Capsule `7ad22d50ebaf4596` |
| `Data/hyperkvasir/hyperkvasir-camera_a_b2c2110b-4047-4b5f-aaa4-0e2cc4ace9ed_ 336 X Ym01sGM.npz` | HyperKvasir `b2c2110b-4047-4b5f-aaa4-0e2cc4ace9ed` |

To run one of them, point `paths.folder_data` at its folder, e.g. `paths.folder_data=Data/c3vd`. For the other
videos, download the datasets from their providers and make the data files as described below:

| Dataset | Source files | Video names (data files) |
|---|---|---|
| C3VDv2 | the frame folders of `c1_ascending_t1_v1`, `c1_descending_t1_v2`, `c1_descending_t2_v3`, `c1_rectum_t2_v2`, `c1_rectum_t4_v3`, `c1_transverse2_t1_v2`, `c2_cecum_t3_v2`, `c2_sigmoid_t2_v2`, `c2_transverse2_t1_v3` | the same names |
| Kvasir-Capsule, mainly normal mucosa | `df6b47bafe5143f5.mp4`, `4560e83f9afc4685.mp4`, `fe5d372e43f94f68.mp4`, `d7a271f233ba4a40.mp4`, `07c1fa15a20a4398.mp4`, `3c8d5f0b90d7475d.mp4` | `kvasir_<file name without .mp4>`, e.g. `kvasir_df6b47bafe5143f5` |
| Kvasir-Capsule, one lesion type each | `0728084c8da942d9.mp4`, `7ad22d50ebaf4596.mp4`, `b2134f4a6f864613.mp4` | `kvasir_0728084c8da942d9`, `kvasir_7ad22d50ebaf4596`, `kvasir_b2134f4a6f864613` |
| HyperKvasir, polyps | `1ddbfddd-24e5-41cf-a3c3-bab8e92def55.avi`, `2a200509-e1d3-46bd-8ae7-7fb1a8491709.avi`, `b2c2110b-4047-4b5f-aaa4-0e2cc4ace9ed.avi`, `d711a386-407f-4200-a355-f14fd3f0af83.avi` | `hyperkvasir-camera_a_<file name without .avi>_` (with the final underscore), e.g. `hyperkvasir-camera_a_b2c2110b-4047-4b5f-aaa4-0e2cc4ace9ed_` |
| HyperKvasir, quality of mucosal view (BBPS 2-3) | `31573497-b434-4c27-86ba-a53a65d5f9ce.avi`, `33143cb2-a5ef-4bab-b25e-148a8076e5dd.avi`, `4dd27426-9dce-4d8f-8d98-5baf4f5d0b68.avi`, `8ca9db2d-4ccc-4b15-bf80-60198b86b047.avi`, `dc7d389f-4c20-47d2-bf1b-1da475ef4a14.avi` | as above |

Each video becomes one data file, `Data/<video> 336 X Ym01sGM.npz`, made with `scripts/make_npz.py`:

- **C3VD:** download [C3VDv2](https://durrlab.github.io/C3VDv2/) and point the script at the folder with
  the video's frames:

  ```bash
  uv run python scripts/make_npz.py --frames <folder with the frames of c1_descending_t1_v2> --name c1_descending_t1_v2 --out Data
  ```

- **Kvasir-Capsule:** download the videos from [the Kvasir-Capsule dataset](https://osf.io/dv2ag/). Each of
  the 9 videos uses its first 1,001 frames, 0 to 1000 (0-based video frame numbers, first and last
  included), so every video is made with `--first 0 --last 1000`.

  The included data file `Data/kvasir/kvasir_7ad22d50ebaf4596 336 X Ym01sGM.npz` holds these frames but
  numbers them 1000-2000; a file made with `make_npz.py` numbers them 0-1000.

  For example:

  ```bash
  uv run python scripts/make_npz.py --video df6b47bafe5143f5.mp4 --first 0 --last 1000 --name kvasir_df6b47bafe5143f5 --out Data
  ```

- **HyperKvasir:** download the labeled videos from
  [the HyperKvasir dataset](https://datasets.simula.no/hyper-kvasir/), or only these 9 from
  [its OSF page](https://osf.io/mh9sj/) (`labeled-videos/lower-gi-tract/`, folders
  `pathological-findings/polyps` and `quality-of-mucosal-view/BBPS-2-3`). Each data file has at most 2,000
  frames, numbered from 0: 1,053 for `b2c2110b`, 1,402 for `dc7d389f`, 1,584 for `d711a386`, 1,649 for
  `8ca9db2d` and 2,000 for the other five. 2,000 is also the script's default limit, so `--first` and `--last`
  are not needed:

  ```bash
  uv run python scripts/make_npz.py --video b2c2110b-4047-4b5f-aaa4-0e2cc4ace9ed.avi --name hyperkvasir-camera_a_b2c2110b-4047-4b5f-aaa4-0e2cc4ace9ed_ --out Data
  ```

  The HyperKvasir data files of our runs, including the one in `Data/hyperkvasir/`, were not made with
  `make_npz.py` and have a larger mask. Besides more of the specular highlights, it leaves out most of the green
  overlay box, the on-screen text and the black corners. `make_npz.py` has no step that masks these, so metrics
  from a file made with it are not directly comparable with those of our runs.

The script also computes the valid-pixel mask with DUCK-Net: pixels with a specular probability above 0.1 or a
grayscale intensity above 225 are invalid, and the combined mask is dilated with a 5 × 5 kernel, twice (paper,
Section 4.4). More about the data files is in [Data](#3-data).

### 4. Smoke test (a few minutes)

Before a long run, check that everything works with a 3-epoch run of two models on the C3VDv2 data file
that comes with the repository (`Data/c3vd`):

```bash
uv run python train.py dataset=c1_descending_t1_v2 paths.folder_data=Data/c3vd \
  'experiment.models=[VAE,GPVAE_HPA]' 'experiment.encoders=[EndoVAEEnc]' experiment.epochs=3
```

The same check on the Kvasir-Capsule data file that comes with the repository (`Data/kvasir`):

```bash
uv run python train.py data.substring_filter=kvasir_7ad22d50ebaf4596 paths.folder_data=Data/kvasir \
  'experiment.models=[VAE,GPVAE_HPA]' 'experiment.encoders=[EndoVAEEnc]' experiment.epochs=3
```

And on the HyperKvasir data file (`Data/hyperkvasir`):

```bash
uv run python train.py data.substring_filter=hyperkvasir-camera_a_b2c2110b-4047-4b5f-aaa4-0e2cc4ace9ed_ \
  paths.folder_data=Data/hyperkvasir \
  'experiment.models=[VAE,GPVAE_HPA]' 'experiment.encoders=[EndoVAEEnc]' experiment.epochs=3
```

- It passes when the run ends with exit code 0 and `Experiment_Summaries.txt` has a new table with one row per
  model. The metrics of a 3-epoch model mean nothing.
- Add `GastroEnc` to `experiment.encoders` to also check the ViT weights, and run it once more with
  `'experiment.models=[MSVQ_VAE]' 'experiment.encoders=[MSVQEnc]'` to check the MSVQ-VAE baseline.
- Delete `Saved_Models/` afterwards (or run the test in another folder): `run=pretrained` would otherwise
  load these 3-epoch models instead of training new ones.
- Without a GPU the run stops with exit code 1. `GPVAE_ALLOW_CPU=1` runs it on the CPU, much more slowly.
- On Windows, clone the repository into a short folder (e.g. `C:\gpvae`) or enable long paths. The output file
  names contain the video name; for HyperKvasir, the path inside the repository alone is over 220 characters
  long, and Windows allows 260 in total by default.
- `uv run pytest -m "not slow"` checks the code without data or GPU (see [Tests](#11-tests)).

### 5. Train and evaluate

The paper compares ten models per video (paper, Table 1): the nine combinations of `VAE`, `GPVAE_HPA`,
`GPVAE_SPA` × `EndoVAEEnc`, `GastroEnc`, `GaLoRaEnc`, plus the `MSVQ_VAE` baseline. The first command trains
and evaluates the nine combinations on one video with `run=experiment` (500 epochs, 20 % of the frames held
out as test frames, seed 42). Pick a C3VDv2 video with `dataset=`, one of the files in `conf/dataset/`, and any
other video (e.g. Kvasir-Capsule or HyperKvasir) with `data.substring_filter=`:

```bash
uv run python train.py dataset=c1_descending_t1_v2 run=experiment
uv run python train.py data.substring_filter=kvasir_7ad22d50ebaf4596 run=experiment
uv run python train.py data.substring_filter=hyperkvasir-camera_a_b2c2110b-4047-4b5f-aaa4-0e2cc4ace9ed_ run=experiment
```

The tenth model, `MSVQ_VAE`, has its own encoder and decoder, so it gets a command of its own:

```bash
uv run python train.py dataset=c1_descending_t1_v2 run=experiment 'experiment.models=[MSVQ_VAE]' 'experiment.encoders=[MSVQEnc]'
```

- Any setting can be changed on the command line as `key=value` (see [Configuration](#7-configuration)). To
  run only some models or encoders, give a list: `'experiment.encoders=[EndoVAEEnc]'` runs the 3 models that
  do not need `dinov2_base.pth`.
- Each model trains for at most 500 epochs; early stopping can end it sooner.
- The trained models are saved in `Saved_Models/`. To evaluate them again without training, use
  `run=pretrained` instead of `run=experiment`. For the models of another experiment, add
  `experiment.must_always_train_from_scratch=false` to its command, e.g.
  `run=full_training experiment.must_always_train_from_scratch=false`. The evaluation includes the corrected
  denormalisation (see [Evaluation](#5-evaluation)), so it gives the values of the revised tables.
- Other options are described in [Running](#9-running).

The run writes the outputs described in [Outputs](#10-outputs):

- every metric per model, in `Experiment_Summaries.txt`;
- comparison images and a comparison video, in `Debug/`;
- every reconstructed frame, in `Recon/`;
- latent and GP plots, in `Pics/`.

---

## Reproducing the paper

### One config per experiment

Each model is fitted to one video, so every experiment is run once per video (`dataset=<video>` for C3VDv2,
see [step 3](#3-get-the-data)). Unless the table says otherwise, run it for the nine combinations (the default
models and encoders) and once more for MSVQ-VAE (`'experiment.models=[MSVQ_VAE]' 'experiment.encoders=[MSVQEnc]'`).
Each command starts with `uv run python train.py`.

| Experiment | Paper | Command | Epochs (max) |
|---|---|---|---|
| Full training: every frame is used for training | Tables 3, 4, 5, Figures 2, 5, 6, 7 | `dataset=<video> run=full_training` | 500 |
| Missing frames: 10 % of the frames held out | Section 5.2, Figures 3, 4, Table 8 | `dataset=<video> run=experiment data.percentage_for_test=10` | 500 |
| Missing frames: 20, 40 or 60 % of the frames held out | Section 5.2, Figures 3, 4, Table 8 | `dataset=<video> run=experiment data.percentage_for_test=<20, 40 or 60> experiment.epochs=300` | 300 |
| Gap: 10 consecutive frames held out | Section 5.4, Figure 8 | `dataset=<video> run=gap` | 300 |
| Latent dimension 8, 16, 32, 64, 128 (256 is full training) | Section 5.5, Figures 9, 10 | `dataset=<video> run=latent_dim experiment.latent_dim=<dim>` | 300 |
| Masking ablation: trained without the mask (`VAE`, `GPVAE_HPA`, `GPVAE_SPA` with `EndoVAEEnc` only) | Section 4.4, Appendix C, Table 7 | `dataset=<video> run=no_mask` | 500 |
| VAE latent interpolation baseline | Appendix D, Table 8 | No extra run: it uses the `VAE` models of the missing-frames experiment of the same split | as that split |
| Kvasir-Capsule: 20 % of the frames held out | Appendix E, Tables 9, 10, Figure 11 | `data.substring_filter=kvasir_<id> run=experiment` | 500 |
| HyperKvasir: 20 % of the frames held out (the nine combinations only, without `MSVQ_VAE`) | — | `data.substring_filter=hyperkvasir-camera_a_<id>_ run=experiment` | 500 |

All rows except the last two use the nine C3VDv2 videos.

- **Epochs.** Each `run=` uses the number of epochs of the paper (500 for `experiment`, `full_training` and
  `no_mask`; 300 for `gap` and `latent_dim`). `experiment.epochs=` overrides it, as in the 20/40/60 % row above.
  Early stopping (patience 25) is only active in the second half of the epochs, so a run may stop sooner.
- **Latent dimension.** Always give `experiment.latent_dim=` with `run=latent_dim`; without it the run uses 256.
- **Seeds.** Every run uses seed 42 (`data.seed`). The held-out frames are drawn with a fixed random state, so
  they are the same for every seed and every model. As stated in the paper (Section 5.5), runs of the
  latent-dimension study whose training failed were repeated, with a different seed if needed
  (`data.seed=<seed>`).
- **Evaluation only.** To evaluate trained models again, add `experiment.must_always_train_from_scratch=false`
  to the experiment's command, e.g. `dataset=<video> run=full_training experiment.must_always_train_from_scratch=false`
  (`run=pretrained` is the short form for `run=experiment`).

### From runs to tables and figures

The training runs write `Experiment_Summaries.txt` (one row per model, every metric) and the reconstructed frames
in `Recon/`. The tables and figures are made from these with the scripts below. Several scripts have default
folders of the machine they were written on; pass your own folders with their command-line options (`--help`).

| Paper | Script |
|---|---|
| Tables 3 and 4 | `scripts/parse_experiment_summaries.py` (summary tables of the full-training runs) |
| Tables 9 and 10 | the held-out columns (`*_te_im`, `*_te_t`) of `Experiment_Summaries.txt` of the Kvasir-Capsule runs |
| Paired per-video statistics (bootstrap CIs, Wilcoxon signed-rank tests, Holm correction), Sections 5.1 to 5.3, Appendices C to E | *to be added* |
| Table 5 and the temporal columns of Table 7 (flow-warping error, tOF) | *to be added* |
| Table 6, Figures 5 to 7 (camera paths) | `scripts/utils/VisualOdometry.m` (classical visual odometry), the PoseNet of SHADeS (Daher et al.), `scripts/utils/From_Cam2W_to_poses.py` (C3VDv2 ground-truth poses), `scripts/utils/Compare_Resulting_Poses.py` (alignment and comparison of the paths) |
| Table 7, pixel metrics of the models trained without the mask, on the valid pixels | *to be added* |
| Table 8 (VAE latent interpolation) | *to be added* |
| Figure 2 | `scripts/utils/make_reconstruction_grid.py` |
| Figure 3 | `scripts/utils/summarize_test_percentage_rmse.py` |
| Figure 4 (uncertainty vs error) | *to be added* |
| Figure 8 | `scripts/utils/plot_latent_space_all_videos.py` |
| Figures 9 and 10 | `scripts/utils/summarize_latent_dim_rmse.py` |
| Figure 11 | the reconstructed frames in `Recon/` of the Kvasir-Capsule runs |
| HyperKvasir results | the held-out columns (`*_te_im`, `*_te_t`) of `Experiment_Summaries.txt` of the HyperKvasir runs |

---

## Contents

1. [Method](#1-method)
2. [Architecture](#2-architecture)
3. [Data](#3-data)
4. [Training](#4-training)
5. [Evaluation](#5-evaluation)
6. [Code layout](#6-code-layout)
7. [Configuration](#7-configuration)
8. [Installation](#8-installation)
9. [Running](#9-running)
10. [Outputs](#10-outputs)
11. [Tests](#11-tests)
12. [Citation](#12-citation)

---

## 1. Method

### Generative model

A video is a set of frames $y_1, \dots, y_N$ with frame numbers $x_1, \dots, x_N$. Each frame has a latent
vector $z_i \in \mathbb{R}^Q$ ($Q$ = `experiment.latent_dim`, 256 by default).

<p align="center">
  <img src="docs/figures/model.jpg" alt="Encoder q(Z|Y) maps frames to latent points z_i, which follow a GP over their timestamps t_i; decoder p(Y|Z) maps them back to frames" width="750">
</p>

*The model (paper, Fig. 1). The encoder maps each frame to a latent point; a GP prior over the timestamps
couples the latents of neighbouring frames; the decoder maps the latents back to frames.*

| Part | Definition |
|---|---|
| Encoder (inference network) | $q(z_i \mid y_i) = \mathcal{N}(\mu_\phi(y_i), \operatorname{diag}\sigma^2_\phi(y_i))$ |
| Decoder | $\hat y_i = g_\theta(z_i)$, a deterministic image in the normalised pixel space |
| Prior, `VAE` | $p(z_i) = \mathcal{N}(0, I)$, independent across frames |
| Prior, GP-VAE models | For each latent dimension $q$ independently, $Z_{:,q} \mid x \sim \mathcal{N}(0, K_{xx} + \sigma_n^2 I)$ |

The GP kernel is a scaled Cauchy kernel over raw frame numbers (`experiment.kernel=CAUCHY`):

$$k(x, x') = s \cdot \frac{1}{1 + (x - x')^2 / \ell^2}$$

Its hyper-parameters are learned with the networks, inside hard bounds (`gpvae_endo/gp/gp.py`): lengthscale
$\ell \in [1, 30]$ frames, output scale $s \in [0.5, 10]$, noise $\sigma_n^2 \in [10^{-3}, 1]$. With
`data.use_x_scaling=true` the frame numbers are min-max scaled to [0, 1] and the lengthscale bounds become
[0.025, 2]. RBF and Matérn kernels are also available (`RBF`, `MATERN`).

### Objective

Every VAE-family model minimises, per mini-batch,

$$\mathcal{L} = w_\text{mse} \cdot \text{MSE}_M(\hat y, y) + w_\text{lpips} \cdot \text{LPIPS}(\hat y, y) + \beta(t) \cdot w_\text{kl} \cdot \text{KL}$$

with $z$ drawn by the reparameterisation trick.

- $\text{MSE}_M$ is the squared error summed over valid pixels only, divided by the number of valid pixels.
  The mask $M$ marks specular highlights and other artefacts as invalid (see [Data](#3-data)).
- LPIPS uses the VGG backbone. Both images are bilinearly resized to `training.lpips_res` (256) first. The mask is
  not applied to this term.
- The weights are `training.loss_weights` = {mse 4, lpips 2, kl 1}. An optional PatchGAN term on the decoder output
  exists, but it is off (`training.gan.enabled=false`).
- $\beta(t)$ is 0 for the first `training.warmup_epochs` (50) epochs. It then ramps linearly to its maximum
  (`max_beta`) over `training.ramp_epochs` (50) epochs. `max_beta` is fixed in the model classes: 1e-2 for
  `VAE`, 1e-3 for the GP-VAE models.

The models differ mainly in the KL term. `VAEModel.compute_kl_term` is the hook each subclass overrides.

| Model | KL term | Cost per step |
|---|---|---|
| `VAE` | $\text{KL}(q(z_i) \,\Vert\, \mathcal{N}(0, I))$, summed over $Q$, averaged over the batch | $O(bQ)$ |
| `GPVAE_Casale` | Exact $\text{KL}(q(Z) \,\Vert\, \mathcal{N}(0, K_{xx}))$ over all $N$ training frames (Casale et al. 2018). Re-encodes every frame at each step. Base class of the two models below; it cannot be trained itself (see below) | $O(N^3 + NQ)$ |
| `GPVAE_HPA` | Neighbour-block approximation (Shi et al. 2025). For each batch frame $i$, take the block $B_i$ = {$i$ and its $H$ nearest frames in time}, `experiment.nr_of_neighbours` = 50. The KL is between $q(Z_{B_i})$ and the GP prior restricted to $B_i$, divided by the block size and averaged over $Q$ | $O(b H^3)$ |
| `GPVAE_SPA` | Neighbour conditional. The KL is between $q(z_i)$ and the GP conditional $p(z_i \mid z_{\text{nb}(i)}) = \mathcal{N}(\alpha_i^\top z_{\text{nb}(i)}, v_i)$, averaged over $Q$ and scaled by $N/b$ | $O(b H^3)$ |
| `MSVQ_VAE` | No KL. A multi-scale vector-quantised autoencoder with an EMA codebook and a commitment loss. It serves as a non-GP baseline | — |

`GPVAE_Casale` is not one of the paper's models and has no entry in `experiment.allowed_pairs_per_model`. With
an entry added, its training stops with a `TypeError` as soon as the KL weight is no longer 0, as in the
original code.

HPA and SPA build a fixed k-nearest-neighbour graph over the frame numbers once, at construction.

HPA computes its block KL in closed form. The prior covariance $K_B$ is shared by all $Q$ latent dimensions
and the encoder covariance is diagonal, so
$\operatorname{tr}(K_B^{-1}S) = \sum_k (K_B^{-1})_{kk}\, s^2_k$ and the quadratic term is a single
contraction with $K_B^{-1}$. One batched Cholesky per block covers all dimensions
(`GPVAEHPAModel.hpa_kl_batch`).

### Inference from frame numbers ("time encoding")

After training, the GP models can predict a latent for any frame number $x_*$ by GP regression on the
encoded training latents $\mu$ (`GPVAECasaleModel.time_encode`):

$$\bar z_{*,q} = K_{*x}\,(K_{xx} + \sigma_n^2 I)^{-1}\,\mu_{:,q}, \qquad
\operatorname{Var}(z_*) = K_{**} - K_{*x}(K_{xx} + \sigma_n^2 I)^{-1}K_{x*}$$

The decoder turns $\bar z_*$ into a frame. This is how held-out frames are reconstructed without ever being
seen. The posterior variance is the same for every latent dimension. It is plotted as an uncertainty band.

<p align="center">
  <img src="docs/figures/latent_trajectories.jpg" alt="3-D PCA projections of VAE and GPVAE_SPA latent trajectories for the nine C3VD videos; time-encoded points coloured by relative GP posterior uncertainty, highest inside the held-out 10-frame gap" width="750">
</p>

*Image-encoded vs time-encoded latents (paper, Fig. 8): 3-D PCA projections for `VAE` and `GPVAE_SPA`
(`EndoVAEEnc` + `EndoVAEDec`) on the nine C3VD videos, with a contiguous 10-frame gap held out. The squares
are latents predicted from the frame number alone. They follow the image-encoded trajectory, and their
GP uncertainty (yellow = low, red = high, scaled per video) rises inside the gap.*

---

## 2. Architecture

### Pipeline

```mermaid
flowchart LR
    V[Video / PNG frames] -->|scripts/make_npz.py<br/>scripts/prepare_dataset.py| N["NPZ<br/>x, Y, M, means, stds"]
    N --> L[load_video]
    L --> S["split_frames<br/>train / test, sorted by x"]
    S --> F{"for each allowed<br/>(model, encoder, decoder)"}
    F --> B[build_model]
    B --> T["train_vae / train_msvq<br/>(+ checkpoints)"]
    T --> E["evaluate_model<br/>image- and time-encoded<br/>RMSE · SSIM · PSNR · FID"]
    E --> P[plots, videos, PNGs]
    E --> R[Experiment_Summaries.txt]
```

`gpvae_endo/pipeline.py:run` carries out one experiment. It reads the config, opens a tee'd log, seeds the
RNGs and checks for a GPU. It then loads and splits the video and loops over every combination that
`experiment.allowed_pairs_per_model` permits. Each combination is built, trained (or loaded from `Saved_Models/`),
saved, evaluated and summarised. All rows go into one table that is prepended to
`Experiment_Summaries.txt`.

### Model class hierarchy

```
nn.Module
└── VAEModel                      models/vae.py          networks, loss, N(0, I) KL, encode/decode, save/load
    └── GPVAECasaleModel          models/gpvae_casale.py GP prior object, exact KL, time_encode()
        └── NeighbourGPVAEModel   models/gpvae_neighbours.py  kNN graph
            ├── GPVAEHPAModel                             block KL
            └── GPVAESPAModel                             conditional KL
MSVQVAEModel                      models/msvq_vae.py     separate model and training loop (training/msvq_loop.py)
```

`VAEModel` mixes in `AdversarialMixin` (`models/adversarial.py`) for the optional decoder GAN.
`models/factory.py` builds a model from its name and works out its file name in `Saved_Models/`.

### Encoders

The encoder input is a batch of frames in `(B, H, W, C)` layout. Every encoder outputs `(mu, logvar)`, each
`(B, Q)`.

| Name | Class | Structure | Trainable |
|---|---|---|---|
| `EndoVAEEnc` | `networks/endovae.py:EndoVAEEncoder` | Stride-2 4×4 conv + ReLU stack: 336→168→84→42→21 px, channels 32→64→128→256 (stops at the 256-channel cap). Flattened (256·21·21 = 112,896) → `Linear` → 2Q | All |
| `GastroEnc` | `networks/vit.py:GastronetViTEncoder` | ViT-B/14 pretrained on GastroNet-5M (Boers et al. 2024; `dinov2_base.pth`, see [Pretrained weights](#2-pretrained-weights)). Input resized to 224 px; the 768-d CLS feature goes to an MLP head 768→1024→512→512→2Q (GELU, dropout 0.1) | Head only. The backbone is frozen, so its features are computed once for all frames and cached (`backbone_feats`) |
| `GaLoRaEnc` | `networks/vit.py:GastronetViTEncoderLoRABackbone` | Same ViT at 336 px. Rank-8 LoRA adapters (`networks/lora.py`) on the `qkv`, `proj`, `fc1` and `fc2` linears, plus the same MLP head | Head + LoRA adapters. LoRA LR `training.lora_lr` = 1e-5 for `VAE`; the GP-VAE models train the adapters at `experiment.learning_rate` (1e-3) |
| `CNNEnc` | `networks/cnn.py:CNNEncoder` | Generic conv encoder that downsamples until the feature map is `training.min_spatial` (8) | All |
| `MSVQEnc` | `networks/msvq.py:MSVQEncoder` | Multi-scale conv blocks (3×3, 5×5 and 7×7 branches). `MSVQ_VAE` only | All |

### Decoders

| Name | Class | Structure |
|---|---|---|
| `EndoVAEDec` | `networks/endovae.py:EndoVAEDecoder` | Mirror of `EndoVAEEnc`. Outputs logits in the normalised pixel space (no output activation) |
| `CNNDecRes` | `networks/cnn.py:CNNDecoderResidual` | Upsampling conv decoder with residual GroupNorm blocks (`networks/blocks.py`) |
| `MSVQDec` | `networks/msvq.py:MSVQDecoder` | Decoder of the quantised feature map. `MSVQ_VAE` only |

`CNNEnc` and `CNNDecRes` are not used in the experiments. To run them, add their pair to
`experiment.allowed_pairs_per_model`.

In `MSVQ_VAE` the encoder's feature map is flattened and mapped by a linear layer to a latent vector of
size `experiment.latent_dim`. A second linear layer maps it back to a feature map, which is quantised against an
EMA-updated codebook of `experiment.codebook_size` (256) entries before decoding. Its loss is
5 · masked MSE + 2 · LPIPS + 0.25 · commitment loss, with weights fixed in `models/msvq_vae.py`. It always
trains with batch size 8.

### Other networks

- `networks/duck_net.py`: DUCK-Net segmentation network. It is used only during data preparation, to mask
  specular highlights, with the checkpoint `Duck16mod_Spec_99_new.pt` of the
  [official implementation of Yu et al. (2026)](https://github.com/Raven-July/Endoscopic-Artifact-Inpainting).
- `networks/gan.py`: PatchGAN discriminator with feature matching, used by the optional decoder GAN.

---

## 3. Data

### File format

Each video is one NPZ file, `Data/<video> 336 X Ym01sGM.npz`:

| Key | Shape | Content |
|---|---|---|
| `x` | `(N, 1)` int | Frame numbers, as in the source video. They need not be contiguous |
| `Y` | `(N, 336·336·3)` float32 | Frames, flattened HWC. RGB in [0, 1], then standardised per channel with fixed statistics: mean (0.640, 0.361, 0.313), std (0.190, 0.156, 0.141) |
| `M` | `(N, 336·336)` uint8 | Valid-pixel mask: 1 = use, 0 = artefact (specular highlight) |
| `means`, `stds` | `(3,)` | The normalisation above, used by `Denormaliser` to get back to RGB in [0, 1] |

### Making the NPZ

- `scripts/make_npz.py --video V.mp4 --first A --last B --name NAME --out Data` (or `--frames DIR`).
  It reads frames A..B (0-based, inclusive). Frames are resized so the shorter side is 336 px (Lanczos)
  and centre-cropped. The mask and normalisation come from `scripts/prepare_dataset.py`. At most
  `--max-frames` (2,000) frames are used.
- `scripts/prepare_dataset.py`: the folder-of-PNGs path, driven by `paths.img_src_folder`,
  `data.substring_filter` and `data.resolution` (the defaults in `gpvae_endo/config.py`). It writes three
  normalisations; training reads only `Ym01sGM`.

The mask is the union of the enabled detectors (DUCK-Net speculars by default; banding, blur, threshold
specular and over-exposure detectors exist but are switched off). Mask previews go to `Resulting_Masks/`.
The DUCK-Net detector (`scripts/utils/MaskPixels.py:detect_specular_ducknet`) pads the frame with reflected
borders, runs the network at 256 × 256 and flags pixels with probability > 0.1. It also flags pixels with
grayscale intensity > 225, which the network can miss, and dilates the combined mask with a 5 × 5 kernel
twice. The second column of the figure in [Evaluation](#5-evaluation) shows the resulting masks in blue. The
HyperKvasir data files of our runs have a larger mask, made in another way (see [step 3](#3-get-the-data)).

### Train/test split (`data/dataset.py:split_frames`)

- Default: `data.percentage_for_test` (20 %) of the frames, drawn at random with a fixed `random_state=42`, so
  the test frames are the same for every seed.
- `data.must_use_gap_for_test`: instead, a contiguous block of `data.gap_size` frames in the middle of the video.
- `data.percentage_for_tail`: additionally holds out the last part of the video (extrapolation).

Both sets are sorted by frame number. The models see raw frame numbers unless `data.use_x_scaling=true`.

---

## 4. Training

`training/loop.py:train_vae` trains `VAE`, `GPVAE_*`; `training/msvq_loop.py:train_msvq` trains
`MSVQ_VAE`. Each epoch:

1. `GPVAE_HPA` and `GPVAE_SPA` only: encode every training frame once, without gradient, for the neighbour
   blocks of the KL term. Then shuffle the training frames. For each mini-batch (`experiment.batch_size`, 64):
   1. encode, sample $z$, decode;
   2. compute the loss (`compute_total_loss`);
   3. back-propagate and clip the gradient norm to 1.0 (encoder, decoder and GP hyper-parameters);
   4. take an Adam step. A batch with a non-finite loss is skipped.
2. Record the epoch means of every loss component and log one line with the losses, β, the learning rate
   and, for GP models, the current ℓ, s and σ²ₙ.
3. Early stopping: `training.early_stopping_patience` (25) epochs without improvement, checked only after
   `training.early_stopping_start_fraction` (50 %) of the epochs. Then step the LR schedule.

**Optimiser and schedule.** Adam with learning rate `experiment.learning_rate` (1e-3). The GP hyper-parameters get
10× that rate, and the LoRA adapters of `VAE` get `training.lora_lr` (1e-5). The LR warms up linearly from 0.1×
to 1× over `training.warmup_epochs`, then decays with a cosine schedule to 1e-5.

**Frozen ViT cache.** For `GastroEnc`, the backbone runs once over all frames at construction. Training
then runs only the MLP head on the cached features.

**Best epoch.** The weights of the epoch with the lowest training loss are kept as a CPU copy and
restored at the end. Only epochs at the full KL weight ($\beta = $ `max_beta`) are candidates; earlier
epochs have a lower loss only because β is lower. If training stops before β reaches its maximum, the last
epoch is kept. Afterwards every training frame is encoded once more. The means become `model.Z` /
`model.mu_all`, and the GP regression in `time_encode` conditions on them.

**MSVQ-VAE.** Its loop differs in three ways: the frames are shuffled once, before the first epoch; the best
epoch is chosen among all epochs, because there is no KL term; and the training frames are not encoded again
afterwards.

**Checkpointing** (`training/checkpoint.py`, enabled with `checkpoint.enabled=true`). The loop saves its full state
at epoch boundaries: weights (loaded back *into* the existing modules, because the optimiser holds
references to them), optimiser, both LR schedulers, early-stopping tracker, best-epoch snapshot, loss
histories and every RNG state. A save happens every `checkpoint.interval_s` seconds (900) and when the
next epoch would end within `checkpoint.deadline_margin_s` seconds of the job's time limit (read from
`SLURM_JOB_END_TIME` when the run is a Slurm job; without it there is no time limit). In the second case the
process exits with code **85** ("saved, run me again"). A resumed run is bit-identical to an uninterrupted
one. Writes are atomic. Resuming refuses a checkpoint whose settings fingerprint differs from the current
run.

**Device.** Training needs CUDA. Without a GPU the run stops with exit code 1, unless `GPVAE_ALLOW_CPU=1`
is set.

---

## 5. Evaluation

`evaluation/evaluate.py:evaluate_model` reconstructs frames in two ways:

| Suffix | Path | Available for |
|---|---|---|
| `im` (image-encoded) | frame → encoder mean → decoder | All models |
| `t` (time-encoded) | frame number → `time_encode` (GP posterior mean) → decoder | GP-VAE models only |

Both paths run on training (`tr`) and test (`te`) frames. **`te_t` is the main metric**: it measures how
well the model reconstructs frames it never saw, from their position in time alone.

<p align="center">
  <img src="docs/figures/test_split.jpg" alt="Left: time-encoded test RMSE rises from about 0.020-0.023 at 10% to 0.031-0.037 at 60% held-out frames. Right: mean GP posterior uncertainty on the held-out frames for the same six GP-VAE configurations" width="800">
</p>

*Held-out frames vs test percentage (paper, Fig. 3), averaged over the nine C3VD videos. Left: `te_t` RMSE
of the six GP-VAE configurations at 10–60 % held-out frames. Right: their mean GP posterior uncertainty on
the held-out frames. Its level depends on the learned kernel hyper-parameters, so compare it within one
configuration, not across configurations.*

Metrics (`evaluation/metrics.py`) are computed on frames denormalised to RGB in [0, 1]. With
`data.must_use_mask`, RMSE, SSIM and PSNR cover only the valid pixels; FID always uses the whole frames.

The denormalisation of a batch of frames was corrected in the revision of the paper: before, only the first
three pixel columns of each frame were restored and the rest stayed at zero, which changed RMSE, PSNR, SSIM and
FID. The code in this repository has the fix (`Denormaliser` in `evaluation/metrics.py`, tested in
`tests/test_metrics.py`), so its metrics correspond to the corrected tables of the paper.

| Metric | Implementation | Better |
|---|---|---|
| RMSE | Per-pixel root-mean-square error | lower |
| SSIM | Masked SSIM | higher |
| PSNR | Masked PSNR, data range 1 | higher |
| FID | `torchmetrics` `FrechetInceptionDistance`, 2048-d Inception features, uint8 frames | lower |

Each model also gets the following outputs:

- loss curves and RMSE per frame;
- latent trajectories, with optional 2-D and PCA plots;
- the GP posterior per latent dimension with its uncertainty band;
- the prior covariance (optional);
- comparison images;
- an MP4 with four panels (run information, original, original with mask, reconstruction) and every
  reconstructed frame as a PNG (`evaluation.must_reconstruct_all`). Here training frames are image-encoded and
  held-out frames time-encoded, so the held-out frames of `VAE` and `MSVQ_VAE` are black.

<p align="center">
  <img src="docs/figures/reconstructions.jpg" alt="Frame 50 of each of the nine C3VD videos: original, masked frame (mask in blue), VAE reconstruction, GPVAE-HPA reconstruction, and their difference map with a magnified 64x64 region" width="650">
</p>

*Frame 50 of each C3VD video (paper, Fig. 2). Columns: original frame, valid-pixel mask (invalid pixels in
blue), `VAE` reconstruction, `GPVAE_HPA` reconstruction (both `EndoVAEEnc` + `EndoVAEDec`), and the
difference between the two reconstructions, scaled per video. The cyan box marks the 64 × 64 region where
the two reconstructions differ most; it is magnified in the insets. The `VAE` reconstructions are blurrier.*

Evaluation runs its steps in a fixed order, because some of them draw random numbers, which affects the
initialisation of the next model in the same run.

---

## 6. Code layout

```
train.py                       command line (Hydra): python train.py dataset=<video> [key=value ...]
conf/                          Hydra config groups: machine/local, dataset/ (the 9 C3VD videos), run/ (experiment,
                               full_training, gap, latent_dim, no_mask, pretrained,
                               full_training, gap, latent_dim, no_mask)
gpvae_endo/                    the package
  cli.py                       runs one experiment and turns the outcome into an exit code
  pipeline.py                  one experiment run, end to end
  config.py                    every setting and its default (the typed schema for conf/)
  paths.py                     output folders (created on demand), weights folder lookup
  data/dataset.py              NPZ loading, train/test split, frame-number scaling
  networks/                    endovae.py, cnn.py, vit.py + lora.py, msvq.py, gan.py, blocks.py,
                               duck_net.py, dinov2/ (ViT backbone code)
  gp/gp.py, gp/kernels.py      GPyTorch ExactGP with bounded hyper-parameters; Cauchy kernel
  models/                      vae.py, gpvae_casale.py, gpvae_neighbours.py (HPA, SPA), msvq_vae.py,
                               adversarial.py (decoder GAN mixin), factory.py
  training/                    loop.py, msvq_loop.py, checkpoint.py, progress.py (early stopping)
  evaluation/                  evaluate.py (post-training pipeline), metrics.py
  viz/                         training curves, latents, GP posterior, image comparisons, videos
  reporting/summary.py         the Experiment_Summaries table
  utils/                       device check, seeding/RNG state, Tee logging, atomic writes
scripts/                       make_npz.py, prepare_dataset.py, parse_experiment_summaries.py,
                               utils/ (one-off analysis and plotting scripts)
docs/figures/                  figures from the paper, used in this README
docs/review_scripts/           checks of the original code (bugs, time per training step)
tests/                         pytest suite
```

---

## 7. Configuration

All settings and their defaults are in `gpvae_endo/config.py`. Change any of them on the command line:

```bash
uv run python train.py experiment.epochs=50 data.seed=7
uv run python train.py 'experiment.models=[VAE]' 'experiment.encoders=[EndoVAEEnc]'
```

Ready-made settings in `conf/` can be combined:

| Option | Use it for |
|---|---|
| `dataset=<video>` | one of the 9 C3VD videos (300 epochs, unless `run=` sets another number). For Kvasir-Capsule and HyperKvasir use `data.substring_filter=<video>` |
| `run=experiment` | the paper's 9 combinations (`VAE`, `GPVAE_HPA`, `GPVAE_SPA` × 3 encoders) |
| `run=pretrained` | the same, but evaluate the models already in `Saved_Models/` instead of training |
| `run=full_training`, `gap`, `latent_dim`, `no_mask` | the other paper experiments (see [Reproducing the paper](#reproducing-the-paper)) |
| `machine=local` | quick tests on a laptop (batch 8, smaller LPIPS, fewer model and encoder combinations; 100 epochs, but `dataset=` and `run=` override that). It writes the reconstructed frames to `C:/Endo/Recon/`; change that with `paths.folder_to_save_reconstructed=Recon/` |

For example, `uv run python train.py dataset=c1_descending_t1_v2 run=experiment`.

- Command-line values win over the options above.
- Add `--cfg job` to print the settings without running.
- Each run saves its settings in `Logs/hydra/`.

Weights are looked up in `weights/`, then `Models/Weights/`. `dinov2_base.pth` (for `GastroEnc` and
`GaLoRaEnc`) is the public GastroNet-5M ViT of Boers et al. (2024); where to download it is in
[Pretrained weights](#2-pretrained-weights). The VGG weights (for LPIPS) and the Inception weights (for FID)
are downloaded by their libraries.

---

## 8. Installation

Requirements: Python 3.12 (managed by `uv`), an NVIDIA GPU with a recent driver, Windows or Linux. PyTorch
2.7.1 with CUDA 12.6 wheels comes from the PyTorch index. All versions are pinned in `uv.lock`.

```bash
uv sync                    # creates .venv
uv sync --group dev        # + pytest
uv run python -c "import torch; print(torch.cuda.is_available())"
```

Put the data in `Data/` and the weights in `weights/`:

- `weights/dinov2_base.pth`, needed for `GastroEnc` and `GaLoRaEnc`;
- `weights/Duck16mod_Spec_99_new.pt`, needed for data preparation.

Both are public; the download links are in [Pretrained weights](#2-pretrained-weights).

---

## 9. Running

```bash
uv run python train.py                                                      # default settings (video c1_ascending_t1_v1)
uv run python train.py dataset=c1_descending_t1_v2                          # one video
uv run python train.py dataset=c1_descending_t1_v2 run=experiment           # the paper's 9 combinations
uv run python train.py data.substring_filter=kvasir_<id> run=experiment                 # a Kvasir-Capsule video
uv run python train.py data.substring_filter=hyperkvasir-camera_a_<id>_ run=experiment  # a HyperKvasir video
uv run python train.py dataset=c1_descending_t1_v2 run=pretrained           # evaluate saved models again
uv run python train.py dataset=c1_descending_t1_v2 machine=local \
    experiment.epochs=100                                                   # quick laptop settings
uv run python train.py dataset=c1_descending_t1_v2 checkpoint.enabled=true  # with checkpoint/resume
uv run python train.py dataset=c1_descending_t1_v2 'experiment.models=[VAE,GPVAE_HPA]' \
    'experiment.encoders=[EndoVAEEnc]' experiment.epochs=5                  # small smoke run
uv run python train.py dataset=c1_descending_t1_v2 --cfg job                # print the config, do not run
```

Overrides are `key=value` with no spaces around `=`. Quote lists so the shell leaves the brackets alone.

| Checkpoint option | Default | Meaning |
|---|---|---|
| `checkpoint.enabled` | `false` | Save training state and resume from `Saved_Models/<model>.ckpt.pt` |
| `checkpoint.interval_s` | 900 | Seconds between checkpoints |
| `checkpoint.deadline_margin_s` | 600 | Stop and exit 85 this many seconds before the job's time limit (`SLURM_JOB_END_TIME`, if set) |
| `checkpoint.stop_after_epochs` | `null` | Testing: save and exit 85 after N epochs |

Exit codes: 0 = done, 85 = checkpoint saved (run again to continue), 1 = no GPU, other = error.

For a short run that only checks that everything works, see [Smoke test](#4-smoke-test-a-few-minutes).

---

## 10. Outputs

All outputs are written relative to the working directory (except the reconstructed frames with `machine=local`,
see [Configuration](#7-configuration)).

| Path | Content |
|---|---|
| `Experiment_Summaries.txt` | One table per run, newest first: a row per model with every metric, training time and epochs |
| `Logs/` | Full stdout of each run; `Logs/hydra/` holds each run's composed config |
| `Saved_Models/*.pth` | Trained models (`state_dict_full`: networks, GP state, latents, loss histories). Reused when `experiment.must_always_train_from_scratch=false` |
| `Saved_Models/*.ckpt.pt` | Training checkpoints (`checkpoint.enabled=true`) |
| `Pics/` | Loss curves, RMSE per frame, latent plots, GP posterior and covariance plots |
| `Debug/<video>/` | Comparison images and the four-panel MP4 |
| `Recon/<video>/Frames/` | Every reconstructed frame as a PNG |

`scripts/parse_experiment_summaries.py <Experiment_Summaries.txt>` prints the mean and standard deviation of the
training-frame metrics per model, encoder and decoder; `--json <file>` saves all parsed rows.

---

## 11. Tests

```bash
uv run pytest -m "not slow"    # ~5 min on a CPU
uv run pytest                  # + the two ViT cases (needs dinov2_base.pth, ~6 min more)
```

| Test | What it checks |
|---|---|
| `tests/test_equivalence.py` | Trains tiny models and compares every loss, learning rate, weight and output with recorded reference values (`tests/equivalence/legacy_reference.json`). Exact, except `GPVAE_HPA` at tolerance 1e-4. Also checks that the best epoch is restored |
| `tests/test_checkpoint.py` | A run that is stopped and resumed equals an uninterrupted run, bit for bit |
| `tests/test_hpa_kl.py` | The closed-form HPA block KL against a per-dimension reference computation |
| `tests/test_metrics.py` | Denormalisation and metrics |
| `tests/test_device.py` | The missing-GPU check and `GPVAE_ALLOW_CPU` |
| `tests/test_experiment_config.py` | The Hydra config: defaults, dataset files, paper experiments, overrides, rejected typos |

---

## 12. Citation

If you use this code, please cite the paper:

```bibtex
@article{deboi2026gpvae,
  title   = {Gaussian Process Prior Variational Autoencoder for Endoscopic Videos},
  author  = {De Boi, Ivan and Shi, Xinxing and Jiang, Xiaoyu and Jaspers, Tim J. M. and Caetano, Francisco and
             {\'A}lvarez, Mauricio A. and van der Sommen, Fons and Van der Jeught, Sam},
  journal = {arXiv preprint arXiv:2606.19908},
  year    = {2026},
  url     = {https://arxiv.org/abs/2606.19908}
}
```

The paper is under review at *Medical Image Analysis*; the journal reference will replace this entry once it is
accepted.
