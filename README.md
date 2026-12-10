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

## Contents

1. [Install](#1-install)
2. [Get the pretrained weights](#2-get-the-pretrained-weights)
3. [Get the data](#3-get-the-data)
4. [Check the setup with a short run](#4-check-the-setup-with-a-short-run)
5. [Train and evaluate](#5-train-and-evaluate)
6. [Read the results](#6-read-the-results)
7. [Reproduce the paper](#7-reproduce-the-paper)
8. [How the model works](#8-how-the-model-works)
9. [Code layout](#9-code-layout)
10. [Tests](#10-tests)
11. [Citation](#11-citation)

---

## 1. Install

You need Python 3.12 and an NVIDIA GPU with a recent driver, on Windows or Linux. In the folder that contains
this README:

```bash
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # PyTorch 2.7.1 + CUDA 12.6, pytest; the versions of uv.lock
python -c "import torch; print(torch.cuda.is_available())"   # True = the GPU is found
```

With [`uv`](https://docs.astral.sh/uv/)
```bash
uv sync
```
On Windows, clone the repository into a short folder (e.g. `C:\gpvae`) or enable long paths.
---

## 2. Get the pretrained weights

Put the pretrained weights in `weights/` (also listed in `weights/WEIGHTS.md`):

| File | Needed for | Source |
|---|---|---|
| `weights/dinov2_base.pth` | the ViT encoders `GastroEnc` and `GaLoRaEnc` | The ViT-B/14 pretrained on GastroNet-5M by [Boers et al. (2024)](https://doi.org/10.1016/j.media.2024.103298). Its page on Hugging Face, [`tgwboers/GastroNet-5M_Pretrained_Weights`](https://huggingface.co/tgwboers/GastroNet-5M_Pretrained_Weights), links to the download on [Theta Vision Cortex](https://cortex.thetavision.nl/dataset-provider/listing/2/). Request access there, download the ViT-B checkpoint and save it under this name |
| `weights/Duck16mod_Spec_99_new.pt` | making your own data files ([step 3](#3-get-the-data)) | The DUCK-Net specular-highlight checkpoint of the official implementation of [Yu et al. (2025)](https://github.com/Raven-July/Endoscopic-Artifact-Inpainting); its README links the Google Drive download |

- `dinov2_base.pth` must hold the backbone's `state_dict` itself; it is loaded as is, with `strict=True`.
  Without the file, the code tries to download it from the Hugging Face repository above, which holds no
  weights, so `GastroEnc` and `GaLoRaEnc` stop with a `FileNotFoundError`.
- You can do without it: the `EndoVAEEnc` encoder is trained from scratch, so every model runs with
  `'experiment.encoders=[EndoVAEEnc]'`. The only other pretrained networks, VGG (for LPIPS) and Inception (for
  FID), are downloaded by their libraries.
- Trained models are not released, because of their size (about 0.4 TB for all experiments). They can be retrained with
  the commands in [Reproduce the paper](#7-reproduce-the-paper).

---

## 3. Get the data

Each video is one data file, `<video> 336 X Ym01sGM.npz`, read from the folder `paths.folder_data` (default
`Data/`). Three samples come with the repository, stored with Git LFS (run `git lfs pull` after cloning):

| File | Video |
|---|---|
| `Data/c3vd/c1_descending_t1_v2 336 X Ym01sGM.npz` | C3VDv2 `c1_descending_t1_v2` |
| `Data/kvasir/kvasir_7ad22d50ebaf4596 336 X Ym01sGM.npz` | Kvasir-Capsule `7ad22d50ebaf4596` (the first 1,001 frames, numbered 1000-2000) |
| `Data/hyperkvasir/hyperkvasir-camera_a_b2c2110b-4047-4b5f-aaa4-0e2cc4ace9ed_ 336 X Ym01sGM.npz` | HyperKvasir `b2c2110b-4047-4b5f-aaa4-0e2cc4ace9ed` |

They are in subfolders, so point `paths.folder_data` at one of them to use it, e.g. `paths.folder_data=Data/c3vd`.

### The videos of the paper

The experiments use 9 videos of C3VDv2 (paper, Table 2), 9 of Kvasir-Capsule (paper, Appendix E) and 9 of
HyperKvasir:

| Dataset | Source files | Video names (data files) |
|---|---|---|
| C3VDv2 | the frame folders of `c1_ascending_t1_v1`, `c1_descending_t1_v2`, `c1_descending_t2_v3`, `c1_rectum_t2_v2`, `c1_rectum_t4_v3`, `c1_transverse2_t1_v2`, `c2_cecum_t3_v2`, `c2_sigmoid_t2_v2`, `c2_transverse2_t1_v3` | the same names |
| Kvasir-Capsule, mainly normal mucosa | `df6b47bafe5143f5.mp4`, `4560e83f9afc4685.mp4`, `fe5d372e43f94f68.mp4`, `d7a271f233ba4a40.mp4`, `07c1fa15a20a4398.mp4`, `3c8d5f0b90d7475d.mp4` | `kvasir_<file name without .mp4>`, e.g. `kvasir_df6b47bafe5143f5` |
| Kvasir-Capsule, one lesion type each | `0728084c8da942d9.mp4`, `7ad22d50ebaf4596.mp4`, `b2134f4a6f864613.mp4` | `kvasir_0728084c8da942d9`, `kvasir_7ad22d50ebaf4596`, `kvasir_b2134f4a6f864613` |
| HyperKvasir, polyps | `1ddbfddd-24e5-41cf-a3c3-bab8e92def55.avi`, `2a200509-e1d3-46bd-8ae7-7fb1a8491709.avi`, `b2c2110b-4047-4b5f-aaa4-0e2cc4ace9ed.avi`, `d711a386-407f-4200-a355-f14fd3f0af83.avi` | `hyperkvasir-camera_a_<file name without .avi>_` (with the final underscore), e.g. `hyperkvasir-camera_a_b2c2110b-4047-4b5f-aaa4-0e2cc4ace9ed_` |
| HyperKvasir, quality of mucosal view (BBPS 2-3) | `31573497-b434-4c27-86ba-a53a65d5f9ce.avi`, `33143cb2-a5ef-4bab-b25e-148a8076e5dd.avi`, `4dd27426-9dce-4d8f-8d98-5baf4f5d0b68.avi`, `8ca9db2d-4ccc-4b15-bf80-60198b86b047.avi`, `dc7d389f-4c20-47d2-bf1b-1da475ef4a14.avi` | as above |

### Data pre-processing

`scripts/make_npz.py` turns a video (`--video`) or a folder of frames (`--frames`) into a data file in `Data/`.
It reads frames `--first` to `--last` (0-based, both included; at most `--max-frames`, 2,000), resizes them so
the shorter side is 336 px (Lanczos), crops the centre, normalises them and computes the valid-pixel mask.

- **C3VDv2:** download [C3VDv2](https://durrlab.github.io/C3VDv2/) and point the script at the video's frames:

  ```bash
  python scripts/make_npz.py --frames <folder with the frames of c1_descending_t1_v2> --name c1_descending_t1_v2 --out Data
  ```

- **Kvasir-Capsule:** download the videos from [the Kvasir-Capsule dataset](https://osf.io/dv2ag/). Every
  video uses its first 1,001 frames:

  ```bash
  python scripts/make_npz.py --video df6b47bafe5143f5.mp4 --first 0 --last 1000 --name kvasir_df6b47bafe5143f5 --out Data
  ```

  A file made this way numbers the frames 0-1000; the included sample numbers the same frames 1000-2000.

- **HyperKvasir:** download the labeled videos from
  [the HyperKvasir dataset](https://datasets.simula.no/hyper-kvasir/), or only these 9 from
  [its OSF page](https://osf.io/mh9sj/) (`labeled-videos/lower-gi-tract/`, folders
  `pathological-findings/polyps` and `quality-of-mucosal-view/BBPS-2-3`). Every video uses at most its first
  2,000 frames, the script's default, so `--first` and `--last` are not needed: 1,053 frames for `b2c2110b`,
  1,402 for `dc7d389f`, 1,584 for `d711a386`, 1,649 for `8ca9db2d` and 2,000 for the other five.

  ```bash
  python scripts/make_npz.py --video b2c2110b-4047-4b5f-aaa4-0e2cc4ace9ed.avi --name hyperkvasir-camera_a_b2c2110b-4047-4b5f-aaa4-0e2cc4ace9ed_ --out Data
  ```

  The HyperKvasir files of the paper's runs, including the included sample, have a larger mask
  : besides the specular highlights, it leaves out most of the green overlay box, the on-screen
  text and the black corners. `make_npz.py` does not mask these, so its metrics are not directly comparable
  with those of the paper's runs.

**The mask.** DUCK-Net (`scripts/utils/MaskPixels.py:detect_specular_ducknet`) runs on the frame, padded with
reflected borders, at 256 × 256. A pixel is invalid when its specular probability is above 0.1 or its grayscale
intensity is above 225 (bright highlights the network can miss); the combined mask is then dilated with a
5 × 5 kernel, twice (paper, Section 4.4). Other detectors (banding, blur, threshold speculars, over-exposure)
exist but are switched off. Mask previews are written to `Resulting_Masks/`.

`scripts/prepare_dataset.py` does the same for a folder of PNGs, driven by the settings `paths.img_src_folder`,
`data.substring_filter` and `data.resolution`. It writes three normalisations; training reads only `Ym01sGM`.

### File format

| Key | Shape | Content |
|---|---|---|
| `x` | `(N, 1)` int | Frame numbers, as in the source video. They need not be contiguous |
| `Y` | `(N, 336·336·3)` float32 | Frames, flattened HWC. RGB in [0, 1], then standardised per channel with fixed statistics: mean (0.640, 0.361, 0.313), std (0.190, 0.156, 0.141) |
| `M` | `(N, 336·336)` uint8 | Valid-pixel mask: 1 = use, 0 = artefact (specular highlight) |
| `means`, `stds` | `(3,)` | The normalisation above, used to get back to RGB in [0, 1] for the metrics |

---

## 4. Check the setup with a short run

Before a long run, train two models for 3 epochs on a sample (a few minutes):

```bash
# C3VDv2
python train.py dataset=c1_descending_t1_v2 paths.folder_data=Data/c3vd \
  'experiment.models=[VAE,GPVAE_HPA]' 'experiment.encoders=[EndoVAEEnc]' experiment.epochs=3
# Kvasir-Capsule
python train.py data.substring_filter=kvasir_7ad22d50ebaf4596 paths.folder_data=Data/kvasir \
  'experiment.models=[VAE,GPVAE_HPA]' 'experiment.encoders=[EndoVAEEnc]' experiment.epochs=3
# HyperKvasir
python train.py data.substring_filter=hyperkvasir-camera_a_b2c2110b-4047-4b5f-aaa4-0e2cc4ace9ed_ \
  paths.folder_data=Data/hyperkvasir \
  'experiment.models=[VAE,GPVAE_HPA]' 'experiment.encoders=[EndoVAEEnc]' experiment.epochs=3
```

- The setup works when the run ends with exit code 0 and `Experiment_Summaries.txt` has a new table with one
  row per model. The metrics of a 3-epoch model mean nothing.
- Add `GastroEnc` to `experiment.encoders` to also check the ViT weights, and run once more with
  `'experiment.models=[MSVQ_VAE]' 'experiment.encoders=[MSVQEnc]'` to check the MSVQ-VAE baseline.
- Delete `Saved_Models/` afterwards (or run the check in another folder). Otherwise `run=pretrained` loads these
  3-epoch models instead of training new ones.
- Without a GPU the run stops with exit code 1. `GPVAE_ALLOW_CPU=1` runs it on the CPU, much more slowly.
- `pytest -m "not slow"` checks the code without data or GPU (see [Tests](#10-tests)).

---

## 5. Train and evaluate

### One command per video

The paper compares ten models per video (paper, Table 1): the nine combinations of the models `VAE`,
`GPVAE_HPA`, `GPVAE_SPA` with the encoders `EndoVAEEnc`, `GastroEnc`, `GaLoRaEnc`, plus the `MSVQ_VAE`
baseline. `run=experiment` trains and evaluates the nine combinations on one video: at most 500 epochs, 20 % of
the frames held out as test frames, seed 42.

Pick a C3VDv2 video with `dataset=` (one of the files in `conf/dataset/`), and any other video with
`data.substring_filter=` (the data file name before ` 336 X ...`). On the samples:

```bash
python train.py dataset=c1_descending_t1_v2 paths.folder_data=Data/c3vd run=experiment
python train.py data.substring_filter=kvasir_7ad22d50ebaf4596 paths.folder_data=Data/kvasir run=experiment
python train.py data.substring_filter=hyperkvasir-camera_a_b2c2110b-4047-4b5f-aaa4-0e2cc4ace9ed_ \
  paths.folder_data=Data/hyperkvasir run=experiment
```

`MSVQ_VAE` has its own encoder and decoder, so it gets a command of its own:

```bash
python train.py dataset=c1_descending_t1_v2 paths.folder_data=Data/c3vd run=experiment \
  'experiment.models=[MSVQ_VAE]' 'experiment.encoders=[MSVQEnc]'
```

For data files you made yourself in `Data/`, leave out `paths.folder_data`.

### What a run does

```mermaid
flowchart LR
    N["NPZ<br/>x, Y, M, means, stds"] --> L[load_video]
    L --> S["split_frames<br/>train / test, sorted by x"]
    S --> F{"for each allowed<br/>(model, encoder, decoder)"}
    F --> B[build_model]
    B --> T["train_vae / train_msvq<br/>(+ checkpoints)"]
    T --> E["evaluate_model<br/>image- and time-encoded<br/>RMSE · SSIM · PSNR · FID"]
    E --> P[plots, videos, PNGs]
    E --> R[Experiment_Summaries.txt]
```

`gpvae_endo/pipeline.py:run` reads the settings, opens the log, seeds the random number generators and checks
for a GPU. It loads the video and splits the frames into training and test frames:

- by default `data.percentage_for_test` (20 %) of the frames, drawn with a fixed `random_state=42`, so the test
  frames are the same for every seed and every model;
- with `data.must_use_gap_for_test=true`, a contiguous block of `data.gap_size` frames in the middle of the
  video instead;
- with `data.percentage_for_tail`, also the last part of the video (extrapolation).

It then trains every combination of model, encoder and decoder that `experiment.allowed_pairs_per_model`
permits, saves it in `Saved_Models/`, evaluates it and adds its row to the summary table.

- Each model trains for at most the given number of epochs. Early stopping (25 epochs without improvement) is
  active only in the second half of the epochs, so a run may stop sooner.
- The models of one run share the random number generator. Evaluation draws random numbers too, so a model's
  initial weights depend on the models that ran before it in the same run.

### Settings

Every setting and its default is in `gpvae_endo/config.py`. Change any of them on the command line as
`key=value`, with no spaces around `=`; quote lists so the shell leaves the brackets alone:

```bash
python train.py dataset=c1_descending_t1_v2 experiment.epochs=50 data.seed=7
python train.py dataset=c1_descending_t1_v2 'experiment.models=[VAE]' 'experiment.encoders=[EndoVAEEnc]'
```

The folders of `conf/` hold ready-made groups of settings, combined on the command line:

| Option | Use it for |
|---|---|
| `dataset=<video>` | one of the 9 C3VDv2 videos (300 epochs, unless `run=` sets another number) |
| `run=experiment` | the paper's nine combinations, 500 epochs, 20 % test frames |
| `run=pretrained` | the same, but evaluate the models already in `Saved_Models/` instead of training them |
| `run=full_training`, `gap`, `latent_dim`, `no_mask` | the other paper experiments (see [Reproduce the paper](#7-reproduce-the-paper)) |
| `machine=local` | quick tests on a laptop: batch 8, smaller LPIPS resolution, fewer combinations, 100 epochs (`dataset=` and `run=` override the epochs). It writes the reconstructed frames to `C:/Endo/Recon/`; change that with `paths.folder_to_save_reconstructed=Recon/` |

- Values given on the command line win over these groups.
- Without `dataset=` or `data.substring_filter=`, the run uses `c1_ascending_t1_v1` from `Data/`.
- `--cfg job` prints the settings without running. Each run saves its settings in `Logs/hydra/`.

### Evaluating saved models again

`run=pretrained` loads the models of `run=experiment` from `Saved_Models/` and evaluates them without training
(a model that is not there is trained). For another experiment, add
`experiment.must_always_train_from_scratch=false` to its command, e.g.
`run=full_training experiment.must_always_train_from_scratch=false`. A saved model is found by its file name,
which holds the model, video, kernel, encoder, decoder, latent size, LPIPS, mask, GAN, gap and test-percentage
settings, but not the number of epochs or the seed: a model trained with other epochs or another seed is
loaded as if it matched.

### Long runs and Slurm

With `checkpoint.enabled=true` the training loop saves its full state at epoch boundaries (weights, optimiser,
learning-rate schedules, early-stopping state, best epoch, loss histories and every random number generator) and
resumes from it when run again. A resumed run is bit-identical to an uninterrupted one. A checkpoint whose
settings differ from the current run is refused.

| Option | Default | Meaning |
|---|---|---|
| `checkpoint.enabled` | `false` | Save training state and resume from `Saved_Models/<model>.ckpt.pt` |
| `checkpoint.interval_s` | 900 | Seconds between checkpoints |
| `checkpoint.deadline_margin_s` | 600 | Save and exit with code 85 when the next epoch would end within this many seconds of the job's time limit (`SLURM_JOB_END_TIME`; without it there is no limit) |
| `checkpoint.stop_after_epochs` | `null` | For testing: save and exit with code 85 after N epochs |

Exit codes: 0 = done, 85 = checkpoint saved (run the same command again to continue), 1 = no GPU,
other = error. A Slurm script can resubmit itself while the exit code is 85.

---

## 6. Read the results

All outputs are written relative to the working directory (except the reconstructed frames with
`machine=local`):

| Path | Content |
|---|---|
| `Experiment_Summaries.txt` | One table per run, newest first: a row per model with every metric, training time and epochs |
| `Logs/` | Full output of each run; `Logs/hydra/` holds each run's settings |
| `Saved_Models/*.pth` | Trained models: networks, GP state, latents, loss histories |
| `Saved_Models/*.ckpt.pt` | Training checkpoints (`checkpoint.enabled=true`) |
| `Pics/` | Loss curves, RMSE per frame, latent trajectories (optionally 2-D and PCA), GP posterior per latent dimension with its uncertainty band, prior covariance (optional) |
| `Debug/<video>/` | Comparison images, and an MP4 of 2 × 2 panels: run information and original on top, original with mask and reconstruction below |
| `Recon/<video>/Frames/` | Every reconstructed frame as a PNG (`evaluation.must_reconstruct_all`) |

### The metrics

Every model reconstructs frames in two ways, and both are scored on the training (`tr`) and test (`te`) frames:

| Suffix | Path | Available for |
|---|---|---|
| `im` (image-encoded) | frame → encoder mean → decoder | All models |
| `t` (time-encoded) | frame number → GP posterior mean → decoder | GP-VAE models only |

**`te_t` is the main metric**: how well the model reconstructs frames it never saw, from their position in time
alone. In the MP4 and in `Recon/`, training frames are image-encoded and test frames time-encoded, so the test
frames of `VAE` and `MSVQ_VAE`, which cannot time-encode, are black.

<p align="center">
  <img src="docs/figures/test_split.jpg" alt="Left: time-encoded test RMSE rises from about 0.020-0.023 at 10% to 0.031-0.037 at 60% held-out frames. Right: mean GP posterior uncertainty on the held-out frames for the same six GP-VAE configurations" width="800">
</p>

*Held-out frames vs test percentage (paper, Fig. 3), averaged over the nine C3VDv2 videos. Left: `te_t` RMSE
of the six GP-VAE configurations at 10–60 % held-out frames. Right: their mean GP posterior uncertainty on
the held-out frames. Its level depends on the learned kernel hyper-parameters, so compare it within one
configuration, not across configurations.*

The metrics (`gpvae_endo/evaluation/metrics.py`) are computed on frames converted back to RGB in [0, 1]. With
`data.must_use_mask=true` (the default), RMSE, SSIM and PSNR cover only the valid pixels; FID always uses whole
frames.

| Metric | Implementation | Better |
|---|---|---|
| RMSE | Root-mean-square error per pixel | lower |
| SSIM | SSIM map averaged over the valid pixels | higher |
| PSNR | From the masked MSE, data range 1 | higher |
| FID | `torchmetrics` `FrechetInceptionDistance`, 2048-d Inception features, uint8 frames | lower |

The metrics match the corrected tables of the paper's revised version, whose denormalisation of the frames
differs from that of the first version.

`scripts/parse_experiment_summaries.py <Experiment_Summaries.txt>` prints the mean and standard deviation of the
training-frame metrics per model, encoder and decoder; `--json <file>` saves all parsed rows.

<p align="center">
  <img src="docs/figures/reconstructions.jpg" alt="Frame 50 of each of the nine C3VD videos: original, masked frame (mask in blue), VAE reconstruction, GPVAE-HPA reconstruction, and their difference map with a magnified 64x64 region" width="650">
</p>

*Frame 50 of each C3VDv2 video (paper, Fig. 2). Columns: original frame, valid-pixel mask (invalid pixels in
blue), `VAE` reconstruction, `GPVAE_HPA` reconstruction (both `EndoVAEEnc` + `EndoVAEDec`), and the
difference between the two reconstructions, scaled per video. The cyan box marks the 64 × 64 region where
the two reconstructions differ most; it is magnified in the insets. The `VAE` reconstructions are blurrier.*

---

## 7. Reproduce the paper

### Training runs

Each model is fitted to one video, so every experiment is run once per video. Unless the table says otherwise,
run it for the nine combinations (the default) and once more for MSVQ-VAE
(`'experiment.models=[MSVQ_VAE]' 'experiment.encoders=[MSVQEnc]'`). Each command starts with
`python train.py` and expects the data files in `Data/` (for the samples, add `paths.folder_data`).

| Experiment | Paper | Command | Epochs (max) |
|---|---|---|---|
| Full training: every frame is used for training | Tables 3, 4, 5, Figures 2, 5, 6, 7 | `dataset=<video> run=full_training` | 500 |
| Missing frames: 10 % of the frames held out | Section 5.2, Figures 3, 4, Table 8 | `dataset=<video> run=experiment data.percentage_for_test=10` | 500 |
| Missing frames: 20, 40 or 60 % of the frames held out | Section 5.2, Figures 3, 4, Table 8 | `dataset=<video> run=experiment data.percentage_for_test=<20, 40 or 60> experiment.epochs=300` | 300 |
| Gap: 10 consecutive frames held out | Section 5.4, Figure 8 | `dataset=<video> run=gap` | 300 |
| Latent dimension 8, 16, 32, 64, 128 (256 is full training) | Section 5.5, Figures 9, 10 | `dataset=<video> run=latent_dim experiment.latent_dim=<dim>` | 300 |
| Masking ablation: trained without the mask (`VAE`, `GPVAE_HPA`, `GPVAE_SPA` with `EndoVAEEnc` only) | Section 4.4, Appendix C, Table 7 | `dataset=<video> run=no_mask` | 500 |
| VAE latent interpolation baseline | Appendix D, Table 8 | No extra run: it uses the `VAE` models of the missing-frames run with the same split | as that run |
| Kvasir-Capsule: 20 % of the frames held out | Appendix E, Tables 9, 10, Figure 11 | `data.substring_filter=kvasir_<id> run=experiment` | 500 |
| HyperKvasir: 20 % of the frames held out (the nine combinations only, without `MSVQ_VAE`) | — | `data.substring_filter=hyperkvasir-camera_a_<id>_ run=experiment` | 500 |

All rows except the last two use the nine C3VDv2 videos.

- **Latent dimension.** Always give `experiment.latent_dim=` with `run=latent_dim`; without it the run uses 256.
- **Masking ablation.** Without the mask the metrics are also computed on all pixels; Table 7 compares both
  ablation arms on the valid pixels.
- **Seeds.** Every run uses seed 42 (`data.seed`). As stated in the paper (Section 5.5), runs of the
  latent-dimension study whose training failed were repeated, with a different seed if needed.

### From runs to tables and figures

The tables and figures are made from `Experiment_Summaries.txt`, `Saved_Models/` and `Recon/` with the scripts
below. Their default folders are those of the machine they were written on. Most scripts take your own folders
as command-line options (`--help`); `From_Cam2W_to_poses.py` and `Compare_Resulting_Poses.py` have none, so edit
the paths at the top of those files.

| Paper | Script |
|---|---|
| Tables 3 and 4 | `scripts/parse_experiment_summaries.py` on the full-training runs |
| Tables 9 and 10 | the test columns (`*_te_im`, `*_te_t`) of `Experiment_Summaries.txt` of the Kvasir-Capsule runs |
| HyperKvasir results | the test columns of `Experiment_Summaries.txt` of the HyperKvasir runs |
| Table 6, Figures 5 to 7 (camera paths) | `scripts/utils/VisualOdometry.m` (classical visual odometry), the PoseNet of SHADeS (Daher et al.), `scripts/utils/From_Cam2W_to_poses.py` (C3VDv2 ground-truth poses), `scripts/utils/Compare_Resulting_Poses.py` (alignment and comparison of the paths) |
| Figure 2 | `scripts/utils/make_reconstruction_grid.py --frame 50`: the grid of original, masked, `VAE` and `GPVAE_HPA` frames (the default is frame 100; the paper's box and insets are not drawn) |
| Figure 3 | `scripts/utils/summarize_test_percentage_rmse.py` |
| Figures 9 and 10 | `scripts/utils/summarize_latent_dim_rmse.py` |
| Figure 11 | the reconstructed frames in `Recon/` of the Kvasir-Capsule runs |
| Paired per-video statistics (bootstrap CIs, Wilcoxon signed-rank tests, Holm correction), Sections 5.1 to 5.3, Appendices C to E | *to be added* |
| Table 5 and the temporal columns of Table 7 (flow-warping error, tOF) | *to be added* |
| Table 7, pixel metrics on the valid pixels | *to be added* |
| Table 8 (VAE latent interpolation) | *to be added* |
| Figure 4 (uncertainty vs error) | *to be added* |
| Figure 8 | *to be added*. `scripts/utils/plot_latent_space_all_videos.py` plots only the image-encoded latents of full-training models (`VAE` and `GPVAE_HPA` by default), without the gap and the time-encoded points |

---

## 8. How the model works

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
| Encoder | $q(z_i \mid y_i) = \mathcal{N}(\mu_\phi(y_i), \operatorname{diag}\sigma^2_\phi(y_i))$ |
| Decoder | $\hat y_i = g_\theta(z_i)$, a deterministic image in the normalised pixel space |
| Prior, `VAE` | $p(z_i) = \mathcal{N}(0, I)$, independent across frames |
| Prior, GP-VAE models | For each latent dimension $q$ independently, $Z_{:,q} \mid x \sim \mathcal{N}(0, K_{xx} + \sigma_n^2 I)$. Every GP KL below uses this covariance, noise included, restricted to the frames involved (plus a $10^{-6}$ jitter) |

The GP kernel is a scaled Cauchy kernel over the raw frame numbers (`experiment.kernel=CAUCHY`; `RBF` and
`MATERN` are also available):

$$k(x, x') = s \cdot \frac{1}{1 + (x - x')^2 / \ell^2}$$

Its hyper-parameters are learned with the networks, inside hard bounds (`gpvae_endo/gp/gp.py`): lengthscale
$\ell \in [1, 30]$ frames, output scale $s \in [0.5, 10]$, noise $\sigma_n^2 \in [10^{-3}, 1]$. With
`data.use_x_scaling=true` the frame numbers are min-max scaled to [0, 1] and the lengthscale bounds become
[0.025, 2].

### Loss

Every model except `MSVQ_VAE` minimises, per mini-batch,

$$\mathcal{L} = w_\text{mse} \cdot \text{MSE}_M(\hat y, y) + w_\text{lpips} \cdot \text{LPIPS}(\hat y, y) + \beta(t) \cdot w_\text{kl} \cdot \text{KL}$$

with $z$ drawn by the reparameterisation trick.

- $\text{MSE}_M$ is the squared error summed over the valid pixels, divided by their number.
- LPIPS uses the VGG backbone, on both images bilinearly resized to `training.lpips_res` (256). The mask is not
  applied to this term.
- The weights are `training.loss_weights` = {mse 4, lpips 2, kl 1}. An optional PatchGAN term on the decoder
  output is off (`training.gan.enabled=false`).
- $\beta(t)$ is 0 for the first `training.warmup_epochs` (50) epochs, then rises linearly to `max_beta` over
  `training.ramp_epochs` (50) epochs. `max_beta` is 1e-2 for `VAE` and 1e-3 for the GP-VAE models, fixed in the
  model classes.

The models differ in the KL term (`compute_kl_term`):

| Model | KL term | Cost per step |
|---|---|---|
| `VAE` | $\text{KL}(q(z_i) \,\Vert\, \mathcal{N}(0, I))$, summed over $Q$, averaged over the batch | $O(bQ)$ |
| `GPVAE_HPA` | Neighbour-block approximation (Shi et al. 2025). For each batch frame $i$, the block $B_i$ is $i$ and its $H$ nearest frames in time (`experiment.nr_of_neighbours` = 50). The KL is between $q(Z_{B_i})$ and the GP prior restricted to $B_i$, divided by the block size and averaged over $Q$. The block's encodings are computed once per epoch, without gradient, so this KL trains the GP hyper-parameters, not the encoder | $O(b H^3)$ |
| `GPVAE_SPA` | Neighbour conditional. The KL is between $q(z_i)$ and the GP conditional $p(z_i \mid z_{\text{nb}(i)}) = \mathcal{N}(\alpha_i^\top z_{\text{nb}(i)}, v_i)$ given the neighbours' encodings of the epoch, averaged over $Q$ and scaled by $N/b$ | $O(b H^3)$ |
| `MSVQ_VAE` | No KL. A multi-scale vector-quantised autoencoder with an EMA codebook and a commitment loss; a non-GP baseline | — |

- HPA and SPA build a fixed k-nearest-neighbour graph over the frame numbers once. HPA computes its block KL in
  closed form: the prior covariance $K_B$ is shared by all $Q$ dimensions and the encoder covariance is
  diagonal, so $\operatorname{tr}(K_B^{-1}S) = \sum_k (K_B^{-1})_{kk}\, s^2_k$, and one batched Cholesky per
  block covers all dimensions.
- `GPVAE_Casale`, the base class of HPA and SPA, holds the full KL over all $N$ frames (Casale et al. 2018),
  $O(QN^3)$ per step. It is not one of the paper's models and cannot be trained: its KL stops with a
  `TypeError` once β > 0, and its trace term is $\operatorname{tr}(K^{-2}S)$ instead of
  $\operatorname{tr}(K^{-1}S)$.

### Predicting a frame from its frame number

After training, the GP models predict a latent for any frame number $x_*$ by GP regression on the encoder means
$\mu$ of the training frames (`time_encode`):

$$\bar z_{*,q} = K_{*x}\,(K_{xx} + \sigma_n^2 I)^{-1}\,\mu_{:,q}, \qquad
\operatorname{Var}(z_*) = K_{**} - K_{*x}(K_{xx} + \sigma_n^2 I)^{-1}K_{x*}$$

The decoder turns $\bar z_*$ into a frame; this is how test frames are reconstructed without being seen. The
posterior variance is the same for every latent dimension and is plotted as an uncertainty band.

<p align="center">
  <img src="docs/figures/latent_trajectories.jpg" alt="3-D PCA projections of VAE and GPVAE_SPA latent trajectories for the nine C3VD videos; time-encoded points coloured by relative GP posterior uncertainty, highest inside the held-out 10-frame gap" width="750">
</p>

*Image-encoded vs time-encoded latents (paper, Fig. 8): 3-D PCA projections for `VAE` and `GPVAE_SPA`
(`EndoVAEEnc` + `EndoVAEDec`) on the nine C3VDv2 videos, with a contiguous 10-frame gap held out. The squares
are latents predicted from the frame number alone. They follow the image-encoded trajectory, and their
GP uncertainty (yellow = low, red = high, scaled per video) rises inside the gap.*

### Encoders and decoders

The encoders take frames in `(B, H, W, C)` layout. All except `MSVQEnc` output `(mu, logvar)`, each `(B, Q)`.

| Name | Class | Structure | Trained |
|---|---|---|---|
| `EndoVAEEnc` | `networks/endovae.py:EndoVAEEncoder` | Stride-2 4×4 conv + ReLU stack: 336→168→84→42→21 px, channels 32→64→128→256. Flattened (256·21·21 = 112,896) → `Linear` → 2Q | All |
| `GastroEnc` | `networks/vit.py:GastronetViTEncoder` | ViT-B/14 pretrained on GastroNet-5M (`dinov2_base.pth`). Input resized to 224 px; the 768-d CLS feature goes to an MLP head 768→1024→512→512→2Q (GELU, dropout 0.1) | Head only. The backbone is frozen, so its features are computed once for all frames and cached |
| `GaLoRaEnc` | `networks/vit.py:GastronetViTEncoderLoRABackbone` | Same ViT at 336 px, with rank-8 LoRA adapters (`networks/lora.py`) on the `qkv`, `proj`, `fc1` and `fc2` linears, plus the same MLP head | Head + LoRA adapters |
| `CNNEnc` | `networks/cnn.py:CNNEncoder` | Generic conv encoder that downsamples until the feature map is `training.min_spatial` (8) | All |
| `MSVQEnc` | `networks/msvq.py:MSVQEncoder` | Multi-scale conv blocks (3×3, 5×5 and 7×7 branches); outputs a feature map. `MSVQ_VAE` only | All |

| Name | Class | Structure |
|---|---|---|
| `EndoVAEDec` | `networks/endovae.py:EndoVAEDecoder` | Mirror of `EndoVAEEnc`. Outputs the normalised pixel values directly (no output activation) |
| `CNNDecRes` | `networks/cnn.py:CNNDecoderResidual` | Upsampling conv decoder with residual GroupNorm blocks |
| `MSVQDec` | `networks/msvq.py:MSVQDecoder` | Decoder of the quantised feature map. `MSVQ_VAE` only |

`CNNEnc` and `CNNDecRes` are not used in the paper; to run them, add their pair to
`experiment.allowed_pairs_per_model`.

In `MSVQ_VAE` the encoder's feature map is flattened and mapped by a linear layer to a latent vector of size
`experiment.latent_dim`. A second linear layer maps it back to a feature map, which is quantised against an
EMA-updated codebook of `experiment.codebook_size` (256) entries before decoding. Its loss is
5 · masked MSE + 2 · LPIPS + 0.25 · commitment loss, and it always trains with batch size 8.

### Training loop

`training/loop.py:train_vae` trains `VAE` and the GP-VAE models. Each epoch:

1. `GPVAE_HPA` and `GPVAE_SPA` only: encode every training frame without gradient, for the neighbour terms of
   the KL.
2. Shuffle the training frames. For each mini-batch (`experiment.batch_size`, 64): encode, sample $z$, decode,
   compute the loss, clip the gradient norm to 1.0 and take an Adam step. A batch with a non-finite loss is
   skipped.
3. Log the epoch means of the loss terms, β, the learning rate and, for GP models, the current ℓ, s and σ²ₙ.
4. Check early stopping and step the learning-rate schedule.

- **Learning rates.** Adam at `experiment.learning_rate` (1e-3); the GP hyper-parameters get 10× that rate. The
  LoRA adapters of `GaLoRaEnc` train at `training.lora_lr` (1e-5) in `VAE`, but at 1e-3 in the GP-VAE models.
  The rate warms up linearly from 0.1× to 1× over `training.warmup_epochs`, then decays with a cosine schedule
  to 1e-5.
- **Best epoch.** The weights of the epoch with the lowest training loss are restored at the end. Only epochs at
  the full KL weight (β = `max_beta`) are candidates, because earlier epochs have a lower loss only through a
  lower β; if training stops before β reaches its maximum, the last epoch is kept. Afterwards every training
  frame is encoded once more, and `time_encode` conditions on these means.
- **MSVQ-VAE** (`training/msvq_loop.py:train_msvq`) shuffles the frames once, before the first epoch, chooses the
  best epoch among all epochs, and does not encode the training frames again afterwards.

---

## 9. Code layout

```
train.py                       command line (Hydra): python train.py dataset=<video> [key=value ...]
conf/                          setting groups: machine/local, dataset/ (the 9 C3VDv2 videos), run/ (experiment,
                               pretrained, full_training, gap, latent_dim, no_mask)
gpvae_endo/                    the package
  cli.py                       runs one experiment and turns the outcome into an exit code
  pipeline.py                  one experiment run, end to end
  config.py                    every setting and its default (the typed schema for conf/)
  paths.py                     output folders, weights folder
  data/dataset.py              NPZ loading, train/test split, frame-number scaling
  networks/                    endovae.py, cnn.py, vit.py + lora.py, msvq.py, gan.py, blocks.py,
                               duck_net.py, dinov2/ (ViT backbone code)
  gp/gp.py, gp/kernels.py      GPyTorch ExactGP with bounded hyper-parameters; Cauchy kernel
  models/                      vae.py, gpvae_casale.py, gpvae_neighbours.py (HPA, SPA), msvq_vae.py,
                               adversarial.py (optional decoder GAN), factory.py (builds a model, names its file)
  training/                    loop.py, msvq_loop.py, checkpoint.py, progress.py (early stopping)
  evaluation/                  evaluate.py (everything after training), metrics.py
  viz/                         training curves, latents, GP posterior, image comparisons, videos
  reporting/summary.py         the Experiment_Summaries table
  utils/                       device check, seeding and random state, logging, atomic writes
scripts/                       make_npz.py, prepare_dataset.py, parse_experiment_summaries.py,
                               utils/ (analysis and plotting scripts)
docs/figures/                  figures from the paper, used in this README
docs/review_scripts/           bug checks and time per training step
tests/                         pytest suite
```

Model classes:

```
nn.Module
└── VAEModel                      models/vae.py               networks, loss, N(0, I) KL, encode/decode, save/load
    └── GPVAECasaleModel          models/gpvae_casale.py      GP prior, full KL, time_encode()
        └── NeighbourGPVAEModel   models/gpvae_neighbours.py  kNN graph
            ├── GPVAEHPAModel                                 block KL
            └── GPVAESPAModel                                 conditional KL
MSVQVAEModel                      models/msvq_vae.py          own model and training loop
```

---

## 10. Tests

```bash
pytest -m "not slow"    # ~5 min on a CPU, no data or GPU needed
pytest                  # + the two ViT cases (needs dinov2_base.pth, ~6 min more)
```

| Test | What it checks |
|---|---|
| `tests/test_equivalence.py` | Trains tiny models and compares every loss, learning rate, weight and output with recorded reference values (`tests/equivalence/legacy_reference.json`). Exact, except `GPVAE_HPA` at tolerance 1e-4. Also checks that the best epoch is restored |
| `tests/test_checkpoint.py` | A run that is stopped and resumed equals an uninterrupted run, bit for bit |
| `tests/test_hpa_kl.py` | The closed-form HPA block KL against a per-dimension reference computation |
| `tests/test_metrics.py` | Denormalisation and metrics |
| `tests/test_device.py` | The missing-GPU check and `GPVAE_ALLOW_CPU` |
| `tests/test_experiment_config.py` | The settings: defaults, dataset files, paper experiments, overrides, rejected typos |

---

## 11. Citation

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
