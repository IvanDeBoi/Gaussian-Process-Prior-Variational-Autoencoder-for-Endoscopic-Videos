"""Settings: which video, which models, how long to train, what to compute afterwards.

Every setting and its default (the values of the original ``config_endo.py``, ``is_on_HPC = True``) is
defined once, in the dataclasses below (:class:`Config` and its parts).
They are registered with Hydra as the schema ``base_config``, so the YAML files in ``conf/`` and
command-line overrides are type-checked and unknown keys are rejected, e.g.

    python train.py dataset=c1_descending_t1_v2 run=experiment experiment.epochs=50

The code that trains and evaluates reads two flat objects built from the final :class:`Config`:

* :class:`ExperimentConfig` (:meth:`Config.experiment_config`) -- what to run: video, models, epochs, batch
  size, test split, which metrics and plots;
* :class:`ModelSettings` (:meth:`Config.model_settings`) -- training details the model code uses: LR
  warm-up, KL ramp, loss weights, early stopping, LoRA, GAN, LPIPS resolution.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch

# Per-channel normalisation of the GastroNet backbone; the "m01sG" data files are normalised with it.
GASTRONET_MEAN = [0.64041256, 0.36125767, 0.31330117]
GASTRONET_STD = [0.18983584, 0.15554344, 0.14093774]

_DEFAULT_PAIRS = [["EndoVAEEnc", "EndoVAEDec"], ["GastroEnc", "EndoVAEDec"], ["GaLoRaEnc", "EndoVAEDec"]]


# ------------------------------------------------ schema ----------------------------------------------------
@dataclass
class PathsConfig:
    folder_data: str = "Data/"
    folder_output: str = "Pics/"
    folder_logs: str = "Logs/"
    folder_poses: str = "Poses/"
    folder_to_save_models: str = "Saved_Models/"
    folder_to_save_reconstructed: str = "Recon/"
    folder_to_save_frames_for_debugging: str = "Debug/"
    images_root: str = "C:/Endo/Images from datasets/"
    img_src_folder: Optional[str] = None  # frames to make a data file from; default <images_root>C3VDv2/<video>


@dataclass
class DataConfig:
    substring_filter: str = "c1_ascending_t1_v1"  # video name: the data file name before " 336 X ..."
    resolution: int = 336
    substring_normalisation: str = "m01sG"  # which data file normalisation to load
    must_preserve_color: bool = True
    must_use_mask: bool = True
    percentage_for_test: float = 20
    percentage_for_tail: float = 0
    must_use_gap_for_test: bool = False
    gap_size: int = 10
    use_x_scaling: bool = False  # True: frame numbers scaled to [0, 1]; False: raw frame numbers
    seed: int = 42


@dataclass
class GanSettings:
    """Optional adversarial (PatchGAN) loss on the decoder output."""

    enabled: bool = False
    type: str = "patchgan"  # only patchgan is implemented
    loss: str = "hinge"  # "hinge" or "bce"
    disc_weight: float = 1.0  # discriminator loss scaling
    lr: float = 2e-4
    betas: List[float] = field(default_factory=lambda: [0.5, 0.999])
    base_channels: int = 32
    num_layers: int = 3  # 4-5 is typical for 256-336 px images
    norm: str = "instance"  # "instance", "batch", "group" or "none"
    use_mask: bool = True  # zero invalid pixels before the discriminator
    detach_recon_for_d: bool = True  # standard GAN training
    label_smoothing: float = 0.0  # only used by the BCE loss
    disc_updates: int = 1  # discriminator steps per generator step
    warmup_epochs: int = 150  # no adversarial term before this epoch
    feature_matching_weight: float = 0.1


@dataclass
class TrainingSettings:
    loss_weights: Dict[str, float] = field(
        default_factory=lambda: {"mse": 4.0, "lpips": 2.0, "gan": 0.001, "kl": 1.0})
    must_use_lpips: bool = True
    lpips_res: int = 256  # LPIPS input size; full 336 px is slower and not needed
    warmup_epochs: int = 50  # KL weight is 0 for these epochs (LR warms up too)
    ramp_epochs: int = 50  # then the KL weight ramps linearly to its maximum
    early_stopping_patience: int = 25
    early_stopping_start_fraction: float = 0.5  # early stopping only after this fraction of the epochs
    lora_rank: int = 8
    lora_alpha: int = 8
    lora_lr: float = 1e-5
    # "qkv"/"proj": attention input/output projections; "fc1"/"fc2": the transformer MLP blocks
    lora_target_keywords: List[str] = field(default_factory=lambda: ["qkv", "proj", "fc1", "fc2"])
    min_spatial: int = 8  # CNN encoders downsample until the feature map is this small
    gan: GanSettings = field(default_factory=GanSettings)


@dataclass
class ExperimentSettings:
    models: List[str] = field(default_factory=lambda: ["VAE", "GPVAE_HPA", "GPVAE_SPA", "MSVQ_VAE"])
    encoders: List[str] = field(
        default_factory=lambda: ["CNNEnc", "EndoVAEEnc", "GastroEnc", "GaLoRaEnc", "MSVQEnc"])
    decoders: List[str] = field(default_factory=lambda: ["CNNDecRes", "EndoVAEDec", "MSVQDec"])
    # model -> the [encoder, decoder] pairs it runs with; other combinations of the lists above are skipped
    allowed_pairs_per_model: Dict[str, List[List[str]]] = field(default_factory=lambda: {
        "VAE": [list(p) for p in _DEFAULT_PAIRS],
        "GPVAE_HPA": [list(p) for p in _DEFAULT_PAIRS],
        "GPVAE_SPA": [list(p) for p in _DEFAULT_PAIRS],
        "MSVQ_VAE": [["MSVQEnc", "MSVQDec"]],
    })
    must_always_train_from_scratch: bool = True  # False: load and evaluate a model saved in Saved_Models/
    epochs: int = 500
    latent_dim: int = 256
    batch_size: int = 64
    learning_rate: float = 1e-3
    kernel: str = "CAUCHY"
    nr_of_neighbours: int = 50  # neighbours per block in GPVAE_HPA / GPVAE_SPA
    codebook_size: int = 256  # MSVQ_VAE only


@dataclass
class EvaluationConfig:
    must_calculate_fid: bool = True
    must_calculate_ssim: bool = True
    must_calculate_psnr: bool = True
    must_plot_covariance: bool = False
    must_plot_2d_latent: bool = False
    must_plot_pca: bool = False
    must_reconstruct_all: bool = True
    must_save_reconstruction_grids: bool = False  # per-frame grid PNGs; the .mp4 videos are always made
    must_time_encode_new_images: bool = False
    pca_target_variance: float = 0.95


@dataclass
class CheckpointOptions:
    """Save training state regularly and resume from it; exit with code 85 shortly before the Slurm job
    ends (``SLURM_JOB_END_TIME``), so the job can be submitted again to continue."""

    enabled: bool = False
    interval_s: float = 900.0  # seconds between checkpoints
    deadline_margin_s: float = 600.0  # stop this many seconds before SLURM_JOB_END_TIME
    stop_after_epochs: Optional[int] = None  # testing: save and exit 85 after N epochs in this process


@dataclass
class Config:
    paths: PathsConfig = field(default_factory=PathsConfig)
    data: DataConfig = field(default_factory=DataConfig)
    experiment: ExperimentSettings = field(default_factory=ExperimentSettings)
    training: TrainingSettings = field(default_factory=TrainingSettings)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    checkpoint: CheckpointOptions = field(default_factory=CheckpointOptions)

    @property
    def device(self) -> str:
        return "cuda" if torch.cuda.is_available() else "cpu"

    @property
    def image_source_folder(self) -> str:
        return self.paths.img_src_folder or self.paths.images_root + "C3VDv2/" + self.data.substring_filter

    def runs(self) -> list[tuple[str, str, str]]:
        """(model, encoder, decoder) for every allowed combination, in run order."""
        e = self.experiment
        return [(m, enc, dec) for m in e.models for enc in e.encoders for dec in e.decoders
                if [enc, dec] in e.allowed_pairs_per_model.get(m, [])]

    def validate(self) -> None:
        """A typo in a model or encoder name would otherwise give a run that skips that model silently."""
        planned = {m for m, _, _ in self.runs()}
        idle = [m for m in self.experiment.models if m not in planned]
        if idle:
            raise ValueError(f"no allowed (encoder, decoder) pair for {idle} with experiment.encoders="
                             f"{list(self.experiment.encoders)} and experiment.decoders="
                             f"{list(self.experiment.decoders)} (see experiment.allowed_pairs_per_model)")

    def experiment_config(self) -> "ExperimentConfig":
        p, d, e, t, v = self.paths, self.data, self.experiment, self.training, self.evaluation
        return ExperimentConfig(
            substring_filter=d.substring_filter, resolution=d.resolution,
            substring_normalisation=d.substring_normalisation, img_src_folder=self.image_source_folder,
            folder_data=p.folder_data, folder_output=p.folder_output,
            folder_to_save_reconstructed=p.folder_to_save_reconstructed,
            folder_to_save_frames_for_debugging=p.folder_to_save_frames_for_debugging,
            folder_logs=p.folder_logs, folder_to_save_models=p.folder_to_save_models,
            models=list(e.models), encoders=list(e.encoders), decoders=list(e.decoders),
            allowed_pairs_per_model={m: {tuple(pair) for pair in pairs}
                                     for m, pairs in e.allowed_pairs_per_model.items()},
            epochs=e.epochs, latent_dim=e.latent_dim, kernel=e.kernel, nr_of_neighbours=e.nr_of_neighbours,
            codebook_size=e.codebook_size, batch_size=e.batch_size, learning_rate=e.learning_rate,
            seed=d.seed, device=self.device, must_always_train_from_scratch=e.must_always_train_from_scratch,
            percentage_for_test=d.percentage_for_test, percentage_for_tail=d.percentage_for_tail,
            must_use_gap_for_test=d.must_use_gap_for_test, gap_size=d.gap_size, use_x_scaling=d.use_x_scaling,
            must_use_lpips=t.must_use_lpips, lpips_res=t.lpips_res, must_use_mask=d.must_use_mask,
            must_use_decoder_gan=t.gan.enabled, must_preserve_color=d.must_preserve_color,
            must_calculate_ssim=v.must_calculate_ssim, must_calculate_psnr=v.must_calculate_psnr,
            must_calculate_fid=v.must_calculate_fid, must_plot_2d_latent=v.must_plot_2d_latent,
            must_plot_pca=v.must_plot_pca, must_plot_covariance=v.must_plot_covariance,
            must_reconstruct_all=v.must_reconstruct_all,
            must_save_reconstruction_grids=v.must_save_reconstruction_grids,
            must_time_encode_new_images=v.must_time_encode_new_images,
        )

    def model_settings(self) -> "ModelSettings":
        t, g = self.training, self.training.gan
        weights = dict(t.loss_weights)
        if not t.must_use_lpips:
            weights["lpips"] = 0.0
        if not g.enabled:
            weights["gan"] = 0.0
        return ModelSettings(
            warmup_epochs=t.warmup_epochs, ramp_epochs=t.ramp_epochs, lpips_res=t.lpips_res, loss_weights=weights,
            early_stopping_patience=t.early_stopping_patience,
            early_stopping_start_fraction=t.early_stopping_start_fraction,
            lora_rank=t.lora_rank, lora_alpha=t.lora_alpha, lora_lr=t.lora_lr,
            lora_target_keywords=tuple(t.lora_target_keywords), min_spatial=t.min_spatial,
            use_x_scaling=self.data.use_x_scaling, must_use_decoder_gan=g.enabled,
            gan_type=g.type, gan_loss=g.loss, gan_disc_weight=g.disc_weight, gan_lr=g.lr, gan_betas=tuple(g.betas),
            gan_base_channels=g.base_channels, gan_num_layers=g.num_layers, gan_norm=g.norm,
            gan_use_mask=g.use_mask, gan_detach_recon_for_d=g.detach_recon_for_d,
            gan_label_smoothing=g.label_smoothing, gan_disc_updates=g.disc_updates,
            gan_warmup_epochs=g.warmup_epochs, gan_feature_matching_weight=g.feature_matching_weight,
        )


def register_schema() -> None:
    """Make :class:`Config` available to Hydra as the config schema ``base_config`` (see conf/config.yaml)."""
    from hydra.core.config_store import ConfigStore

    ConfigStore.instance().store(name="base_config", node=Config)


def to_config(cfg) -> Config:
    """Hydra's composed DictConfig -> typed :class:`Config`."""
    from omegaconf import OmegaConf

    return OmegaConf.to_object(cfg)


def load_model_settings() -> ModelSettings:
    """The default :class:`ModelSettings` (for scripts and tests that build models without a run)."""
    return Config().model_settings()


# ------------------------------------- what the training code reads -----------------------------------------
@dataclass(frozen=True)
class ExperimentConfig:
    """What one run of the pipeline does (built by :meth:`Config.experiment_config`)."""

    # which video
    substring_filter: str          # video name, e.g. "c1_descending_t1_v2"
    resolution: int                # frame size in pixels (336)
    substring_normalisation: str   # which NPZ normalisation to load ("m01sG")
    img_src_folder: str
    # folders
    folder_data: str
    folder_output: str
    folder_to_save_reconstructed: str
    folder_to_save_frames_for_debugging: str
    folder_logs: str
    folder_to_save_models: str
    # what to train
    models: list
    encoders: list
    decoders: list
    allowed_pairs_per_model: dict  # model -> set of (encoder, decoder)
    epochs: int
    latent_dim: int
    kernel: str
    nr_of_neighbours: int          # neighbours per block in GPVAE_HPA / GPVAE_SPA
    codebook_size: int             # MSVQ_VAE only
    batch_size: int
    learning_rate: float
    seed: int
    device: str
    must_always_train_from_scratch: bool
    # test frames
    percentage_for_test: float
    percentage_for_tail: float
    must_use_gap_for_test: bool
    gap_size: int
    use_x_scaling: bool
    # loss switches (used for file names and the summary; the loss itself reads ModelSettings)
    must_use_lpips: bool
    lpips_res: int
    must_use_mask: bool
    must_use_decoder_gan: bool
    must_preserve_color: bool
    # what to compute and draw after training
    must_calculate_ssim: bool
    must_calculate_psnr: bool
    must_calculate_fid: bool
    must_plot_2d_latent: bool
    must_plot_pca: bool
    must_plot_covariance: bool
    must_reconstruct_all: bool
    must_save_reconstruction_grids: bool
    must_time_encode_new_images: bool


@dataclass(frozen=True)
class ModelSettings:
    """Training details read by the model code (built by :meth:`Config.model_settings`)."""

    warmup_epochs: int                    # LR warm-up length; also the epochs with KL weight 0
    ramp_epochs: int                      # KL weight ramps from 0 to max over this many epochs
    lpips_res: int                        # frames are resized to this size for the LPIPS loss
    loss_weights: dict                    # {"mse", "lpips", "gan", "kl"}; disabled terms are 0
    early_stopping_patience: int
    early_stopping_start_fraction: float  # early stopping only after this fraction of the epochs
    lora_rank: int
    lora_alpha: int
    lora_lr: float
    lora_target_keywords: tuple
    min_spatial: int                      # CNN encoders downsample until the feature map is this small
    use_x_scaling: bool                   # chooses the GP lengthscale bounds (frames vs [0, 1])
    must_use_decoder_gan: bool
    gan_type: str
    gan_loss: str
    gan_disc_weight: float
    gan_lr: float
    gan_betas: tuple
    gan_base_channels: int
    gan_num_layers: int
    gan_norm: str
    gan_use_mask: bool
    gan_detach_recon_for_d: bool
    gan_label_smoothing: float
    gan_disc_updates: int
    gan_warmup_epochs: int
    gan_feature_matching_weight: float

    def replace(self, **changes) -> "ModelSettings":
        from dataclasses import replace
        return replace(self, **changes)
