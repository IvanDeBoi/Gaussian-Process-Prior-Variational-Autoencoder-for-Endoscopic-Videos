"""The Hydra configuration (conf/ + the schema in gpvae_endo/config.py) gives the intended runs."""
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from hydra.errors import ConfigCompositionException

from gpvae_endo.config import register_schema, to_config

CONF = Path(__file__).resolve().parents[1] / "conf"
register_schema()


def config(*overrides):
    with initialize_config_dir(config_dir=str(CONF), version_base="1.3"):
        return to_config(compose(config_name="config", overrides=list(overrides)))


def test_defaults_are_config_endo():
    c = config()
    assert c.data.substring_filter == "c1_ascending_t1_v1" and c.experiment.epochs == 500
    assert c.experiment.models == ["VAE", "GPVAE_HPA", "GPVAE_SPA", "MSVQ_VAE"] and len(c.runs()) == 10
    assert c.model_settings().loss_weights == {"mse": 4.0, "lpips": 2.0, "gan": 0.0, "kl": 1.0}


def test_experiment_gives_the_nine_combinations():
    c = config("dataset=c1_descending_t1_v2", "run=experiment", "paths.folder_data=/data/c3vd")
    cfg = c.experiment_config()
    assert cfg.substring_filter == "c1_descending_t1_v2" and cfg.folder_data == "/data/c3vd"
    assert cfg.epochs == 500 and cfg.percentage_for_test == 20 and cfg.seed == 42 and cfg.batch_size == 64
    assert cfg.must_always_train_from_scratch
    assert sorted(c.runs()) == sorted((m, e, "EndoVAEDec") for m in ("VAE", "GPVAE_HPA", "GPVAE_SPA")
                                      for e in ("EndoVAEEnc", "GastroEnc", "GaLoRaEnc"))
    assert not config("dataset=c1_descending_t1_v2", "run=pretrained").experiment.must_always_train_from_scratch


def test_paper_experiments():
    full = config("run=full_training")
    assert full.data.percentage_for_test == 0 and full.experiment.epochs == 500 and len(full.runs()) == 9
    gap = config("run=gap")
    assert gap.data.percentage_for_test == 0 and gap.data.must_use_gap_for_test and gap.data.gap_size == 10
    assert gap.experiment.epochs == 300
    small = config("run=latent_dim", "experiment.latent_dim=16")
    assert small.experiment.latent_dim == 16 and small.experiment.epochs == 300 and small.data.percentage_for_test == 0
    no_mask = config("run=no_mask")
    assert not no_mask.data.must_use_mask and no_mask.data.percentage_for_test == 0
    assert sorted(no_mask.runs()) == sorted((m, "EndoVAEEnc", "EndoVAEDec") for m in ("VAE", "GPVAE_HPA", "GPVAE_SPA"))


def test_dataset_and_command_line_win_over_machine():
    assert config("machine=local").experiment.epochs == 100
    assert config("machine=local", "dataset=c2_cecum_t3_v2").experiment.epochs == 300
    assert config("dataset=c2_cecum_t3_v2", "experiment.epochs=7").experiment.epochs == 7


def test_one_combination_per_job():
    c = config("experiment.models=[GPVAE_HPA]", "experiment.encoders=[GaLoRaEnc]", "data.seed=7")
    assert c.runs() == [("GPVAE_HPA", "GaLoRaEnc", "EndoVAEDec")] and c.data.seed == 7
    assert config("experiment.models=[MSVQ_VAE]").runs() == [("MSVQ_VAE", "MSVQEnc", "MSVQDec")]


def test_rejects_typos():
    with pytest.raises(ValueError, match="no allowed"):
        config("experiment.models=[GPVAE_HAP]").validate()
    with pytest.raises(ValueError, match="no allowed"):
        config("experiment.encoders=[GaLoraEnc]").validate()
    with pytest.raises(ConfigCompositionException, match="experiment.epoch"):
        config("experiment.epoch=3")


def test_a_run_creates_its_output_folders(monkeypatch, tmp_path):
    """A new run folder starts empty; the original crashed there at its first log line (no Logs/)."""
    from gpvae_endo.paths import OutputPaths

    cfg = config("data.substring_filter=vid_k").experiment_config()
    monkeypatch.chdir(tmp_path)
    OutputPaths.from_config(cfg).create()
    for sub in ("Logs", "Pics", "Saved_Models", "Recon/vid_k/Frames", "Debug/vid_k"):
        assert (tmp_path / sub).is_dir(), sub
