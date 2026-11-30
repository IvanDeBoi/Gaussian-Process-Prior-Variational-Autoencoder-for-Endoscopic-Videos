"""Masking ablation of the paper (Section 4.4, Appendix C, Table 7): full training without the valid-pixel mask, so
every pixel, specular highlights included, enters the reconstruction loss.

Same as configs/full_training.py (every frame used for training), except:

    MUST_USE_MASK = False
    ENCODERS <- GPVAE_ENCODERS (default EndoVAEEnc, the only encoder of the ablation)

Note: with MUST_USE_MASK = False the pipeline also computes its metrics on all pixels. Table 7 compares both
versions on the valid pixels of the mask.
"""
import os as _os

_BASE_RUN = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "full_training.py")
with open(_BASE_RUN, encoding="utf-8") as _f:
    exec(compile(_f.read(), _BASE_RUN, "exec"))

MUST_USE_MASK = False
ENCODERS = _env_list("GPVAE_ENCODERS", ["EndoVAEEnc"])  # noqa: F821 (defined by experiment.py)
