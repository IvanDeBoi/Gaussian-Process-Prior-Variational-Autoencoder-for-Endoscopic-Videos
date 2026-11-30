"""Latent-dimension study of the paper (Section 5.5, Figures 9 and 10): full training at a smaller latent size.

Same as configs/full_training.py (every frame used for training), except:

    LATENT_DIM <- GPVAE_LATENT_DIM (required: 8, 16, 32, 64 or 128; the 256 values are those of full_training.py)
    EPOCHS     <- GPVAE_EPOCHS     (default 300, as in the paper)
"""
import os as _os

_BASE_RUN = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "full_training.py")
with open(_BASE_RUN, encoding="utf-8") as _f:
    exec(compile(_f.read(), _BASE_RUN, "exec"))

try:
    LATENT_DIM = int(_os.environ["GPVAE_LATENT_DIM"])
except KeyError:
    raise KeyError("configs/latent_dim.py: set GPVAE_LATENT_DIM to the latent size (8, 16, 32, 64 or 128)") from None
EPOCHS = int(_os.environ.get("GPVAE_EPOCHS", "300"))
