"""Gap experiment of the paper (Section 5.4, Figure 8): a contiguous block of 10 frames in the middle of the video
is held out; these are the only frames excluded from training.

Same as configs/experiment.py (video, models, encoders and seed from the GPVAE_* environment variables), except:

    MUST_USE_GAP_FOR_TEST = True, GAP_SIZE = 10, PERCENTAGE_FOR_TEST = 0 (no random test frames)
    EPOCHS <- GPVAE_EPOCHS (default 300, as in the paper)
"""
import os as _os

_BASE_RUN = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "experiment.py")
with open(_BASE_RUN, encoding="utf-8") as _f:
    exec(compile(_f.read(), _BASE_RUN, "exec"))

PERCENTAGE_FOR_TEST = 0
MUST_USE_GAP_FOR_TEST = True
GAP_SIZE = 10
EPOCHS = int(_os.environ.get("GPVAE_EPOCHS", "300"))
