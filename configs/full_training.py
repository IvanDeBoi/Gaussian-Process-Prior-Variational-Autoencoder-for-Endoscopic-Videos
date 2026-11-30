"""Full-training experiment of the paper (Tables 3, 4 and 5, Figures 2, 5, 6 and 7): every frame is used for training.

Same as configs/experiment.py (video, models, encoders and seed from the GPVAE_* environment variables), except:

    PERCENTAGE_FOR_TEST = 0   (no held-out frames; 500 epochs, as in the paper)
"""
import os as _os

_BASE_RUN = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "experiment.py")
with open(_BASE_RUN, encoding="utf-8") as _f:
    exec(compile(_f.read(), _BASE_RUN, "exec"))

PERCENTAGE_FOR_TEST = 0
