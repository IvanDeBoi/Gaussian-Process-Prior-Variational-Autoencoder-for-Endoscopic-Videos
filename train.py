"""Train and evaluate every requested model on one video.

Usage (Hydra overrides; the settings and their defaults are in gpvae_endo/config.py, the groups in conf/):
    python train.py dataset=c1_descending_t1_v2 run=experiment        # the paper's 9 combinations
    python train.py dataset=c1_descending_t1_v2 run=pretrained        # evaluate the saved models again
    python train.py dataset=c1_descending_t1_v2 machine=local         # quick laptop settings
    python train.py dataset=c1_descending_t1_v2 'experiment.encoders=[EndoVAEEnc]' experiment.epochs=5
    python train.py dataset=c1_descending_t1_v2 --cfg job             # print the composed config and exit

Exit codes: see gpvae_endo/cli.py (85 = checkpoint saved, submit the job again to continue).
"""
import os
import sys

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

from gpvae_endo.cli import execute
from gpvae_endo.config import register_schema, to_config

# The original driver set CUDA_LAUNCH_BLOCKING=1 and TORCH_USE_CUDA_DSA=1 here: CUDA debugging switches that
# make the CPU wait for every GPU operation. They slow training down and do not change any result, so they
# are gone. To debug a CUDA error, set CUDA_LAUNCH_BLOCKING=1 in the shell for that one run.
register_schema()


@hydra.main(version_base="1.3", config_path="conf", config_name="config")
def main(cfg: DictConfig) -> None:
    source = os.path.join(HydraConfig.get().runtime.output_dir, ".hydra", "config.yaml")
    sys.exit(execute(to_config(cfg), source))


if __name__ == "__main__":
    main()
