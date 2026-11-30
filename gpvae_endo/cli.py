"""Run one experiment and turn its outcome into an exit code (used by ``train.py``).

Exit codes: 0 = finished; 85 = checkpoint saved because the job's time is nearly up, submit the job again
to continue (only with ``checkpoint.enabled=true``); 1 = no GPU (set ``GPVAE_ALLOW_CPU=1`` to run on the CPU
anyway); anything else = error.
"""
from __future__ import annotations

import sys

from gpvae_endo.config import Config
from gpvae_endo.training.checkpoint import EXIT_REQUEUE


def execute(config: Config, config_source: str = "defaults") -> int:
    from gpvae_endo import pipeline
    from gpvae_endo.training.checkpoint import RequeueRequested
    from gpvae_endo.utils.device import NoGPUError

    try:
        pipeline.run(config, config_source)
    except RequeueRequested as exc:
        print(f"[checkpoint] {exc}. Exit code {EXIT_REQUEUE}: submit the job again to continue.")
        sys.stdout.flush()
        return EXIT_REQUEUE
    except NoGPUError as exc:
        print(f"ERROR: {exc}")
        sys.stdout.flush()
        return 1
    return 0
