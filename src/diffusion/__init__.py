"""Score-based diffusion with measurement guidance.

Module map
----------
``schedule.py``          the forward noise schedule and every derived quantity
``unet.py``              the compact epsilon-prediction U-Net and its padding wrapper
``train_ddpm.py``        the unconditional denoising trainer (checkpointed, resumable)
``guided_sampler.py``    DDPM/DDIM reverse sampling with the three guidance variants
``evaluate_diffusion.py``M-member ensemble evaluation, both accuracy columns

Project-wide rules this package obeys
-------------------------------------
* **No mixed precision anywhere**:
  Pascal GP107 runs fp16 arithmetic at 1/64 of the fp32 rate. ``torch.autocast`` and
  ``torch.cuda.amp.GradScaler`` never appear in this package, and
  ``tests/test_diffusion.py::test_no_mixed_precision_in_source`` greps for them.
* fp32 everywhere on the GPU, ``torch.backends.cudnn.benchmark = True``, no
  deterministic-algorithms flag, no ``torch.compile`` and no ``channels_last``
.
* All randomness flows through an explicit ``torch.Generator`` or a seed derived from the
  run config.
"""

from __future__ import annotations

__all__ = [
    "NoiseSchedule",
    "UNet",
    "PaddedUNet",
    "build_unet",
    "GuidedSampler",
    "DiffusionReconstructor",
    "train_ddpm",
]


def __getattr__(name: str):  # pragma: no cover - thin lazy re-export
    """Lazy attribute access so that importing the package does not import torch."""
    if name == "NoiseSchedule":
        from src.diffusion.schedule import NoiseSchedule

        return NoiseSchedule
    if name in ("UNet", "PaddedUNet", "build_unet"):
        import src.diffusion.unet as _u

        return getattr(_u, name)
    if name in ("GuidedSampler", "DiffusionReconstructor"):
        import src.diffusion.guided_sampler as _g

        return getattr(_g, name)
    if name == "train_ddpm":
        from src.diffusion.train_ddpm import train_ddpm

        return train_ddpm
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
