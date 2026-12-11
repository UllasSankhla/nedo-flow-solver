"""NeDO-Diff: NeDO-guided proximal optimization for frozen Video Diffusion / Flow Matching."""

from .compat import apply_diffusers_compat
from .latent_energy import LatentVideoProximalEnergy, hard_project_latent
from .video_optimizer import NeDOVideoOptimizer

__all__ = [
    "apply_diffusers_compat",
    "LatentVideoProximalEnergy",
    "NeDOVideoOptimizer",
    "hard_project_latent",
]
