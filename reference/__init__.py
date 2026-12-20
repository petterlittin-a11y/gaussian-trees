"""CPU reference implementations for Gaussian proposals.

The Merge sampler and pricing functions only need NumPy.
Import reference.pair separately when SciPy is available.
"""

from .calibrate import choose
from .merge import Draw, Sampler, Step, fan, path

__all__ = ["Draw", "Sampler", "Step", "choose", "fan", "path"]
