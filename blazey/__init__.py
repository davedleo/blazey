"""
Blazey: efficient deep learning with NumPy.

    import blazey as bz

    bz.model.modules.Module
    bz.model.modules.layer.initialization.XavierUniform
    bz.registry.parse_type
"""

from . import registry
from . import model
from . import optimization


__version__ = "0.1.0"

__all__ = [
    "registry",
    "model",
    "optimization",
]
