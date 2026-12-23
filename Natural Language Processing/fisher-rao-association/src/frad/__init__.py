"""FRAD: Fisher-Rao Association Dynamics.

A computable information-geometric theory of audio-to-concept association.

The package treats the space of predictive concept distributions as a statistical
manifold endowed with the Fisher-Rao metric.  Association is then defined as
geodesic dynamics on that manifold; length, drift, curvature and holonomy become
measurable association observables.

Public surface
-------------
``frad.geometry``   Fisher-Rao geometry on the probability simplex (closed form)
``frad.models``     audio-text backends (synthetic, CLAP, Qwen2-Audio)
``frad.manifold``   audio -> distribution -> association space
``frad.dynamics``   geodesic / natural-gradient / replicator association flows
``frad.experiment`` experiment 1 harness and statistics
``frad.api``        FastAPI deployment
"""

from __future__ import annotations

from .version import __version__
from .config import AppConfig, load_config
from .types import AudioClip, AssociationPath, HolonomyResult
from .errors import FradError

__all__ = [
    "__version__",
    "AppConfig",
    "load_config",
    "AudioClip",
    "AssociationPath",
    "HolonomyResult",
    "FradError",
]
