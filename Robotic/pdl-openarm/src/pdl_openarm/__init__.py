"""PDL-OpenArm: Physical-Dimensional Latent Space Learning on the OpenArm platform.

A runnable implementation of the PDL report
(*Physical-Dimensional Latent Space Learning*, 2026-11-29) on the OpenArm
7-DOF humanoid arm in MuJoCo:

* ``pdl_openarm.sim``    -- MuJoCo cell, series-elastic force-sensing tool, IK,
                           admittance force control, episode runner.
* ``pdl_openarm.data``   -- Tier-1 dimensional-pair collection, storage, pairing.
* ``pdl_openarm.pdl``    -- dimension directions, Dimensional Equivariance Loss,
                           training loop, synthetic identifiability check.
* ``pdl_openarm.models`` -- encoders, task heads, baselines.
* ``pdl_openarm.eval``   -- dimensional probing benchmark, zero-shot extrapolation,
                           reporting.
* ``pdl_openarm.cli``    -- command line entry point (``pdl-openarm ...``).
"""

__version__ = "1.0.0"
