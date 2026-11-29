"""Identifiability: DEL must recover a known direction (report Proposition 1)."""
from pdl_openarm.pdl.synthetic import run_synthetic_recovery


def test_recovers_known_direction():
    rec = run_synthetic_recovery(latent_dim=32, n_pairs=3000, sigma_epsilon=0.2,
                                 steps=300, seed=1)
    assert rec.angle_deg < 5.0, rec.to_dict()


def test_noise_degrades_recovery_monotonically_in_the_mean():
    angles = []
    for sigma in (0.05, 0.5):
        angles.append(run_synthetic_recovery(latent_dim=32, n_pairs=2000, sigma_epsilon=sigma,
                                             steps=250, seed=2).angle_deg)
    assert angles[0] < angles[1]
