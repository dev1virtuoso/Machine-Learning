"""Information geometry: Fisher--Rao metrics and Hellinger embeddings."""

from sheafscope.geometry.fisher import (
    SparseDistribution,
    bhattacharyya_coefficient,
    bregman_divergence,
    chordal_energy,
    embed_distributions,
    fisher_information_categorical,
    fisher_information_gaussian,
    fisher_rao_distance,
    fisher_rao_distance_sq,
    fisher_rao_gaussian,
    fisher_rao_matrix,
    hellinger_embedding,
    jensen_shannon,
    kl_divergence,
    symmetric_kl,
)

__all__ = [
    "SparseDistribution",
    "bhattacharyya_coefficient",
    "bregman_divergence",
    "chordal_energy",
    "embed_distributions",
    "fisher_information_categorical",
    "fisher_information_gaussian",
    "fisher_rao_distance",
    "fisher_rao_distance_sq",
    "fisher_rao_gaussian",
    "fisher_rao_matrix",
    "hellinger_embedding",
    "jensen_shannon",
    "kl_divergence",
    "symmetric_kl",
]
