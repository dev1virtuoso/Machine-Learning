"""Neural components for non-commutative operator semantics."""

from ncalg.nn.compose import (
    CommutativeComposer,
    OrderedComposer,
    build_composer,
    commutator_magnitude,
)
from ncalg.nn.models import (
    MLPHead,
    ModelConfig,
    OperatorClassifier,
    build_model,
    count_parameters,
)
from ncalg.nn.operators import ProjectedOperatorMap, TokenOperatorEncoder
from ncalg.nn.readout import AlgebraReadout

__all__ = [
    "OrderedComposer",
    "CommutativeComposer",
    "build_composer",
    "commutator_magnitude",
    "TokenOperatorEncoder",
    "ProjectedOperatorMap",
    "AlgebraReadout",
    "ModelConfig",
    "OperatorClassifier",
    "MLPHead",
    "build_model",
    "count_parameters",
]
