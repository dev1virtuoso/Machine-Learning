"""The Braided Gauge Register virtual machine."""

from __future__ import annotations

from .certificate import Certificate, LedgerEntry
from .compiler import (
    compile_binding,
    compile_instance,
    compile_protected,
    dry_run_state,
    read_binding_answer,
)
from .decoder import analyze_definedness, answer_distribution, majority_answer
from .executor import ExecutionResult, execute, execute_reversible, invert_ops, replay
from .ir import (
    IR_VERSION,
    Op,
    OpKind,
    Program,
    is_physical,
    move_generators,
    program_from_ops,
)
from .register import GaugeRegister, GaugeState, braid_pair

__all__ = [
    "IR_VERSION",
    "Certificate",
    "ExecutionResult",
    "GaugeRegister",
    "GaugeState",
    "LedgerEntry",
    "Op",
    "OpKind",
    "Program",
    "braid_pair",
    "compile_binding",
    "compile_instance",
    "compile_protected",
    "dry_run_state",
    "analyze_definedness",
    "answer_distribution",
    "execute",
    "execute_reversible",
    "invert_ops",
    "is_physical",
    "majority_answer",
    "move_generators",
    "program_from_ops",
    "read_binding_answer",
    "replay",
]
