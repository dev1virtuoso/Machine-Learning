"""Proof certificates for gauge-register executions.

A certificate is the machine-checkable witness that an answer follows from a
program by exact finite algebra.  It records the initial and final total charges,
a digest of the program that produced them, and (optionally) a per-step ledger
showing whether each operation conserved the total charge.

The point of the certificate is *auditability*: an answer is only accepted when
its certificate verifies.  This is what turns a symbolic engine into a deployable
component for LLM pipelines — the model may propose, but the algebra disposes.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

from ..errors import CertificateError
from ..groups.core import Element, FiniteGroup
from .ir import Program, is_physical


@dataclass(frozen=True)
class LedgerEntry:
    """One row of the conservation ledger."""

    step: int
    kind: str
    physical: bool
    conserved: bool
    total_before: Element
    total_after: Element

    def to_json(self, group: FiniteGroup) -> dict[str, Any]:
        """Serialise the row."""
        return {
            "step": self.step,
            "op": self.kind,
            "physical": self.physical,
            "conserved": self.conserved,
            "before": list(group.to_json(self.total_before)),
            "after": list(group.to_json(self.total_after)),
        }


@dataclass
class Certificate:
    """Machine-checkable witness for one execution."""

    group_name: str
    n_sites: int
    initial_total: Element
    final_total: Element
    program_digest: str
    n_ops: int
    physical_violations: int = 0
    valid: bool = True
    problems: tuple[str, ...] = ()
    reversible: bool | None = None
    ledger: tuple[LedgerEntry, ...] | None = field(default=None, repr=False)
    digest: str = ""

    # ------------------------------------------------------------------ digest
    def payload(self) -> dict[str, Any]:
        """Canonical, JSON-compatible certificate body (ledger excluded)."""
        return {
            "group": self.group_name,
            "n_sites": self.n_sites,
            "initial_total": list(self.initial_total),
            "final_total": list(self.final_total),
            "program_digest": self.program_digest,
            "n_ops": self.n_ops,
            "physical_violations": self.physical_violations,
            "valid": self.valid,
            "reversible": self.reversible,
        }

    def compute_digest(self) -> str:
        """Hash of the certificate body (tamper-evident)."""
        blob = json.dumps(self.payload(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:32]

    def seal(self) -> Certificate:
        """Compute and store the digest."""
        self.digest = self.compute_digest()
        return self

    # ------------------------------------------------------------------ verification
    def verify(self, program: Program | None = None, group: FiniteGroup | None = None) -> bool:
        """Verify the certificate, optionally against the program that produced it.

        Checks performed:
        * the stored digest matches the recomputed digest (tamper evidence);
        * the certificate is flagged valid and has no physical violations;
        * the final total charge equals the initial one whenever *every* operation
          in the program is physical (pure-braiding programs must conserve charge);
        * when ``program`` is supplied: the program digest matches and, if a
          ledger is present, every row's conservation flag is arithmetically
          correct and every physical op is conserved.
        """
        if self.digest != self.compute_digest():
            return False
        if not self.valid or self.physical_violations:
            return False
        if program is not None:
            if program.digest() != self.program_digest:
                return False
            if len(program) != self.n_ops:
                return False
            all_physical = all(is_physical(op.kind) for op in program.ops)
            if all_physical and self.initial_total != self.final_total:
                return False
        if self.ledger is not None:
            for row in self.ledger:
                if row.physical and not row.conserved:
                    return False
                if row.conserved != (row.total_before == row.total_after):
                    return False
        return True

    def require_valid(self, program: Program | None = None) -> None:
        """Raise :class:`CertificateError` when verification fails."""
        if not self.verify(program):
            raise CertificateError(f"certificate failed verification: {self.problems}")

    # ------------------------------------------------------------------ serialisation
    def to_json(self, group: FiniteGroup | None = None) -> dict[str, Any]:
        """Serialise; include the ledger only when a group is provided."""
        out = self.payload()
        out["digest"] = self.digest or self.compute_digest()
        if self.ledger is not None and group is not None:
            out["ledger"] = [row.to_json(group) for row in self.ledger]
        out["problems"] = list(self.problems)
        return out

    def summary(self) -> str:
        """One-line human summary."""
        status = "VALID" if self.valid and not self.physical_violations else "INVALID"
        return (
            f"[{status}] {self.group_name} n={self.n_sites} ops={self.n_ops} "
            f"violations={self.physical_violations} digest={self.digest or self.compute_digest()}"
        )

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"Certificate({self.summary()})"
