"""Verification layer between a language model and the exact gauge register.

The verifier is the trust boundary of TopoBind:

* it extracts a JSON object from free-form model output
  (:meth:`Verifier.parse_statement_json`);
* it converts the statement DSL into a typed task instance, rejecting unknown
  variables/values and malformed statements (:meth:`Verifier.to_instance`);
* it re-checks a compiled program structurally, statically and by execution
  (:meth:`Verifier.check`);
* it verifies the execution certificate (:meth:`Verifier.verify_certificate`);
* it aggregates several self-consistency samples (:meth:`Verifier.majority`).

Nothing here trusts the model: every claim is re-derived from the algebra.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from ..errors import CompilationError, ProgramError, TaskError, TopoBindError
from ..groups.core import FiniteGroup
from ..groups.families import get_group
from ..tasks.binding import (
    BindingInstance,
    Statement,
    codebook,
    element_to_value,
    reference_solve,
)
from ..vm import (
    Program,
    analyze_definedness,
    execute,
    majority_answer,
)
from ..vm.executor import ExecutionResult

if TYPE_CHECKING:  # pragma: no cover - import cycle broken at runtime
    from .compiler import CompileResult

__all__ = ["Verifier"]

_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_FENCED_BLOCK = re.compile(r"```(?:json)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)
_VALID_KINDS = frozenset({"assign", "alias", "overwrite"})


def _find_json_object(text: str) -> str | None:
    """Return the first balanced ``{...}`` object in ``text`` (string-aware)."""
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return None


class Verifier:
    """Parse, type-check, execute-check and certify compiler output."""

    # ------------------------------------------------------------------ parsing
    @staticmethod
    def parse_statement_json(raw: str) -> dict[str, Any]:
        """Extract the statement-DSL object from raw model text.

        Tolerates markdown fences and surrounding prose, but requires a single
        well-formed JSON object.  Raises :class:`CompilationError` with the
        offending snippet when no usable object can be recovered.
        """
        if not isinstance(raw, str) or not raw.strip():
            raise CompilationError("model output is empty")
        text = raw.strip()
        fenced = _FENCED_BLOCK.search(text)
        if fenced is not None:
            text = fenced.group(1).strip()
        else:
            text = text.replace("```json", "").replace("```", "").strip()
        candidate = _find_json_object(text)
        if candidate is None:
            raise CompilationError(f"no JSON object found in model output: {raw[:300]!r}")
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError as exc:
            raise CompilationError(
                f"invalid JSON in model output ({exc.msg} at char {exc.pos}): {candidate[:300]!r}"
            ) from exc
        if not isinstance(payload, dict):
            raise CompilationError(
                f"statement payload must be a JSON object, got {type(payload).__name__}"
            )
        if "error" in payload:
            raise CompilationError(f"backend reported a parse error: {payload['error']!r}")
        return payload

    # ------------------------------------------------------------------ typing
    def to_instance(
        self,
        payload: dict[str, Any],
        group_name: str,
        variables: Sequence[str] | None = None,
        values: Sequence[str] | None = None,
    ) -> BindingInstance:
        """Validate a statement payload and build a :class:`BindingInstance`.

        Unknown variables, unknown values and structurally invalid statements
        are rejected with :class:`CompilationError`.  The reference answer is
        recomputed from the statements, never taken from the model.
        """
        if not isinstance(payload, dict):
            raise CompilationError(f"payload must be a dict, got {type(payload).__name__}")
        group = get_group(group_name)
        variable_pool: tuple[str, ...] | None = (
            None if variables is None else tuple(str(item) for item in variables)
        )
        value_pool: tuple[str, ...] = (
            codebook(group) if values is None else tuple(str(item) for item in values)
        )

        raw_statements = payload.get("statements")
        if not isinstance(raw_statements, list):
            raise CompilationError("payload must contain a `statements` list")
        statements: list[Statement] = []
        for index, item in enumerate(raw_statements):
            if not isinstance(item, dict):
                raise CompilationError(f"statement {index} is not an object: {item!r}")
            kind = item.get("kind")
            if kind not in _VALID_KINDS:
                raise CompilationError(
                    f"statement {index} has unknown kind {kind!r}; "
                    f"expected one of {sorted(_VALID_KINDS)}"
                )
            target = item.get("target")
            if not isinstance(target, str) or not _IDENTIFIER.fullmatch(target):
                raise CompilationError(f"statement {index} has invalid target {target!r}")
            if variable_pool is not None and target not in variable_pool:
                raise CompilationError(f"statement {index} targets unknown variable {target!r}")
            if kind == "alias":
                source = item.get("source")
                if not isinstance(source, str) or not _IDENTIFIER.fullmatch(source):
                    raise CompilationError(f"alias statement {index} has invalid source {source!r}")
                if variable_pool is not None and source not in variable_pool:
                    raise CompilationError(
                        f"alias statement {index} reads unknown variable {source!r}"
                    )
                if item.get("value") is not None:
                    raise CompilationError(f"alias statement {index} must not carry a `value`")
                statements.append(Statement(kind="alias", target=target, source=source))
            else:
                value = item.get("value")
                if not isinstance(value, str) or not _IDENTIFIER.fullmatch(value):
                    raise CompilationError(f"{kind} statement {index} has invalid value {value!r}")
                if value not in value_pool:
                    raise CompilationError(
                        f"{kind} statement {index} uses unknown value {value!r}; "
                        f"codebook is {list(value_pool)}"
                    )
                if item.get("source") is not None:
                    raise CompilationError(f"{kind} statement {index} must not carry a `source`")
                statements.append(Statement(kind=kind, target=target, value=value))

        query = payload.get("query")
        if not isinstance(query, str) or not _IDENTIFIER.fullmatch(query):
            raise CompilationError(f"payload has invalid `query` {query!r}")
        if variable_pool is not None and query not in variable_pool:
            raise CompilationError(f"query names unknown variable {query!r}")

        if variable_pool is None:
            inferred: list[str] = []
            for statement in statements:
                if statement.target not in inferred:
                    inferred.append(statement.target)
                if statement.source is not None and statement.source not in inferred:
                    inferred.append(statement.source)
            if query not in inferred:
                inferred.append(query)
            variable_pool = tuple(inferred)

        try:
            instance = BindingInstance(
                group_name=group_name,
                variables=variable_pool,
                values=value_pool,
                statements=tuple(statements),
                query=query,
                answer="",
            )
        except TaskError as exc:
            raise CompilationError(f"invalid binding instance: {exc}") from exc
        return replace(instance, answer=reference_solve(instance))

    # ------------------------------------------------------------------ checks
    def check(
        self,
        program: Program,
        group: FiniteGroup | None = None,
    ) -> tuple[bool, list[str]]:
        """Structural + static + execution check for one compiled program."""
        grp = group or get_group(program.group_name)
        problems: list[str] = list(program.validate(grp))
        problems.extend(analyze_definedness(program, grp))
        try:
            result = execute(program, grp, collect_ledger=True, verify_reversible=True)
        except TopoBindError as exc:
            problems.append(f"execution raised: {exc}")
            return False, problems
        if not result.ok:
            problems.append(f"execution failed: {result.error}")
        cert_ok, cert_problems = self.verify_certificate(result, program)
        if not cert_ok:
            problems.extend(problem for problem in cert_problems if problem not in problems)
        return (not problems), problems

    def verify_certificate(
        self,
        result: ExecutionResult,
        program: Program,
    ) -> tuple[bool, list[str]]:
        """Check that ``result`` carries a certificate valid for ``program``."""
        problems: list[str] = []
        certificate = getattr(result, "certificate", None)
        if certificate is None:
            return False, ["execution result has no certificate"]
        if not result.ok:
            problems.append(f"execution did not succeed: {result.error}")
        if certificate.program_digest != program.digest():
            problems.append("certificate program digest does not match the program")
        if len(program) != certificate.n_ops:
            problems.append(
                f"certificate covers {certificate.n_ops} ops but program has {len(program)}"
            )
        try:
            verified = certificate.verify(program)
        except TopoBindError as exc:  # pragma: no cover - verify does not raise today
            problems.append(f"certificate verification raised: {exc}")
            verified = False
        if not verified:
            problems.append(
                "certificate failed verification "
                f"(digest={certificate.digest or 'unset'}, problems={list(certificate.problems)})"
            )
        return (not problems), problems

    # ------------------------------------------------------------------ aggregation
    def majority(self, results: list[CompileResult]) -> CompileResult:
        """Aggregate self-consistency samples into one :class:`CompileResult`.

        The modal answer wins (deterministic tie-break); the result is ``valid``
        only when at least one sample with that answer executed cleanly and its
        certificate verified.  ``agreement`` is the fraction of samples that
        produced the modal answer.
        """

        if not results:
            raise CompilationError("cannot take a majority of zero results")
        winner, agreement = majority_answer([result.answer for result in results])
        agreeing = [result for result in results if result.answer == winner]
        valid_agreeing = [result for result in agreeing if result.valid]
        representative = valid_agreeing[0] if valid_agreeing else agreeing[0]
        if valid_agreeing:
            return replace(representative, agreement=agreement, valid=True)
        problems: list[str] = []
        for result in agreeing:
            for problem in result.problems:
                if problem not in problems:
                    problems.append(problem)
        return replace(
            representative,
            agreement=agreement,
            valid=False,
            problems=tuple(problems) or ("no sample produced a verifiable program",),
        )


def answer_to_name(
    answer: Any,
    group: FiniteGroup | None = None,
    group_name: str = "S3",
) -> str:
    """Decode an execution answer element into a binding value name."""
    grp = group or get_group(group_name)
    if answer is None:
        return "unbound"
    name = element_to_value(grp, tuple(answer))
    return "unbound" if name is None else name


def program_problems(program: Program) -> list[str]:
    """Convenience wrapper: structural validation problems only."""
    try:
        return list(program.validate(get_group(program.group_name)))
    except ProgramError:  # pragma: no cover - validate does not raise today
        return ["program could not be validated"]
