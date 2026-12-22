"""Semantic compiler: natural language -> statement DSL -> exact program.

The compiler wires the pieces together and owns the *repair loop*:

1. turn the instance into chat messages (:mod:`topobind.llm.prompts`);
2. ask a backend for a statement-DSL JSON object;
3. parse and type-check it (:class:`~topobind.llm.verifier.Verifier`);
4. compile it to a gauge-register program with the deterministic compiler;
5. execute it and verify the certificate;
6. decode the answer, or feed the error back to the backend and retry.

The model never performs algebra.  A failed compilation is a *reported result*
(``valid=False`` with human-readable problems), not an exception; only transport
failures (:class:`~topobind.errors.BackendError`) propagate.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

from ..errors import BackendError, CompilationError, TopoBindError
from ..groups.core import Element, FiniteGroup
from ..groups.families import get_group
from ..tasks.protected import ProtectedInstance
from ..tasks.protected import reference_solve as protected_reference_solve
from ..vm import (
    Certificate,
    Program,
    analyze_definedness,
    compile_binding,
    compile_protected,
    execute,
    read_binding_answer,
)
from ..vm.executor import ExecutionResult
from .backends import LLMBackend, default_backend
from .prompts import build_compile_messages, build_repair_messages
from .verifier import Verifier

__all__ = ["CompileResult", "SemanticCompiler"]

_TOKEN_PATTERN = re.compile(r"^B(?P<index>\d+)$")


@dataclass
class CompileResult:
    """Outcome of one semantic compilation.

    ``valid`` is the single source of truth: it is ``True`` only when the
    program is structurally sound, executes cleanly, and its certificate
    verifies.  Invalid results carry ``problems`` instead of raising.
    """

    program: Program | None = None
    answer: Element | None = None
    answer_name: str = ""
    raw: str = ""
    attempts: int = 0
    valid: bool = False
    problems: tuple[str, ...] = ()
    latency_ms: float = 0.0
    backend: str = ""
    agreement: float = 1.0
    certificate: Certificate | None = None
    group_name: str = "S3"

    def to_dict(self) -> dict[str, Any]:
        """JSON-compatible representation (includes the certificate)."""
        group = get_group(self.group_name)
        certificate = None
        if self.certificate is not None:
            certificate = self.certificate.to_json(group)
        return {
            "group": self.group_name,
            "backend": self.backend,
            "answer": None if self.answer is None else [int(x) for x in self.answer],
            "answer_name": self.answer_name,
            "valid": self.valid,
            "problems": list(self.problems),
            "attempts": int(self.attempts),
            "latency_ms": round(float(self.latency_ms), 3),
            "agreement": round(float(self.agreement), 6),
            "program": None if self.program is None else self.program.to_json(),
            "certificate": certificate,
            "raw": self.raw,
        }

    def to_json(self) -> dict[str, Any]:
        """Alias for :meth:`to_dict` (kept for symmetry with the VM types)."""
        return self.to_dict()


@dataclass
class _Attempt:
    """Internal outcome of one backend call plus its full verification."""

    raw: str = ""
    program: Program | None = None
    execution: ExecutionResult | None = None
    answer: Element | None = None
    answer_name: str = ""
    problems: tuple[str, ...] = ()
    valid: bool = False


class SemanticCompiler:
    """Translate instance text into a certified exact program.

    Parameters
    ----------
    backend:
        Any :class:`~topobind.llm.backends.LLMBackend`; ``None`` selects the
        environment-configured default (Ollama if reachable, else the offline
        rule backend).
    group_name:
        Finite-group registry name supplying the value codebook.
    max_repairs:
        Number of repair rounds after the first attempt (0 disables repairs).
    n_samples:
        Number of independent samples; more than one enables self-consistency
        majority voting over decoded answers.
    temperature:
        Sampling temperature forwarded to the backend.  ``0.0`` is greedy.
    use_cache:
        Enable a per-instance in-memory cache keyed by a content hash.
    """

    def __init__(
        self,
        backend: LLMBackend | None = None,
        group_name: str = "S3",
        max_repairs: int = 2,
        n_samples: int = 1,
        temperature: float = 0.0,
        use_cache: bool = False,
    ) -> None:
        if max_repairs < 0:
            raise ValueError("max_repairs must be >= 0")
        if n_samples < 1:
            raise ValueError("n_samples must be >= 1")
        if not 0.0 <= temperature <= 2.0:
            raise ValueError("temperature must be within [0, 2]")
        self.backend: LLMBackend = backend if backend is not None else default_backend()
        self.group: FiniteGroup = get_group(group_name)
        self.group_name: str = self.group.name
        self.max_repairs = int(max_repairs)
        self.n_samples = int(n_samples)
        self.temperature = float(temperature)
        self.verifier = Verifier()
        self._cache: dict[str, CompileResult] | None = {} if use_cache else None

    # ------------------------------------------------------------------ public API
    def compile(
        self,
        text: str,
        task: str = "binding",
        variables: Sequence[str] | None = None,
        values: Sequence[str] | None = None,
    ) -> CompileResult:
        """Compile ``text`` into a program and return a certified result.

        Raises :class:`ValueError` for empty input and lets
        :class:`~topobind.errors.BackendError` propagate (transport failures are
        not compilation failures).
        """
        if not isinstance(text, str) or not text.strip():
            raise ValueError("cannot compile empty text")
        if task not in {"binding", "protected"}:
            raise ValueError(f"unknown task {task!r}; expected 'binding' or 'protected'")
        cache_key = self._cache_key(text, task, variables, values)
        if self._cache is not None and cache_key in self._cache:
            return replace(self._cache[cache_key])

        started = time.perf_counter()
        if self.n_samples == 1:
            result = self._compile_with_repairs(text, task, variables, values)
        else:
            samples = [
                self._compile_with_repairs(text, task, variables, values)
                for _ in range(self.n_samples)
            ]
            result = self.verifier.majority(samples)
            result = replace(
                result,
                attempts=sum(sample.attempts for sample in samples),
                latency_ms=(time.perf_counter() - started) * 1000.0,
            )
        if self._cache is not None:
            self._cache[cache_key] = replace(result)
        return result

    def answer(
        self,
        text: str,
        task: str = "binding",
        variables: Sequence[str] | None = None,
        values: Sequence[str] | None = None,
    ) -> CompileResult:
        """Compile and decode the final answer (alias for :meth:`compile`)."""
        return self.compile(text, task=task, variables=variables, values=values)

    # ------------------------------------------------------------------ internals
    def _cache_key(
        self,
        text: str,
        task: str,
        variables: Sequence[str] | None,
        values: Sequence[str] | None,
    ) -> str:
        """Stable hash of everything that changes a compilation outcome."""
        payload = {
            "text": text,
            "task": task,
            "group": self.group_name,
            "variables": list(variables) if variables is not None else None,
            "values": list(values) if values is not None else None,
            "backend": self.backend.name(),
            "max_repairs": self.max_repairs,
            "n_samples": self.n_samples,
            "temperature": self.temperature,
        }
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:32]

    def _compile_with_repairs(
        self,
        text: str,
        task: str,
        variables: Sequence[str] | None,
        values: Sequence[str] | None,
    ) -> CompileResult:
        """One sample: attempt, verify, and repair on failure up to the limit."""
        started = time.perf_counter()
        messages = build_compile_messages(
            text,
            variables=variables,
            values=values,
            group_name=self.group_name,
            task=task,
        )
        attempts = 0
        last = _Attempt()
        for attempt_index in range(1, self.max_repairs + 2):
            attempts = attempt_index
            last = self._run_attempt(messages, task, variables, values)
            if last.valid:
                break
            if attempt_index > self.max_repairs:
                break
            error = "; ".join(last.problems) or "the previous answer could not be compiled"
            messages = build_repair_messages(
                text,
                last.raw,
                error,
                variables=variables,
                values=values,
                group_name=self.group_name,
                task=task,
            )
        latency_ms = (time.perf_counter() - started) * 1000.0
        return CompileResult(
            program=last.program,
            answer=last.answer,
            answer_name=last.answer_name,
            raw=last.raw,
            attempts=attempts,
            valid=last.valid,
            problems=last.problems,
            latency_ms=latency_ms,
            backend=self.backend.name(),
            agreement=1.0,
            certificate=last.execution.certificate if last.execution is not None else None,
            group_name=self.group_name,
        )

    def _run_attempt(
        self,
        messages: list[dict[str, str]],
        task: str,
        variables: Sequence[str] | None,
        values: Sequence[str] | None,
    ) -> _Attempt:
        """Generate, parse, compile, execute and certify one model response."""
        raw = self.backend.generate(messages, temperature=self.temperature)
        try:
            payload = self.verifier.parse_statement_json(raw)
            if task == "protected":
                program, execution, answer, answer_name = self._compile_protected(payload)
            else:
                program, execution, answer, answer_name = self._compile_binding(
                    payload, variables, values
                )
        except BackendError:
            raise
        except TopoBindError as exc:
            return _Attempt(raw=raw, problems=(str(exc),), valid=False)

        problems: list[str] = list(program.validate(self.group))
        problems.extend(analyze_definedness(program, self.group))
        if not execution.ok:
            problems.append(f"execution failed: {execution.error}")
        certificate_ok, certificate_problems = self.verifier.verify_certificate(execution, program)
        if not certificate_ok:
            problems.extend(problem for problem in certificate_problems if problem not in problems)
        return _Attempt(
            raw=raw,
            program=program,
            execution=execution,
            answer=answer,
            answer_name=answer_name,
            problems=tuple(problems),
            valid=not problems,
        )

    def _compile_binding(
        self,
        payload: dict[str, Any],
        variables: Sequence[str] | None,
        values: Sequence[str] | None,
    ) -> tuple[Program, ExecutionResult, Element | None, str]:
        """Statement DSL -> binding instance -> exact program -> execution."""
        instance = self.verifier.to_instance(
            payload, self.group_name, variables=variables, values=values
        )
        program = compile_binding(instance, self.group)
        execution = execute(
            program,
            self.group,
            collect_ledger=True,
            verify_reversible=True,
        )
        answer = execution.answer
        answer_name = read_binding_answer(execution, instance, self.group)
        return program, execution, answer, answer_name

    def _compile_protected(
        self,
        payload: dict[str, Any],
    ) -> tuple[Program, ExecutionResult, Element | None, str]:
        """Protected payload -> braid program -> execution + invariant label."""
        instance = self._protected_instance(payload)
        program = compile_protected(instance, self.group)
        execution = execute(
            program,
            self.group,
            collect_ledger=True,
            verify_reversible=True,
        )
        from ..tasks.protected import invariant_label

        label = (
            ""
            if execution.final_word == ()
            else invariant_label(tuple(execution.final_word), self.group)
        )
        return program, execution, None, label

    def _protected_instance(self, payload: dict[str, Any]) -> ProtectedInstance:
        """Validate a protected-task payload and build a typed instance."""
        n_sites = payload.get("n_sites")
        if not isinstance(n_sites, int) or isinstance(n_sites, bool) or n_sites < 2:
            raise CompilationError(f"protected payload needs integer n_sites >= 2, got {n_sites!r}")
        charges_raw = payload.get("initial_charges")
        if not isinstance(charges_raw, list) or len(charges_raw) != n_sites:
            raise CompilationError(
                f"protected payload needs {n_sites} initial_charges, got {charges_raw!r}"
            )
        charges: list[int] = []
        for index, charge in enumerate(charges_raw):
            if not isinstance(charge, int) or isinstance(charge, bool):
                raise CompilationError(f"initial charge {index} is not an integer: {charge!r}")
            if not 0 <= charge < len(self.group):
                raise CompilationError(
                    f"initial charge {index}={charge} out of range for {self.group.name}"
                )
            charges.append(charge)
        tokens_raw = payload.get("tokens")
        if not isinstance(tokens_raw, list):
            raise CompilationError("protected payload needs a `tokens` list")
        tokens: list[int] = []
        for index, token in enumerate(tokens_raw):
            if isinstance(token, int) and not isinstance(token, bool):
                generator = token
            elif isinstance(token, str):
                match = _TOKEN_PATTERN.match(token.strip())
                if match is None:
                    raise CompilationError(
                        f"token {index} must look like 'B0', 'B1', ..., got {token!r}"
                    )
                generator = int(match.group("index"))
            else:
                raise CompilationError(f"token {index} has unsupported type {type(token).__name__}")
            if not 0 <= generator < n_sites - 1:
                raise CompilationError(
                    f"token {index}={generator} out of range for n_sites={n_sites}"
                )
            tokens.append(generator)
        instance = ProtectedInstance(
            group_name=self.group_name,
            n_sites=n_sites,
            initial_charges=tuple(charges),
            tokens=tuple(tokens),
            answer="",
        )
        return replace(instance, answer=protected_reference_solve(instance))
