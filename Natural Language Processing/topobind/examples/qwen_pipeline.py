#!/usr/bin/env python
"""End-to-end natural-language pipeline: Qwen -> statement DSL -> exact engine.

Run with a local Ollama Qwen model (free-form natural language):

    ollama serve &
    ollama pull qwen2.5:7b-instruct
    python examples/qwen_pipeline.py

or fully offline (the deterministic ``RuleBackend`` understands the formal
binding language and its tolerant variants: ``:=``, "x is set to v",
"x copies y", "x takes y", "let x be set to v"):

    TOPOBIND_LLM_BACKEND=rule python examples/qwen_pipeline.py
"""

from __future__ import annotations

from topobind.llm import SemanticCompiler, default_backend

# Free-form natural language: requires a real model (Qwen).
NATURAL_LANGUAGE = [
    "Let x0 be set to b. Then x1 copies x0, and x2 copies x1. What is x2?",
    "Assign e to x0. Copy x0 into x1. Now overwrite x0 with c. Report the value of x1.",
    "Set x0 to d. Make x1 an alias of x0. Set the distractor x3 to a. Finally x2 takes x1. Query x2.",
]

# Formal language and tolerant variants: also understood by the offline backend.
FORMAL = [
    "x0 = a\nx1 = x0\nx2 = x1\nQuery: x2",
    "x0 is set to b. x1 copies x0. x2 takes x1. Query: x2",
    "x0 := d\nx1 := x0\nx3 := a\nx2 := x1\nQuery: x2",
]


def main() -> None:
    """Compile and execute each example, printing the answer and certificate."""
    backend = default_backend()
    offline = backend.name() == "rule"
    texts = FORMAL if offline else FORMAL + NATURAL_LANGUAGE
    print(f"backend: {backend.name()}{' (offline deterministic parser)' if offline else ''}\n")

    compiler = SemanticCompiler(backend=backend, group_name="S3", max_repairs=2, n_samples=1)
    for text in texts:
        result = compiler.compile(text)
        print("INPUT:")
        print("\n".join(f"    {line}" for line in text.splitlines()))
        print(f"  answer      : {result.answer_name}")
        print(f"  valid       : {result.valid}")
        print(f"  attempts    : {result.attempts}")
        print(f"  latency     : {result.latency_ms:.0f} ms")
        if result.certificate is not None:
            print(f"  certificate : {result.certificate.summary()}")
        if not result.valid:
            print(f"  problems    : {list(result.problems)}")
        print()


if __name__ == "__main__":
    main()
