"""Prompt construction for the Qwen semantic compiler.

The model's *only* job is to translate an instance into the small JSON
statement DSL.  It never performs algebra: the deterministic compiler and the
exact gauge-register executor own the semantics, and the certificate checks the
result.  Keeping the prompt narrow is what makes a small local model viable.

The instance text is always wrapped in explicit delimiters so that an offline
deterministic backend (:class:`~topobind.llm.backends.RuleBackend`) can recover
it from the conversation without parsing prose.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

__all__ = [
    "INSTANCE_BEGIN",
    "INSTANCE_END",
    "JSON_SCHEMA_HINT",
    "PROTECTED_SYSTEM_PROMPT",
    "REPAIR_TEMPLATE",
    "SYSTEM_PROMPT",
    "build_compile_messages",
    "build_repair_messages",
    "format_instance_block",
]

# Delimiters shared with the offline RuleBackend.  Changing them requires
# changing :mod:`topobind.llm.backends` in lockstep.
INSTANCE_BEGIN = "=== INSTANCE BEGIN ==="
INSTANCE_END = "=== INSTANCE END ==="

Message = dict[str, str]

JSON_SCHEMA_HINT = """\
Return exactly one JSON object with this shape and no other keys:

  {"statements": [<statement>, ...], "query": "<variable>"}

Every <statement> is one of:

  {"kind": "assign",    "target": "<variable>", "value": "<value>"}
  {"kind": "overwrite", "target": "<variable>", "value": "<value>"}
  {"kind": "alias",     "target": "<variable>", "source": "<variable>"}

Rules:
  * "target" must be a declared variable.
  * "value" must be one of the declared VALUES (never a variable).
  * "alias" copies the current value of "source"; it does NOT assign a literal.
  * "overwrite" is an assign to a variable that already holds a value; both kinds
    compile to the same register operation, so choose the semantically accurate one.
  * "query" must be a declared variable.
  * Preserve the order of the statements exactly as given.
  * Emit JSON only: no prose, no markdown fences, no comments."""

_BINDING_EXAMPLES = """\
Example 1
INSTANCE:
x0 = a
x1 = x0
Query: x1
OUTPUT:
{"statements": [{"kind": "assign", "target": "x0", "value": "a"}, {"kind": "alias", "target": "x1", "source": "x0"}], "query": "x1"}

Example 2
INSTANCE:
x0 = b
x1 = a
x0 = c
Query: x0
OUTPUT:
{"statements": [{"kind": "assign", "target": "x0", "value": "b"}, {"kind": "assign", "target": "x1", "value": "a"}, {"kind": "overwrite", "target": "x0", "value": "c"}], "query": "x0"}"""

_PROTECTED_SECTION = """\
For the `protected` task you do NOT emit statements.  The instance lists
`N_SITES`, `INITIAL_CHARGES` (group element indices, one per site) and `TOKENS`.
A token is written `B0`, `B1`, `B2`, ... where `B<i>` means "apply braid
generator sigma_i", and `i` must satisfy 0 <= i < N_SITES - 1.  Emit:

  {"n_sites": <int>, "initial_charges": [<int>, ...], "tokens": ["B0", "B1", ...]}

Copy the numbers and tokens exactly; do not compute the answer."""

SYSTEM_PROMPT = f"""\
You are the semantic front-end of TopoBind, a discrete topological-phase
reasoning engine.  You translate a small imperative variable-binding instance
into a JSON statement DSL.  You do NOT solve the problem: a deterministic
compiler turns your statements into exact finite-group register operations, and
a machine-checkable certificate verifies the answer.  Accuracy of the
translation is the only thing that matters.

{JSON_SCHEMA_HINT}

Two worked examples:

{_BINDING_EXAMPLES}

{_PROTECTED_SECTION}

Answer with a single JSON object and nothing else."""

PROTECTED_SYSTEM_PROMPT = f"""\
You are the semantic front-end of TopoBind, a discrete topological-phase
reasoning engine.  You translate a protected-braiding instance into JSON.
You do NOT solve the problem: a deterministic compiler and exact executor do.

{_PROTECTED_SECTION}

{JSON_SCHEMA_HINT}

Answer with a single JSON object and nothing else."""

REPAIR_TEMPLATE = """\
Your previous answer could not be used.

PREVIOUS OUTPUT:
{previous}

PROBLEM:
{error}

Correct it.  The instance is repeated below; translate it again from scratch and
return only the corrected JSON object (no prose, no markdown fences).
"""


def _join(items: Iterable[str] | None) -> str:
    """Render an iterable of identifiers as a comma-separated list."""
    if not items:
        return "(none)"
    return ", ".join(str(item) for item in items)


def format_instance_block(text: str) -> str:
    """Wrap raw instance text in the delimiters understood by every backend."""
    body = text.strip("\n")
    return f"{INSTANCE_BEGIN}\n{body}\n{INSTANCE_END}"


def _system_prompt(task: str) -> str:
    """Pick the system prompt for a task name."""
    return PROTECTED_SYSTEM_PROMPT if task == "protected" else SYSTEM_PROMPT


def _user_content(
    text: str,
    variables: Sequence[str] | None,
    values: Sequence[str] | None,
    group_name: str,
    task: str,
) -> str:
    """Build the user-role content shared by the compile and repair prompts."""
    lines = [f"TASK: {task}", f"GROUP: {group_name}"]
    if task != "protected":
        lines.append(f"VARIABLES: {_join(variables)}")
        lines.append(f"VALUES: {_join(values)}")
    lines.append("")
    lines.append(format_instance_block(text))
    lines.append("")
    lines.append("Emit the JSON object for this instance now.")
    return "\n".join(lines)


def build_compile_messages(
    text: str,
    variables: Sequence[str] | None = None,
    values: Sequence[str] | None = None,
    group_name: str = "S3",
    task: str = "binding",
) -> list[Message]:
    """Build the chat messages that ask the model for a statement-DSL object.

    Parameters
    ----------
    text:
        The instance to translate (formal statement lines or a natural-language
        paraphrase).
    variables:
        Declared variable names; ``None`` lets the model rely on the text alone.
    values:
        Declared value codebook; ``None`` lets the model rely on the text alone.
    group_name:
        Finite-group registry name, passed through for context.
    task:
        ``"binding"`` (default) or ``"protected"``.
    """
    if not text or not text.strip():
        raise ValueError("cannot build compile messages from empty text")
    return [
        {"role": "system", "content": _system_prompt(task)},
        {"role": "user", "content": _user_content(text, variables, values, group_name, task)},
    ]


def build_repair_messages(
    original_text: str,
    bad_output: str,
    error: str,
    variables: Sequence[str] | None = None,
    values: Sequence[str] | None = None,
    group_name: str = "S3",
    task: str = "binding",
) -> list[Message]:
    """Build the chat messages for one repair round after a failed parse.

    The original instance text is repeated verbatim inside the delimiters, so a
    stateless model (and the offline :class:`RuleBackend`) can start over instead
    of trying to patch an unknown conversation.
    """
    repair = REPAIR_TEMPLATE.format(previous=bad_output.strip(), error=error.strip())
    content = "\n".join(
        [
            repair,
            "",
            f"TASK: {task}",
            f"GROUP: {group_name}",
            f"VARIABLES: {_join(variables)}",
            f"VALUES: {_join(values)}",
            "",
            format_instance_block(original_text),
            "",
            "Return only the corrected JSON object.",
        ]
    )
    return [
        {"role": "system", "content": _system_prompt(task)},
        {"role": "user", "content": content},
    ]
