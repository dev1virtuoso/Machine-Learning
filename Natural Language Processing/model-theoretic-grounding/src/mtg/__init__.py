"""Model-Theoretic Grounding (MTG).

A lightweight, deployable semantic-grounding layer for language models:
categorial grammar -> typed lambda terms -> finite models -> exact satisfaction
checking, with frozen-LLM hidden-state probes that predict type and
denotation constraints.

Public entry points are re-exported here for convenience; the submodules
document the theory in detail.
"""

from __future__ import annotations

__version__ = "0.1.0"
__all__ = [
    "__version__",
    "LexEntry",
    "Node",
    "Parse",
    "ParseResult",
    "App",
    "Bin",
    "Iota",
    "Lam",
    "Not",
    "Quant",
    "SemanticError",
    "type_class",
    "Atom",
    "Fun",
    "Type",
    "E",
    "S",
    "T",
    "parse_type",
    "Var",
    "Const",
    "Term",
    "infer_type",
    "alpha_key",
    "beta_normalize",
    "pretty",
    "Cat",
    "parse_cat",
    "Lexicon",
    "load_lexicon",
    "ChartParser",
    "parse_sentence",
    "Model",
    "Ext",
    "CheckResult",
]

from .cats import Cat, parse_cat
from .lexicon import LexEntry, Lexicon, load_lexicon
from .model import CheckResult, Ext, Model
from .parser import ChartParser, Node, Parse, ParseResult, parse_sentence
from .terms import (
    App,
    Bin,
    Const,
    Iota,
    Lam,
    Not,
    Quant,
    SemanticError,
    Term,
    Var,
    alpha_key,
    beta_normalize,
    infer_type,
    pretty,
)
from .types import Atom, E, Fun, S, T, Type, parse_type, type_class
