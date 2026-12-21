"""Light English morphology for surface-to-lemma lookup.

The grammar is defined over lemmas (``run``, ``sleep``, ``visit``) while
generated and user text uses inflected forms (``runs``, ``sleeps``,
``visits``).  Instead of duplicating lexical entries for every inflection, the
parser tries lemma candidates and only accepts them for entries tagged
``verb``.  This keeps the lexicon small without letting noun or adjective
stems leak across categories.
"""

from __future__ import annotations

from typing import Iterable, List

#: Irregular third-person singular forms.
IRREGULAR_3SG = {
    "has": "have",
    "does": "do",
    "is": "be",
    "goes": "go",
    "says": "say",
}


def verb_lemmas(word: str) -> List[str]:
    """Candidate lemmas for a possibly inflected verb form.

    >>> verb_lemmas("runs")
    ['run']
    >>> "dance" in verb_lemmas("dances")
    True
    """
    word = word.lower()
    out: List[str] = []
    if word in IRREGULAR_3SG:
        out.append(IRREGULAR_3SG[word])
    if len(word) > 3 and word.endswith("ies"):
        out.append(word[:-3] + "y")
    if len(word) > 2 and word.endswith("es"):
        out.append(word[:-2])
        out.append(word[:-1])
    elif len(word) > 2 and word.endswith("s") and not word.endswith("ss"):
        out.append(word[:-1])
    if len(word) > 3 and word.endswith("ing"):
        out.append(word[:-3])
        out.append(word[:-3] + "e")
    if len(word) > 2 and word.endswith("ed"):
        out.append(word[:-1])
        out.append(word[:-2])
    seen: List[str] = []
    for candidate in out:
        if candidate and candidate != word and candidate not in seen:
            seen.append(candidate)
    return seen


def third_person(word: str) -> str:
    """Surface third-person singular form of a verb lemma.

    Handles both lexical conventions used in the fragment (lemmas such as
    ``run`` and lemmas that are already third person such as ``likes``).
    """
    word = word.lower()
    if word.endswith("s") and not word.endswith("ss"):
        return word
    if word.endswith(("ch", "sh", "x", "z", "o")):
        return word + "es"
    if word.endswith("y") and len(word) > 1 and word[-2] not in "aeiou":
        return word[:-1] + "ies"
    return word + "s"


def base_form(word: str) -> str:
    """Base (infinitive) form of a verb lemma."""
    word = word.lower()
    if word.endswith("ies") and len(word) > 3:
        return word[:-3] + "y"
    if word.endswith("es") and len(word) > 2:
        stem = word[:-2]
        if stem.endswith(("ch", "sh", "s", "x", "z")):
            return stem
    if word.endswith("s") and not word.endswith("ss") and len(word) > 2:
        return word[:-1]
    return word


def is_verb_entry_cat_leaves(leaves: Iterable[str]) -> bool:
    """True when a category's leaves start with ``s`` (VP-ish categories)."""
    leaves = list(leaves)
    return bool(leaves) and leaves[0] == "s"
