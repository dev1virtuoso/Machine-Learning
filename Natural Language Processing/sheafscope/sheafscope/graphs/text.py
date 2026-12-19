"""Dependency-free text utilities that turn raw model text into character spans.

This module is deliberately pure stdlib (numpy is the only runtime dependency of
SheafScope) and defensive: every function tolerates empty strings, CJK
punctuation, newlines, fenced code blocks and text without terminal
punctuation.  Nothing here touches a model or a file system.

Invariant
---------
All offsets are *character* offsets into the original string and every
:class:`~sheafscope.core.types.Span` returned by this module satisfies
``text[span.start:span.end] == span.text``.  Spans returned by
:func:`split_sentences` / :func:`claim_spans` are sorted, non-overlapping and
never empty.
"""

from __future__ import annotations

import re
from typing import Sequence

from sheafscope.core.types import Span

__all__ = [
    "claim_spans",
    "detect_polarity",
    "extract_entities",
    "extract_numbers",
    "find_subspan",
    "normalize_whitespace",
    "sentence_of",
    "split_sentences",
    "token_estimate",
]


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: ASCII sentence terminators (``;`` is a sentence end by default) and CJK ones.
_ASCII_TERMINATORS = ".!?;…"
_CJK_TERMINATORS = "。！？；"
_TERMINATORS = _ASCII_TERMINATORS + _CJK_TERMINATORS

#: Characters that may legitimately trail a terminal punctuation mark.
_SENT_CLOSERS = "\"')]}»”’」』）】》〉"

#: CJK closing marks consumed after a CJK terminator.
_CJK_CLOSERS = "”’」』）】》〉〕｝"

#: Fence line: up to three leading spaces, then ``` or ~~~ and the rest of the line.
_FENCE_LINE_RE = re.compile(r"(?m)^[ \t]{0,3}(`{3,}|~{3,})[^\n]*$")

#: A blank line (two newlines with only spaces/tabs/CR between them).
_BLANK_LINE_RE = re.compile(r"\n[ \t\r]*\n")

#: Abbreviations that must not end a sentence.
_ABBREVIATIONS = frozenset(
    {
        "mr",
        "mrs",
        "ms",
        "dr",
        "prof",
        "sr",
        "jr",
        "st",
        "vs",
        "etc",
        "e.g",
        "i.e",
        "fig",
        "figs",
        "eq",
        "eqs",
        "no",
        "nos",
        "vol",
        "vols",
        "pp",
        "p",
        "ch",
        "sec",
        "ca",
        "cf",
        "approx",
        "dept",
        "univ",
        "inc",
        "ltd",
        "co",
        "corp",
        "a.m",
        "p.m",
        "u.s",
        "u.k",
        "u.n",
        "al",
        "esp",
        "min",
        "max",
        "ft",
        "lbs",
        "lb",
        "oz",
        "mi",
        "km",
        "cm",
        "mm",
        "kg",
        "hr",
        "hrs",
        "mins",
        "secs",
    }
)

# Quoted regions: a terminator inside one of them never ends a sentence.
_QUOTE_REGION_PATTERNS = (
    re.compile(r'"[^"\n]{1,500}"'),
    re.compile(r"“[^”\n]{1,500}”"),
    re.compile(r"«[^»\n]{1,500}»"),
)

_BRACKET_OPEN = "([{（【《「『"
_BRACKET_CLOSE = {
    ")": "(",
    "]": "[",
    "}": "{",
    "）": "（",
    "】": "【",
    "》": "《",
    "」": "「",
    "』": "『",
}

# Boilerplate lead-ins that are stripped from claims (never counted as content).
_LEAD_INTERJECTION_RE = re.compile(
    r"^(?:sure(?: thing)?|of course|certainly|absolutely|okay|ok|great|alright|"
    r"no problem|indeed|well)\b\s*[,!:.;\-–—]*\s*",
    re.IGNORECASE,
)
_LEAD_APOLOGY_RE = re.compile(
    r"^(?:i'?m sorry|i am sorry|sorry)\b\s*[,!:.;\-–—]*\s*",
    re.IGNORECASE,
)
_LEAD_AI_RE = re.compile(
    r"^(?:as an? ai(?:\s+(?:language model|assistant|model))?|as a language model)\b"
    r"\s*[,!:.;\-–—]*\s*",
    re.IGNORECASE,
)
_LEAD_PRESENT_LABEL_RE = re.compile(
    r"^(?:here(?:'s| is| are)|below (?:is|are)|the following (?:is|are))\b"
    r"[^\n:：]{0,60}[:：]\s*",
    re.IGNORECASE,
)
_LEAD_PRESENT_RE = re.compile(
    r"^(?:here(?:'s| is| are)|below (?:is|are)|the following (?:is|are))\b\s+",
    re.IGNORECASE,
)
_LEAD_LABEL_RE = re.compile(
    r"^(?:answer|response|explanation|summary|result)\s*[:：]\s*",
    re.IGNORECASE,
)
_LEAD_COLON_RE = re.compile(r"^[,;:：\-–—]+\s*")

# Trailing boilerplate that is cut away from the end of a claim.
_TRAIL_BOILERPLATE_RE = re.compile(
    r"(?:^|\s)(?:let me know|let us know|feel free to|i hope this helps|"
    r"hope this helps|hope that helps|happy to help|is there anything else|"
    r"would you like|do you want|please let me know)\b",
    re.IGNORECASE,
)

_SEMICOLON_RE = re.compile(r";")
_AND_RE = re.compile(r"\s+and\s+")

# --- entity extraction patterns ------------------------------------------------
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9&'’.\-]*")
_ACRONYM_RE = re.compile(r"\b[A-Z]{2,10}\b")
_QUOTE_ENTITY_PATTERNS = (
    re.compile(r'"([^"\n]{1,120})"'),
    re.compile(r"“([^”\n]{1,120})”"),
    re.compile(r"«([^»\n]{1,120})»"),
    re.compile(r"(?<![A-Za-z])'([^'\n]{2,120})'(?![A-Za-z])"),
    re.compile(r"‘([^’\n]{1,120})’"),
)
_ENTITY_NUMBER_RE = re.compile(
    r"(?<![\w.])\d{4}[-/]\d{1,2}[-/]\d{1,2}(?!\w)"
    r"|(?<![\w.])(?:19|20)\d{2}\s*[-–—]\s*(?:19|20)\d{2}(?!\w)"
    r"|(?<![\w.])\d{1,3}(?:,\d{3})+(?:\.\d+)?(?!\w)"
    r"|(?<![\w.])\d+(?:\.\d+)?%?(?!\w)"
)

# --- number extraction ---------------------------------------------------------
_NUMBER_RE = re.compile(
    r"(?P<year_range>(?<![\w.])(?:19|20)\d{2}\s*[-–—]\s*(?:19|20)\d{2}(?!\w))"
    r"|(?P<thousands>(?<![\w.])\d{1,3}(?:,\d{3})+(?:\.\d+)?(?!\w))"
    r"|(?P<decimal>(?<![\w.])\d+\.\d+(?!\w))"
    r"|(?P<integer>(?<![\w.])\d+(?!\w))"
)

# --- polarity ------------------------------------------------------------------
_EN_NEGATION_RE = re.compile(
    r"\b(?:not|no|never|none|nobody|nothing|neither|nor|cannot|hardly|barely|"
    r"without|untrue|false|incorrect|deny|denies|denied|fails?\s+to)\b"
    r"|\b\w+n['’]t\b",
    re.IGNORECASE,
)
_ZH_NEGATION_CHARS = "不没無无未非"

# Connectors allowed inside a capitalised multiword entity ("Bank of America").
_NAME_CONNECTORS = frozenset(
    {
        "of",
        "the",
        "and",
        "for",
        "de",
        "van",
        "von",
        "der",
        "la",
        "le",
        "el",
        "del",
        "di",
        "da",
        "dos",
        "das",
        "bin",
        "al",
    }
)

# Function words that are not entities even when capitalised at a sentence start.
_SENTENCE_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "this",
        "that",
        "these",
        "those",
        "it",
        "its",
        "we",
        "our",
        "us",
        "i",
        "you",
        "your",
        "he",
        "she",
        "they",
        "them",
        "their",
        "his",
        "her",
        "however",
        "but",
        "and",
        "or",
        "so",
        "if",
        "when",
        "while",
        "where",
        "why",
        "how",
        "what",
        "which",
        "who",
        "whom",
        "whose",
        "whether",
        "because",
        "although",
        "though",
        "unless",
        "until",
        "since",
        "after",
        "before",
        "then",
        "there",
        "here",
        "also",
        "such",
        "many",
        "most",
        "some",
        "all",
        "each",
        "every",
        "both",
        "either",
        "neither",
        "no",
        "not",
        "yes",
        "okay",
        "ok",
        "well",
        "now",
        "first",
        "second",
        "third",
        "finally",
        "thus",
        "therefore",
        "moreover",
        "furthermore",
        "overall",
        "in",
        "on",
        "at",
        "for",
        "to",
        "by",
        "with",
        "from",
        "of",
        "as",
        "during",
        "between",
        "among",
        "within",
        "without",
        "through",
        "about",
        "above",
        "across",
        "against",
        "along",
        "around",
        "behind",
        "below",
        "beneath",
        "beside",
        "beyond",
        "down",
        "except",
        "inside",
        "into",
        "like",
        "near",
        "off",
        "onto",
        "outside",
        "over",
        "past",
        "per",
        "plus",
        "round",
        "toward",
        "towards",
        "under",
        "underneath",
        "unlike",
        "upon",
        "via",
        "versus",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "do",
        "does",
        "did",
        "have",
        "has",
        "had",
        "can",
        "could",
        "will",
        "would",
        "shall",
        "should",
        "may",
        "might",
        "must",
        "let",
        "lets",
        "hello",
        "hi",
        "thanks",
        "thank",
    }
)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def split_sentences(text: str) -> list[Span]:
    """Split ``text`` into sentences, returning character-offset spans.

    A sentence ends at ``. ! ? ; …`` followed by whitespace or end-of-text, at
    CJK ``。！？；`` (no whitespace required), and at blank lines.  Common
    abbreviations (``Mr.``, ``e.g.``, ``i.e.``, ``Dr.``, ``vs.``, ``No.`` …),
    decimals (``3.14``), and terminal punctuation inside quotes/brackets are
    not treated as sentence boundaries.  Fenced code blocks are kept as one
    span.  Spans shorter than three characters are merged into the previous
    span.
    """
    if not isinstance(text, str):
        raise TypeError("split_sentences expects a string")
    if not text or not text.strip():
        return []
    return _split_impl(text, semicolon_terminates=True)


def claim_spans(text: str, *, max_claims: int = 32) -> list[Span]:
    """Split ``text`` into *claim*-sized spans.

    Starts from sentence segmentation (semicolons are *not* hard boundaries
    here) and then splits further on ``;`` and on `` and `` when both sides are
    longer than 20 characters.  Pure boilerplate lead-ins (``Sure,``,
    ``Here is``, ``As an AI`` …) and trailing boilerplate (``Let me know …``)
    are stripped or dropped.  At most ``max_claims`` spans are returned.
    """
    if not isinstance(text, str):
        raise TypeError("claim_spans expects a string")
    if not text or not text.strip():
        return []
    try:
        limit = int(max_claims)
    except (TypeError, ValueError):
        limit = 32
    if limit <= 0:
        return []

    sentences = _split_impl(text, semicolon_terminates=False)
    claims: list[Span] = []
    seen: set[tuple[int, int]] = set()
    for sentence in sentences:
        for chunk_start, chunk_end in _soft_split(text, sentence.start, sentence.end):
            cleaned = _clean_claim_span(text, chunk_start, chunk_end)
            if cleaned is None:
                continue
            key = (cleaned.start, cleaned.end)
            if key in seen:
                continue
            seen.add(key)
            claims.append(cleaned)
            if len(claims) >= limit:
                return claims
    return claims


def token_estimate(text: str) -> int:
    """Cheap token-count estimate: ``max(1, len(text) // 4)``."""
    if not text:
        return 1
    return max(1, len(text) // 4)


def detect_polarity(text: str) -> int:
    """Return ``-1`` when a negation cue dominates ``text``, else ``+1``.

    English cues are word-boundary matched (the ``n't`` family is covered by a
    single alternative), Chinese negation characters map to ``-1``.
    """
    if not text:
        return 1
    if any(ch in _ZH_NEGATION_CHARS for ch in text):
        return -1
    return -1 if _EN_NEGATION_RE.search(text) else 1


def extract_entities(text: str) -> list[str]:
    """Extract entities: capitalised sequences, quoted strings, acronyms, numbers/dates.

    Sentence-initial function words are filtered out where cheap to detect; the
    result is deduplicated case-insensitively while preserving first-appearance
    order.
    """
    if not text or not text.strip():
        return []

    candidates: list[tuple[int, int, str, str]] = []  # (start, end, text, source)
    sentence_starts = _sentence_start_positions(text)
    lowercase_forms = {m.group() for m in _WORD_RE.finditer(text) if m.group()[0].islower()}

    _collect_capitalised(text, candidates, sentence_starts, lowercase_forms)
    _collect_quoted(text, candidates)
    _collect_acronyms(text, candidates)
    _collect_number_entities(text, candidates)

    candidates.sort(key=lambda item: (item[0], -(item[1] - item[0])))
    capitalised_ranges = [(s, e) for s, e, _, source in candidates if source == "cap"]

    entities: list[str] = []
    seen: set[str] = set()
    for start, end, ent, source in candidates:
        if source == "acronym" and any(
            cs <= start and end <= ce and (ce - cs) > (end - start) for cs, ce in capitalised_ranges
        ):
            continue
        key = ent.casefold()
        if not key or key in seen:
            continue
        seen.add(key)
        entities.append(ent)
    return entities


def extract_numbers(text: str) -> list[float]:
    """Extract numbers as floats, in order of appearance.

    Handles integers, decimals, percentages, thousands separators and year
    ranges (``2019-2021`` contributes two numbers).  Dates such as
    ``2024-01-02`` contribute their numeric components.
    """
    if not text:
        return []
    values: list[float] = []
    for match in _NUMBER_RE.finditer(text):
        group = match.lastgroup
        token = match.group()
        if group == "year_range":
            values.extend(float(year) for year in re.findall(r"\d{4}", token)[:2])
            continue
        cleaned = token.replace(",", "")
        if cleaned.endswith("%"):
            cleaned = cleaned[:-1]
        try:
            values.append(float(cleaned))
        except ValueError:  # pragma: no cover - regex guarantees parseability
            continue
    return values


def normalize_whitespace(text: str) -> str:
    """Collapse every whitespace run to a single space and trim the ends."""
    if not text:
        return ""
    return re.sub(r"\s+", " ", text).strip()


def find_subspan(haystack: str, needle: str) -> Span | None:
    """Return the first occurrence of ``needle`` in ``haystack`` as a span."""
    if not haystack or not needle:
        return None
    start = haystack.find(needle)
    if start >= 0:
        return Span(start, start + len(needle), needle)
    stripped = needle.strip()
    if stripped and stripped != needle:
        start = haystack.find(stripped)
        if start >= 0:
            return Span(start, start + len(stripped), stripped)
    return None


def sentence_of(spans: Sequence[Span], char_index: int) -> int | None:
    """Index of the sentence span containing ``char_index``, or ``None``.

    A character index that falls in the whitespace gap between two sentences is
    attributed to the preceding sentence; ``char_index == spans[-1].end`` is
    attributed to the last sentence; anything before the first span yields
    ``None``.
    """
    spans = list(spans)
    if not spans or char_index < 0:
        return None
    for index, span in enumerate(spans):
        if span.start <= char_index < span.end:
            return index
        if char_index < span.start:
            return index - 1 if index > 0 else None
    if char_index == spans[-1].end:
        return len(spans) - 1
    return None


# ---------------------------------------------------------------------------
# Sentence segmentation internals
# ---------------------------------------------------------------------------


def _split_impl(text: str, *, semicolon_terminates: bool) -> list[Span]:
    """Shared sentence scanner used by :func:`split_sentences` and :func:`claim_spans`."""
    raw: list[tuple[int, int]] = []
    for kind, start, end in _units(text):
        start, end = _trim_range(text, start, end)
        if start >= end:
            continue
        if kind == "code":
            raw.append((start, end))
        else:
            raw.extend(_scan_sentences(text, start, end, semicolon_terminates=semicolon_terminates))

    spans: list[Span] = []
    for start, end in raw:
        start, end = _trim_range(text, start, end)
        if start >= end:
            continue
        spans.append(Span(start, end, text[start:end]))

    # Merge spans shorter than three characters into the previous one.
    merged: list[Span] = []
    for span in spans:
        if merged and span.length < 3:
            previous = merged[-1]
            merged[-1] = Span(previous.start, span.end, text[previous.start : span.end])
        else:
            merged.append(span)
    return merged


def _units(text: str) -> list[tuple[str, int, int]]:
    """Split ``text`` into ``("text"|"code", start, end)`` units, in order.

    Fenced code blocks are whole units; everything else is split on blank
    lines into paragraph units.
    """
    blocks = _fence_blocks(text)
    units: list[tuple[str, int, int]] = []
    cursor = 0
    for block_start, block_end in blocks:
        if block_start > cursor:
            units.extend(_paragraph_units(text, cursor, block_start))
        units.append(("code", block_start, block_end))
        cursor = block_end
    if cursor < len(text):
        units.extend(_paragraph_units(text, cursor, len(text)))
    units.sort(key=lambda unit: unit[1])
    return units


def _fence_blocks(text: str) -> list[tuple[int, int]]:
    """Character ranges of fenced code blocks (an unclosed fence runs to the end)."""
    blocks: list[tuple[int, int]] = []
    open_start: int | None = None
    for match in _FENCE_LINE_RE.finditer(text):
        if open_start is None:
            open_start = match.start()
        else:
            blocks.append((open_start, match.end()))
            open_start = None
    if open_start is not None:
        blocks.append((open_start, len(text)))
    return blocks


def _paragraph_units(text: str, start: int, end: int) -> list[tuple[str, int, int]]:
    units: list[tuple[str, int, int]] = []
    cursor = start
    for match in _BLANK_LINE_RE.finditer(text, start, end):
        if match.start() > cursor:
            units.append(("text", cursor, match.start()))
        cursor = match.end()
    if cursor < end:
        units.append(("text", cursor, end))
    return units


def _scan_sentences(text: str, start: int, end: int, *, semicolon_terminates: bool) -> list[tuple[int, int]]:
    """Break one paragraph range into sentence ranges."""
    protected = _protected_mask(text, start, end)
    out: list[tuple[int, int]] = []
    segment_start = start
    index = start
    while index < end:
        char = text[index]

        # CJK terminators end a sentence immediately, without requiring whitespace.
        if char in _CJK_TERMINATORS:
            cursor = index + 1
            while cursor < end and text[cursor] in _CJK_TERMINATORS:
                cursor += 1
            while cursor < end and text[cursor] in _CJK_CLOSERS:
                cursor += 1
            out.append((segment_start, cursor))
            segment_start = cursor
            index = cursor
            continue

        is_terminator = char in ".!?…" or (char == ";" and semicolon_terminates)
        if not is_terminator:
            index += 1
            continue
        if protected[index - start]:
            index += 1
            continue
        if char == ".":
            # Part of an ellipsis run: the final dot will close the sentence.
            if index + 1 < end and text[index + 1] == ".":
                index += 1
                continue
            if _is_abbreviation_or_decimal(text, index, start):
                index += 1
                continue

        cursor = index + 1
        while cursor < end and text[cursor] in "!?…":
            cursor += 1
        while cursor < end and text[cursor] in _SENT_CLOSERS and (cursor - index) <= 4:
            cursor += 1
        if cursor < end and not text[cursor].isspace():
            index += 1
            continue
        out.append((segment_start, cursor))
        segment_start = cursor
        index = cursor
    out.append((segment_start, end))
    return out


def _protected_mask(text: str, start: int, end: int) -> bytearray:
    """Mark characters inside quoted spans or matched brackets."""
    mask = bytearray(end - start)
    for pattern in _QUOTE_REGION_PATTERNS:
        for match in pattern.finditer(text, start, end):
            for position in range(match.start() - start, match.end() - start):
                mask[position] = 1

    stack: list[tuple[str, int]] = []
    for position in range(start, end):
        char = text[position]
        if char in _BRACKET_OPEN:
            stack.append((char, position))
        elif char in _BRACKET_CLOSE:
            wanted = _BRACKET_CLOSE[char]
            if stack and stack[-1][0] == wanted:
                _, open_position = stack.pop()
                for marked in range(open_position - start, position - start + 1):
                    mask[marked] = 1
    return mask


def _is_abbreviation_or_decimal(text: str, index: int, lower_bound: int) -> bool:
    if 0 < index and index + 1 < len(text) and text[index - 1].isdigit() and text[index + 1].isdigit():
        return True
    match = re.search(r"([A-Za-z][A-Za-z.'’\-]*)$", text[max(lower_bound, index - 24) : index])
    if not match:
        return False
    token = match.group(1)
    lowered = token.lower().rstrip(".").rstrip("'’")
    if lowered in _ABBREVIATIONS:
        return True
    # Dotted acronyms ("U.S.A.", "a.m.", "Ph.D.") end in a short segment.
    if "." in lowered:
        last_segment = lowered.rsplit(".", 1)[-1]
        if 0 < len(last_segment) <= 2 and last_segment.isalpha():
            return True
    # A single capital letter before a dot is almost always an initial ("J. K.").
    return len(token) == 1 and token.isupper()


def _trim_range(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


# ---------------------------------------------------------------------------
# Claim segmentation internals
# ---------------------------------------------------------------------------


def _soft_split(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """Split a sentence on ``;`` and on `` and `` when both sides exceed 20 chars."""
    parts: list[tuple[int, int]] = [(start, end)]
    for pattern in (_SEMICOLON_RE, _AND_RE):
        next_parts: list[tuple[int, int]] = []
        for part_start, part_end in parts:
            next_parts.extend(_split_on(text, part_start, part_end, pattern))
        parts = next_parts
    return parts


def _split_on(text: str, start: int, end: int, pattern: re.Pattern[str]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    cursor = start
    for match in pattern.finditer(text, start, end):
        left_len = match.start() - cursor
        right_len = end - match.end()
        if left_len > 20 and right_len > 20:
            out.append((cursor, match.start()))
            cursor = match.end()
    out.append((cursor, end))
    return out


def _clean_claim_span(text: str, start: int, end: int) -> Span | None:
    """Strip boilerplate / edge punctuation; return ``None`` if nothing is left."""
    start, end = _trim_range(text, start, end)
    for _ in range(4):
        previous = (start, end)
        start, end = _strip_leading_boilerplate(text, start, end)
        start, end = _strip_trailing_boilerplate(text, start, end)
        if (start, end) == previous:
            break
    start, end = _trim_range(text, start, end)
    while start < end and text[start] in ",;:：-–—":
        start += 1
    while end > start and text[end - 1] in ",;:：-–—":
        end -= 1
    start, end = _trim_range(text, start, end)
    if start >= end:
        return None
    body = text[start:end]
    if not any(char.isalnum() for char in body):
        return None
    return Span(start, end, body)


def _skip_leading_separators(text: str, start: int, end: int) -> int:
    while start < end and (text[start].isspace() or text[start] in ",;:：-–—"):
        start += 1
    return start


def _strip_leading_boilerplate(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end:
        body = text[start:end]
        matched = False
        for pattern in (
            _LEAD_INTERJECTION_RE,
            _LEAD_APOLOGY_RE,
            _LEAD_AI_RE,
            _LEAD_PRESENT_LABEL_RE,
            _LEAD_PRESENT_RE,
            _LEAD_LABEL_RE,
            _LEAD_COLON_RE,
        ):
            match = pattern.match(body)
            if match and match.end() > 0:
                candidate = _skip_leading_separators(text, start + match.end(), end)
                if candidate < end:
                    start = candidate
                    matched = True
                    break
                return start, start  # nothing but boilerplate remains
        if not matched:
            break
    return start, end


def _strip_trailing_boilerplate(text: str, start: int, end: int) -> tuple[int, int]:
    body = text[start:end]
    match = _TRAIL_BOILERPLATE_RE.search(body)
    if not match:
        return start, end
    cut = _trim_range(text, start, start + match.start())[1]
    while cut > start and text[cut - 1] in " ,;:–—-—":
        cut -= 1
    return start, cut


# ---------------------------------------------------------------------------
# Entity / number helpers
# ---------------------------------------------------------------------------


def _sentence_start_positions(text: str) -> set[int]:
    starts: set[int] = set()
    expect = True
    for index, char in enumerate(text):
        if expect:
            if char.isspace() or char in _SENT_CLOSERS:
                continue
            starts.add(index)
            expect = False
            continue
        if char in _TERMINATORS or char == "\n":
            expect = True
    return starts


def _is_capitalised(token: str) -> bool:
    for char in token:
        if char.isalpha():
            return char.isupper()
    return False


def _token_ends_sentence(token: str) -> bool:
    """True when ``token`` is a word that closes a sentence (not an abbreviation/initial)."""
    if not token.endswith((".", "!", "?")):
        return False
    if len(token.rstrip(".")) == 1 and token[0].isupper():
        return False  # an initial, e.g. "J." in "J. K. Rowling"
    return token.lower().rstrip(".").rstrip("'’") not in _ABBREVIATIONS


def _gap_is_space(gap: str) -> bool:
    return bool(gap) and all(char in " \t" for char in gap)


def _collect_capitalised(
    text: str,
    candidates: list[tuple[int, int, str, str]],
    sentence_starts: set[int],
    lowercase_forms: set[str],
) -> None:
    tokens = [(match.start(), match.end(), match.group()) for match in _WORD_RE.finditer(text)]
    index = 0
    while index < len(tokens):
        start, end, token = tokens[index]
        if not _is_capitalised(token):
            index += 1
            continue
        sequence = [(start, end, token)]
        cursor = index + 1
        while cursor < len(tokens):
            previous_end = sequence[-1][1]
            next_start, next_end, next_token = tokens[cursor]
            if not _gap_is_space(text[previous_end:next_start]):
                break
            # Never join a capitalised sequence across a sentence boundary.
            if _token_ends_sentence(sequence[-1][2]):
                break
            if _is_capitalised(next_token):
                sequence.append((next_start, next_end, next_token))
                cursor += 1
                continue
            # Include a lowercase connector ("Bank of America") only when it is
            # followed immediately by another capitalised word: this keeps
            # "NASA and the FBI" from collapsing into one bogus entity.
            if (
                next_token.lower() in _NAME_CONNECTORS
                and cursor + 1 < len(tokens)
                and _gap_is_space(text[next_end : tokens[cursor + 1][0]])
                and _is_capitalised(tokens[cursor + 1][2])
            ):
                sequence.append((next_start, next_end, next_token))
                cursor += 1
                continue
            break
        # A sentence-initial article ("The United States") is not part of a name.
        while (
            len(sequence) > 1
            and sequence[0][0] in sentence_starts
            and sequence[0][2].lower() in _SENTENCE_STOPWORDS
        ):
            sequence.pop(0)
        while len(sequence) > 1 and sequence[-1][2].lower() in _NAME_CONNECTORS:
            sequence.pop()
        first_start = sequence[0][0]
        last_end = sequence[-1][1]
        entity = text[first_start:last_end]
        # Trim trailing sentence punctuation while preserving dotted abbreviations.
        while entity and entity[-1] in ".,;:" and not (entity[-1] == "." and "." in entity[:-1]):
            entity = entity[:-1]
            last_end -= 1
        if not _accept_capitalised(sequence, entity, sentence_starts, lowercase_forms):
            index = max(cursor, index + 1)
            continue
        candidates.append((first_start, last_end, entity, "cap"))
        index = max(cursor, index + 1)


def _accept_capitalised(
    sequence: list[tuple[int, int, str]],
    entity: str,
    sentence_starts: set[int],
    lowercase_forms: set[str],
) -> bool:
    if not entity:
        return False
    if len(sequence) >= 2:
        return True
    start = sequence[0][0]
    lowered = entity.lower().strip(".")
    if len(lowered.replace(".", "")) <= 1:
        return False
    if start in sentence_starts:
        if lowered in _SENTENCE_STOPWORDS:
            return False
        if lowered in lowercase_forms:
            return False
    return True


def _collect_quoted(text: str, candidates: list[tuple[int, int, str, str]]) -> None:
    for pattern in _QUOTE_ENTITY_PATTERNS:
        for match in pattern.finditer(text):
            inner = match.group(1)
            lead = len(inner) - len(inner.lstrip())
            inner_start = match.start(1) + lead
            inner_end = match.start(1) + len(inner.rstrip())
            if inner_end <= inner_start:
                continue
            entity = text[inner_start:inner_end]
            if len(entity) > 120 or not any(char.isalnum() for char in entity):
                continue
            candidates.append((inner_start, inner_end, entity, "quote"))


def _collect_acronyms(text: str, candidates: list[tuple[int, int, str, str]]) -> None:
    for match in _ACRONYM_RE.finditer(text):
        candidates.append((match.start(), match.end(), match.group(), "acronym"))


def _collect_number_entities(text: str, candidates: list[tuple[int, int, str, str]]) -> None:
    for match in _ENTITY_NUMBER_RE.finditer(text):
        candidates.append((match.start(), match.end(), match.group(), "num"))
