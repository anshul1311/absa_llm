"""The target string the LLM writes, and the parser that reads it back (Section 3.4).

The generative setups are scored on the text the model produces, so the
format of that text is part of the experiment. Two things guided it:

1. Fixed ordering. Aspects are listed in the order they first appear in the
   sentence, so the model is never marked down for picking a different but
   equally valid order.

2. The parser is allowed to fail. Output we can't read back is a real
   weakness of the generative approach and is reported as a metric
   (Section 3.7), so the parser returns a status instead of guessing.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from .config import POLARITIES

Pair = Tuple[str, str]          # (aspect term, polarity)

# What it looks like, e.g.
#   screen: negative | clicking buttons: negative
PAIR_SEP = " | "
FIELD_SEP = ": "
NONE_TOKEN = "none"


# ---- writing ----
def order_pairs(sentence: str, pairs: Sequence[Pair]) -> List[Pair]:
    """Sort pairs by where each aspect first shows up in the sentence.

    Aspects we can't find go to the end in their original order, so nothing
    gets lost here.
    """
    def key(item):
        idx = sentence.find(item[0])
        return (1, 0) if idx < 0 else (0, idx)

    return [p for _, p in sorted(enumerate(pairs), key=lambda t: (key(t[1]), t[0]))]


def to_target_string(sentence: str, pairs: Sequence[Pair]) -> str:
    """Turn gold pairs into the target string."""
    ordered = order_pairs(sentence, pairs)
    if not ordered:
        return NONE_TOKEN
    return PAIR_SEP.join(f"{a}{FIELD_SEP}{p}" for a, p in ordered)


# ---- reading ----
@dataclass
class ParseResult:
    pairs: List[Pair]
    ok: bool                       # False -> counts towards the parse-failure rate
    reason: Optional[str] = None
    raw: str = ""


_CODE_FENCE = re.compile(r"```[a-zA-Z]*\n?|```")


def _clean(text: str) -> str:
    text = _CODE_FENCE.sub("", text)
    # models like to put "Answer:" etc. in front - strip that off
    text = text.strip()
    for prefix in ("Output:", "output:", "Answer:", "answer:", "A:"):
        if text.startswith(prefix):
            text = text[len(prefix):].strip()
    return text.strip()


def parse_target_string(text: str) -> ParseResult:
    """Parse the target string back into pairs.

    Tries our own format first, then the Python-list format the dataset uses,
    since an instruction-tuned model may have picked that style up. Anything
    else counts as a parse failure.
    """
    raw = text
    text = _clean(text)

    if not text:
        return ParseResult([], False, "empty output", raw)

    if text.strip().lower() == NONE_TOKEN:
        return ParseResult([], True, None, raw)

    # -- fallback: the dataset style "[['screen', 'negative']]" --
    stripped = text.strip()
    if stripped.startswith("["):
        literal = _try_literal(stripped)
        if literal is not None:
            return ParseResult(literal, True, None, raw)
        # starts with [ but will not parse -> real failure
        return ParseResult([], False, "malformed list literal", raw)

    # -- our format --
    pairs: List[Pair] = []
    for chunk in text.split(PAIR_SEP.strip()):
        chunk = chunk.strip()
        if not chunk:
            continue
        if FIELD_SEP.strip() not in chunk:
            return ParseResult([], False, f"missing '{FIELD_SEP.strip()}' in segment: {chunk[:40]!r}", raw)
        aspect, _, polarity = chunk.rpartition(FIELD_SEP.strip())
        aspect = aspect.strip()
        polarity = polarity.strip().lower()
        if not aspect:
            return ParseResult([], False, "empty aspect term", raw)
        if polarity not in POLARITIES:
            return ParseResult([], False, f"unknown polarity {polarity!r}", raw)
        pairs.append((aspect, polarity))

    if not pairs:
        return ParseResult([], False, "no pairs recovered", raw)
    return ParseResult(pairs, True, None, raw)


def _try_literal(text: str) -> Optional[List[Pair]]:
    """Parse the dataset's own output field, e.g. "[['screen', 'negative']]"."""
    try:
        obj = ast.literal_eval(text)
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        return None
    return normalise_literal(obj)


def normalise_literal(obj) -> Optional[List[Pair]]:
    """Turn a parsed literal into a list of (aspect, polarity) pairs.

    Returns None if it isn't the aspect-term variant. data.py relies on this
    to tell the variants apart (Section 3.4).
    """
    if not isinstance(obj, (list, tuple)):
        return None
    out: List[Pair] = []
    for item in obj:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            return None
        aspect, polarity = item
        if not isinstance(aspect, str) or not isinstance(polarity, str):
            return None
        out.append((aspect.strip(), polarity.strip().lower()))
    return out


def parse_dataset_output(output_field: str) -> Tuple[Optional[List[Pair]], Optional[str]]:
    """Parse the dataset's `output` field.

    Gives (pairs, None) for the aspect-term variant and (None, reason) for
    everything else. The SemEval-2014 term+category dict and the MAMS
    category variant both end up here, so they get filtered out instead of
    being mis-read.
    """
    try:
        obj = ast.literal_eval(output_field)
    except (ValueError, SyntaxError, MemoryError, RecursionError) as exc:
        return None, f"literal_eval failed: {type(exc).__name__}"

    if isinstance(obj, dict):
        return None, "dict output (combined term+category variant)"

    pairs = normalise_literal(obj)
    if pairs is None:
        return None, "not a list of 2-element pairs"
    return pairs, None
