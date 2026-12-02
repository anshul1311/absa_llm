"""Loading the datasets and pre-processing them (Sections 3.3 and 3.4).

Both releases come as instruction-style JSON, not the original XML, so most of
the work here is turning records that are already serialised into something
we can trust.

Every step that throws a record away also counts it. Those counts end up in
the thesis (Section 4.4), so they matter as results, not just as logging.
"""

from __future__ import annotations

import ast
import json
import logging
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from .config import (
    CACHE_DIR, CFG, DATA_VERSION, DROPPED_POLARITIES, HF_DATA_DIR, HF_DATASETS, POLARITIES,
    PROCESSED_DIR, SPLITS,
)
from .serialization import (
    Pair, normalise_literal, order_pairs, parse_dataset_output, to_target_string,
)

log = logging.getLogger(__name__)


# ---- record ----
@dataclass
class Record:
    """One usable example after pre-processing."""
    uid: str
    dataset: str
    split: str
    sentence: str
    pairs: List[Pair]                       # (aspect, polarity) in sentence order
    spans: List[Tuple[int, int]]            # char offsets, found by string matching
    target: str                             # target string the LLM is trained/scored on
    domain: str = ""                        # "laptop" or "restaurant"

    @property
    def n_aspects(self) -> int:
        return len(self.pairs)

    @property
    def is_multi_aspect(self) -> bool:
        """Two or more aspects that disagree on polarity (the MAMS definition)."""
        return len({p for _, p in self.pairs}) > 1

    def to_json(self) -> dict:
        d = asdict(self)
        d["pairs"] = [list(p) for p in self.pairs]
        d["spans"] = [list(s) for s in self.spans]
        return d

    @staticmethod
    def from_json(d: dict) -> "Record":
        return Record(
            uid=d["uid"], dataset=d["dataset"], split=d["split"],
            sentence=d["sentence"],
            pairs=[tuple(p) for p in d["pairs"]],
            spans=[tuple(s) for s in d["spans"]],
            target=d["target"],
            domain=d.get("domain", ""),
        )


@dataclass
class PipelineStats:
    """How many records each step removed, and why."""
    loaded: int = 0
    dropped_wrong_variant: int = 0
    dropped_parse_failure: int = 0
    dropped_empty_sentence: int = 0
    dropped_duplicate: int = 0
    dropped_bad_polarity: int = 0
    dropped_ungrounded: int = 0
    aspects_total: int = 0
    aspects_ungrounded: int = 0
    aspects_matched_case_insensitive: int = 0
    kept: int = 0
    variant_reasons: Counter = field(default_factory=Counter)

    def as_dict(self) -> dict:
        d = {k: v for k, v in asdict(self).items() if k != "variant_reasons"}
        d["variant_reasons"] = dict(self.variant_reasons)
        d["aspect_grounding_failure_rate"] = (
            self.aspects_ungrounded / self.aspects_total if self.aspects_total else 0.0
        )
        return d

    def report(self) -> str:
        d = self.as_dict()
        lines = ["Pre-processing summary", "-" * 46]
        for k in ("loaded", "dropped_wrong_variant", "dropped_parse_failure",
                  "dropped_empty_sentence", "dropped_duplicate",
                  "dropped_bad_polarity", "dropped_ungrounded", "kept"):
            lines.append(f"  {k:<28} {d[k]:>7}")
        lines.append("-" * 46)
        lines.append(f"  {'aspects total':<28} {d['aspects_total']:>7}")
        lines.append(f"  {'aspects ungrounded':<28} {d['aspects_ungrounded']:>7}")
        lines.append(f"  {'grounding failure rate':<28} {d['aspect_grounding_failure_rate']:>7.4f}")
        return "\n".join(lines)


# ---- loading ----
def load_raw(dataset_key: str, split: str, cache_dir: Optional[Path] = None):
    """Load one split from the Hugging Face hub.

    `datasets` is imported inside the function so serialization and evaluate
    can be imported and tested without it installed.
    """
    from datasets import load_dataset  # noqa: WPS433 - lazy import on purpose

    if dataset_key not in HF_DATASETS:
        raise KeyError(f"unknown dataset {dataset_key!r}; expected one of {list(HF_DATASETS)}")
    repo = HF_DATASETS[dataset_key]
    data_dir = HF_DATA_DIR.get(dataset_key)
    kwargs = {"split": split, "cache_dir": str(cache_dir or CACHE_DIR)}
    if data_dir:
        # just one sub-corpus (see HF_DATA_DIR in config.py)
        kwargs["data_dir"] = data_dir
    return load_dataset(repo, **kwargs)


def _extract_sentence(row: dict) -> str:
    """Get the review sentence out of the `input` field.

    Checked on the actual release: `input` is a list and the sentence is the
    first item. (My first draft of the method assumed it sat inside
    `instruction` - it doesn't.)
    """
    raw = row.get("input")
    if isinstance(raw, (list, tuple)):
        parts = [str(x) for x in raw if x is not None and str(x).strip()]
        return parts[0].strip() if parts else ""
    if isinstance(raw, str):
        return raw.strip()
    return ""


# ---- text normalisation (Section 3.4) ----
def normalise_text(text: str) -> str:
    """Only unicode and whitespace clean-up.

    Case stays, no stemming, no stop-word removal, punctuation stays.
    Section 3.4 explains why each of these is left alone.
    """
    text = unicodedata.normalize("NFKC", text)
    text = text.replace(" ", " ")
    return " ".join(text.split())


def normalise_polarity(polarity: str) -> Optional[str]:
    """Map to positive/negative/neutral; None if the label is out of scope."""
    p = polarity.strip().lower()
    if p in POLARITIES:
        return p
    if p in DROPPED_POLARITIES:
        return None
    # accept the usual spelling variants
    alias = {"pos": "positive", "neg": "negative", "neu": "neutral", "neutral.": "neutral"}
    return alias.get(p)


# ---- aspect grounding (Section 3.4) ----
def ground_aspect(sentence: str, aspect: str,
                  case_insensitive_fallback: bool = True) -> Tuple[Optional[Tuple[int, int]], bool]:
    """Find where an aspect string sits in its sentence.

    Neither release gives character offsets, so we search for it. Returns
    ((start, end), used_fallback), or (None, False) if it can't be found -
    the caller then counts the aspect and drops it instead of making up a
    position.
    """
    if not aspect:
        return None, False
    idx = sentence.find(aspect)
    if idx >= 0:
        return (idx, idx + len(aspect)), False
    if case_insensitive_fallback:
        idx = sentence.lower().find(aspect.lower())
        if idx >= 0:
            return (idx, idx + len(aspect)), True
    return None, False


# ---- which task is this row? (Section 3.4) ----
# Both releases mix more than one task in the same file, and the only
# reliable way to tell rows apart is the instruction text:
#
#   "Extracting aspect terms and their corresponding sentiment polarities"
#       -> ATSA, aspect TERMS - the one we want
#   "Extracting aspect terms' aspect categories and their ... polarities"
#       -> ACSA, aspect CATEGORIES - leave these out
#
# The second phrase contains the first one, so check for the category task
# first. Doing it the other way round lets category rows through.
_CATEGORY_MARKERS = ("aspect categor", "term categor")

# Only the "Task:" part says what the row really is. The "Output:" part
# after it is unreliable - the SemEval-2014 term variant describes its own
# output as "the extracted aspect category", which is just wrong in the
# release. Matching on the whole instruction would throw away all 1,060
# valid term rows because of that one phrase.
_TASK_CLAUSE = re.compile(r"task\s*:\s*(.*?)(?:\binput\s*:|$)", re.S)


def task_clause(row: dict) -> str:
    """The 'Task: ...' sentence from the instruction, lowercased."""
    instruction = (row.get("instruction") or "").lower()
    m = _TASK_CLAUSE.search(instruction)
    return (m.group(1) if m else instruction).strip()


def is_aspect_term_task(row: dict) -> bool:
    """True if this row is the aspect-TERM task.

    If the instruction is missing or has no Task clause we keep the row, so
    an unexpected release doesn't quietly end up empty. Grounding still
    catches anything that isn't a real span in the sentence.
    """
    if not (row.get("instruction") or "").strip():
        return True
    clause = task_clause(row)
    if not clause:
        return True
    return not any(m in clause for m in _CATEGORY_MARKERS)


# ---- the pipeline ----
def build_records(rows: Iterable[dict], dataset: str, split: str,
                  cfg=CFG.data) -> Tuple[List[Record], PipelineStats]:
    """Run all the pre-processing steps over the raw rows."""
    stats = PipelineStats()
    seen: set = set()
    out: List[Record] = []

    for i, row in enumerate(rows):
        stats.loaded += 1

        # -- task filter + parse the output field --
        # Three variants live in these files (Section 3.4):
        #   list of pairs, term task      -> keep        (SemEval laptop, MAMS ATSA)
        #   list of pairs, category task  -> drop        (MAMS ACSA)
        #   dict with aspect_term list    -> keep terms  (SemEval restaurant)
        # The two list variants look identical, so the Task clause has to decide.
        # When I relied on grounding alone, 2,104 MAMS category labels slipped
        # through as aspect terms.
        raw_out = row.get("output", "") or ""
        try:
            obj = ast.literal_eval(raw_out)
        except (ValueError, SyntaxError, MemoryError, RecursionError):
            stats.dropped_parse_failure += 1
            stats.variant_reasons["literal_eval failed"] += 1
            continue

        variant = "pairs"
        if isinstance(obj, dict):
            terms = obj.get("aspect_term")
            if cfg.include_combined_variant and isinstance(terms, (list, tuple)):
                pairs_raw = normalise_literal(terms)
                variant = "combined"
                if pairs_raw is None:
                    stats.dropped_parse_failure += 1
                    stats.variant_reasons["malformed aspect_term list"] += 1
                    continue
            else:
                stats.dropped_wrong_variant += 1
                stats.variant_reasons["dict output without usable aspect_term"] += 1
                continue
        else:
            if not is_aspect_term_task(row):
                stats.dropped_wrong_variant += 1
                stats.variant_reasons["aspect-category task (per instruction)"] += 1
                continue
            pairs_raw = normalise_literal(obj)
            if pairs_raw is None:
                stats.dropped_wrong_variant += 1
                stats.variant_reasons["not a list of 2-element pairs"] += 1
                continue

        sentence = normalise_text(_extract_sentence(row))
        if not sentence:
            stats.dropped_empty_sentence += 1
            continue

        # -- drop duplicates --
        if cfg.deduplicate:
            key = (sentence, tuple(sorted(pairs_raw)))
            if key in seen:
                stats.dropped_duplicate += 1
                continue
            seen.add(key)

        # -- normalise labels + ground aspects --
        kept_pairs: List[Pair] = []
        kept_spans: List[Tuple[int, int]] = []
        bad_polarity = False
        ungrounded_here = 0

        for aspect_raw, polarity_raw in pairs_raw:
            aspect = normalise_text(aspect_raw)
            polarity = normalise_polarity(polarity_raw)
            stats.aspects_total += 1

            if polarity is None:
                bad_polarity = True
                continue

            span, used_fallback = ground_aspect(
                sentence, aspect, cfg.case_insensitive_fallback
            )
            if span is None:
                stats.aspects_ungrounded += 1
                ungrounded_here += 1
                continue
            if used_fallback:
                stats.aspects_matched_case_insensitive += 1
                # take the casing from the sentence so exact-match scoring stays fair
                aspect = sentence[span[0]:span[1]]

            kept_pairs.append((aspect, polarity))
            kept_spans.append(span)

        if bad_polarity and not kept_pairs:
            stats.dropped_bad_polarity += 1
            continue
        if cfg.drop_unmatched_aspects and ungrounded_here and not kept_pairs:
            stats.dropped_ungrounded += 1
            continue
        if not kept_pairs:
            stats.dropped_ungrounded += 1
            continue

        ordered = order_pairs(sentence, kept_pairs)
        span_of = dict(zip(kept_pairs, kept_spans))
        rec = Record(
            uid=f"{dataset}-{split}-{i}",
            dataset=dataset,
            split=split,
            sentence=sentence,
            pairs=ordered,
            spans=[span_of[p] for p in ordered],
            target=to_target_string(sentence, ordered),
            # Checked on the release: the combined variant is restaurant and the
            # plain term variant is laptop.
            domain=("restaurant" if (variant == "combined" or dataset == "mams")
                    else "laptop" if dataset == "semeval2014" else ""),
        )
        out.append(rec)
        stats.kept += 1

    return out, stats


def prepare(dataset_key: str, split: str, cfg=CFG.data,
            save: bool = True) -> Tuple[List[Record], PipelineStats]:
    """Load one split from the hub and run it through the pipeline."""
    raw = load_raw(dataset_key, split)
    rows = (dict(r) for r in raw)
    records, stats = build_records(rows, dataset_key, split, cfg)
    log.info("%s/%s: kept %d of %d", dataset_key, split, stats.kept, stats.loaded)
    if save:
        save_records(records, dataset_key, split)
        (PROCESSED_DIR / f"{dataset_key}_{split}_stats.json").write_text(
            json.dumps(dict(stats.as_dict(), data_version=DATA_VERSION), indent=2)
        )
    return records, stats


def prepare_all(cfg=CFG.data) -> Dict[str, Dict[str, List[Record]]]:
    out: Dict[str, Dict[str, List[Record]]] = {}
    for key in HF_DATASETS:
        out[key] = {}
        for split in SPLITS:
            try:
                recs, stats = prepare(key, split, cfg)
            except ValueError as exc:
                # datasets raises ValueError for a split that does not exist - fine.
                # Anything else (network, schema change, a bug in our code) must not
                # be swallowed, otherwise we would quietly report results on half a
                # dataset.
                if "split" not in str(exc).lower():
                    raise
                log.warning("no %s split for %s - skipping", split, key)
                continue
            out[key][split] = recs
            print(f"\n=== {key} / {split} ===")
            print(stats.report())
    return out


# ---- saving / loading processed data ----
def save_records(records: List[Record], dataset_key: str, split: str) -> Path:
    path = PROCESSED_DIR / f"{dataset_key}_{split}.jsonl"
    with path.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r.to_json(), ensure_ascii=False) + "\n")
    return path


def load_records(dataset_key: str, split: str) -> List[Record]:
    path = PROCESSED_DIR / f"{dataset_key}_{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found - run absa.data.prepare({dataset_key!r}, {split!r}) first"
        )
    # Files from an older pipeline version hold different data (v1 had no
    # restaurant sentences for SemEval-2014), so pretend they are not there
    # and rebuild them.
    stats_path = PROCESSED_DIR / f"{dataset_key}_{split}_stats.json"
    try:
        version = json.loads(stats_path.read_text()).get("data_version")
    except (OSError, ValueError):
        version = None
    if version != DATA_VERSION:
        raise FileNotFoundError(
            f"{path} was produced by pre-processing version {version!r}, "
            f"current is {DATA_VERSION!r} - run absa.data.prepare again"
        )
    with path.open(encoding="utf-8") as fh:
        return [Record.from_json(json.loads(line)) for line in fh if line.strip()]


# ---- EDA numbers (Section 4.3) ----
def describe(records: List[Record]) -> dict:
    """The distributions reported in the EDA section."""
    pol = Counter(p for r in records for _, p in r.pairs)
    n_asp = Counter(r.n_aspects for r in records)
    lengths = [len(r.sentence.split()) for r in records]
    tgt_lengths = [len(r.target) for r in records]
    multi = sum(1 for r in records if r.is_multi_aspect)
    n = len(records) or 1
    return {
        "n_records": len(records),
        "n_aspects": sum(r.n_aspects for r in records),
        "polarity_counts": dict(pol),
        "polarity_share": {k: round(v / max(sum(pol.values()), 1), 4) for k, v in pol.items()},
        "aspects_per_sentence": dict(sorted(n_asp.items())),
        "mean_aspects_per_sentence": round(sum(r.n_aspects for r in records) / n, 3),
        "multi_aspect_records": multi,
        "multi_aspect_share": round(multi / n, 4),
        "sentence_words_mean": round(sum(lengths) / max(len(lengths), 1), 2),
        "sentence_words_max": max(lengths) if lengths else 0,
        "target_chars_mean": round(sum(tgt_lengths) / max(len(tgt_lengths), 1), 2),
        "target_chars_max": max(tgt_lengths) if tgt_lengths else 0,
    }
