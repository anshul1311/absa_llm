"""One F1 scorer for every configuration (Section 3.7).

Everything is scored by this same code. If the LLM runs and the encoder
baselines were scored differently, any gap between them would be meaningless.

Three views of the same predictions:

  extraction  exact-match F1 on the aspect spans
  polarity    per-class F1 on the aspects that were extracted correctly
              (micro and macro)
  pair        only counts if the span AND the polarity are both right

We also report the parse-failure rate. The encoders can't have one, so it is
a real cost of generating text.

Matching uses multisets, not sets. A sentence can mention the same aspect
twice, and with sets a duplicate prediction would be quietly forgiven.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, asdict, field
from typing import Dict, List, Optional, Sequence, Tuple

from .config import POLARITIES

Pair = Tuple[str, str]


# ---- basic counts ----
def prf(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    """Precision, recall and F1 from counts (Equations 3.1-3.3)."""
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return precision, recall, f1


def _multiset_counts(gold: Sequence, pred: Sequence) -> Tuple[int, int, int]:
    """TP / FP / FN on multisets."""
    g, p = Counter(gold), Counter(pred)
    tp = sum((g & p).values())
    fp = sum((p - g).values())
    fn = sum((g - p).values())
    return tp, fp, fn


# ---- result holder ----
@dataclass
class Scores:
    n_examples: int = 0
    n_gold_aspects: int = 0
    n_pred_aspects: int = 0

    extraction_p: float = 0.0
    extraction_r: float = 0.0
    extraction_f1: float = 0.0

    polarity_micro_f1: float = 0.0
    polarity_macro_f1: float = 0.0
    polarity_per_class: Dict[str, float] = field(default_factory=dict)
    polarity_support: Dict[str, int] = field(default_factory=dict)

    pair_p: float = 0.0
    pair_r: float = 0.0
    pair_f1: float = 0.0

    parse_failure_rate: float = 0.0
    n_parse_failures: int = 0

    def as_dict(self) -> dict:
        return asdict(self)

    def summary(self) -> str:
        return (
            f"n={self.n_examples}  "
            f"ATE-F1={self.extraction_f1:.4f}  "
            f"POL-F1={self.polarity_micro_f1:.4f} (macro {self.polarity_macro_f1:.4f})  "
            f"PAIR-F1={self.pair_f1:.4f}  "
            f"parse-fail={self.parse_failure_rate:.4f}"
        )


# ---- scorer ----
def score(gold: Sequence[Sequence[Pair]],
          pred: Sequence[Sequence[Pair]],
          parse_ok: Optional[Sequence[bool]] = None) -> Scores:
    """Score predictions against gold.

    gold / pred : a list of (aspect, polarity) pairs for each example
    parse_ok    : whether each example parsed. A failed parse counts as an
                  empty prediction (so it loses recall, which is fair) and
                  goes into the parse-failure rate. Use None for the encoder
                  baselines - they can't fail to parse.
    """
    if len(gold) != len(pred):
        raise ValueError(f"gold/pred length mismatch: {len(gold)} vs {len(pred)}")
    if parse_ok is not None and len(parse_ok) != len(gold):
        raise ValueError("parse_ok length mismatch")

    s = Scores(n_examples=len(gold))

    ate_tp = ate_fp = ate_fn = 0
    pair_tp = pair_fp = pair_fn = 0
    # polarity confusion, only on aspects that were extracted correctly
    pol_tp = Counter()
    pol_fp = Counter()
    pol_fn = Counter()

    for i, (g_pairs, p_pairs) in enumerate(zip(gold, pred)):
        ok = True if parse_ok is None else bool(parse_ok[i])
        if not ok:
            s.n_parse_failures += 1
            p_pairs = []        # could not read the answer -> it predicts nothing

        g_pairs = list(g_pairs)
        p_pairs = list(p_pairs)
        s.n_gold_aspects += len(g_pairs)
        s.n_pred_aspects += len(p_pairs)

        # -- extraction: spans only --
        g_spans = [a for a, _ in g_pairs]
        p_spans = [a for a, _ in p_pairs]
        tp, fp, fn = _multiset_counts(g_spans, p_spans)
        ate_tp += tp
        ate_fp += fp
        ate_fn += fn

        # -- pair level: span + polarity --
        tp, fp, fn = _multiset_counts(g_pairs, p_pairs)
        pair_tp += tp
        pair_fp += fp
        pair_fn += fn

        # -- polarity, only where the span was right --
        g_by_span: Dict[str, List[str]] = {}
        for a, pol in g_pairs:
            g_by_span.setdefault(a, []).append(pol)
        p_by_span: Dict[str, List[str]] = {}
        for a, pol in p_pairs:
            p_by_span.setdefault(a, []).append(pol)

        for span, gold_pols in g_by_span.items():
            if span not in p_by_span:
                continue                      # span missed -> that is an extraction error, not polarity
            pred_pols = p_by_span[span]
            k = min(len(gold_pols), len(pred_pols))
            for gp, pp in zip(sorted(gold_pols)[:k], sorted(pred_pols)[:k]):
                if gp == pp:
                    pol_tp[gp] += 1
                else:
                    pol_fp[pp] += 1           # predicted this class wrongly
                    pol_fn[gp] += 1           # missed the true class

    s.extraction_p, s.extraction_r, s.extraction_f1 = prf(ate_tp, ate_fp, ate_fn)
    s.pair_p, s.pair_r, s.pair_f1 = prf(pair_tp, pair_fp, pair_fn)

    per_class: Dict[str, float] = {}
    support: Dict[str, int] = {}
    for c in POLARITIES:
        _, _, f1 = prf(pol_tp[c], pol_fp[c], pol_fn[c])
        per_class[c] = f1
        support[c] = pol_tp[c] + pol_fn[c]
    s.polarity_per_class = per_class
    s.polarity_support = support
    # Equation 3.4: plain mean over the three labels
    s.polarity_macro_f1 = sum(per_class.values()) / len(POLARITIES)
    _, _, s.polarity_micro_f1 = prf(
        sum(pol_tp.values()), sum(pol_fp.values()), sum(pol_fn.values())
    )

    s.parse_failure_rate = s.n_parse_failures / len(gold) if gold else 0.0
    return s


# ---- slices (Section 3.7 reports the hard cases separately) ----
def score_slices(records, pred: Sequence[Sequence[Pair]],
                 parse_ok: Optional[Sequence[bool]] = None) -> Dict[str, Scores]:
    """Score overall, on the multi-aspect slice and by number of aspects.

    `records` is a list of absa.data.Record (anything with .pairs,
    .is_multi_aspect and .n_aspects works).
    """
    gold = [r.pairs for r in records]
    out: Dict[str, Scores] = {"overall": score(gold, pred, parse_ok)}

    def subset(mask: List[int]) -> Scores:
        return score(
            [gold[i] for i in mask],
            [pred[i] for i in mask],
            [parse_ok[i] for i in mask] if parse_ok is not None else None,
        )

    multi = [i for i, r in enumerate(records) if r.is_multi_aspect]
    single = [i for i, r in enumerate(records) if not r.is_multi_aspect]
    if multi:
        out["multi_aspect"] = subset(multi)
    if single:
        out["single_polarity"] = subset(single)

    domains = sorted({getattr(r, "domain", "") for r in records} - {""})
    if len(domains) > 1:
        for dom in domains:
            idx = [i for i, r in enumerate(records) if getattr(r, "domain", "") == dom]
            out[f"domain_{dom}"] = subset(idx)

    by_n: Dict[int, List[int]] = {}
    for i, r in enumerate(records):
        by_n.setdefault(min(r.n_aspects, 4), []).append(i)
    for n, idx in sorted(by_n.items()):
        label = f"n_aspects_{n}" + ("plus" if n == 4 else "")
        out[label] = subset(idx)

    return out


def scores_table(all_scores: Dict[str, Dict[str, Scores]]) -> "object":
    """Flatten {config: {slice: Scores}} into a DataFrame."""
    import pandas as pd

    rows = []
    for cfg_name, slices in all_scores.items():
        for slice_name, sc in slices.items():
            row = {"configuration": cfg_name, "slice": slice_name}
            row.update(sc.as_dict())
            row.pop("polarity_per_class", None)
            row.pop("polarity_support", None)
            rows.append(row)
    return pd.DataFrame(rows)


# ---- error analysis (Section 5.5) ----
def categorise_errors(records, pred: Sequence[Sequence[Pair]],
                      parse_ok: Optional[Sequence[bool]] = None) -> Dict[str, int]:
    """Count the different kinds of mistakes for the Chapter 5 error analysis."""
    cats = Counter()
    for i, r in enumerate(records):
        ok = True if parse_ok is None else bool(parse_ok[i])
        if not ok:
            cats["unparseable_output"] += 1
            continue
        g = dict(r.pairs)
        p = dict(pred[i])
        for span, gold_pol in g.items():
            if span not in p:
                # missed completely, or found with the wrong boundaries?
                if any(span in ps or ps in span for ps in p):
                    cats["boundary_error"] += 1
                else:
                    cats["aspect_missed"] += 1
            elif p[span] != gold_pol:
                cats["wrong_polarity"] += 1
            else:
                cats["correct"] += 1
        for span in p:
            if span not in g:
                if span and span not in r.sentence:
                    cats["hallucinated_aspect"] += 1
                elif not any(span in gs or gs in span for gs in g):
                    cats["spurious_aspect"] += 1
    return dict(cats)

# ---- polarity confusion matrix (Chapter 4) ----
def confusion_matrix(gold: Sequence[Sequence[Pair]],
                     pred: Sequence[Sequence[Pair]],
                     parse_ok: Optional[Sequence[bool]] = None) -> Dict[str, Dict[str, int]]:
    """Gold vs predicted polarity, only on correctly extracted aspects.

    This restriction is on purpose: if the model never found the span, that is
    an extraction error, and counting it here would mix two different
    problems. Rows = gold, columns = predicted.
    """
    cm = {g: {p: 0 for p in POLARITIES} for g in POLARITIES}
    for i, (g_pairs, p_pairs) in enumerate(zip(gold, pred)):
        if parse_ok is not None and not parse_ok[i]:
            continue
        p_by_span: Dict[str, List[str]] = {}
        for a, pol in p_pairs:
            p_by_span.setdefault(a, []).append(pol)
        for a, gold_pol in g_pairs:
            if a not in p_by_span or not p_by_span[a]:
                continue
            pred_pol = p_by_span[a].pop(0)
            if gold_pol in cm and pred_pol in cm[gold_pol]:
                cm[gold_pol][pred_pol] += 1
    return cm


def confusion_frame(cm: Dict[str, Dict[str, int]]):
    """Confusion matrix as a DataFrame (gold on the rows)."""
    import pandas as pd
    df = pd.DataFrame(cm).T[POLARITIES]
    df.index.name = "gold"
    df.columns.name = "predicted"
    return df
