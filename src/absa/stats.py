"""Confidence intervals and significance tests.

One F1 number per configuration doesn't really support the claims in the
thesis. If C3 gets 0.71 and BERT gets 0.69, the real question is whether that
gap would still be there if we re-ran everything - a single number can't
tell you that.

Both tools here are non-parametric, because F1 is a ratio of counts and is not
normally distributed:

  bootstrap_ci        resample the test set to get an interval for one score
  paired_bootstrap    score both systems on the same resample each round, so
                      the fact that some sentences are just harder than others
                      cancels out

The paired test is what we use to compare configurations. Scoring the two
systems on separate resamples would throw the pairing away and make the
uncertainty look bigger than it is.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .evaluate import Pair, Scores, score

Metric = str
METRICS = ("extraction_f1", "polarity_micro_f1", "polarity_macro_f1", "pair_f1")


@dataclass
class Interval:
    point: float
    lower: float
    upper: float
    n_resamples: int

    def __str__(self) -> str:
        return f"{self.point:.4f} [{self.lower:.4f}, {self.upper:.4f}]"

    def as_dict(self) -> dict:
        return {"point": self.point, "lower": self.lower,
                "upper": self.upper, "n_resamples": self.n_resamples}


@dataclass
class Comparison:
    metric: str
    a_name: str
    b_name: str
    a_score: float
    b_score: float
    difference: float
    p_value: float
    ci: Interval
    n_resamples: int

    @property
    def significant(self) -> bool:
        return self.p_value < 0.05

    def __str__(self) -> str:
        verdict = "significant" if self.significant else "not significant"
        return (f"{self.a_name} - {self.b_name} on {self.metric}: "
                f"{self.difference:+.4f} "
                f"[{self.ci.lower:+.4f}, {self.ci.upper:+.4f}], "
                f"p = {self.p_value:.4f} ({verdict})")

    def as_dict(self) -> dict:
        return {"metric": self.metric, "a": self.a_name, "b": self.b_name,
                "a_score": self.a_score, "b_score": self.b_score,
                "difference": self.difference, "p_value": self.p_value,
                "significant": self.significant, "ci": self.ci.as_dict()}


def _metric_of(s: Scores, metric: Metric) -> float:
    if not hasattr(s, metric):
        raise AttributeError(f"unknown metric {metric!r}; expected one of {METRICS}")
    return float(getattr(s, metric))


# ---- CI for a single system ----
def bootstrap_ci(gold: Sequence[Sequence[Pair]],
                 pred: Sequence[Sequence[Pair]],
                 parse_ok: Optional[Sequence[bool]] = None,
                 metric: Metric = "pair_f1",
                 n_resamples: int = 1000,
                 alpha: float = 0.05,
                 seed: int = 42) -> Interval:
    """Percentile bootstrap interval over the test examples."""
    n = len(gold)
    if n == 0:
        return Interval(0.0, 0.0, 0.0, 0)

    point = _metric_of(score(gold, pred, parse_ok), metric)

    rng = random.Random(seed)
    draws: List[float] = []
    for _ in range(n_resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        s = score([gold[i] for i in idx], [pred[i] for i in idx],
                  [parse_ok[i] for i in idx] if parse_ok is not None else None)
        draws.append(_metric_of(s, metric))

    draws.sort()
    lo = draws[int((alpha / 2) * n_resamples)]
    hi = draws[min(n_resamples - 1, int((1 - alpha / 2) * n_resamples))]
    return Interval(point, lo, hi, n_resamples)


# ---- paired comparison of two systems ----
def paired_bootstrap(gold: Sequence[Sequence[Pair]],
                     pred_a: Sequence[Sequence[Pair]],
                     pred_b: Sequence[Sequence[Pair]],
                     parse_ok_a: Optional[Sequence[bool]] = None,
                     parse_ok_b: Optional[Sequence[bool]] = None,
                     metric: Metric = "pair_f1",
                     a_name: str = "A", b_name: str = "B",
                     n_resamples: int = 1000,
                     seed: int = 42) -> Comparison:
    """Two-sided paired bootstrap test on the difference between A and B.

    Each round scores both systems on the *same* resample, so we are asking
    whether A beats B on the same sentences, not on average over different
    ones.

    p is the share of resamples where the observed advantage vanishes or
    flips. It is computed around the mean difference, so the null hypothesis
    is "no difference" and not "A is worse".
    """
    if not (len(gold) == len(pred_a) == len(pred_b)):
        raise ValueError("gold, pred_a and pred_b must be the same length")
    n = len(gold)
    if n == 0:
        z = Interval(0.0, 0.0, 0.0, 0)
        return Comparison(metric, a_name, b_name, 0.0, 0.0, 0.0, 1.0, z, 0)

    a_point = _metric_of(score(gold, pred_a, parse_ok_a), metric)
    b_point = _metric_of(score(gold, pred_b, parse_ok_b), metric)
    observed = a_point - b_point

    rng = random.Random(seed)
    diffs: List[float] = []
    for _ in range(n_resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        g = [gold[i] for i in idx]
        sa = score(g, [pred_a[i] for i in idx],
                   [parse_ok_a[i] for i in idx] if parse_ok_a is not None else None)
        sb = score(g, [pred_b[i] for i in idx],
                   [parse_ok_b[i] for i in idx] if parse_ok_b is not None else None)
        diffs.append(_metric_of(sa, metric) - _metric_of(sb, metric))

    mean_diff = sum(diffs) / len(diffs)
    # shift to the null, then count how often |shifted| >= |observed|
    extreme = sum(1 for d in diffs if abs(d - mean_diff) >= abs(observed))
    p = (extreme + 1) / (n_resamples + 1)        # +1 so p is never exactly 0

    diffs.sort()
    lo = diffs[int(0.025 * n_resamples)]
    hi = diffs[min(n_resamples - 1, int(0.975 * n_resamples))]
    ci = Interval(observed, lo, hi, n_resamples)

    return Comparison(metric, a_name, b_name, a_point, b_point,
                      observed, min(1.0, p), ci, n_resamples)


# ---- spread across seeds ----
def seed_summary(scores_by_seed: Dict[int, float]) -> dict:
    """Mean, SD and range over repeated runs.

    Use this whenever a configuration was run with more than one seed. If
    the gap between two configurations is smaller than the seed-to-seed
    spread of either one, it isn't really a finding.
    """
    vals = list(scores_by_seed.values())
    if not vals:
        return {}
    mean = sum(vals) / len(vals)
    if len(vals) > 1:
        var = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)
        sd = var ** 0.5
    else:
        sd = 0.0
    return {"n_seeds": len(vals), "mean": mean, "sd": sd,
            "min": min(vals), "max": max(vals), "per_seed": dict(scores_by_seed)}


# ---- helper: compare all LLM runs against one baseline ----
def compare_runs(runs: Dict[str, Tuple[Sequence, Sequence, Optional[Sequence]]],
                 baseline_name: str,
                 metric: Metric = "pair_f1",
                 n_resamples: int = 1000,
                 seed: int = 42) -> List[Comparison]:
    """Compare each run with one baseline on the same test set.

    runs: {name: (gold, pred, parse_ok)} - gold has to be the same for all.
    """
    if baseline_name not in runs:
        raise KeyError(f"{baseline_name!r} not among runs: {list(runs)}")
    g_base, p_base, ok_base = runs[baseline_name]

    out: List[Comparison] = []
    for name, (g, p, ok) in runs.items():
        if name == baseline_name:
            continue
        if len(g) != len(g_base):
            raise ValueError(f"{name} evaluated on {len(g)} items, "
                             f"{baseline_name} on {len(g_base)} - not comparable")
        out.append(paired_bootstrap(g_base, p, p_base, ok, ok_base,
                                    metric=metric, a_name=name,
                                    b_name=baseline_name,
                                    n_resamples=n_resamples, seed=seed))
    return sorted(out, key=lambda c: -c.difference)
