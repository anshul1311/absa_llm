"""Tests for the bits that have to be right before any model gets trained.

No torch, no transformers and no network needed.
Run with:  python -m pytest tests -q
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from absa import data, evaluate, serialization as S  # noqa: E402


# --- serialization ---
def test_target_string_orders_by_first_occurrence():
    sent = "The screen is great but the battery dies fast."
    pairs = [("battery", "negative"), ("screen", "positive")]
    assert S.to_target_string(sent, pairs) == "screen: positive | battery: negative"


def test_roundtrip():
    sent = "Great food but the service was slow."
    pairs = [("food", "positive"), ("service", "negative")]
    txt = S.to_target_string(sent, pairs)
    res = S.parse_target_string(txt)
    assert res.ok and res.pairs == pairs


def test_empty_is_none_token():
    assert S.to_target_string("Nothing here.", []) == "none"
    r = S.parse_target_string("none")
    assert r.ok and r.pairs == []


def test_parse_failures_are_flagged():
    for bad in ["", "screen positive", "screen: amazing", "[[unclosed", "   "]:
        r = S.parse_target_string(bad)
        assert not r.ok, f"{bad!r} should have failed to parse"


def test_parser_tolerates_dataset_literal_form():
    r = S.parse_target_string("[['screen', 'negative'], ['buttons', 'negative']]")
    assert r.ok
    assert r.pairs == [("screen", "negative"), ("buttons", "negative")]


def test_parser_strips_code_fences_and_prefixes():
    r = S.parse_target_string("```\nOutput: food: positive\n```")
    assert r.ok and r.pairs == [("food", "positive")]


def test_dataset_output_variant_detection():
    pairs, reason = S.parse_dataset_output("[['mousepad', 'neutral']]")
    assert reason is None and pairs == [("mousepad", "neutral")]

    pairs, reason = S.parse_dataset_output("{'aspect_terms': [], 'categories': []}")
    assert pairs is None and "dict" in reason


# --- grounding ---
def test_ground_aspect_exact_and_fallback():
    sent = "The Screen is lovely."
    span, fb = data.ground_aspect(sent, "Screen")
    assert span == (4, 10) and not fb

    span, fb = data.ground_aspect(sent, "screen")
    assert span == (4, 10) and fb          # found via the case-insensitive retry

    span, fb = data.ground_aspect(sent, "keyboard")
    assert span is None                     # not found -> we do not guess


def test_pipeline_counts_and_drops():
    rows = [
        # fine: two aspects, opposite polarity
        {"input": ["The screen is great but the battery dies fast."],
         "output": "[['screen', 'positive'], ['battery', 'negative']]"},
        # exact duplicate -> dropped
        {"input": ["The screen is great but the battery dies fast."],
         "output": "[['screen', 'positive'], ['battery', 'negative']]"},
        # wrong variant (dict) -> dropped
        {"input": ["Lovely place."], "output": "{'cat': 'FOOD#QUALITY'}"},
        # aspect not in the sentence -> cannot ground, record dropped
        {"input": ["Nice and quiet."], "output": "[['keyboard', 'positive']]"},
        # "conflict" is out of scope -> dropped
        {"input": ["The price is odd."], "output": "[['price', 'conflict']]"},
        # broken literal -> parse failure
        {"input": ["Broken row."], "output": "[['a', "},
    ]
    recs, st = data.build_records(rows, "unit", "test")

    assert st.loaded == 6
    assert st.kept == 1
    assert st.dropped_duplicate == 1
    assert st.dropped_wrong_variant == 1
    assert st.dropped_parse_failure == 1
    assert st.aspects_ungrounded == 1
    assert recs[0].is_multi_aspect
    assert recs[0].n_aspects == 2
    assert recs[0].target == "screen: positive | battery: negative"


def test_record_json_roundtrip():
    rows = [{"input": ["Great food."], "output": "[['food', 'positive']]"}]
    recs, _ = data.build_records(rows, "unit", "test")
    again = data.Record.from_json(recs[0].to_json())
    assert again.pairs == recs[0].pairs and again.target == recs[0].target


# --- scoring ---
def test_perfect_score():
    gold = [[("food", "positive"), ("service", "negative")]]
    s = evaluate.score(gold, gold)
    assert s.extraction_f1 == 1.0
    assert s.pair_f1 == 1.0
    assert s.polarity_micro_f1 == 1.0


def test_right_span_wrong_polarity_is_penalised_at_pair_level():
    gold = [[("food", "positive")]]
    pred = [[("food", "negative")]]
    s = evaluate.score(gold, pred)
    assert s.extraction_f1 == 1.0        # span is right
    assert s.pair_f1 == 0.0              # but the pair is not
    assert s.polarity_micro_f1 == 0.0


def test_parse_failure_costs_recall_and_is_counted():
    gold = [[("food", "positive")], [("service", "negative")]]
    pred = [[("food", "positive")], [("service", "negative")]]
    s = evaluate.score(gold, pred, parse_ok=[True, False])
    assert s.n_parse_failures == 1
    assert s.parse_failure_rate == 0.5
    assert s.pair_r == 0.5               # second example: nothing predicted
    assert s.pair_p == 1.0               # what it did predict was correct


def test_macro_f1_weights_rare_class_equally():
    # 10 positives right, 1 neutral wrong -> micro high, macro much lower
    gold = [[("a%d" % i, "positive")] for i in range(10)] + [[("z", "neutral")]]
    pred = [[("a%d" % i, "positive")] for i in range(10)] + [[("z", "positive")]]
    s = evaluate.score(gold, pred)
    assert s.polarity_macro_f1 < s.polarity_micro_f1
    assert s.polarity_per_class["neutral"] == 0.0


def test_duplicate_aspect_not_forgiven():
    gold = [[("food", "positive")]]
    pred = [[("food", "positive"), ("food", "positive")]]
    s = evaluate.score(gold, pred)
    assert s.pair_p == 0.5               # one of these two is spurious
    assert s.pair_r == 1.0


def test_slices_split_multi_aspect():
    rows = [
        {"input": ["The screen is great but the battery dies fast."],
         "output": "[['screen', 'positive'], ['battery', 'negative']]"},
        {"input": ["Great food and great service."],
         "output": "[['food', 'positive'], ['service', 'positive']]"},
    ]
    recs, _ = data.build_records(rows, "unit", "test")
    pred = [r.pairs for r in recs]
    sl = evaluate.score_slices(recs, pred)
    assert sl["multi_aspect"].n_examples == 1
    assert sl["single_polarity"].n_examples == 1
    assert sl["overall"].pair_f1 == 1.0


def test_error_categories():
    rows = [{"input": ["The screen is great but the battery dies fast."],
             "output": "[['screen', 'positive'], ['battery', 'negative']]"}]
    recs, _ = data.build_records(rows, "unit", "test")
    pred = [[("screen", "negative"), ("warranty", "positive")]]
    cats = evaluate.categorise_errors(recs, pred)
    assert cats.get("wrong_polarity") == 1
    assert cats.get("aspect_missed") == 1
    assert cats.get("hallucinated_aspect") == 1


# --- confusion matrix ---
def test_confusion_matrix_counts_only_correct_spans():
    gold = [[("food", "positive"), ("service", "negative")]]
    pred = [[("food", "negative"), ("ambience", "positive")]]
    cm = evaluate.confusion_matrix(gold, pred)
    assert cm["positive"]["negative"] == 1   # food: right span, wrong polarity
    assert cm["negative"]["negative"] == 0   # service: never extracted
    assert sum(sum(r.values()) for r in cm.values()) == 1


def test_confusion_matrix_skips_parse_failures():
    gold = [[("food", "positive")], [("service", "negative")]]
    pred = [[("food", "positive")], [("service", "negative")]]
    cm = evaluate.confusion_matrix(gold, pred, parse_ok=[True, False])
    assert cm["positive"]["positive"] == 1
    assert cm["negative"]["negative"] == 0


# --- statistics ---
def test_bootstrap_ci_brackets_the_point_estimate():
    from absa import stats
    gold = [[("a%d" % i, "positive")] for i in range(40)]
    pred = [p if i % 4 else [] for i, p in enumerate(gold)]   # 75% recall
    ci = stats.bootstrap_ci(gold, pred, n_resamples=200, seed=1)
    assert ci.lower <= ci.point <= ci.upper
    assert 0.0 <= ci.lower and ci.upper <= 1.0


def test_identical_systems_are_not_significant():
    from absa import stats
    gold = [[("a%d" % i, "positive")] for i in range(40)]
    c = stats.paired_bootstrap(gold, gold, gold, metric="pair_f1",
                               n_resamples=200, seed=1)
    assert c.difference == 0.0
    assert not c.significant


def test_large_gap_is_significant():
    from absa import stats
    gold = [[("a%d" % i, "positive")] for i in range(60)]
    good = list(gold)                                   # perfect
    bad = [[] if i % 2 else g for i, g in enumerate(gold)]   # half of it missing
    c = stats.paired_bootstrap(gold, good, bad, a_name="good", b_name="bad",
                               n_resamples=300, seed=1)
    assert c.difference > 0.2
    assert c.significant
    assert c.ci.lower > 0


def test_seed_summary():
    from absa import stats
    s = stats.seed_summary({42: 0.70, 43: 0.72, 44: 0.68})
    assert s["n_seeds"] == 3
    assert abs(s["mean"] - 0.70) < 1e-9
    assert s["min"] == 0.68 and s["max"] == 0.72
    assert s["sd"] > 0


def test_compare_runs_rejects_mismatched_test_sets():
    from absa import stats
    import pytest as _pt
    g = [[("a", "positive")]]
    runs = {"base": (g, g, None), "other": (g + g, g + g, None)}
    with _pt.raises(ValueError):
        stats.compare_runs(runs, "base")


# --- seed suffix naming ---
def test_run_name_suffix_only_when_multi_seed():
    from absa.pipeline import _run_name
    # one seed -> plain name, so older results still load
    assert _run_name("c3_lora_f100_semeval2014", 42, [42]) == "c3_lora_f100_semeval2014"
    # several seeds -> suffix that notebook 05 groups on
    assert _run_name("c3_lora_f100_semeval2014", 43, [42, 43]) == "c3_lora_f100_semeval2014_s43"


def test_seed_suffix_round_trips_through_notebook_regex():
    """Notebook 05 groups runs with r'(.+)_s(\\d+)$' - names must match it."""
    import re
    from absa.pipeline import _run_name
    seeds = [42, 43, 44]
    names = [_run_name("c3_lora_f100_semeval2014", s, seeds) for s in seeds]
    grouped = {}
    for n in names:
        m = re.match(r"(.+)_s(\d+)$", n)
        assert m, f"{n} does not match the notebook's pattern"
        grouped.setdefault(m.group(1), []).append(int(m.group(2)))
    assert list(grouped) == ["c3_lora_f100_semeval2014"]
    assert sorted(grouped["c3_lora_f100_semeval2014"]) == seeds


# --- task variant detection (ATSA vs ACSA) ---
def test_category_task_is_rejected():
    """ACSA rows have exactly the same output shape as ATSA, so only the
    instruction tells them apart - and the category phrase CONTAINS the term
    phrase, so the order of the checks matters."""
    acsa = {"instruction": " Task: Extracting aspect terms' aspect categories "
                           "and their corresponding sentiment polarities.",
            "input": ["Though the service might be slow, the waitresses are friendly."],
            "output": "[['service', 'negative']]"}
    assert not data.is_aspect_term_task(acsa)


def test_term_task_is_accepted():
    atsa = {"instruction": "Task: Extracting aspect terms and their "
                           "corresponding sentiment polarities.",
            "input": ["The screen is great."],
            "output": "[['screen', 'positive']]"}
    assert data.is_aspect_term_task(atsa)


def test_missing_instruction_defaults_to_accept():
    assert data.is_aspect_term_task({"input": ["x"], "output": "[['x','positive']]"})


def test_category_rows_do_not_contaminate_the_pipeline():
    """What this protects against: a category label that happens to appear
    word for word in the sentence would ground fine and then get scored as
    if it were an aspect term."""
    rows = [
        {"instruction": "Task: Extracting aspect terms and their corresponding "
                        "sentiment polarities.",
         "input": ["The screen is great but the battery dies fast."],
         "output": "[['screen', 'positive'], ['battery', 'negative']]"},
        # category row whose label DOES appear in the sentence
        {"instruction": " Task: Extracting aspect terms' aspect categories and "
                        "their corresponding sentiment polarities.",
         "input": ["Though the service might be slow, the waitresses are friendly."],
         "output": "[['service', 'negative']]"},
    ]
    recs, st = data.build_records(rows, "unit", "test")
    assert st.kept == 1, "the category row must not survive"
    assert st.dropped_wrong_variant == 1
    assert recs[0].pairs == [("screen", "positive"), ("battery", "negative")]


def test_task_clause_is_read_without_the_output_description():
    """The SemEval-2014 aspect-TERM variant describes its own output as
    "the extracted aspect category", which is wrong. Matching on the whole
    instruction would drop all 1,060 valid rows because of that phrase."""
    row = {"instruction": " Task: Extracting aspect terms and their corresponding "
                          "sentiment polarities. Input: A sentence. Output: A list "
                          "of 2-tuples, where each tuple contains the extracted "
                          "aspect category and their corresponding sentiment polarity."}
    assert "aspect categor" in row["instruction"].lower()      # the misleading phrase
    assert "aspect categor" not in data.task_clause(row)       # not in the Task: part
    assert data.is_aspect_term_task(row)


def test_semeval_combined_dict_variant_is_rejected():
    row = {"instruction": " Task: Extracting aspect terms , their aspect categories "
                          "and their corresponding sentiment polarities in a dict. "
                          "Input: A sentence."}
    assert not data.is_aspect_term_task(row)


# --- gradient checkpointing + dropout do not mix ---
def test_dropout_with_checkpointing_is_refused_up_front():
    """Checkpointing recomputes the forward pass and dropout draws new masks
    on the recompute, so a different number of tensors is saved and torch
    throws CheckpointError partway through the first backward pass. We
    should refuse that combination before using any GPU time."""
    import pytest as _pt
    from dataclasses import replace
    from absa.config import CFG
    from absa import lora_ft

    bad = replace(CFG.generative, gradient_checkpointing=True, lora_dropout=0.05)
    with _pt.raises(ValueError, match="lora_dropout"):
        lora_ft.validate_config(bad)


def test_shipped_defaults_are_a_valid_combination():
    from absa.config import CFG
    g = CFG.generative
    if g.gradient_checkpointing:
        assert g.lora_dropout == 0.0, "shipped defaults would raise CheckpointError"


# --- generation sanity check ---
def test_total_parse_failure_is_raised_not_recorded():
    """If every generation failed, that is a bug. It must not be saved as a
    score of 0 and end up in a results table looking like a real number."""
    import pytest as _pt
    from absa.pipeline import _sanity_check
    from absa.evaluate import score

    gold = [[("food", "positive")] for _ in range(10)]
    pred = [[] for _ in range(10)]
    slices = {"overall": score(gold, pred, parse_ok=[False] * 10)}
    assert slices["overall"].parse_failure_rate == 1.0
    with _pt.raises(RuntimeError, match="bug, not a result"):
        _sanity_check("c3_lora_f100_test", slices)


def test_healthy_run_passes_the_sanity_check():
    from absa.pipeline import _sanity_check
    from absa.evaluate import score
    gold = [[("food", "positive")] for _ in range(10)]
    slices = {"overall": score(gold, gold, parse_ok=[True] * 10)}
    _sanity_check("c2_fewshot_k5_test", slices)       # should not raise


# --- combined variant (restaurant) ---
TERM = "Task: Extracting aspect terms and their corresponding sentiment polarities. Input: A sentence."
COMBINED = (" Task: Extracting aspect terms , their aspect categories and their corresponding "
            "sentiment polarities in a dict. Input: A sentence.")
CATEGORY = (" Task: Extracting aspect terms' aspect categories and their corresponding "
            "sentiment polarities. Input: A sentence.")


def test_combined_variant_contributes_its_aspect_terms():
    rows = [{"instruction": COMBINED, "input": ["and you can't beat the prices."],
             "output": "{'aspect_term': [['prices', 'positive']], 'aspect_category': [[None, 'positive']]}"}]
    recs, st = data.build_records(rows, "semeval2014", "test")
    assert st.kept == 1 and st.dropped_wrong_variant == 0
    assert recs[0].pairs == [("prices", "positive")]
    assert recs[0].domain == "restaurant"


def test_domains_are_tagged_and_category_rows_still_excluded():
    rows = [
        {"instruction": TERM, "input": ["The screen is great."], "output": "[['screen', 'positive']]"},
        {"instruction": COMBINED, "input": ["The food was cold."],
         "output": "{'aspect_term': [['food', 'negative']], 'aspect_category': [['food', 'negative']]}"},
        {"instruction": CATEGORY, "input": ["The service was slow."], "output": "[['service', 'negative']]"},
    ]
    recs, st = data.build_records(rows, "semeval2014", "test")
    assert [r.domain for r in recs] == ["laptop", "restaurant"]
    assert st.dropped_wrong_variant == 1
    sl = evaluate.score_slices(recs, [r.pairs for r in recs])
    assert sl["domain_laptop"].n_examples == 1 and sl["domain_restaurant"].n_examples == 1


def test_combined_variant_can_be_switched_off():
    from dataclasses import replace
    from absa.config import CFG
    rows = [{"instruction": COMBINED, "input": ["The food was cold."],
             "output": "{'aspect_term': [['food', 'negative']], 'aspect_category': []}"}]
    recs, st = data.build_records(rows, "semeval2014", "test",
                                  cfg=replace(CFG.data, include_combined_variant=False))
    assert st.kept == 0 and st.dropped_wrong_variant == 1


def test_runs_from_another_data_version_are_not_done(tmp_path, monkeypatch):
    import json
    from absa import utils
    monkeypatch.setattr(utils, "PRED_DIR", tmp_path)
    d = tmp_path / "c1_zeroshot_semeval2014"; d.mkdir()
    (d / "scores.json").write_text(json.dumps({"scores": {}, "data_version": "v1"}))
    assert not utils.run_exists("c1_zeroshot_semeval2014")
    (d / "scores.json").write_text(json.dumps({"scores": {}, "data_version": utils.DATA_VERSION}))
    assert utils.run_exists("c1_zeroshot_semeval2014")


def test_stale_processed_files_are_rejected(tmp_path, monkeypatch):
    import json, pytest as _pt
    monkeypatch.setattr(data, "PROCESSED_DIR", tmp_path)
    (tmp_path / "semeval2014_train.jsonl").write_text("")
    (tmp_path / "semeval2014_train_stats.json").write_text(json.dumps({"kept": 0}))
    with _pt.raises(FileNotFoundError, match="version"):
        data.load_records("semeval2014", "train")
