"""Download both datasets, check them, and print what is actually in them.

Run this first (use python3 on macOS and most Linux):

    python3 -m pip install datasets         # only thing this script needs

    python3 download_data.py                # both datasets
    python3 download_data.py --dataset mams # only one
    python3 download_data.py --subfolders   # also look at each sub-corpus

It pulls the data from the Hugging Face hub, runs the Section 3.4
pre-processing and prints the numbers used in Chapter 4. It also checks
something I didn't want to just assume: whether the SemEval-2014 laptop
subset really has aspect TERMS, or only aspect categories.

No models, no GPU needed.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "src"

if not (SRC / "absa").is_dir():
    print("Cannot find the `absa` package.\n")
    print(f"  This script is at : {HERE}")
    print(f"  It expected       : {SRC / 'absa'}\n")
    print("download_data.py has to sit inside the absa_llm folder, next to src/.")
    print("Running it on its own will not work.\n")
    print("Fix it like this:\n")
    print("  1. Download absa_llm.zip and unzip it")
    print("  2. cd into the folder it creates, for example:\n")
    print("       cd ~/Downloads/absa_llm\n")
    print("  3. Run it from there:\n")
    print("       python3 download_data.py --subfolders\n")
    print("Easier alternative: skip the local setup and open notebooks/01_data_and_eda.ipynb")
    print("in Google Colab, which downloads the same data with nothing to install.")
    raise SystemExit(1)

sys.path.insert(0, str(SRC))

from absa.config import HF_DATASETS, PROCESSED_DIR, SPLITS  # noqa: E402
from absa.data import build_records, describe, load_raw, prepare, save_records  # noqa: E402
from absa.serialization import parse_dataset_output  # noqa: E402

LINE = "-" * 68


def banner(text: str) -> None:
    print(f"\n{LINE}\n{text}\n{LINE}")


# ----------------------------------------
def inspect_raw(dataset_key: str, split: str = "train", n: int = 2000) -> dict:
    """Look at the raw rows before any filtering and print the mix of tasks."""
    raw = load_raw(dataset_key, split)
    total = len(raw)
    sample = raw.select(range(min(n, total)))

    variants = Counter()
    sources = Counter()
    task_types = Counter()

    for row in sample:
        row = dict(row)
        sources[str(row.get("dataset", "?"))] += 1
        task_types[str(row.get("task_type", "?"))] += 1
        pairs, reason = parse_dataset_output(row.get("output", "") or "")
        variants["aspect-term pairs" if pairs is not None else (reason or "unparseable")] += 1

    return {"rows_total": total, "rows_sampled": len(sample),
            "variants": dict(variants), "dataset_field": dict(sources),
            "task_type": dict(task_types)}


def report_raw(dataset_key: str) -> None:
    banner(f"RAW CONTENT — {dataset_key}  ({HF_DATASETS[dataset_key]})")
    for split in SPLITS:
        try:
            info = inspect_raw(dataset_key, split)
        except Exception as exc:
            name = type(exc).__name__
            print(f"  {split:11} unavailable: {name}: {exc}")
            if any(w in name.lower() or w in str(exc).lower()
                   for w in ("proxy", "connection", "403", "ssl", "timeout", "resolve")):
                print("              -> looks like a network block rather than a data problem.")
                print("                 On a restricted network, run this in Google Colab instead,")
                print("                 or set HF_ENDPOINT to a mirror you can reach.")
            continue
        print(f"  {split:11} {info['rows_total']:>6} rows")
        print(f"              dataset field : {info['dataset_field']}")
        print(f"              task_type     : {info['task_type']}")
        for k, v in sorted(info["variants"].items(), key=lambda kv: -kv[1]):
            share = 100 * v / max(info["rows_sampled"], 1)
            print(f"              {k[:46]:48} {v:>5}  ({share:4.1f}%)")


# ----------------------------------------
def check_subfolders() -> None:
    """Load each sub-corpus separately and check whether it has aspect terms.

    The dataset card says the SemEval-2014 laptop folder is about aspect
    CATEGORIES and restaurant about aspect TERMS. If that were true, all the
    term data would come from restaurant and the laptop domain in Sections
    1.5 and 3.3 would not hold - so this checks it directly.
    """
    from datasets import load_dataset

    banner("SUB-CORPUS CHECK — does each subfolder carry aspect terms?")
    probes = [
        ("NEUDM/semeval-2014", "laptop"),
        ("NEUDM/semeval-2014", "restaurant"),
        ("NEUDM/mams", "Generation/ATSA"),
        ("NEUDM/mams", "Generation/ACSA"),
    ]
    verdicts = {}
    for repo, sub in probes:
        try:
            ds = load_dataset(repo, data_dir=sub, split="train")
        except Exception as exc:
            print(f"  {repo}/{sub:18} could not load: {type(exc).__name__}")
            continue
        sample = ds.select(range(min(500, len(ds))))
        n_terms = sum(1 for r in sample
                      if parse_dataset_output(dict(r).get("output", "") or "")[0] is not None)
        share = n_terms / max(len(sample), 1)
        verdict = "ASPECT TERMS" if share > 0.5 else "categories / other"
        verdicts[f"{repo}/{sub}"] = share
        print(f"  {repo.split('/')[-1]:14} {sub:18} {len(ds):>6} rows  "
              f"{share:5.1%} parse as term pairs  -> {verdict}")

    lap = verdicts.get("NEUDM/semeval-2014/laptop")
    if lap is not None:
        print()
        if lap < 0.5:
            print("  FINDING: the laptop subset does NOT carry aspect terms.")
            print("  Your aspect-term data for SemEval-2014 comes from restaurant only.")
            print("  Sections 1.5 and 3.3 claim the study covers laptop reviews - correct them,")
            print("  or set HF_DATA_DIR['semeval2014'] = 'restaurant' and say so explicitly.")
        else:
            print("  FINDING: the laptop subset does carry aspect terms.")
            print("  The 'laptop and restaurant' claim in Sections 1.5 and 3.3 stands.")


# ----------------------------------------
def run(dataset_key: str) -> None:
    banner(f"PRE-PROCESSING — {dataset_key}")
    kept_any = False
    for split in SPLITS:
        try:
            records, stats = prepare(dataset_key, split)
        except Exception as exc:
            print(f"  {split:11} failed: {type(exc).__name__}: {exc}")
            continue
        kept_any = kept_any or bool(records)
        print(f"\n  === {split} ===")
        print("  " + stats.report().replace("\n", "\n  "))
        if records:
            d = describe(records)
            print(f"  {'records kept':<28} {d['n_records']:>7}")
            print(f"  {'aspects':<28} {d['n_aspects']:>7}")
            print(f"  {'aspects / sentence':<28} {d['mean_aspects_per_sentence']:>7}")
            print(f"  {'multi-aspect share':<28} {d['multi_aspect_share']:>7}")
            print(f"  {'polarity counts':<28} {d['polarity_counts']}")
    if not kept_any:
        print("\n  WARNING: nothing survived pre-processing for this dataset.")
        print("  Check the task-variant filter before trusting anything downstream.")


def summarise() -> None:
    banner("SUMMARY — figures for Table 3.1 and Chapter 4")
    rows = []
    for p in sorted(PROCESSED_DIR.glob("*_stats.json")):
        st = json.loads(p.read_text())
        st["file"] = p.stem.replace("_stats", "")
        rows.append(st)
    if not rows:
        print("  nothing processed yet")
        return
    hdr = f"  {'split':<26}{'loaded':>8}{'kept':>8}{'variant':>9}{'ungrounded':>12}{'fail rate':>11}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for st in rows:
        print(f"  {st['file']:<26}{st['loaded']:>8}{st['kept']:>8}"
              f"{st['dropped_wrong_variant']:>9}{st['aspects_ungrounded']:>12}"
              f"{st['aspect_grounding_failure_rate']:>11.4f}")
    print(f"\n  processed files written to: {PROCESSED_DIR}")
    print("  Report the grounding failure rate in Chapter 4 - it is a finding.")


# ----------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=list(HF_DATASETS), default=None,
                    help="only this dataset (default: both)")
    ap.add_argument("--subfolders", action="store_true",
                    help="also probe each sub-corpus for aspect terms")
    ap.add_argument("--raw-only", action="store_true",
                    help="inspect the raw rows without pre-processing")
    args = ap.parse_args(argv)

    try:
        import datasets  # noqa: F401
    except ImportError:
        print("The `datasets` package is missing. Install it first:\n")
        print("    python3 -m pip install datasets\n")
        print("That is the only dependency this script needs - torch and")
        print("transformers are not required until you train a model.\n")
        return 1

    keys = [args.dataset] if args.dataset else list(HF_DATASETS)

    for key in keys:
        report_raw(key)
        if not args.raw_only:
            run(key)

    if args.subfolders:
        check_subfolders()

    if not args.raw_only:
        summarise()

    print("\nDone. Next: python3 -m absa.pipeline prepare, or run the JarvisLabs notebook.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
