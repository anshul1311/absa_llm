"""Runs each configuration end to end (Section 3.6, Table 3.3).

Each function is one step of the experiment and saves its predictions, scores
and settings in results/predictions/<run_name>/, so every number in Chapter 5
can be traced back to the run that produced it.

Works from a notebook or from the command line:

    python -m absa.pipeline prepare
    python -m absa.pipeline c0 --dataset semeval2014
    python -m absa.pipeline c1 --dataset semeval2014
    python -m absa.pipeline c2 --dataset semeval2014
    python -m absa.pipeline c3 --dataset semeval2014
"""

from __future__ import annotations

import argparse
import logging
from typing import Dict, List, Optional, Sequence

from .config import CFG, HF_DATASETS
from .data import Record, load_records, prepare
from .evaluate import categorise_errors, score_slices
from .utils import gpu_report, run_exists, save_run, set_seed, setup_logging

log = logging.getLogger(__name__)



def _sanity_check(run_name: str, slices) -> None:
    """Don't save a run where basically nothing parsed.

    A parse-failure rate close to 1.0 means something is broken in generation
    or in the prompt - it says nothing about the model. If we saved it, it
    would end up in a results table looking like a real measurement.
    """
    overall = slices.get("overall")
    if overall is None:
        return
    if overall.parse_failure_rate >= 0.95:
        raise RuntimeError(
            f"{run_name}: {overall.parse_failure_rate:.0%} of generated output "
            "could not be parsed. This is a bug, not a result.\n"
            "Most likely causes, in order:\n"
            "  1. the model was not switched to eval() / gradient checkpointing "
            "left enabled before generation (see lora_ft.prepare_for_inference)\n"
            "  2. the chat template used at inference differs from training\n"
            "  3. the adapter failed to attach\n"
            "Inspect predictions.jsonl 'raw' fields before re-running."
        )
    if overall.parse_failure_rate >= 0.25:
        log.warning("%s: %.0f%% of output failed to parse - inspect the raw "
                    "fields before reporting this run",
                    run_name, 100 * overall.parse_failure_rate)


def _run_name(base: str, seed: int, seed_list: Sequence[int]) -> str:
    """Add a seed suffix, but only when more than one seed is being run.

    Single-seed runs keep their plain name so older results and the notebooks
    that read them still work. Multi-seed runs get `_s<seed>`, which is what
    notebook 05 groups on.
    """
    return base if len(seed_list) <= 1 else f"{base}_s{seed}"


def _load_split(dataset: str, split: str) -> List[Record]:
    try:
        return load_records(dataset, split)
    except FileNotFoundError:
        log.info("processed %s/%s not found - preparing it now", dataset, split)
        records, _ = prepare(dataset, split)
        return records


# ---- steps 1-2: data prep ----
def run_prepare() -> None:
    from .data import prepare_all
    prepare_all()


# ---- step 3: C0 baselines ----
def _selection_file(name: str):
    from .config import RESULTS_DIR
    return RESULTS_DIR / f"selected_{name}.json"


def _load_selection(name: str):
    import json
    from .config import DATA_VERSION
    path = _selection_file(name)
    if not path.exists():
        return None
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return None
    return saved if saved.get("data_version") == DATA_VERSION else None


def _save_selection(name: str, payload: dict) -> None:
    import json
    from .config import DATA_VERSION
    payload = dict(payload, data_version=DATA_VERSION)
    _selection_file(name).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def select_baseline_lr(dataset: str, model_name: str, train_recs, dev_recs) -> float:
    """Pick the baseline learning rate on the dev split.

    One training run per candidate, each keeping its best dev epoch. The
    choice and all the trials are saved in results/ so the selection can be
    reported and a restarted session doesn't have to redo it.
    """
    from . import baselines
    from dataclasses import replace

    tag = f"c0_{model_name.replace('/', '-')}_{dataset}"
    saved = _load_selection(tag)
    if saved:
        log.info("%s: learning rate %g already selected", tag, saved["learning_rate"])
        return float(saved["learning_rate"])

    cfg = CFG.baseline
    trials = []
    for lr in cfg.learning_rates:
        log.info("=== selecting %s: lr=%g ===", tag, lr)
        out = baselines.train(train_recs, dev_recs, model_name=model_name,
                              cfg=replace(cfg, learning_rate=lr))
        best = max((h.get("dev_pair_f1", 0.0) for h in out.history), default=0.0)
        trials.append({"learning_rate": lr, "dev_pair_f1": best})
        del out
        _free_gpu()
    chosen = max(trials, key=lambda t: t["dev_pair_f1"])
    _save_selection(tag, {"learning_rate": chosen["learning_rate"], "trials": trials})
    log.info("%s: selected lr=%g (dev pair-F1 %.4f)", tag,
             chosen["learning_rate"], chosen["dev_pair_f1"])
    return float(chosen["learning_rate"])


def run_c0(dataset: str = "semeval2014",
           model_names: Optional[Sequence[str]] = None,
           seeds: Optional[Sequence[int]] = None,
           skip_existing: bool = True) -> Dict[str, dict]:
    from . import baselines
    from dataclasses import replace

    base_cfg = CFG.baseline
    train_recs = _load_split(dataset, "train")
    dev_recs = _load_split(dataset, "validation")
    test_recs = _load_split(dataset, "test")
    seed_list = list(seeds if seeds is not None else base_cfg.seeds)

    results: Dict[str, dict] = {}
    for model_name in (model_names or base_cfg.model_names):
        names = [_run_name(f"c0_{model_name.replace('/', '-')}_{dataset}", sd, seed_list)
                 for sd in seed_list]
        if skip_existing and all(run_exists(n) for n in names):
            log.info("%s: all seeds already done - skipping", names[0])
            continue

        lr = select_baseline_lr(dataset, model_name, train_recs, dev_recs)

        for seed, run_name in zip(seed_list, names):
            if skip_existing and run_exists(run_name):
                log.info("%s already done - skipping", run_name)
                continue
            log.info("=== %s ===", run_name)
            set_seed(seed)
            cfg = replace(base_cfg, seed=seed, learning_rate=lr)

            out = baselines.train(train_recs, dev_recs, model_name=model_name, cfg=cfg)
            preds = baselines.predict(out.model, out.tokenizer, test_recs, cfg)

            slices = score_slices(test_recs, preds)      # parse_ok=None: encoders cannot fail to parse
            errors = categorise_errors(test_recs, preds)
            rows = [{"uid": r.uid, "sentence": r.sentence,
                     "gold": [list(p) for p in r.pairs],
                     "pred": [list(p) for p in pr]}
                    for r, pr in zip(test_recs, preds)]

            save_run(run_name, rows,
                     {k: v.as_dict() for k, v in slices.items()},
                     config={"model": model_name, "baseline": cfg, "seed": seed},
                     extra={"history": out.history, "errors": errors,
                            "seed": seed, "n_labelled": len(train_recs),
                            "selected_learning_rate": lr})
            if seed == seed_list[0]:
                baselines.save(out.model, out.tokenizer, run_name)
            log.info("%s -> %s", run_name, slices["overall"].summary())
            results[run_name] = {k: v.as_dict() for k, v in slices.items()}
            del out
            _free_gpu()
    return results


# ---- steps 4-5: C1 zero-shot and C2 few-shot ----
def run_c1_c2(dataset: str = "semeval2014",
              ks: Optional[Sequence[int]] = None,
              limit: Optional[int] = None,
              seeds: Optional[Sequence[int]] = None,
              include_zero_shot: bool = True,
              skip_existing: bool = True) -> Dict[str, dict]:
    from . import prompting

    cfg = CFG.generative
    set_seed(cfg.seed)
    train_recs = _load_split(dataset, "train")
    test_recs = _load_split(dataset, "test")
    if limit:
        test_recs = test_recs[:limit]

    log.info("loading %s (%s)", cfg.model_name, gpu_report())
    model, tok = prompting.load_model(cfg)

    k_list = list(ks if ks is not None else cfg.few_shot_ks)
    if include_zero_shot and 0 not in k_list:
        k_list = [0] + k_list
    seed_list = list(seeds if seeds is not None else cfg.seeds)

    results: Dict[str, dict] = {}
    for seed in seed_list:
        for k in k_list:
            tag = "c1_zeroshot" if k == 0 else f"c2_fewshot_k{k}"
            run_name = _run_name(f"{tag}_{dataset}", seed, seed_list)
            if skip_existing and run_exists(run_name):
                log.info("%s already done - skipping", run_name)
                continue
            log.info("=== %s ===", run_name)
            set_seed(seed)

            exemplars = prompting.select_exemplars(
                train_recs, k, cfg.multi_aspect_exemplar_ratio, seed
            ) if k else []

            preds = prompting.run(model, tok, test_recs, exemplars, cfg)
            pred_pairs, parse_ok = prompting.predictions_to_lists(preds)

            slices = score_slices(test_recs, pred_pairs, parse_ok)
            errors = categorise_errors(test_recs, pred_pairs, parse_ok)
            _sanity_check(run_name, slices)
            rows = [{"uid": p.uid, "sentence": p.sentence,
                     "gold": [list(x) for x in p.gold],
                     "pred": [list(x) for x in p.pred],
                     "parse_ok": p.parse_ok, "parse_reason": p.parse_reason,
                     "raw": p.raw_output} for p in preds]

            save_run(run_name, rows,
                     {kk: v.as_dict() for kk, v in slices.items()},
                     config={"generative": cfg, "k": k, "seed": seed},
                     extra={"errors": errors,
                            "n_labelled": k,
                            "seed": seed,
                            "exemplar_uids": [e.uid for e in exemplars]})
            log.info("%s -> %s", run_name, slices["overall"].summary())
            results[run_name] = {kk: v.as_dict() for kk, v in slices.items()}

    del model
    _free_gpu()
    return results


# ---- step 6: C3 LoRA ----
def select_lora_hparams(dataset: str, train_recs, dev_recs) -> dict:
    """Pick the LoRA rank and learning rate on the dev split.

    Each candidate trains for two epochs on 25% of the training data and is
    judged on dev loss. This is done once, on the first dataset, and reused
    for the other one - repeating it on MAMS would take several GPU-hours,
    and the thesis says it wasn't repeated. The epoch is still chosen
    separately in every reported run.
    """
    from . import lora_ft
    from dataclasses import replace

    saved = _load_selection(f"c3_{dataset}")
    if not saved:
        for other in HF_DATASETS:
            saved = saved or _load_selection(f"c3_{other}")
    if saved:
        log.info("C3: using rank %s, lr %g selected on %s",
                 saved["lora_r"], saved["lora_learning_rate"], saved["selected_on"])
        return saved

    cfg = CFG.generative
    trials = []
    for rank, lr in cfg.lora_grid:
        rank = int(rank)
        log.info("=== selecting C3 on %s: rank=%d lr=%g ===", dataset, rank, lr)
        trial_cfg = replace(cfg, lora_r=rank, lora_alpha=2 * rank,
                            lora_learning_rate=float(lr), lora_epochs=2,
                            select_epoch_on_dev=True)
        out = lora_ft.train(train_recs, dev_recs, fraction=0.25, cfg=trial_cfg,
                            run_name=f"selection_r{rank}_lr{lr:g}_{dataset}")
        best = min((h["dev_loss"] for h in out.history if "dev_loss" in h),
                   default=float("inf"))
        trials.append({"lora_r": rank, "lora_learning_rate": float(lr), "dev_loss": best})
        del out
        _free_gpu()
    chosen = min(trials, key=lambda t: t["dev_loss"])
    payload = {"lora_r": chosen["lora_r"],
               "lora_learning_rate": chosen["lora_learning_rate"],
               "selected_on": dataset, "trials": trials}
    _save_selection(f"c3_{dataset}", payload)
    log.info("C3: selected rank %d, lr %g (dev loss %.4f)",
             chosen["lora_r"], chosen["lora_learning_rate"], chosen["dev_loss"])
    return payload


def run_c3(dataset: str = "semeval2014",
           fractions: Optional[Sequence[float]] = None,
           limit: Optional[int] = None,
           seeds: Optional[Sequence[int]] = None,
           skip_existing: bool = True) -> Dict[str, dict]:
    from . import lora_ft
    from dataclasses import replace

    cfg = CFG.generative
    train_recs = _load_split(dataset, "train")
    dev_recs = _load_split(dataset, "validation")
    test_recs = _load_split(dataset, "test")
    if limit:
        test_recs = test_recs[:limit]

    seed_list = list(seeds if seeds is not None else cfg.seeds)
    frac_list = list(fractions if fractions is not None else cfg.data_fractions)
    pending = [(sd, fr) for sd in seed_list for fr in frac_list
               if not (skip_existing and run_exists(
                   _run_name(f"c3_lora_f{int(fr * 100)}_{dataset}", sd, seed_list)))]
    if pending:
        chosen = select_lora_hparams(dataset, train_recs, dev_recs)
        cfg = replace(cfg, lora_r=int(chosen["lora_r"]),
                      lora_alpha=2 * int(chosen["lora_r"]),
                      lora_learning_rate=float(chosen["lora_learning_rate"]))

    results: Dict[str, dict] = {}
    for seed in seed_list:
      for frac in frac_list:
        run_name = _run_name(f"c3_lora_f{int(frac * 100)}_{dataset}", seed, seed_list)
        if skip_existing and run_exists(run_name):
            log.info("%s already done - skipping", run_name)
            continue
        log.info("=== %s ===", run_name)
        set_seed(seed)
        cfg = replace(cfg, seed=seed)

        out = lora_ft.train(train_recs, dev_recs, fraction=frac,
                            cfg=cfg, run_name=run_name)
        preds = lora_ft.predict(out.model, out.tokenizer, test_recs, cfg)

        from .prompting import predictions_to_lists
        pred_pairs, parse_ok = predictions_to_lists(preds)

        slices = score_slices(test_recs, pred_pairs, parse_ok)
        errors = categorise_errors(test_recs, pred_pairs, parse_ok)
        _sanity_check(run_name, slices)
        rows = [{"uid": p.uid, "sentence": p.sentence,
                 "gold": [list(x) for x in p.gold],
                 "pred": [list(x) for x in p.pred],
                 "parse_ok": p.parse_ok, "raw": p.raw_output} for p in preds]

        n_labelled = len(lora_ft.subsample(train_recs, frac, cfg.seed))
        save_run(run_name, rows,
                 {k: v.as_dict() for k, v in slices.items()},
                 config={"generative": cfg, "fraction": frac, "seed": seed},
                 extra={"errors": errors, "history": out.history,
                        "n_labelled": n_labelled, "seed": seed,
                        "trainable_params": out.trainable_params,
                        "total_params": out.total_params,
                        "adapter_path": out.adapter_path})
        log.info("%s -> %s", run_name, slices["overall"].summary())
        results[run_name] = {k: v.as_dict() for k, v in slices.items()}

        del out
        _free_gpu()
    return results


def _free_gpu() -> None:
    try:
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


# ---- steps 7-8: collect everything ----
def collect(save_csv: bool = True):
    from .config import RESULTS_DIR
    from .utils import collect_results

    df = collect_results()
    if save_csv and len(df):
        path = RESULTS_DIR / "all_results.csv"
        df.to_csv(path, index=False)
        print(f"saved {path}")
    return df


# ---- command line ----
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Generative ABSA experiment runner")
    parser.add_argument("step", choices=["prepare", "c0", "c1", "c2", "c3", "collect", "all"])
    parser.add_argument("--dataset", default="semeval2014", choices=list(HF_DATASETS))
    parser.add_argument("--limit", type=int, default=None,
                        help="evaluate on only the first N test records (smoke test)")
    parser.add_argument("--seeds", type=int, nargs="+", default=None,
                        help="repeat each run under these seeds, e.g. --seeds 42 43 44")
    args = parser.parse_args(argv)

    setup_logging("pipeline")
    log.info("GPU: %s", gpu_report())

    if args.step == "prepare":
        run_prepare()
    elif args.step == "c0":
        run_c0(args.dataset, seeds=args.seeds)
    elif args.step == "c1":
        run_c1_c2(args.dataset, ks=[], limit=args.limit, seeds=args.seeds)
    elif args.step == "c2":
        run_c1_c2(args.dataset, ks=CFG.generative.few_shot_ks, limit=args.limit,
                  seeds=args.seeds, include_zero_shot=False)
    elif args.step == "c3":
        run_c3(args.dataset, limit=args.limit, seeds=args.seeds)
    elif args.step == "collect":
        print(collect().to_string())
    elif args.step == "all":
        run_prepare()
        run_c0(args.dataset, seeds=args.seeds)
        run_c1_c2(args.dataset, limit=args.limit, seeds=args.seeds)
        run_c3(args.dataset, limit=args.limit, seeds=args.seeds)
        print(collect().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
