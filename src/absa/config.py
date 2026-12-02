"""All the settings for the study live in this file.

The idea is that one run is fully described by this file plus a seed. Where a
comment mentions a section number, it is the section in the thesis.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import List

# ---- paths ----
# On Colab set ABSA_ROOT=/content/drive/MyDrive/absa_llm before importing.
ROOT = Path(os.environ.get("ABSA_ROOT", Path(__file__).resolve().parents[2]))

DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_DIR = ROOT / "results"
PRED_DIR = RESULTS_DIR / "predictions"
FIG_DIR = RESULTS_DIR / "figures"
CKPT_DIR = ROOT / "checkpoints"
LOG_DIR = ROOT / "logs"

for _d in (DATA_DIR, CACHE_DIR, PROCESSED_DIR, RESULTS_DIR, PRED_DIR, FIG_DIR, CKPT_DIR, LOG_DIR):
    _d.mkdir(parents=True, exist_ok=True)


# ---- datasets (Section 3.3) ----
# What the NEUDM releases actually look like (checked by hand, 8 fields):
#   task_type   : str   -- "generation"
#   dataset     : str   -- "semeval-2014" or "mams"
#   input       : list  -- [sentence]   <- the review text is in here
#   output      : str   -- a Python literal as a string. For aspect terms it is
#                          a list of [aspect, polarity] pairs, e.g.
#                          "[['screen', 'negative'], ['buttons', 'negative']]"
#   situation   : str   -- "none"
#   label       : str   -- ""
#   extra       : str   -- ""
#   instruction : str   -- the task template
#
# There are no character offsets, so aspect spans have to be found by string
# matching later on (Section 3.4).

HF_DATASETS = {
    "semeval2014": "NEUDM/semeval-2014",
    "mams": "NEUDM/mams",
}

# Each repo has several sub-corpora in subfolders and they are NOT the same
# task. From the file listings:
#
#   NEUDM/semeval-2014   laptop/      aspect CATEGORY + polarity
#                        restaurant/  aspect TERM + polarity, and category pairs
#   NEUDM/mams           Generation/ATSA/   aspect TERM  + polarity   <-- wanted
#                        Generation/ACSA/   aspect CATEGORY + polarity
#
# If you load a repo without data_dir, `datasets` just concatenates all of
# them into one "default" config - that is where the mixed variants in
# Table 3.1 come from. The output-shape filter in data.py sorts this out
# anyway, but pointing at the subfolder is tidier and lets laptop and
# restaurant be reported separately.
#
# Put a subfolder in HF_DATA_DIR[key] to load just that one; None = all.
HF_DATA_DIR = {
    "semeval2014": None,          # e.g. "restaurant" -> aspect terms only
    "mams": None,                 # e.g. "Generation/ATSA" -> aspect terms only
}

SPLITS = ("train", "validation", "test")

# Bump this whenever pre-processing changes what the models see. It is saved
# with each run, and a run saved under an older version is not counted as
# done, so results built on different data never end up in one table.
DATA_VERSION = "v2-both-domains"

# Polarity labels (Section 1.5). "conflict" is out of scope, so it is dropped.
POLARITIES: List[str] = ["positive", "negative", "neutral"]
DROPPED_POLARITIES: List[str] = ["conflict"]
POLARITY2ID = {p: i for i, p in enumerate(POLARITIES)}
ID2POLARITY = {i: p for p, i in POLARITY2ID.items()}

# BIO tags for the encoder baselines
BIO_TAGS = ["O", "B-ASP", "I-ASP"]
TAG2ID = {t: i for i, t in enumerate(BIO_TAGS)}
ID2TAG = {i: t for t, i in TAG2ID.items()}


@dataclass
class DataConfig:
    """Pre-processing settings (Section 3.4)."""
    max_length: int = 128             # token cap - comfortably above the longest sentence seen
    lowercase: bool = False           # kept off on purpose, see Section 3.4
    strip_accents: bool = False       # also off on purpose
    deduplicate: bool = True
    # SemEval-2014 only has its restaurant sentences in the combined variant,
    # where output is a dict {"aspect_term": [...], "aspect_category": [...]}.
    # The aspect_term list is exactly what we need, so reading it brings back
    # the restaurant domain promised in the proposal.
    # Checked on the release: 2,659 / 758 / 276 terms, all found verbatim.
    include_combined_variant: bool = True
    drop_unmatched_aspects: bool = True   # count these and drop them, never guess
    case_insensitive_fallback: bool = True  # second try ignores case
    seed: int = 42


@dataclass
class BaselineConfig:
    """C0 - encoder baselines (Section 3.5.3)."""
    model_names: List[str] = field(default_factory=lambda: [
        "bert-base-uncased" if False else "bert-base-cased",
        "roberta-base",
    ])
    learning_rate: float = 3e-5
    # Learning rates tried on the dev split before the real runs (the proposal
    # says hyperparameters are picked there). Same for the epoch: we keep
    # whichever epoch did best on dev.
    learning_rates: List[float] = field(default_factory=lambda: [2e-5, 3e-5, 5e-5])
    seeds: List[int] = field(default_factory=lambda: [42, 43, 44])
    batch_size: int = 16
    eval_batch_size: int = 32
    epochs: int = 8
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    polarity_loss_weight: float = 1.0
    seed: int = 42


@dataclass
class GenerativeConfig:
    """C1-C3 - the generative setups (Sections 3.5.1, 3.5.2).

    The proposal only says "a single openly available instruction-tuned LLM
    that fits LoRA on one GPU" and doesn't name one, so the choice is made here.
    Swapping the model only means changing this class. Defaults fit a Colab T4
    (16 GB) in 4-bit.
    """
    model_name: str = "Qwen/Qwen2.5-7B-Instruct"
    load_in_4bit: bool = True
    bnb_4bit_compute_dtype: str = "bfloat16"
    max_new_tokens: int = 128
    max_prompt_tokens: int = 3072      # max length for the whole few-shot prompt
    temperature: float = 0.0          # greedy decoding - there is only one right answer
    batch_size: int = 8

    # few-shot (C2)
    few_shot_ks: List[int] = field(default_factory=lambda: [2, 5, 10])
    multi_aspect_exemplar_ratio: float = 0.5  # half of the examples have more than one aspect

    # LoRA (C3)
    lora_r: int = 16
    lora_alpha: int = 32
    # Has to be 0.0 while gradient checkpointing is on. Dropout is random, so the
    # recomputed forward pass gets different masks from the first pass, saves a
    # different number of tensors and you get a CheckpointError. At rank 16 we
    # lose very little regularisation. If dev scores start dropping while the
    # train loss keeps falling, cut lora_epochs instead of adding dropout back.
    lora_dropout: float = 0.0
    lora_target_modules: List[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ])
    lora_learning_rate: float = 2e-4
    lora_epochs: int = 3
    # Dev-split selection (Section 3.5.2): keep the epoch with the lowest dev
    # loss. Rank and learning rate are compared on 25% of the training data
    # before the reported runs.
    select_epoch_on_dev: bool = True
    dev_loss_max_examples: int = 300
    lora_grid: List[List[float]] = field(default_factory=lambda: [
        [8, 2e-4], [16, 2e-4], [16, 1e-4]])
    # Sized for a 7B model in 4-bit on a 16 GB T4. Effective batch is always
    # lora_batch_size * lora_grad_accum = 16, so a smaller batch just costs
    # time, it does not change the optimisation.
    lora_batch_size: int = 1
    lora_grad_accum: int = 16
    # Checked against the real data: the longest prompt + target is about 1,500
    # characters, so ~500 tokens at worst. 512 is the smallest cap that never
    # cuts a target. Anything shorter would chop the end off the longest answers
    # and teach the model to stop early - not worth the memory saving.
    lora_max_seq_length: int = 512
    # Trades compute for memory: roughly 40% less activation memory, ~20%
    # slower steps. Needed on a T4, switch it off on a bigger GPU.
    gradient_checkpointing: bool = True
    # Reentrant is the older, more tested path and copes with the module
    # patching that 4-bit + PEFT does. The non-reentrant version is stricter
    # about the forward and recompute passes matching.
    checkpoint_use_reentrant: bool = True
    # On OOM, halve the batch and retry instead of losing the whole run.
    oom_retries: int = 3
    data_fractions: List[float] = field(default_factory=lambda: [0.25, 0.50, 1.00])
    seed: int = 42
    # Seeds for repeated runs, so we report variance and not just one number.
    # One seed is fine for a first look; three tell you whether a gap between
    # configurations holds up when you re-run.
    seeds: List[int] = field(default_factory=lambda: [42])


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    baseline: BaselineConfig = field(default_factory=BaselineConfig)
    generative: GenerativeConfig = field(default_factory=GenerativeConfig)

    def to_dict(self) -> dict:
        return asdict(self)


CFG = Config()
