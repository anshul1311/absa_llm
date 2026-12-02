"""ABSA with generative LLMs - code for my MSc thesis.

Thesis: "LLM-Based Aspect-Based Sentiment Analysis (ABSA) for Customer Reviews",
Anshul Ahuja (1229655), Liverpool John Moores University.

The four setups compared in the thesis:
    C0  BERT / RoBERTa baselines            -> absa.baselines
    C1  zero-shot prompting                 -> absa.prompting
    C2  few-shot prompting (k = 2, 5, 10)   -> absa.prompting
    C3  LoRA fine-tuning (25/50/100% data)  -> absa.lora_ft

Anything that needs torch is imported lazily. That way data, serialization and
evaluate still import (and the tests still run) on a laptop without a GPU stack.
"""

__version__ = "1.0.0"
__author__ = "Anshul Ahuja"

from . import config, serialization, data, evaluate, stats  # noqa: F401

__all__ = ["config", "serialization", "data", "evaluate", "stats",
           "baselines", "prompting", "lora_ft", "analysis", "utils", "pipeline"]


def __getattr__(name):
    """Only import the torch-heavy modules when someone actually uses them."""
    if name in ("baselines", "prompting", "lora_ft", "analysis", "utils", "pipeline"):
        import importlib
        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
