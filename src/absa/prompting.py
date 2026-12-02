"""C1 and C2 - zero-shot and few-shot prompting (Section 3.5.1).

I wrote the prompt here instead of reusing the dataset's own template, so the
instruction wording is something this study controls rather than something
inherited from the release (Section 3.4).

Few-shot examples come from the training split, and on purpose about half of
them are multi-aspect sentences, so the model has seen the hard case before
it meets it in the test set.
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from .config import CFG, POLARITIES
from .data import Record
from .serialization import NONE_TOKEN, parse_target_string, to_target_string
from .utils import device, set_seed

log = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You extract aspect terms from product and restaurant reviews and judge the "
    "sentiment expressed about each one."
)

INSTRUCTION = f"""Find every aspect term in the sentence and give the sentiment expressed about it.

An aspect term is a word or phrase naming a feature, component or service that the
reviewer comments on. Copy it exactly as it appears in the sentence; do not
paraphrase, re-case or correct it. A sentence may contain several aspect terms with
different sentiments.

Sentiment must be one of: {', '.join(POLARITIES)}.

Answer with one line in this format:
aspect: sentiment | aspect: sentiment

List the aspects in the order they appear in the sentence. If the sentence contains
no aspect term, answer exactly: {NONE_TOKEN}

Give the answer only, with no explanation."""


@dataclass
class Prediction:
    uid: str
    sentence: str
    gold: List[Tuple[str, str]]
    pred: List[Tuple[str, str]]
    parse_ok: bool
    parse_reason: Optional[str]
    raw_output: str


# ---- picking the examples (C2) ----
def select_exemplars(train_records: Sequence[Record], k: int,
                     multi_ratio: float = 0.5, seed: int = 42) -> List[Record]:
    """Pick k examples, with extra multi-aspect sentences on purpose.

    They come back in a fixed order so every test item in a run gets exactly
    the same prompt - otherwise k wouldn't be the only thing changing.
    """
    if k <= 0:
        return []
    rng = random.Random(seed)
    multi = [r for r in train_records if r.is_multi_aspect]
    rest = [r for r in train_records if not r.is_multi_aspect]

    n_multi = min(len(multi), max(1, round(k * multi_ratio))) if multi else 0
    n_rest = k - n_multi
    if n_rest > len(rest):
        n_rest = len(rest)
        n_multi = min(len(multi), k - n_rest)

    chosen = rng.sample(multi, n_multi) if n_multi else []
    chosen += rng.sample(rest, n_rest) if n_rest else []
    rng.shuffle(chosen)
    return chosen[:k]


# ---- building the prompt ----
def build_messages(sentence: str, exemplars: Sequence[Record] = ()) -> List[dict]:
    """Chat-style prompt. The examples go in as earlier turns, since that is
    what instruction-tuned chat models are trained to pay attention to."""
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    first = True
    for ex in exemplars:
        content = f"{INSTRUCTION}\n\nSentence: {ex.sentence}" if first else f"Sentence: {ex.sentence}"
        msgs.append({"role": "user", "content": content})
        msgs.append({"role": "assistant", "content": to_target_string(ex.sentence, ex.pairs)})
        first = False
    content = f"{INSTRUCTION}\n\nSentence: {sentence}" if first else f"Sentence: {sentence}"
    msgs.append({"role": "user", "content": content})
    return msgs


def build_plain_prompt(sentence: str, exemplars: Sequence[Record] = ()) -> str:
    """Plain-text fallback for models that have no chat template."""
    parts = [INSTRUCTION, ""]
    for ex in exemplars:
        parts.append(f"Sentence: {ex.sentence}")
        parts.append(f"Answer: {to_target_string(ex.sentence, ex.pairs)}")
        parts.append("")
    parts.append(f"Sentence: {sentence}")
    parts.append("Answer:")
    return "\n".join(parts)


# ---- loading the model ----
def load_model(cfg=None):
    """Load the instruction-tuned LLM (4-bit by default so it fits on a T4)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = cfg or CFG.generative
    tok = AutoTokenizer.from_pretrained(cfg.model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"          # needed for batched generation

    kwargs = {"device_map": "auto"}
    if cfg.load_in_4bit:
        try:
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=getattr(torch, cfg.bnb_4bit_compute_dtype),
            )
        except ImportError:
            log.warning("bitsandbytes unavailable - loading in fp16 instead")
            kwargs["torch_dtype"] = torch.float16
    else:
        kwargs["torch_dtype"] = torch.float16

    model = AutoModelForCausalLM.from_pretrained(cfg.model_name, **kwargs)
    model.eval()
    return model, tok


# ---- generation ----
def _render(tok, sentence: str, exemplars: Sequence[Record]) -> str:
    if getattr(tok, "chat_template", None):
        return tok.apply_chat_template(
            build_messages(sentence, exemplars),
            tokenize=False, add_generation_prompt=True,
        )
    return build_plain_prompt(sentence, exemplars)


def run(model, tok, records: Sequence[Record],
        exemplars: Sequence[Record] = (), cfg=None,
        show_progress: bool = True) -> List[Prediction]:
    """Generate and parse a prediction for every record.

    Always greedy: there is one right answer, and sampling would just add
    noise that has nothing to do with the amount of supervision.
    """
    import torch

    cfg = cfg or CFG.generative
    set_seed(cfg.seed)
    out: List[Prediction] = []

    rng = range(0, len(records), cfg.batch_size)
    if show_progress:
        try:
            from tqdm.auto import tqdm
            rng = tqdm(rng, desc=f"k={len(exemplars)}")
        except ImportError:
            pass

    for i in rng:
        chunk = list(records[i:i + cfg.batch_size])
        prompts = [_render(tok, r.sentence, exemplars) for r in chunk]
        # Truncate from the LEFT. The test sentence is at the END of the prompt,
        # so the default right-truncation would quietly delete the one sentence
        # we are asking about - and it would look like the model failed to
        # understand rather than a bug in our code.
        prev_trunc = getattr(tok, "truncation_side", "right")
        tok.truncation_side = "left"
        try:
            enc = tok(prompts, return_tensors="pt", padding=True,
                      truncation=True, max_length=cfg.max_prompt_tokens).to(model.device)
        finally:
            tok.truncation_side = prev_trunc

        if enc["input_ids"].shape[1] >= cfg.max_prompt_tokens:
            log.warning("prompt hit the %d-token cap with k=%d exemplars; "
                        "reduce k or raise max_prompt_tokens",
                        cfg.max_prompt_tokens, len(exemplars))

        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=cfg.max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                pad_token_id=tok.pad_token_id,
            )
        new = gen[:, enc["input_ids"].shape[1]:]
        texts = tok.batch_decode(new, skip_special_tokens=True)

        for rec, text in zip(chunk, texts):
            # the prompt asks for one line, so keep only the first
            first_line = text.strip().split("\n")[0] if text.strip() else text
            res = parse_target_string(first_line)
            out.append(Prediction(
                uid=rec.uid, sentence=rec.sentence, gold=rec.pairs,
                pred=res.pairs, parse_ok=res.ok, parse_reason=res.reason,
                raw_output=text.strip()[:500],
            ))
    return out


def predictions_to_lists(preds: Sequence[Prediction]):
    return [p.pred for p in preds], [p.parse_ok for p in preds]
