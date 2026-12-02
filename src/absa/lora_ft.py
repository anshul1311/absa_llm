"""C3 - LoRA fine-tuning (Section 3.5.2).

The base model is frozen. We only train small low-rank matrices added to the
attention and MLP projections - a few million parameters on top of billions.
This is the setup behind the main question of the thesis: is adaptation this
cheap already enough to catch up with (or beat) the encoder baselines?

Running it on 25 / 50 / 100% of the data turns the comparison into a learning
curve instead of a single point.
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

from .config import CFG, CKPT_DIR
from .data import Record
from .prompting import INSTRUCTION, SYSTEM_PROMPT, _render, run as generate_run
from .serialization import to_target_string
from .utils import set_seed

log = logging.getLogger(__name__)


# ---- training data ----
def subsample(records: Sequence[Record], fraction: float, seed: int = 42) -> List[Record]:
    """Take a stratified fraction of the training split.

    Stratifying on the multi-aspect flag keeps the share of hard sentences the
    same at every fraction, so the smaller subsets aren't accidentally
    dominated by easy examples.
    """
    if fraction >= 1.0:
        return list(records)
    rng = random.Random(seed)
    multi = [r for r in records if r.is_multi_aspect]
    rest = [r for r in records if not r.is_multi_aspect]
    take = lambda xs: rng.sample(xs, max(1, round(len(xs) * fraction))) if xs else []
    out = take(multi) + take(rest)
    rng.shuffle(out)
    return out


def build_training_texts(records: Sequence[Record], tok) -> List[str]:
    """Turn each record into prompt + gold answer for causal LM training."""
    texts = []
    for r in records:
        target = to_target_string(r.sentence, r.pairs)
        if getattr(tok, "chat_template", None):
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"{INSTRUCTION}\n\nSentence: {r.sentence}"},
                {"role": "assistant", "content": target},
            ]
            texts.append(tok.apply_chat_template(msgs, tokenize=False))
        else:
            texts.append(
                f"{INSTRUCTION}\n\nSentence: {r.sentence}\nAnswer: {target}{tok.eos_token}"
            )
    return texts


class CausalTextDataset:
    """Tokenised prompts, with the labels masked everywhere except the answer.

    The masking matters - if we also trained on the instruction tokens the
    model would waste capacity learning to repeat its own prompt.
    """

    def __init__(self, records: Sequence[Record], tok, max_length: int = 512):
        import torch

        self.examples = []
        for r in records:
            target = to_target_string(r.sentence, r.pairs)
            prompt = _render(tok, r.sentence, ())
            full = prompt + target + (tok.eos_token or "")

            p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
            f_ids = tok(full, add_special_tokens=False, truncation=True,
                        max_length=max_length)["input_ids"]
            labels = list(f_ids)
            for i in range(min(len(p_ids), len(labels))):
                labels[i] = -100
            self.examples.append({
                "input_ids": f_ids,
                "attention_mask": [1] * len(f_ids),
                "labels": labels,
            })

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, i):
        return self.examples[i]


def collate_causal(batch, pad_token_id: int):
    import torch
    maxlen = max(len(b["input_ids"]) for b in batch)
    pad = lambda key, val: [b[key] + [val] * (maxlen - len(b[key])) for b in batch]
    return {
        "input_ids": torch.tensor(pad("input_ids", pad_token_id), dtype=torch.long),
        "attention_mask": torch.tensor(pad("attention_mask", 0), dtype=torch.long),
        "labels": torch.tensor(pad("labels", -100), dtype=torch.long),
    }


# ---- training ----
@dataclass
class LoRAOutput:
    model: object
    tokenizer: object
    adapter_path: str
    trainable_params: int
    total_params: int
    history: List[dict]



def validate_config(cfg) -> None:
    """Catch settings that can't work before we spend any GPU time.

    Gradient checkpointing recomputes the forward pass, and dropout draws new
    masks on that recompute. A different number of tensors gets saved and
    torch throws CheckpointError halfway through the first backward pass -
    i.e. after the model has already been downloaded and loaded, which is a
    painful place to find a config mistake.
    """
    if cfg.gradient_checkpointing and cfg.lora_dropout > 0:
        raise ValueError(
            f"lora_dropout={cfg.lora_dropout} cannot be combined with gradient "
            "checkpointing: the recomputed forward draws different dropout "
            "masks, so torch raises CheckpointError.\n"
            "Set CFG.generative.lora_dropout = 0.0, or turn checkpointing off "
            "if you have the memory for it."
        )


def train(train_records: Sequence[Record],
          dev_records: Optional[Sequence[Record]] = None,
          fraction: float = 1.0,
          cfg=None,
          run_name: Optional[str] = None) -> LoRAOutput:
    """Train with LoRA; on out-of-memory, halve the batch and try again.

    OOM on a shared GPU is often temporary (another process, or one very long
    batch), and losing a 40-minute run to it is annoying. So we free the
    allocator, halve the batch, double the accumulation steps so the
    effective batch stays the same, and retry.
    """
    from dataclasses import replace

    cfg = cfg or CFG.generative
    validate_config(cfg)          # quick check, before anything is downloaded

    import torch
    attempts = max(1, cfg.oom_retries)
    for attempt in range(attempts):
        try:
            return _train_once(train_records, dev_records, fraction, cfg, run_name)
        except torch.cuda.OutOfMemoryError:
            _free()
            if attempt == attempts - 1:
                log.error(
                    "Out of memory after %d attempts (batch size reached %d).\n"
                    "Options, in order of effect:\n"
                    "  1. cfg.gradient_checkpointing = True   (should already be on)\n"
                    "  2. cfg.lora_max_seq_length = 192       (longest real sequence is far shorter)\n"
                    "  3. cfg.lora_target_modules = ['q_proj','k_proj','v_proj','o_proj']\n"
                    "  4. switch to a smaller base model, e.g. Qwen/Qwen2.5-1.5B-Instruct\n"
                    "  5. use a GPU with more memory (Kaggle P100, or Colab Pro)",
                    attempts, cfg.lora_batch_size)
                raise
            new_bs = max(1, cfg.lora_batch_size // 2)
            new_ga = cfg.lora_grad_accum * 2
            if new_bs == cfg.lora_batch_size:
                # batch is already 1 - need shorter sequences instead
                new_len = max(128, cfg.lora_max_seq_length // 2)
                log.warning("OOM at batch size 1; reducing sequence cap %d -> %d",
                            cfg.lora_max_seq_length, new_len)
                cfg = replace(cfg, lora_max_seq_length=new_len)
            else:
                log.warning("OOM; batch %d -> %d, accumulation %d -> %d "
                            "(effective batch unchanged)",
                            cfg.lora_batch_size, new_bs, cfg.lora_grad_accum, new_ga)
                cfg = replace(cfg, lora_batch_size=new_bs, lora_grad_accum=new_ga)
    raise RuntimeError("unreachable")


def _free() -> None:
    import gc
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _train_once(train_records: Sequence[Record],
                dev_records: Optional[Sequence[Record]],
                fraction: float,
                cfg,
                run_name: Optional[str]) -> LoRAOutput:
    """One training attempt. Call train() instead, it deals with OOM."""
    import torch
    from torch.utils.data import DataLoader
    from torch.optim import AdamW
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

    cfg = cfg or CFG.generative
    set_seed(cfg.seed)

    subset = subsample(train_records, fraction, cfg.seed)
    run_name = run_name or f"c3_lora_f{int(fraction * 100)}"
    log.info("C3: fine-tuning on %d of %d examples (%.0f%%)",
             len(subset), len(train_records), fraction * 100)

    tok = AutoTokenizer.from_pretrained(cfg.model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    load_kwargs = {"device_map": "auto"}
    if cfg.load_in_4bit:
        from transformers import BitsAndBytesConfig
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=getattr(torch, cfg.bnb_4bit_compute_dtype),
        )
    else:
        load_kwargs["torch_dtype"] = torch.bfloat16

    model = AutoModelForCausalLM.from_pretrained(cfg.model_name, **load_kwargs)
    if cfg.load_in_4bit:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=cfg.gradient_checkpointing
        )
    model.config.use_cache = False          # does not work with checkpointing

    if cfg.gradient_checkpointing:
        # Turn it on ourselves instead of relying on prepare_model_for_kbit_training -
        # its default has changed between PEFT versions, and this is the biggest
        # chunk of activation memory. use_reentrant=False is needed for
        # checkpointing to work with LoRA adapters.
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={
                "use_reentrant": cfg.checkpoint_use_reentrant
            }
        )
        # Without this the checkpointed blocks get inputs that do not require
        # grad, and the LoRA weights quietly receive no gradient at all.
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        log.info("gradient checkpointing on (slower, much less memory)")

    lora = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=cfg.lora_target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    log.info("trainable %s of %s parameters (%.4f%%)",
             f"{trainable:,}", f"{total:,}", 100 * trainable / max(total, 1))

    ds = CausalTextDataset(subset, tok, max_length=cfg.lora_max_seq_length)
    longest = max((len(e["input_ids"]) for e in ds.examples), default=0)
    log.info("longest training sequence %d tokens (cap %d)",
             longest, cfg.lora_max_seq_length)
    if longest >= cfg.lora_max_seq_length:
        log.warning("sequences are hitting the cap - some targets may be truncated; "
                    "raise cfg.lora_max_seq_length if memory allows")

    dl = DataLoader(ds, batch_size=cfg.lora_batch_size, shuffle=True,
                    collate_fn=lambda b: collate_causal(b, tok.pad_token_id))

    steps = max(1, (len(dl) // cfg.lora_grad_accum) * cfg.lora_epochs)
    optim = AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.lora_learning_rate)
    sched = get_linear_schedule_with_warmup(optim, int(steps * 0.05), steps)

    # Dev-split selection: after every epoch we measure loss on held-out dev
    # examples and keep the adapter from the best epoch. We use loss rather
    # than generated F1 because it does not need a switch into generation
    # mode in the middle of training.
    dev_dl = None
    if cfg.select_epoch_on_dev and dev_records:
        dev_subset = list(dev_records)[:cfg.dev_loss_max_examples]
        dev_ds = CausalTextDataset(dev_subset, tok, max_length=cfg.lora_max_seq_length)
        dev_dl = DataLoader(dev_ds, batch_size=1, shuffle=False,
                            collate_fn=lambda b: collate_causal(b, tok.pad_token_id))

    def _dev_loss() -> float:
        model.eval()
        total, n = 0.0, 0
        with torch.no_grad():
            for batch in dev_dl:
                batch = {k: v.to(model.device) for k, v in batch.items()}
                total += model(**batch).loss.item()
                n += 1
        model.train()
        return total / max(n, 1)

    def _adapter_state():
        return {k: v.detach().cpu().clone()
                for k, v in model.named_parameters() if v.requires_grad}

    history = []
    best_loss, best_state, best_epoch = float("inf"), None, None
    for epoch in range(cfg.lora_epochs):
        model.train()
        total_loss = 0.0
        optim.zero_grad()
        for step, batch in enumerate(dl):
            batch = {k: v.to(model.device) for k, v in batch.items()}
            loss = model(**batch).loss / cfg.lora_grad_accum
            loss.backward()
            total_loss += loss.item() * cfg.lora_grad_accum
            if (step + 1) % cfg.lora_grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0
                )
                optim.step()
                sched.step()
                optim.zero_grad()
        row = {"epoch": epoch + 1, "train_loss": total_loss / max(len(dl), 1)}
        if dev_dl is not None:
            row["dev_loss"] = _dev_loss()
            if row["dev_loss"] < best_loss:
                best_loss, best_epoch = row["dev_loss"], epoch + 1
                best_state = _adapter_state()
        history.append(row)
        log.info("  %s", row)

    if best_state is not None:
        with torch.no_grad():
            for k, v in model.named_parameters():
                if k in best_state:
                    v.copy_(best_state[k].to(v.device, dtype=v.dtype))
        log.info("C3: kept epoch %d (dev loss %.4f)", best_epoch, best_loss)
        for row in history:
            row["selected"] = (row["epoch"] == best_epoch)

    path = CKPT_DIR / run_name
    model.save_pretrained(str(path))
    tok.save_pretrained(str(path))
    prepare_for_inference(model)

    return LoRAOutput(model=model, tokenizer=tok, adapter_path=str(path),
                      trainable_params=trainable, total_params=total, history=history)


def load_adapter(run_name: str, cfg=None):
    """Load a saved adapter back on top of the frozen base model."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = cfg or CFG.generative
    path = CKPT_DIR / run_name
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    kwargs = {"device_map": "auto"}
    if cfg.load_in_4bit:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=getattr(torch, cfg.bnb_4bit_compute_dtype),
        )
    base = AutoModelForCausalLM.from_pretrained(cfg.model_name, **kwargs)
    model = PeftModel.from_pretrained(base, str(path))
    model.eval()
    return model, tok


def prepare_for_inference(model):
    """Put a model that was just trained into a state where it can generate.

    Straight out of the training loop the model is still in train() mode,
    with gradient checkpointing on and the KV cache off. Teacher-forced
    training doesn't mind, because every position is computed once from gold
    inputs. Generation does mind: each token is fed back in, errors pile up
    and after a few tokens the output turns into repeated junk - which looks
    exactly like a model that learned nothing, even when the training loss
    was fine.

    C1 and C2 don't run into this because prompting.load_model calls eval()
    on a model that was never trained in this process.
    """
    model.eval()
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    # use_cache must be set on the inner model as well - the PEFT wrapper
    # doesn't pass the attribute through.
    for m in (model, getattr(model, "base_model", None),
              getattr(getattr(model, "base_model", None), "model", None)):
        if m is not None and hasattr(m, "config"):
            m.config.use_cache = True
    return model


def predict(model, tok, records: Sequence[Record], cfg=None):
    """Generate with the tuned model, using the same decoder and parser as C1/C2."""
    prepare_for_inference(model)
    prev = getattr(tok, "padding_side", None)
    tok.padding_side = "left"
    try:
        return generate_run(model, tok, records, exemplars=(), cfg=cfg)
    finally:
        if prev:
            tok.padding_side = prev
