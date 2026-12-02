"""C0 - the encoder baselines (Section 3.5.3).

BERT-base and RoBERTa-base, fine-tuned the usual way: one shared encoder with
a token-classification head for BIO extraction, plus a second head that gives
each extracted aspect a polarity by pooling over its tokens.

This kind of model was the standard for ABSA before generative models, so it
is the bar the LLM runs have to beat. Both heads are trained together, i.e.
the end-to-end setting of Li et al. (2019), not the easier one where the gold
aspects are given to the classifier.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from .config import CFG, CKPT_DIR, ID2POLARITY, POLARITIES, POLARITY2ID, TAG2ID
from .data import Record
from .utils import device, set_seed

log = logging.getLogger(__name__)

PAD_LABEL = -100


# ---- tokenizer ----
def load_tokenizer(model_name: str):
    """Load a FAST tokenizer and check that it really is one.

    The BIO alignment needs `return_offsets_mapping`, which only the Rust
    ("fast") tokenizers have. If `transformers` silently falls back to the
    slow Python one (happens when `tokenizers` is missing or the checkpoint
    has no fast files), encode_example blows up deep inside the library with
    a confusing error. Better to fail here where the reason is obvious.

    We don't pass `add_prefix_space`. It is meant for byte-level BPE with
    pre-split words, and we tokenise raw sentences. For BERT's WordPiece it
    means nothing, and some versions throw an error.
    """
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if not getattr(tokenizer, "is_fast", False):
        raise RuntimeError(
            f"{model_name} loaded a SLOW tokenizer, which cannot produce the "
            "offset mappings the BIO alignment needs.\n"
            "Install the fast backend with:  pip install 'transformers[torch]' tokenizers"
        )
    return tokenizer


# ---- encoding: aspect spans -> BIO tags on subword tokens ----
def encode_example(record: Record, tokenizer, max_length: int) -> dict:
    """Tokenise and line up the BIO + polarity labels using the offset mapping.

    The character offsets come from pre-processing (Section 3.4); here they
    are mapped onto subword tokens. The length cap is above the longest
    sentence we saw, so no labelled aspect gets cut off.
    """
    enc = tokenizer(
        record.sentence,
        return_offsets_mapping=True,
        truncation=True,
        max_length=max_length,
    )
    offsets = enc.pop("offset_mapping")

    bio = [PAD_LABEL] * len(offsets)
    pol = [PAD_LABEL] * len(offsets)

    # real tokens start as O (special tokens stay ignored)
    for i, (s, e) in enumerate(offsets):
        if e > s:
            bio[i] = TAG2ID["O"]

    for (aspect, polarity), (a_start, a_end) in zip(record.pairs, record.spans):
        pid = POLARITY2ID[polarity]
        first = True
        for i, (s, e) in enumerate(offsets):
            if e <= s:
                continue
            if s >= a_start and e <= a_end:
                bio[i] = TAG2ID["B-ASP"] if first else TAG2ID["I-ASP"]
                pol[i] = pid
                first = False

    enc["bio_labels"] = bio
    enc["pol_labels"] = pol
    return enc


class ABSADataset(Dataset):
    def __init__(self, records: Sequence[Record], tokenizer, max_length: int):
        self.records = list(records)
        self.encoded = [encode_example(r, tokenizer, max_length) for r in self.records]

    def __len__(self) -> int:
        return len(self.encoded)

    def __getitem__(self, i: int) -> dict:
        return self.encoded[i]


def collate(batch: List[dict], pad_token_id: int) -> dict:
    """Pad to the longest sequence in the batch and build attention masks."""
    maxlen = max(len(b["input_ids"]) for b in batch)
    out: Dict[str, torch.Tensor] = {}

    def pad(key, value):
        return [b[key] + [value] * (maxlen - len(b[key])) for b in batch]

    out["input_ids"] = torch.tensor(pad("input_ids", pad_token_id), dtype=torch.long)
    out["attention_mask"] = torch.tensor(pad("attention_mask", 0), dtype=torch.long)
    out["bio_labels"] = torch.tensor(pad("bio_labels", PAD_LABEL), dtype=torch.long)
    out["pol_labels"] = torch.tensor(pad("pol_labels", PAD_LABEL), dtype=torch.long)
    if "token_type_ids" in batch[0]:
        out["token_type_ids"] = torch.tensor(pad("token_type_ids", 0), dtype=torch.long)
    return out


# ---- model ----
class JointABSAModel(nn.Module):
    """One shared encoder with two token-level heads: BIO tags and polarity."""

    def __init__(self, model_name: str, n_tags: int = 3, n_pol: int = 3, dropout: float = 0.1):
        super().__init__()
        from transformers import AutoConfig, AutoModel

        self.config = AutoConfig.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = self.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.bio_head = nn.Linear(hidden, n_tags)
        self.pol_head = nn.Linear(hidden, n_pol)

    def forward(self, input_ids, attention_mask, token_type_ids=None,
                bio_labels=None, pol_labels=None, polarity_loss_weight: float = 1.0):
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None and self.config.model_type not in ("roberta", "distilroberta"):
            kwargs["token_type_ids"] = token_type_ids

        hidden = self.dropout(self.encoder(**kwargs).last_hidden_state)
        bio_logits = self.bio_head(hidden)
        pol_logits = self.pol_head(hidden)

        loss = None
        if bio_labels is not None:
            ce = nn.CrossEntropyLoss(ignore_index=PAD_LABEL)
            loss = ce(bio_logits.view(-1, bio_logits.size(-1)), bio_labels.view(-1))
            if pol_labels is not None:
                # polarity loss only on aspect tokens; PAD_LABEL everywhere else
                # means those positions add nothing to the loss
                loss = loss + polarity_loss_weight * ce(
                    pol_logits.view(-1, pol_logits.size(-1)), pol_labels.view(-1)
                )
        return {"loss": loss, "bio_logits": bio_logits, "pol_logits": pol_logits}


# ---- decoding: BIO + polarity logits -> (aspect, polarity) ----
def decode(sentence: str, offsets: Sequence[Tuple[int, int]],
           bio_ids: Sequence[int], pol_ids: Sequence[int]) -> List[Tuple[str, str]]:
    """Walk through the tags, cut out the spans, and take a majority vote on polarity per span."""
    pairs: List[Tuple[str, str]] = []
    cur_start: Optional[int] = None
    cur_end: Optional[int] = None
    cur_pols: List[int] = []

    def flush():
        nonlocal cur_start, cur_end, cur_pols
        if cur_start is not None and cur_end is not None and cur_end > cur_start:
            text = sentence[cur_start:cur_end].strip()
            if text:
                if cur_pols:
                    pid = max(set(cur_pols), key=cur_pols.count)
                else:
                    pid = POLARITY2ID["neutral"]
                pairs.append((text, ID2POLARITY[pid]))
        cur_start = cur_end = None
        cur_pols = []

    for (s, e), tag, pol in zip(offsets, bio_ids, pol_ids):
        if e <= s:                       # special token
            continue
        if tag == TAG2ID["B-ASP"]:
            flush()
            cur_start, cur_end, cur_pols = s, e, [pol]
        elif tag == TAG2ID["I-ASP"] and cur_start is not None:
            cur_end = e
            cur_pols.append(pol)
        else:
            flush()
    flush()
    return pairs


# ---- train / predict ----
@dataclass
class TrainOutput:
    model: "JointABSAModel"
    tokenizer: object
    history: List[dict]


def train(train_records: Sequence[Record],
          dev_records: Optional[Sequence[Record]] = None,
          model_name: str = "bert-base-cased",
          cfg=None) -> TrainOutput:
    from torch.optim import AdamW
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup

    cfg = cfg or CFG.baseline
    set_seed(cfg.seed)
    dev = device()
    log.info("C0: training %s on %d examples (device=%s)", model_name, len(train_records), dev)

    tokenizer = load_tokenizer(model_name)
    model = JointABSAModel(model_name).to(dev)

    ds = ABSADataset(train_records, tokenizer, CFG.data.max_length)
    dl = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True,
                    collate_fn=lambda b: collate(b, tokenizer.pad_token_id))

    steps = len(dl) * cfg.epochs
    optim = AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    sched = get_linear_schedule_with_warmup(optim, int(steps * cfg.warmup_ratio), steps)

    history = []
    best_f1, best_state, best_epoch = -1.0, None, None
    for epoch in range(cfg.epochs):
        model.train()
        total = 0.0
        for batch in dl:
            batch = {k: v.to(dev) for k, v in batch.items()}
            out = model(**batch, polarity_loss_weight=cfg.polarity_loss_weight)
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            sched.step()
            optim.zero_grad()
            total += out["loss"].item()
        row = {"epoch": epoch + 1, "train_loss": total / max(len(dl), 1)}

        if dev_records:
            from .evaluate import score
            preds = predict(model, tokenizer, dev_records, cfg)
            sc = score([r.pairs for r in dev_records], preds)
            row.update({"dev_pair_f1": sc.pair_f1, "dev_ate_f1": sc.extraction_f1})
            # Keep the weights from the best dev epoch so far.
            # The test split is never looked at here.
            if sc.pair_f1 > best_f1:
                best_f1, best_epoch = sc.pair_f1, epoch + 1
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}
        history.append(row)
        log.info("  %s", row)

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(dev)
        log.info("C0: kept epoch %d (dev pair-F1 %.4f)", best_epoch, best_f1)
        for row in history:
            row["selected"] = (row["epoch"] == best_epoch)

    return TrainOutput(model=model, tokenizer=tokenizer, history=history)


@torch.no_grad()
def predict(model, tokenizer, records: Sequence[Record], cfg=None) -> List[List[Tuple[str, str]]]:
    cfg = cfg or CFG.baseline
    dev = device()
    model.eval()
    out: List[List[Tuple[str, str]]] = []

    for i in range(0, len(records), cfg.eval_batch_size):
        chunk = records[i:i + cfg.eval_batch_size]
        encs = [tokenizer(r.sentence, return_offsets_mapping=True,
                          truncation=True, max_length=CFG.data.max_length)
                for r in chunk]
        offsets = [e["offset_mapping"] for e in encs]
        batch = collate(
            [{k: v for k, v in e.items() if k != "offset_mapping"} |
             {"bio_labels": [PAD_LABEL] * len(e["input_ids"]),
              "pol_labels": [PAD_LABEL] * len(e["input_ids"])}
             for e in encs],
            tokenizer.pad_token_id,
        )
        batch = {k: v.to(dev) for k, v in batch.items()}
        res = model(input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    token_type_ids=batch.get("token_type_ids"))
        bio = res["bio_logits"].argmax(-1).cpu().tolist()
        pol = res["pol_logits"].argmax(-1).cpu().tolist()

        for r, off, b, p in zip(chunk, offsets, bio, pol):
            out.append(decode(r.sentence, off, b[:len(off)], p[:len(off)]))
    return out


def save(model, tokenizer, name: str) -> str:
    path = CKPT_DIR / name
    path.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path / "model.pt")
    tokenizer.save_pretrained(path)
    return str(path)


def load(model_name: str, name: str):
    from transformers import AutoTokenizer
    path = CKPT_DIR / name
    tokenizer = load_tokenizer(str(path))
    model = JointABSAModel(model_name)
    model.load_state_dict(torch.load(path / "model.pt", map_location="cpu"))
    return model.to(device()), tokenizer
