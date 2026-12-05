"""Cross-encoder: pretrained encoder + our own 1-logit head (plain PyTorch)."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer


class CrossEncoder(nn.Module):
    """Encodes "[CLS] claim [SEP] passage [SEP]" and scores P(passage supports claim)."""

    def __init__(self, backbone: str, dropout: float = 0.1, pretrained: bool = True, config=None):
        super().__init__()
        self.backbone_name = backbone
        if config is not None:  # explicit config, random init, no Hub access (used by tests)
            self.encoder = AutoModel.from_config(config)
        elif pretrained:
            self.encoder = AutoModel.from_pretrained(backbone)
        else:  # architecture only; weights come from a saved state_dict
            self.encoder = AutoModel.from_config(AutoConfig.from_pretrained(backbone))
        self.encoder.float()  # fp32 master weights; autocast handles mixed precision
        hidden = self.encoder.config.hidden_size
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, input_ids, attention_mask, token_type_ids=None) -> torch.Tensor:
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids
        h = self.encoder(**kwargs).last_hidden_state[:, 0]  # [CLS]
        return self.head(h).squeeze(-1)  # logits, shape (batch,)


def make_collate(tokenizer, max_len: int):
    def collate(batch):
        enc = tokenizer(
            [b["claim"] for b in batch],
            [b["evidence"] for b in batch],
            truncation="longest_first",
            max_length=max_len,
            padding=True,
            return_tensors="pt",
        )
        enc["labels"] = torch.tensor([float(b["label"]) for b in batch])
        return enc

    return collate


def save_checkpoint(model: CrossEncoder, out_dir: str | Path, max_len: int, extra: dict | None = None):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    state = {k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()}
    torch.save(state, out / "model.pt")
    meta = {"backbone": model.backbone_name, "max_len": max_len, **(extra or {})}
    (out / "config.json").write_text(json.dumps(meta, indent=2))


def load_checkpoint(ckpt_dir: str | Path, device: str = "cpu"):
    ckpt = Path(ckpt_dir)
    meta = json.loads((ckpt / "config.json").read_text())
    model = CrossEncoder(meta["backbone"], pretrained=False)
    state = torch.load(ckpt / "model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()})
    tok = AutoTokenizer.from_pretrained(meta["backbone"])
    return model.to(device).eval(), tok, meta


@torch.no_grad()
def predict_proba(model, tokenizer, pairs, max_len: int, device: str, batch_size: int = 64, amp: bool = True):
    """Return P(supported) for a list of (claim, evidence) pairs."""
    collate = make_collate(tokenizer, max_len)
    out = []
    for i in range(0, len(pairs), batch_size):
        chunk = [{"claim": c, "evidence": e, "label": 0} for c, e in pairs[i : i + batch_size]]
        enc = collate(chunk)
        enc.pop("labels")
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp and device == "cuda"):
            logits = model(**enc)
        out.append(torch.sigmoid(logits.float()).cpu())
    return torch.cat(out).numpy() if out else torch.empty(0).numpy()
