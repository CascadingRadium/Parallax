from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

BASE = "Alibaba-NLP/gte-reranker-modernbert-base"
MAX_TOKENS = 378
BATCH = 16


class CrossWalker(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.tok = AutoTokenizer.from_pretrained(BASE)
        self.enc = AutoModel.from_pretrained(BASE)
        d = self.enc.config.hidden_size
        self.s = nn.Parameter(torch.empty(d).uniform_(-0.1, 0.1))
        self.g = nn.Parameter(torch.tensor(1.0))
        self.rw = nn.Linear(2 * d, d)
        self.eos = nn.Parameter(torch.empty(d).uniform_(-0.1, 0.1))
        self.norm = nn.LayerNorm(d)
        self.bias = nn.Parameter(torch.zeros(1))
        nn.init.normal_(self.rw.weight, std=0.02)
        nn.init.zeros_(self.rw.bias)

    def encode(self, question: str, texts: list[str]) -> torch.Tensor:
        out = []
        for i in range(0, len(texts), BATCH):
            batch = self.tok(
                [question] * len(texts[i : i + BATCH]),
                texts[i : i + BATCH],
                truncation=True,
                max_length=MAX_TOKENS,
                padding=True,
                return_tensors="pt",
            ).to(self.s.device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out.append(self.enc(**batch).last_hidden_state[:, 0].float())
        return torch.cat(out)

    def start(self) -> torch.Tensor:
        return self.g * F.normalize(self.s, dim=0)

    def step(self, h: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return self.g * F.normalize(self.rw(torch.cat([h, w])), dim=0)

    def logits(self, h: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return w @ h + self.bias

    def eoe(self) -> torch.Tensor:
        return self.norm(self.eos)
