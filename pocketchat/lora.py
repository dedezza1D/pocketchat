"""Low-rank adapters (LoRA) for fine-tuning with the pretrained weights frozen.

Each linear layer of the blocks gets two small matrices, A (rank x in) and B (out x rank), and computes
W x + scale * B A x. B starts at zero, so the adapted model starts identical to the pretrained one.
merged_state_dict() folds the adapters back into the weights, so the saved checkpoint is an ordinary GPT.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from pocketchat.model import GPT

TARGETS = ("attn.qkv", "attn.proj", "mlp.gate", "mlp.up", "mlp.down")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        self.A = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (x @ self.A.t() @ self.B.t()) * self.scale

    def merged_weight(self) -> torch.Tensor:
        return self.base.weight + self.scale * (self.B @ self.A)


def add_lora(model: GPT, rank: int, alpha: float, trainable_rows: list[int] | None = None) -> list[nn.Parameter]:
    """Freeze the model, wrap the block linears with adapters and return the parameters to train.

    trainable_rows: token-embedding rows that stay trainable (for tokens the pretrained model never saw).
    The embedding is tied to the output head, so these rows also set the score of those tokens.
    """
    for p in model.parameters():
        p.requires_grad_(False)
    params = []
    for block in model.blocks:
        for path in TARGETS:
            owner_name, attr = path.split(".")
            owner = getattr(block, owner_name)
            wrapped = LoRALinear(getattr(owner, attr), rank, alpha)
            setattr(owner, attr, wrapped)
            params += [wrapped.A, wrapped.B]
    if trainable_rows:
        emb = model.tok_emb.weight
        emb.requires_grad_(True)
        mask = torch.zeros(emb.shape[0], 1, device=emb.device, dtype=emb.dtype)
        mask[trainable_rows] = 1
        emb.register_hook(lambda g: g * mask)
        params.append(emb)
    return params


def merged_state_dict(model: GPT) -> dict[str, torch.Tensor]:
    """State dict of an ordinary GPT, with every adapter folded into its base weight."""
    out = {}
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            out[f"{name}.weight"] = module.merged_weight().detach().clone()
    for key, value in model.state_dict().items():
        if ".base." in key or key.endswith(".A") or key.endswith(".B"):
            continue
        out[key] = value
    return out
