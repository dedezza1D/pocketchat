"""Measured data for the Part 1A animation (the verb agrees with a word far back). Run from the pocketchat folder:

    PYTHONUTF8=1 uv run python scripts/posts/anim_1a.py > evals/posts/anim_1a.json

For three texts from section 1 of Part 1A ("The key(s) to the cabinet(s)"), on the pretrained model:
- the tokens;
- the chance of " is" and of " are" as the next token;
- the attention of the last token over the text in block 8, head 1: of the 64 heads, the one that puts
  the most weight on the subject ("key" or "keys") in all three texts.
"""
import json
import math

import torch

from pocketchat.model import GPT, GPTConfig, apply_rope
from pocketchat.tokenizer import BPETokenizer

tok = BPETokenizer.load("data/tokenizer_full.json")
st = torch.load("checkpoints/pretrain_final.pt", map_location="cpu")
model = GPT(GPTConfig(**st["config"])).eval()
model.load_state_dict(st["model"])
TEXTS = ["The key to the cabinet", "The keys to the cabinet", "The key to the cabinets"]
IS, ARE = tok.encode(" is")[0], tok.encode(" are")[0]
BLOCK, HEAD = 8, 1


@torch.no_grad()
def measure(text):
    ids = tok.encode(text)
    t = len(ids)
    mask = torch.triu(torch.ones(t, t, dtype=torch.bool), diagonal=1)
    x = model.tok_emb(torch.tensor([ids]))
    heads = []
    for block in model.blocks:
        a = block.attn
        h = block.norm1(x)
        q, k, _ = a.qkv(h).split(h.shape[-1], dim=2)
        q = q.view(1, t, a.n_head, a.head_dim).transpose(1, 2)
        k = k.view(1, t, a.n_head, a.head_dim).transpose(1, 2)
        q, k = apply_rope(q, model.rope_cos, model.rope_sin), apply_rope(k, model.rope_cos, model.rope_sin)
        w = torch.softmax(((q @ k.transpose(-1, -2)) / math.sqrt(a.head_dim)).masked_fill(mask, float("-inf")), -1)[0, :, -1, :]
        heads += [w[hi] for hi in range(a.n_head)]
        x = block(x, model.rope_cos, model.rope_sin)
    probs = torch.softmax(model.head(model.norm(x))[0, -1].float(), -1)
    return {
        "text": text,
        "tokens": [tok.decode([i]) for i in ids],
        "is_pct": round(100 * float(probs[IS]), 1),
        "are_pct": round(100 * float(probs[ARE]), 1),
        "head": [round(100 * float(v), 1) for v in heads[(BLOCK - 1) * 8 + (HEAD - 1)]],
    }


print(json.dumps({"block": BLOCK, "head": HEAD, "texts": [measure(t) for t in TEXTS]}, ensure_ascii=False))
