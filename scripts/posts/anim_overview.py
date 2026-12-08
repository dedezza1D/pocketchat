"""Measured data for the overview animation (Post 0). Run from the pocketchat folder:

    PYTHONUTF8=1 uv run python scripts/posts/anim_overview.py > evals/posts/anim_overview.json

- the prompt's tokens; the first 4 numbers of the embedding of " and"; the first 4 numbers of the sentence list
  (last position after the 8 blocks and the final norm)
- the attention of the last token over the sentence in every head, and the head where "hydrogen" gets the most
- scores (logits) and percentages for a few next words
- the tokens of a sampled continuation shown in Part 1 (temperature 0.8)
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
PROMPT = "Water is made of hydrogen and"
CONTINUATION = " oxygen. The mixture is then divided into two groups: the hydrogen and oxygen."

ids = tok.encode(PROMPT)
heads = []
with torch.no_grad():
    x = model.tok_emb(torch.tensor([ids]))
    emb_and = x[0, -1, :4].tolist()
    t = len(ids)
    mask = torch.triu(torch.ones(t, t, dtype=torch.bool), diagonal=1)
    for li, block in enumerate(model.blocks):
        a = block.attn
        h = block.norm1(x)
        q, k, _ = a.qkv(h).split(h.shape[-1], dim=2)
        q = q.view(1, t, a.n_head, a.head_dim).transpose(1, 2)
        k = k.view(1, t, a.n_head, a.head_dim).transpose(1, 2)
        q, k = apply_rope(q, model.rope_cos, model.rope_sin), apply_rope(k, model.rope_cos, model.rope_sin)
        w = torch.softmax(((q @ k.transpose(-1, -2)) / math.sqrt(a.head_dim)).masked_fill(mask, float("-inf")), -1)[0, :, -1, :]
        for hi in range(a.n_head):
            heads.append({"block": li + 1, "head": hi + 1, "weights": [round(100 * v, 1) for v in w[hi].tolist()]})
        x = block(x, model.rope_cos, model.rope_sin)
    hidden = model.norm(x)[0, -1]
    logits = model.head(model.norm(x))[0, -1].float()
probs = torch.softmax(logits, -1)
words = [" oxygen", " hydrogen", " carbon", " table"]
best_h = max(heads, key=lambda h: h["weights"][ids.index(tok.encode(" hydrogen")[0])])
print(json.dumps({
    "prompt": PROMPT,
    "tokens": [tok.decode([i]) for i in ids],
    "emb_and": [round(v, 3) for v in emb_and],
    "sentence_list": [round(v, 3) for v in hidden[:4].tolist()],
    "attention_head": best_h,
    "scores": [{"token": w.strip(), "score": round(float(logits[tok.encode(w)[0]]), 2),
                "pct": float(f"{100 * float(probs[tok.encode(w)[0]]):.4g}")} for w in words],
    "continuation": [tok.decode([i]) for i in tok.encode(CONTINUATION)],
}, ensure_ascii=False))
