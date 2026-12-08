"""Measurements for Part 2, section 2: the chat tokens after pretraining, read-only.

Run from the pocketchat folder:
    PYTHONUTF8=1 uv run python scripts/posts/chat_tokens.py > evals/posts/chat_tokens.txt

- cosine similarity between the rows of <|user|>, <|assistant|> and <|end|> in the pretrained model
- the norm of those rows, against the mean norm of the ordinary token rows
- the probability of each of them as the next token after "Water is made of hydrogen and"
- how "<|assistant|>" typed as text is split into ordinary tokens
- how many fine-tuning conversations mention chemistry words (Part 2, section 6)
"""

import numpy as np
import torch

from pocketchat.model import GPT, GPTConfig
from pocketchat.tokenizer import BPETokenizer

tok = BPETokenizer.load("data/tokenizer_full.json")
state = torch.load("checkpoints/pretrain_final.pt", map_location="cpu")
model = GPT(GPTConfig(**state["config"])).eval()
model.load_state_dict(state["model"])

names = ("<|user|>", "<|assistant|>", "<|end|>")
ids = [tok.special_tokens[n] for n in names]
special = set(tok.special_tokens.values())
W = model.tok_emb.weight.detach()
rows = W[ids]
unit = rows / rows.norm(dim=1, keepdim=True)
cos = unit @ unit.T
normal = torch.tensor([i for i in range(W.shape[0]) if i not in special])
print("cosine between the chat-token rows:")
for i in range(3):
    print("  " + "  ".join(f"{cos[i, j].item():.4f}" for j in range(3)), names[i])
print("norms:", {n: round(rows[k].norm().item(), 3) for k, n in enumerate(names)},
      "| mean norm of ordinary rows:", round(W[normal].norm(dim=1).mean().item(), 3))

with torch.no_grad():
    logits, _ = model(torch.tensor([tok.encode("Water is made of hydrogen and")]))
p = torch.softmax(logits[0, -1].double(), -1)
for n, i in zip(names, ids):
    print(f"P({n} next | 'Water is made of hydrogen and') = {p[i].item():.3e} = {100 * p[i].item():.8f}%")
print(f"P(' table' next) = {100 * p[tok.encode(' table')[0]].item():.6f}%  (for comparison with Part 0)")

pieces = [tok.decode([t]) for t in tok.encode("<|assistant|>", allow_special=False)]
print("'<|assistant|>' typed as text ->", pieces)

d = np.load("data/sft/train.npz")
x, off = d["x"], d["offsets"]
texts = [tok.decode(x[off[i]:off[i + 1]].tolist()).lower() for i in range(len(off) - 1)]
print(f"fine-tuning train conversations: {len(texts)}")
for word in ("oxygen", "hydrogen", "chemical", "hydrogen and oxygen"):
    print(f"  containing '{word}': {sum(word in t for t in texts)}")
