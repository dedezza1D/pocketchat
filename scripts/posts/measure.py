"""Measurements on the pretrained checkpoint for the series' running example (CPU, read-only).

    PYTHONUTF8=1 uv run python scripts/posts/measure.py > evals/posts/measure.txt
"""
import math
import numpy as np
import torch
import torch.nn.functional as F
from pocketchat.model import GPT, GPTConfig, apply_rope
from pocketchat.tokenizer import BPETokenizer

torch.manual_seed(0)
tok = BPETokenizer.load("data/tokenizer_full.json")
ckpt = torch.load("checkpoints/pretrain_final.pt", map_location="cpu")
cfg = GPTConfig(**ckpt["config"])
model = GPT(cfg).eval()
model.load_state_dict(ckpt["model"])
E = model.tok_emb.weight.detach().float()

PROMPT = "Water is made of hydrogen and"


def piece(i):
    return tok.decode([i])


def single(word):
    ids = tok.encode(word)
    return ids[0] if len(ids) == 1 else None


@torch.no_grad()
def run(prompt):
    ids = tok.encode(prompt)
    x = model.tok_emb(torch.tensor([ids]))
    attn = []
    for block in model.blocks:
        a = block.attn
        h = block.norm1(x)
        b, t, c = h.shape
        q, k, v = a.qkv(h).split(c, dim=2)
        q = q.view(b, t, a.n_head, a.head_dim).transpose(1, 2)
        k = k.view(b, t, a.n_head, a.head_dim).transpose(1, 2)
        q, k = apply_rope(q, model.rope_cos, model.rope_sin), apply_rope(k, model.rope_cos, model.rope_sin)
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(a.head_dim)
        mask = torch.triu(torch.ones(t, t, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
        attn.append(torch.softmax(scores, dim=-1)[0, :, -1, :])  # (heads, t) for the last position
        x = block(x, model.rope_cos, model.rope_sin)
    hidden = model.norm(x)[0, -1].float()
    logits = model.head(model.norm(x))[0, -1].float()
    return ids, hidden, logits, attn


print("##### 1. PROMPT")
ids, hidden, logits, attn = run(PROMPT)
print("tokens:", [piece(i) for i in ids], ids)
probs = torch.softmax(logits, -1)
Z = torch.exp(logits.double()).sum().item()
print(f"Z = sum(exp(logit)) over {len(logits)} tokens = {Z:.2f}")
top = torch.topk(probs, 12)
for p, i in zip(top.values.tolist(), top.indices.tolist()):
    print(f"  {piece(i)!r:>14} id {i:5d} logit {logits[i].item():8.4f} exp {math.exp(logits[i].item()):10.2f} p {100*p:8.4f}%")
print("  check hidden·E == logit:", torch.allclose(E @ hidden, logits, atol=1e-3))
print("  rank/prob of other words:")
order = torch.argsort(logits, descending=True).tolist()
for w in [" chair", " table", " music", " Paris", " dog", " house", " money", " book", " car", " school", " river", " helium", " salt", " gold", " iron"]:
    i = single(w)
    if i is None:
        print(f"  {w!r:>14} not a single token: {[piece(j) for j in tok.encode(w)]}")
    else:
        print(f"  {w!r:>14} id {i:5d} logit {logits[i].item():8.4f} exp {math.exp(logits[i].item()):10.4f} p {100*probs[i].item():.6f}% rank {order.index(i)+1}")

print("\n##### 2. VARIATIONS")
for p in ["Stars are made of hydrogen and", "The Sun is made of hydrogen and", "Ammonia is made of hydrogen and",
          "Methane is made of hydrogen and", "Water is made of", "hydrogen and", " hydrogen and",
          "Table salt is made of sodium and", "Air is mostly made of nitrogen and", "Water is made of oxygen and"]:
    _, _, lg, _ = run(p)
    pr = torch.softmax(lg, -1)
    t5 = torch.topk(pr, 6)
    print(f"  {p!r}: " + ", ".join(f"{piece(i)!r} {100*v:.2f}%" for v, i in zip(t5.values.tolist(), t5.indices.tolist())))

print("\n##### 3. EMBEDDINGS")
words = [" oxygen", " hydrogen", " carbon", " nitrogen", " water", " chair", " table", " music", " dog", " book"]
wid = {w: single(w) for w in words if single(w) is not None}
print("hidden first 8:", [round(v, 3) for v in hidden[:8].tolist()], "norm", round(hidden.norm().item(), 3))
for w, i in wid.items():
    e = E[i]
    same = int(((e * hidden) > 0).sum())
    print(f"  {w!r:>11} first 8: {[round(v, 3) for v in e[:8].tolist()]} norm {e.norm().item():.3f} "
          f"dot(h) {float(e @ hidden):.4f} same-sign {same}/512 first4-partial {float((e[:4]*hidden[:4]).sum()):.4f}")
print("pairwise dot / cosine:")
ws = list(wid)
for a in ws:
    row = []
    for b in ws:
        d = float(E[wid[a]] @ E[wid[b]])
        c = float(F.cosine_similarity(E[wid[a]], E[wid[b]], dim=0))
        row.append(f"{d:6.2f}/{c:5.2f}")
    print(f"  {a!r:>11} " + " ".join(row))
print("   columns:", ws)
print("nearest tokens by cosine to ' oxygen':")
cos = F.cosine_similarity(E, E[wid[" oxygen"]][None, :], dim=1)
for v, i in zip(*torch.topk(cos, 12)):
    print(f"    {piece(int(i))!r} {float(v):.3f}")
print("mean norm of all rows:", float(E.norm(dim=1).mean()))

print("\n##### 4. TEMPERATURE")
for T in [0.5, 0.7, 1.0, 2.0]:
    pr = torch.softmax(logits / T, -1)
    line = ", ".join(f"{w!r} {100*pr[i].item():.4f}%" for w, i in wid.items() if w in (" oxygen", " hydrogen", " carbon", " nitrogen", " chair"))
    print(f"  T={T}: {line}")

print("\n##### 5. ATTENTION (last position over tokens)")
toks = [piece(i) for i in ids]
for li, a in enumerate(attn):
    for hi in range(a.shape[0]):
        w = a[hi].tolist()
        best = max(range(len(w)), key=lambda j: w[j])
        print(f"  block {li+1} head {hi+1}: " + " ".join(f"{toks[j].strip() or toks[j]!s}:{100*w[j]:.1f}" for j in range(len(w))) + f"  -> {toks[best]!r}")

print("\n##### 6. TOKENIZER")
for s in [PROMPT + " oxygen", "photosynthesis", "electromagnetic", "Austen", "lowest", "hydrogen", "Hydrogen", "oxygen", "helium", "unbelievable", "chlorophyll", "water", "Water"]:
    print(f"  {s!r} -> {[piece(i) for i in tok.encode(s)]}")
merges = sorted(tok.merges.items(), key=lambda kv: kv[1])
print("  first 12 merges:")
for (a, b), new in merges[:12]:
    print(f"    {piece(a)!r} + {piece(b)!r} -> {piece(new)!r} (id {new})")
print("  number of merges:", len(merges), "vocab:", tok.vocab_size)

print("\n##### 7. CORPUS COUNTS (train.bin)")
data = np.memmap("data/full/train.bin", dtype=np.uint16, mode="r")
h_id, and_id = single(" hydrogen"), single(" and")
print("ids:", h_id, and_id, "total tokens", len(data))
pos = np.flatnonzero(np.asarray(data[:-2]) == h_id)
pos = pos[np.asarray(data)[pos + 1] == and_id]
nxt = np.asarray(data)[pos + 2]
vals, counts = np.unique(nxt, return_counts=True)
total = counts.sum()
print(f"' hydrogen and' occurrences: {total}; ' hydrogen' occurrences: {int((np.asarray(data) == h_id).sum())}")
for j in np.argsort(-counts)[:15]:
    print(f"    {piece(int(vals[j]))!r:>12} {counts[j]:6d} {100*counts[j]/total:6.2f}%")
_, _, lg2, _ = run(" hydrogen and")
print("  (model with only ' hydrogen and' as context is in section 2)")

print("\n##### 8. SAMPLES")
for prompt in [PROMPT, "What is water made of?", "What is the capital of France?"]:
    for s in range(4):
        torch.manual_seed(100 + s)
        out = model.generate(torch.tensor([tok.encode(prompt)]), 30, 0.8, 50, {tok.special_tokens["<|endoftext|>"]})
        print(f"  [{prompt!r} seed {100+s}] {tok.decode(out[0].tolist())!r}")
