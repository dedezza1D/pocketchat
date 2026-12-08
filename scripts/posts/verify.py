"""Extra checks for the numbers quoted in the rewritten posts (CPU, read-only).

    PYTHONUTF8=1 uv run python scripts/posts/verify.py > evals/posts/verify.txt
"""
import math
import numpy as np
import torch
from pocketchat.model import GPT, GPTConfig, apply_rope
from pocketchat.tokenizer import BPETokenizer

tok = BPETokenizer.load("data/tokenizer_full.json")
ckpt = torch.load("checkpoints/pretrain_final.pt", map_location="cpu")
model = GPT(GPTConfig(**ckpt["config"])).eval()
model.load_state_dict(ckpt["model"])
E = model.tok_emb.weight.detach().float()
one = lambda w: (lambda ids: ids[0] if len(ids) == 1 else None)(tok.encode(w))

# --- corpus counts after " hydrogen and"
data = np.asarray(np.memmap("data/full/train.bin", dtype=np.uint16, mode="r"))
h_id, and_id = one(" hydrogen"), one(" and")
pos = np.flatnonzero(data[:-2] == h_id)
pos = pos[data[pos + 1] == and_id]
nxt = data[pos + 2]
print("total ' hydrogen and':", len(nxt))
for w in [" oxygen", " carbon", " nitrogen", " table", " hel", " water", " hydrogen"]:
    print(f"  next {w!r}: {int((nxt == one(w)).sum())}")
hel = pos[nxt == one(" hel")]
ium = tok.encode(" helium")
print("  ' hel' followed by 'ium':", int((data[hel + 3] == ium[1]).sum()), "of", len(hel))
# full sentence occurrences
seq = tok.encode(" is made of hydrogen and")
m = np.flatnonzero(data[: -len(seq)] == seq[0])
for k in range(1, len(seq)):
    m = m[data[m + k] == seq[k]]
print("' is made of hydrogen and' occurrences:", len(m), [tok.decode(data[i - 2 : i + 7].tolist()) for i in m[:8]])

# --- softmax table
with torch.no_grad():
    ids = tok.encode("Water is made of hydrogen and")
    logits, _ = model(torch.tensor([ids]))
    lg = logits[0, -1].double()
Z = torch.exp(lg).sum().item()
shown = [" oxygen", " hydrogen", " carbon", " nitrogen", " table"]
tot = 0.0
for w in shown:
    e = math.exp(lg[one(w)].item())
    tot += e
    print(f"  {w!r}: nota {lg[one(w)].item():.4f} exp {e:.4f} pct {100*e/Z:.6f}")
print(f"  Z {Z:.2f}; others exp {Z - tot:.2f} pct {100*(Z-tot)/Z:.4f}; count others {len(lg) - len(shown)}")
print("  ratio oxygen/hydrogen:", math.exp(lg[one(' oxygen')].item() - lg[one(' hydrogen')].item()),
      "note diff", lg[one(' oxygen')].item() - lg[one(' hydrogen')].item())
print("  uniform pct:", 100 / 8192, " params in table:", 8192 * 512)
order = torch.argsort(lg, descending=True).tolist()
print("  rank of table:", order.index(one(" table")) + 1, " tokens with p>=1%:", int((torch.softmax(lg, -1) >= 0.01).sum()))
print("  cumulative top-5 pct:", 100 * torch.softmax(lg, -1)[order[:5]].sum().item())

# --- sign agreement between word lists
for a, b in [(" oxygen", " nitrogen"), (" oxygen", " hydrogen"), (" oxygen", " carbon"), (" oxygen", " table"), (" oxygen", " book")]:
    ea, eb = E[one(a)], E[one(b)]
    print(f"  {a}·{b}: dot {float(ea @ eb):.4f} same-sign {int(((ea * eb) > 0).sum())}/512")
for w in [" oxygen", " nitrogen", " table"]:
    print(f"  {w!r} first 4: {[round(v, 3) for v in E[one(w)][:4].tolist()]}")

# --- attention head counts (last position)
with torch.no_grad():
    x = model.tok_emb(torch.tensor([ids]))
    count = {}
    for block in model.blocks:
        a = block.attn
        h = block.norm1(x)
        b, t, c = h.shape
        q, k, _ = a.qkv(h).split(c, dim=2)
        q = apply_rope(q.view(b, t, a.n_head, a.head_dim).transpose(1, 2), model.rope_cos, model.rope_sin)
        k = apply_rope(k.view(b, t, a.n_head, a.head_dim).transpose(1, 2), model.rope_cos, model.rope_sin)
        s = (q @ k.transpose(-1, -2)) / math.sqrt(a.head_dim)
        s = s.masked_fill(torch.triu(torch.ones(t, t, dtype=torch.bool), 1), float("-inf"))
        w = torch.softmax(s, -1)[0, :, -1, :]
        for j in w.argmax(-1).tolist():
            count[tok.decode([ids[j]])] = count.get(tok.decode([ids[j]]), 0) + 1
        x = block(x, model.rope_cos, model.rope_sin)
print("heads by most-attended token:", count, "total", sum(count.values()))

# --- miniature (lists of two numbers)
def soft(v):
    e = [math.exp(a) for a in v]
    return [a / sum(e) for a in e]
f = [0.5, 0.5]
L = {"oxygen": [0.2, -0.1], "carbon": [-0.3, 0.2], "table": [0.1, 0.3]}
def notes():
    return {w: f[0] * v[0] + f[1] * v[1] for w, v in L.items()}
def show(tag):
    n = notes(); p = soft(list(n.values()))
    print(tag, {w: (round(n[w], 3), round(100 * pp, 1), [round(a, 3) for a in L[w]]) for w, pp in zip(n, p)})
    return dict(zip(n, p))
p = show("mini start")
for right in ["oxygen", "carbon"]:
    for w in L:
        m = (1 - p[w]) if w == right else -p[w]
        L[w] = [L[w][0] + m * f[0], L[w][1] + m * f[1]]
    p = show(f"mini after '{right}'")
print("attention mini:", [round(100 * a, 1) for a in soft([1, 0.5, 0])],
      [round(soft([1, .5, 0])[0] * 1 + soft([1, .5, 0])[1] * .5, 3), round(soft([1, .5, 0])[1] * .2, 3)])
print("partials oxygen:", [round(a * b, 4) for a, b in zip([2.324, -1.347, 0.371, 2.043], [-0.012, -0.022, 0.053, 0.054])])
print("partials table:", [round(a * b, 4) for a, b in zip([2.324, -1.347, 0.371, 2.043], [-0.066, -0.052, -0.005, -0.063])])
print("perplexities:", [round(math.exp(v), 1) for v in [9.10, 4.58, 4.08, 3.66, 3.54, 3.36, 3.24, 3.2429]])
