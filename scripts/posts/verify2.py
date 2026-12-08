"""More checks for the posts: how words split into tokens, chances and ranks after "Water is made of hydrogen and", temperature.

    PYTHONUTF8=1 uv run python scripts/posts/verify2.py > evals/posts/verify2.txt
"""
import math
import torch
from pocketchat.model import GPT, GPTConfig
from pocketchat.tokenizer import BPETokenizer

tok = BPETokenizer.load("data/tokenizer_full.json")
ckpt = torch.load("checkpoints/pretrain_final.pt", map_location="cpu")
model = GPT(GPTConfig(**ckpt["config"])).eval()
model.load_state_dict(ckpt["model"])
for s in [" Water", " water", "water", "Water", " photosynthesis", " helium", " lowest", " unbelievable", " hydrides",
          " oxygen", " hydrogen", "Water is made of hydrogen and oxygen."]:
    print(repr(s), [tok.decode([i]) for i in tok.encode(s)])
with torch.no_grad():
    lg = model(torch.tensor([tok.encode("Water is made of hydrogen and")]))[0][0, -1].double()
p = torch.softmax(lg, -1)
order = torch.argsort(p, descending=True).tolist()
for w in [" hyd", " hel", " oxygen", " table"]:
    i = tok.encode(w)[0]
    print(repr(w), repr(tok.decode([i])), f"{100*p[i].item():.6f}% rank {order.index(i)+1} loss {-math.log(p[i].item()):.3f}")
print("ln 8192 =", math.log(8192), " special tokens:", tok.special_tokens)
for T in [0.5, 1.0, 2.0]:
    q = torch.softmax(lg / T, -1)
    print(T, "top:", repr(tok.decode([int(q.argmax())])), [round(100 * q[tok.encode(w)[0]].item(), 2) for w in [" oxygen", " hydrogen", " carbon", " nitrogen"]])
