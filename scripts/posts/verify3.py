"""Chance of " oxygen" and " hel" after three prompts that end in "hydrogen and".

    PYTHONUTF8=1 uv run python scripts/posts/verify3.py > evals/posts/verify3.txt
"""
import torch
from pocketchat.model import GPT, GPTConfig
from pocketchat.tokenizer import BPETokenizer

tok = BPETokenizer.load("data/tokenizer_full.json")
ckpt = torch.load("checkpoints/pretrain_final.pt", map_location="cpu")
model = GPT(GPTConfig(**ckpt["config"])).eval()
model.load_state_dict(ckpt["model"])
ox, hel = tok.encode(" oxygen")[0], tok.encode(" hel")[0]
with torch.no_grad():
    for p in [" hydrogen and", "Stars are made of hydrogen and", "Water is made of hydrogen and"]:
        pr = torch.softmax(model(torch.tensor([tok.encode(p)]))[0][0, -1].double(), -1)
        print(repr(p), f"oxygen {100*pr[ox].item():.4f}%  hel {100*pr[hel].item():.4f}%")
