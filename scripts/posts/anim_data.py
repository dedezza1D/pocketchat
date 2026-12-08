"""Measured data for the animated LinkedIn posts (CPU, read-only). Run from the pocketchat folder:

    PYTHONUTF8=1 uv run python scripts/posts/anim_data.py > evals/posts/anim_data.json

- temperature sweep: next-token percentages for TEMP_PROMPT from T=0.3 to T=2.5
- generation: the token pieces of the answers to GEN_QUESTION from evals/ (pretrained vs fine-tuned)
- forgetting: top next tokens for FORGET_PROMPT, before (pretrain_final) and after (sft_reinit) fine-tuning
"""
import json

import torch
import torch.nn.functional as F

from pocketchat.model import GPT, GPTConfig
from pocketchat.tokenizer import BPETokenizer

tok = BPETokenizer.load("data/tokenizer_full.json")
TEMP_PROMPT = "A triangle has three"
WORDS = [" sides", " parts", " points", " lines"]
GEN_QUESTION = "Write a short poem about the ocean."
FORGET_PROMPT = "The heart pumps"
FORGET_TOP = 4


def load(path):
    st = torch.load(path, map_location="cpu")
    m = GPT(GPTConfig(**st["config"])).eval()
    m.load_state_dict(st["model"])
    return m


@torch.no_grad()
def logits(model, text):
    out = model(torch.tensor([tok.encode(text)]))
    out = out[0] if isinstance(out, tuple) else out
    return out[0, -1].float()


def top(probs, k):
    p, i = probs.topk(k)
    return [{"token": tok.decode([int(j)]), "pct": round(100 * float(q), 2)} for q, j in zip(p, i)]


pre, sft = load("checkpoints/pretrain_final.pt"), load("checkpoints/sft_reinit.pt")
z = logits(pre, TEMP_PROMPT)
ids = {w: tok.encode(w)[0] for w in WORDS}
sweep = []
for k in range(0, 221):
    t = round(0.3 + k * 0.01, 2)
    p = F.softmax(z / t, -1)
    row = {"t": t, **{w.strip(): round(100 * float(p[ids[w]]), 3) for w in WORDS}}
    row["others"] = round(100 - sum(row[w.strip()] for w in WORDS), 3)
    sweep.append(row)

answers = {}
for name in ["pretrain_baseline", "sft_reinit"]:
    ev = json.load(open(f"evals/{name}.json", encoding="utf-8"))
    a = next(x for x in ev["answers"] if x["question"] == GEN_QUESTION)
    answers[name] = {"answer": a["answer"], "ended": a["ended"], "length": a["length"],
                     "pieces": [tok.decode([i]) for i in tok.encode(a["answer"])],
                     "settings": ev["summary"]["settings"]}

p_pre, p_sft = F.softmax(logits(pre, FORGET_PROMPT), -1), F.softmax(logits(sft, FORGET_PROMPT), -1)
forgetting = {"before": top(p_pre, FORGET_TOP), "after": top(p_sft, FORGET_TOP)}
union = []
for e in forgetting["before"] + forgetting["after"]:
    if e["token"] not in [u["token"] for u in union]:
        i = tok.encode(e["token"])[0]
        union.append({"token": e["token"], "before": round(100 * float(p_pre[i]), 2), "after": round(100 * float(p_sft[i]), 2)})
forgetting["both"] = union

print(json.dumps({"temp_prompt": TEMP_PROMPT, "gen_question": GEN_QUESTION, "forget_prompt": FORGET_PROMPT, "sweep": sweep, "answers": answers, "forgetting": forgetting}, ensure_ascii=False))
