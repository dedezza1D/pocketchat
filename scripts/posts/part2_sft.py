"""Measurements for Part 2 (chat fine-tuning), read-only.

Run from the pocketchat folder:
    PYTHONUTF8=1 uv run python scripts/posts/part2_sft.py > evals/posts/part2_sft.json

Compares the pretrained model with the two fine-tuned checkpoints:
- answers to "What is water made of?" in chat format (3 seeds, eval sampling settings)
- probability of " oxygen" after "Water/Stars are made of hydrogen and", as plain text and in chat format
- probability of <|end|> right after a complete answer
- chat-eval summaries and fine-tuning validation losses
"""

import json

import torch
import torch.nn.functional as F

from pocketchat.chat_format import END, USER, prompt_ids
from pocketchat.model import GPT, GPTConfig
from pocketchat.tokenizer import BPETokenizer

tok = BPETokenizer.load("data/tokenizer_full.json")
END_ID, USER_ID, ASSIST_ID = (tok.special_tokens[k] for k in (END, USER, "<|assistant|>"))
OXYGEN = tok.encode(" oxygen")
assert len(OXYGEN) == 1, OXYGEN
OXYGEN = OXYGEN[0]

CKPTS = {
    "pretrain": "checkpoints/pretrain_final.pt",
    "sft_keep": "checkpoints/sft_keep.pt",
    "sft_reinit": "checkpoints/sft_reinit.pt",
}


def load(path):
    st = torch.load(path, map_location="cpu")
    m = GPT(GPTConfig(**st["config"])).eval()
    m.load_state_dict(st["model"])
    return m


@torch.no_grad()
def next_prob(model, ids, target):
    logits, _ = model(torch.tensor([ids]))
    return F.softmax(logits[0, -1].float(), -1)[target].item()


def chat_prefix(question, answer_start):
    return prompt_ids(tok, [("user", question)]) + tok.encode(answer_start, allow_special=False)


out = {}
for name, path in CKPTS.items():
    model = load(path)
    r = {}
    for subject in ("Water", "Stars"):
        r[f"p_oxygen_text_{subject}"] = next_prob(model, tok.encode(f"{subject} are made of hydrogen and" if subject == "Stars" else f"{subject} is made of hydrogen and"), OXYGEN)
    r["p_oxygen_chat_Water"] = next_prob(model, chat_prefix("What is water made of?", "Water is made of hydrogen and"), OXYGEN)
    r["p_end_after_answer"] = next_prob(model, chat_prefix("What is water made of?", "Water is made of hydrogen and oxygen."), END_ID)

    answers = []
    for seed in (1, 2, 3):
        g = torch.Generator().manual_seed(seed)
        prompt = torch.tensor([prompt_ids(tok, [("user", "What is water made of?")])])
        res = model.generate(prompt, 120, 0.7, top_k=None, stop_ids={END_ID, USER_ID}, top_p=0.9,
                             repetition_penalty=1.1, generator=g)
        new = res[0, prompt.shape[1]:].tolist()
        answers.append({"seed": seed, "ended": bool(new) and new[-1] == END_ID,
                        "text": tok.decode([t for t in new if t not in (END_ID, USER_ID)]).strip()})
    r["answers_water_question"] = answers
    out[name] = r

for name in ("pretrain_baseline", "sft_keep", "sft_reinit"):
    out.setdefault("evals", {})[name] = json.load(open(f"evals/{name}.json", encoding="utf-8"))["summary"]
for v in ("keep", "reinit"):
    log = json.load(open(f"checkpoints/sft_{v}.log.json"))
    best = min(log, key=lambda e: e["val_loss"])
    out.setdefault("sft_val_loss", {})[v] = {"start": log[0]["val_loss"], "best": best["val_loss"],
                                             "best_step": best["step"], "last": log[-1]["val_loss"]}
out["sft_data"] = json.load(open("data/sft/stats.json"))

print(json.dumps(out, indent=1, ensure_ascii=False))
