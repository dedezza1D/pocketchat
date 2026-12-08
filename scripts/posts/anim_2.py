"""Measured data for the Part 2 video post (before and after fine-tuning). Run from the pocketchat folder:

    PYTHONUTF8=1 uv run python scripts/posts/anim_2.py > evals/posts/anim_2.json

The same question, in the chat format, answered by the pretrained model (pretrain_final) and the fine-tuned one
(sft_reinit), with the settings of evals/ (temperature 0.7, top-p 0.9, repetition penalty 1.1, 200 tokens) and the
same seed for both. Also the share of the 30 eval questions whose answer ends with <|end|>, from evals/.
"""
import json

import torch

from pocketchat.chat_format import END, USER, prompt_ids
from pocketchat.checkpoint import load_model

Q = "How many legs does a spider have?"
SEED = 2
SET = dict(temperature=0.7, top_k=None, top_p=0.9, repetition_penalty=1.1)

pre, tok, _ = load_model("checkpoints/pretrain_final.pt", "cpu")
sft, _, _ = load_model("checkpoints/sft_reinit.pt", "cpu")
end_id, user_id = tok.special_tokens[END], tok.special_tokens[USER]
ids = prompt_ids(tok, [("user", Q)])


@torch.no_grad()
def answer(model):
    g = torch.Generator().manual_seed(SEED)
    out = model.generate(torch.tensor([ids]), 200, stop_ids={end_id, user_id}, generator=g, **SET)
    new = out[0, len(ids):].tolist()
    ended = bool(new) and new[-1] == end_id
    body = [t for t in new if t not in (end_id, user_id)]
    return {"pieces": [tok.decode([t]) for t in body], "ended": ended, "length": len(body)}


evals = {name: json.load(open(f"evals/{name}.json", encoding="utf-8"))["summary"]["ended"]
         for name in ("pretrain_baseline", "sft_reinit")}
print(json.dumps({"question": Q, "seed": SEED, "settings": SET, "before": answer(pre), "after": answer(sft),
                  "ended_share": {"before": round(100 * evals["pretrain_baseline"]), "after": round(100 * evals["sft_reinit"])}},
                 ensure_ascii=False))
