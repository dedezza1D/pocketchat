"""Examples for the Part 2 edition, measured on pocketchat. Run from the pocketchat folder:

    PYTHONUTF8=1 uv run python scripts/posts/part2_examples.py > evals/posts/part2_examples.json

- continuations of a question by the pretrained model, as plain text (no chat tokens);
- answers to the same question in the chat format, before (pretrain_final) and after (sft_reinit) fine-tuning;
- the chance of <|end|> right after a correct answer, before and after;
- the chance of a word after a few sentence beginnings, before and after (forgetting), and how many training
  conversations contain that word.
Sampling uses the settings of evals/ (temperature 0.7, top-p 0.9, repetition penalty 1.1), seeds 1 to 3.
"""
import json
import re

import numpy as np
import torch
import torch.nn.functional as F

from pocketchat.chat_format import ASSISTANT, END, USER, encode_conversation, prompt_ids
from pocketchat.checkpoint import load_model

Q = "How many legs does a spider have?"
A = "A spider has eight legs."
FORGET = [("The heart pumps", " blood"), ("Blood is pumped through the body by the", " heart"),
          ("The lungs fill with", " air"), ("Plants make their food from", " sunlight")]
SET = dict(temperature=0.7, top_k=None, top_p=0.9, repetition_penalty=1.1)

pre, tok, _ = load_model("checkpoints/pretrain_final.pt", "cpu")
sft, _, _ = load_model("checkpoints/sft_reinit.pt", "cpu")
end_id, user_id = tok.special_tokens[END], tok.special_tokens[USER]


@torch.no_grad()
def sample(model, ids, seed, max_new, stop=None):
    g = torch.Generator().manual_seed(seed)
    out = model.generate(torch.tensor([ids]), max_new, stop_ids=stop, generator=g, **SET)
    new = out[0, len(ids):].tolist()
    return new


@torch.no_grad()
def next_prob(model, ids, token_id):
    logits, _ = model(torch.tensor([ids]))
    return 100 * float(F.softmax(logits[0, -1].float(), -1)[token_id])


plain = [tok.decode(sample(pre, tok.encode(Q), s, 40)) for s in (1, 2, 3)]
chat_ids = prompt_ids(tok, [("user", Q)])
chat_pre = [tok.decode([t for t in sample(pre, chat_ids, s, 40, {end_id, user_id}) if t not in (end_id, user_id)]) for s in (1, 2, 3)]
chat_sft = []
for s in (1, 2, 3):
    new = sample(sft, chat_ids, s, 200, {end_id, user_id})
    chat_sft.append({"answer": tok.decode([t for t in new if t not in (end_id, user_id)]), "ended": bool(new) and new[-1] == end_id})

ids, _ = encode_conversation(tok, [("user", Q)])
ids = ids + [tok.special_tokens[ASSISTANT]] + tok.encode(A)
end_chance = {"before": round(next_prob(pre, ids, end_id), 2), "after": round(next_prob(sft, ids, end_id), 2)}

d = np.load("data/sft/train.npz")
x, off = d["x"], d["offsets"]
convs = [tok.decode(x[off[i]:off[i + 1]].tolist()) for i in range(len(off) - 1)]
forgetting = []
for text, word in FORGET:
    wid = tok.encode(word)[0]
    forgetting.append({"text": text, "word": word.strip(),
                       "before": round(next_prob(pre, tok.encode(text), wid), 1),
                       "after": round(next_prob(sft, tok.encode(text), wid), 1),
                       "conversations_with_word": sum(1 for c in convs if re.search(rf"\b{word.strip()}\b", c, re.I))})

print(json.dumps({"question": Q, "answer": A, "settings": SET, "plain_continuations": plain,
                  "chat_before": chat_pre, "chat_after": chat_sft, "end_chance": end_chance,
                  "training_conversations": len(convs), "forgetting": forgetting}, ensure_ascii=False, indent=1))
