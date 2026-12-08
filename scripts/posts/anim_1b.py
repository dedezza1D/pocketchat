"""Measured data for the Part 1B temperature animation. Run from the pocketchat folder:

    PYTHONUTF8=1 uv run python scripts/posts/anim_1b.py > evals/posts/anim_1b.json

For "A triangle has three" on the pretrained model, at temperatures 0.5, 1 and 2:
- the chance that the next token is " sides";
- how many of 10 sampled next tokens are " sides" (fixed seed);
- 5 sampled continuations of 4 tokens each (fixed seed), as the model wrote them.
"""
import json

import torch
import torch.nn.functional as F

from pocketchat.checkpoint import load_model

PROMPT = "A triangle has three"
WORD = " sides"
TEMPS = [0.5, 1.0, 2.0]
SEED_WORDS, SEED_PHRASES = 7, 11
N_WORDS, N_PHRASES, PHRASE_TOKENS = 10, 5, 4

model, tok, _ = load_model("checkpoints/pretrain_final.pt", "cpu")
prompt_ids = tok.encode(PROMPT)
word_id = tok.encode(WORD)[0]


@torch.no_grad()
def probs(ids, t):
    logits, _ = model(torch.tensor([ids]))
    return F.softmax(logits[0, -1].float() / t, -1)


def continuation(t, g):
    ids = list(prompt_ids)
    for _ in range(PHRASE_TOKENS):
        ids.append(int(torch.multinomial(probs(ids, t), 1, generator=g)))
    return tok.decode(ids[len(prompt_ids):])


states = []
for t in TEMPS:
    p = probs(prompt_ids, t)
    g = torch.Generator().manual_seed(SEED_WORDS)
    first = [int(torch.multinomial(p, 1, generator=g)) for _ in range(N_WORDS)]
    g = torch.Generator().manual_seed(SEED_PHRASES)
    states.append({
        "t": t,
        "word_pct": round(100 * float(p[word_id]), 1),
        "word_hits": sum(i == word_id for i in first),
        "draws": N_WORDS,
        "phrases": [continuation(t, g) for _ in range(N_PHRASES)],
    })

print(json.dumps({"prompt": PROMPT, "word": WORD.strip(), "seeds": [SEED_WORDS, SEED_PHRASES], "states": states}, ensure_ascii=False))
