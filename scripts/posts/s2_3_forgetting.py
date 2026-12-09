"""Measured data for Season 2, Part 3 (forgetting less with replay and LoRA). Run from the pocketchat folder:

    PYTHONUTF8=1 uv run python scripts/posts/s2_3_forgetting.py > evals/posts/s2_3_forgetting.json

Read from evals/forget/results.txt (perplexity on the pretraining validation set) and evals/next_token.txt (the chance
of " blood" after "The heart pumps"), for the pretrained model, the published chat model and the runs in
evals/forget. Nothing is run again.
"""
import json
import re

GROUPS = [
    ("normal fine-tuning", ["sft_reinit", "base_s1", "base_s2"]),
    ("10% replay", ["replay10", "replay10_s1", "replay10_s2"]),
    ("30% replay", ["replay30"]),
    ("LoRA", ["lora16"]),
]


def perplexities():
    text = open("evals/forget/results.txt", encoding="utf-8").read()
    pre, pub = re.search(r"pretrained model: ([\d.]+); published chat model \(seed 1337\): ([\d.]+)", text).groups()
    ppl = {"pretrain_final": float(pre), "sft_reinit": float(pub)}
    for name, value in re.findall(r"checkpoints/forget/(\w+)\.pt: .*? perplexity ([\d.]+)", text):
        ppl[name] = float(value)
    return ppl


def blood():
    text = open("evals/next_token.txt", encoding="utf-8").read()
    block = text.split('## "The heart pumps" -> " blood"')[1].split("##")[0]
    return {name: float(value) for name, value in re.findall(r"checkpoints/(?:forget/)?(\w+)\.pt\s+([\d.]+)%", block)}


ppl, chance = perplexities(), blood()
runs = {name: {"perplexity": ppl[name], "rise": round(ppl[name] - ppl["pretrain_final"], 2), "blood": chance[name]}
        for _, names in GROUPS for name in names}
print(json.dumps({"prompt": "The heart pumps", "word": " blood",
                  "pretrained": {"perplexity": ppl["pretrain_final"], "blood": chance["pretrain_final"]},
                  "groups": [{"label": label, "runs": [runs[n] for n in names]} for label, names in GROUPS]},
                 ensure_ascii=False, indent=1))
