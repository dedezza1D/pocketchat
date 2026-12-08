"""Cosine between the chat-token embedding rows and their norm against ordinary rows (README, Findings).

    uv run python scripts/chat_token_rows.py --ckpt checkpoints/pretrain_final.pt > evals/chat_token_rows.txt
"""

import argparse

import torch

from pocketchat.chat_format import ASSISTANT, END, USER
from pocketchat.checkpoint import load_model


def row_stats(W: torch.Tensor, special_ids: set[int], chat_ids: list[int]):
    """Cosine matrix of the chat rows, their norms, and the mean norm of the rows that are not special tokens."""
    rows = W[chat_ids]
    unit = rows / rows.norm(dim=1, keepdim=True)
    normal = [i for i in range(W.shape[0]) if i not in special_ids]
    return unit @ unit.T, rows.norm(dim=1), W[normal].norm(dim=1).mean()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/pretrain_final.pt")
    args = ap.parse_args()
    model, tok, _ = load_model(args.ckpt, "cpu")
    names = [USER, ASSISTANT, END]
    ids = [tok.special_tokens[n] for n in names]
    cos, norms, mean_norm = row_stats(model.tok_emb.weight.detach().float(), set(tok.special_tokens.values()), ids)
    print(f"{args.ckpt}: cosine between the chat-token rows")
    for name, row in zip(names, cos.tolist()):
        print("  " + "  ".join(f"{c:.4f}" for c in row) + f"  {name}")
    print("norms: " + ", ".join(f"{n} {v:.3f}" for n, v in zip(names, norms.tolist()))
          + f" | mean norm of ordinary rows {mean_norm:.3f}")


if __name__ == "__main__":
    main()
