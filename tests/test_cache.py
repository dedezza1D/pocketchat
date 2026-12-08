import pytest
import torch

from pocketchat.model import GPT, GPTConfig, KVCache

CFG = GPTConfig(vocab_size=64, seq_len=16, n_layer=2, n_head=2, n_embd=32)


def small_model():
    torch.manual_seed(0)
    return GPT(CFG).eval()


def test_cached_logits_match_a_full_pass():
    model = small_model()
    ids = torch.randint(0, CFG.vocab_size, (1, 12))
    full, _ = model(ids)
    cache = KVCache(CFG)
    first, _ = model(ids[:, :5], cache=cache)
    steps = [model(ids[:, i : i + 1], cache=cache)[0] for i in range(5, 12)]
    torch.testing.assert_close(torch.cat([first, *steps], dim=1), full, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("kw", [dict(temperature=1.0, top_k=1),
                                dict(temperature=0.9, top_k=None, top_p=0.9, repetition_penalty=1.1)])
def test_generate_gives_the_same_tokens_with_and_without_the_cache(kw):
    model = small_model()
    prompt = torch.randint(0, CFG.vocab_size, (1, 6))
    # 30 new tokens go past the 16-token window, where the cache is refilled
    runs = [model.generate(prompt, 30, generator=torch.Generator().manual_seed(1), use_cache=c, **kw)
            for c in (False, True)]
    assert torch.equal(*runs)


def test_a_filled_cache_takes_one_token_at_a_time():
    model = small_model()
    cache = KVCache(CFG)
    model(torch.zeros((1, 4), dtype=torch.long), cache=cache)
    with pytest.raises(ValueError):
        model(torch.zeros((1, 2), dtype=torch.long), cache=cache)
