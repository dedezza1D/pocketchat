import torch

from pocketchat.lora import LoRALinear, add_lora, merged_state_dict
from pocketchat.model import GPT, GPTConfig

CFG = GPTConfig(vocab_size=64, seq_len=16, n_layer=2, n_head=2, n_embd=32)


def tiny():
    torch.manual_seed(0)
    return GPT(CFG).eval()


def test_adapters_start_as_the_pretrained_model():
    model, x = tiny(), torch.randint(0, 64, (2, 10))
    before, _ = model(x)
    add_lora(model, rank=4, alpha=8)
    after, _ = model(x)
    assert torch.allclose(before, after)


def test_only_adapters_and_chosen_rows_get_gradients():
    model = tiny()
    params = add_lora(model, rank=4, alpha=8, trainable_rows=[5, 7])
    frozen = {id(p) for p in params}
    x = torch.randint(0, 64, (2, 10))
    _, loss = model(x, x)
    loss.backward()
    for name, p in model.named_parameters():
        if id(p) not in frozen:
            assert p.grad is None, name
    grad = model.tok_emb.weight.grad
    others = [i for i in range(64) if i not in (5, 7)]
    assert grad[others].abs().sum() == 0
    assert grad[[5, 7]].abs().sum() > 0


def test_merged_weights_reproduce_the_adapted_model():
    model = tiny()
    add_lora(model, rank=4, alpha=8)
    for module in model.modules():
        if isinstance(module, LoRALinear):
            torch.nn.init.normal_(module.B, std=0.05)
    x = torch.randint(0, 64, (2, 10))
    adapted, _ = model(x)

    plain = GPT(CFG).eval()
    plain.load_state_dict(merged_state_dict(model))
    merged, _ = plain(x)
    assert torch.allclose(adapted, merged, atol=1e-5)
