import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.model import GPT, CausalSelfAttention


def test_causal_attention_shapes():
    B, T, C, n_head, block_size = 3, 5, 12, 2, 8
    attn = CausalSelfAttention(d_model=C, n_head=n_head, block_size=block_size)
    x = torch.randn(B, T, C)
    out = attn(x)
    assert out.shape == (B, T, C), f"Attendu {(B, T, C)}, reçu {out.shape}"


def test_causal_attention_no_future_leak():
    torch.manual_seed(42)
    B, T, C, n_head, block_size = 2, 6, 12, 3, 8
    attn = CausalSelfAttention(d_model=C, n_head=n_head, block_size=block_size)
    attn.eval()

    x1 = torch.randn(B, T, C)
    x2 = x1.clone()
    # On modifie uniquement le dernier token (position future pour 0..T-2)
    x2[:, -1, :] += 100.0

    out1 = attn(x1)
    out2 = attn(x2)

    assert torch.allclose(out1[:, :-1, :], out2[:, :-1, :], atol=1e-6), (
        "Fuite du futur détectée : modifier le dernier token a changé les sorties précédentes !"
    )
    assert not torch.allclose(out1[:, -1, :], out2[:, -1, :], atol=1e-6)


def test_gpt_shapes_and_initial_loss():
    torch.manual_seed(42)
    vocab_size, block_size, n_layer, n_head, d_model = 1024, 16, 2, 4, 32
    model = GPT(vocab_size, block_size, n_layer, n_head, d_model)
    B, T = 3, 7
    idx = torch.randint(0, vocab_size, (B, T))
    targets = torch.randint(0, vocab_size, (B, T))

    logits, loss = model(idx, targets)
    assert logits.shape == (B, T, vocab_size)
    expected_loss = math.log(vocab_size)
    print(f"Loss initiale GPT : {loss.item():.4f} (attendu ~ ln({vocab_size}) = {expected_loss:.4f})")
    assert abs(loss.item() - expected_loss) < 0.5


def test_gpt_causality():
    torch.manual_seed(42)
    model = GPT(vocab_size=64, block_size=12, n_layer=2, n_head=2, d_model=16)
    model.eval()

    idx1 = torch.randint(0, 64, (2, 8))
    idx2 = idx1.clone()
    idx2[:, -1] = (idx2[:, -1] + 1) % 64

    logits1, _ = model(idx1)
    logits2, _ = model(idx2)
    assert torch.allclose(logits1[:, :-1, :], logits2[:, :-1, :], atol=1e-5)


def test_gpt_overfit_minibatch():
    torch.manual_seed(42)
    model = GPT(vocab_size=64, block_size=16, n_layer=2, n_head=4, d_model=32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)

    x = torch.randint(0, 64, (8, 16))
    y = torch.randint(0, 64, (8, 16))

    for _ in range(200):
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    print(f"Loss après sur-apprentissage d'un mini-batch (200 pas) : {loss.item():.4f}")
    assert loss.item() < 0.05


if __name__ == "__main__":
    test_causal_attention_shapes()
    test_causal_attention_no_future_leak()
    test_gpt_shapes_and_initial_loss()
    test_gpt_causality()
    test_gpt_overfit_minibatch()
    print("Tous les tests de l'étape 3 (Transformer complet) sont passés !")
