import sys
from pathlib import Path

import torch

# Ajoute la racine du projet au PYTHONPATH pour importer src.*
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.model import BigramLanguageModel
from src.tokenizer import CharTokenizer


def test_tokenizer_roundtrip():
    sample = "Bonjour le monde ! Les accents : éèêàç."
    tok = CharTokenizer(sample)
    assert tok.vocab_size == len(set(sample))
    encoded = tok.encode(sample)
    assert isinstance(encoded, list)
    assert tok.decode(encoded) == sample


def test_bigram_forward_shapes_and_loss():
    vocab_size = 20
    B, T = 3, 5
    model = BigramLanguageModel(vocab_size)
    idx = torch.randint(0, vocab_size, (B, T))
    targets = torch.randint(0, vocab_size, (B, T))

    logits_no_target, loss_no_target = model(idx)
    assert logits_no_target.shape == (B, T, vocab_size)
    assert loss_no_target is None

    logits, loss = model(idx, targets)
    assert logits.shape == (B * T, vocab_size)
    assert loss is not None
    assert loss.ndim == 0
    assert loss.item() > 0


def test_bigram_generate():
    vocab_size = 15
    B, T = 2, 4
    max_new_tokens = 10
    model = BigramLanguageModel(vocab_size)
    idx = torch.zeros((B, T), dtype=torch.long)

    out = model.generate(idx, max_new_tokens=max_new_tokens)
    assert out.shape == (B, T + max_new_tokens)
    assert (out >= 0).all() and (out < vocab_size).all()


if __name__ == "__main__":
    test_tokenizer_roundtrip()
    test_bigram_forward_shapes_and_loss()
    test_bigram_generate()
    print("Tous les tests de l'étape 0 (tokenizer + modèle) sont passés !")
