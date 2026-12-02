import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.tokenizer import BPETokenizer


def test_bpe_roundtrip_1000_texts():
    corpus_path = Path(__file__).resolve().parent.parent / "data" / "corpus.txt"
    text = corpus_path.read_text(encoding="utf-8")
    train_text = text[: int(0.9 * len(text))]

    tok = BPETokenizer()
    # Entraînement rapide (vocab 512) sur un extrait d'entraînement pour le test
    tok.train(train_text[:50_000], vocab_size=512)

    # 1 000 extraits variés (split de validation + cas limites)
    val_text = text[int(0.9 * len(text)) :]
    samples = [val_text[i * 80 : i * 80 + 80] for i in range(995)]
    samples += ["", "a", "éèêàçœ—«»", "Bonjour ! 12345 ?", "🚀🔥"]

    for s in samples:
        assert tok.decode(tok.encode(s)) == s, f"Échec roundtrip sur: {s!r}"


def test_bpe_compression_ratio():
    corpus_path = Path(__file__).resolve().parent.parent / "data" / "corpus.txt"
    text = corpus_path.read_text(encoding="utf-8")
    train_text = text[: int(0.9 * len(text))]
    val_text = text[int(0.9 * len(text)) :]

    tok = BPETokenizer()
    tok.train(train_text[:50_000], vocab_size=512)

    sample = val_text[:10_000]
    encoded = tok.encode(sample)
    ratio = len(sample) / len(encoded)
    print(f"Ratio de compression (vocab=512) : {ratio:.2f} caractères/token")
    assert ratio > 1.0


def test_bpe_special_tokens_and_save_load():
    tok = BPETokenizer()
    tok.train("Bonjour le monde ! Bonjour le soleil !", vocab_size=270)

    sample = "Bonjour<|fin|><|user|>Salut<|assistant|>Bonjour !"
    ids = tok.encode(sample)
    # Les tokens spéciaux doivent être encodés en un seul ID chacun
    assert tok.special_tokens["<|fin|>"] in ids
    assert tok.special_tokens["<|user|>"] in ids
    assert tok.special_tokens["<|assistant|>"] in ids
    assert tok.decode(ids) == sample

    tmp_path = Path(__file__).resolve().parent / "_tmp_tok.json"
    try:
        tok.save(str(tmp_path))
        loaded = BPETokenizer.load(str(tmp_path))
        assert loaded.encode(sample) == ids
        assert loaded.decode(ids) == sample
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


if __name__ == "__main__":
    test_bpe_roundtrip_1000_texts()
    test_bpe_compression_ratio()
    test_bpe_special_tokens_and_save_load()
    print("Tous les tests BPE sont passés !")
