import re
from pathlib import Path

import numpy as np

from tokenizer import BPETokenizer


def main():
    root = Path(__file__).resolve().parent.parent
    corpus_path = root / "data" / "corpus.txt"
    text = corpus_path.read_text(encoding="utf-8")

    # Découpe par chapitres (documents) en conservant le titre de chaque chapitre
    docs = [d.strip() for d in re.split(r"\n(?=[IVXLCDM]+\n)", text) if d.strip()]
    n_train = max(1, int(0.9 * len(docs)))
    train_docs = docs[:n_train]
    val_docs = docs[n_train:]

    print(f"Documents : {len(docs)} au total ({len(train_docs)} train, {len(val_docs)} val)")

    # Entraînement du tokenizer UNIQUEMENT sur le split d'entraînement
    vocab_size = 1024
    tok = BPETokenizer()
    train_text_raw = "\n\n".join(train_docs)
    print(f"Entraînement BPE (vocab_size={vocab_size}) sur {len(train_text_raw):,} caractères...")
    tok.train(train_text_raw, vocab_size=vocab_size)
    tok.save(str(root / "data" / "tokenizer.json"))

    eot_id = tok.special_tokens["<|fin|>"]

    def encode_docs(doc_list: list[str]) -> np.ndarray:
        ids: list[int] = []
        for doc in doc_list:
            ids.extend(tok.encode(doc))
            ids.append(eot_id)
        return np.array(ids, dtype=np.uint16)

    train_ids = encode_docs(train_docs)
    val_ids = encode_docs(val_docs)

    train_ids.tofile(root / "data" / "train.bin")
    val_ids.tofile(root / "data" / "val.bin")

    print(f"Tokens train : {len(train_ids):,} -> data/train.bin")
    print(f"Tokens val   : {len(val_ids):,} -> data/val.bin")


if __name__ == "__main__":
    main()
