import json
import re

class CharTokenizer:
    def __init__(self, text: str):
        unique_chars = set(text)
        sorted_chars = sorted(unique_chars)
        self.vocab_size = len(sorted_chars)
        self.stoi = {char: index for index, char in enumerate(sorted_chars)}
        self.itos = {index: char for index, char in enumerate(sorted_chars)}
    def encode(self, text: str) -> list[int]:
        return [self.stoi[char] for char in text]

    def decode(self, ids: list[int]) -> str: #ids = ID des tokens 
        return "".join([self.itos[i] for i in ids])


def _get_stats(ids:list[int]) -> dict[tuple[int, int], int]:
    counts = {}
    for pair in zip(ids, ids[1:]):
        counts[pair] = counts.get(pair, 0) + 1
    return counts
def _merge(ids:list[int], pair:tuple[int, int], idx:int) -> list[int]:
    new_ids = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
            new_ids.append(idx)
            i += 2
        else:
            new_ids.append(ids[i])
            i += 1
    return new_ids

SPECIAL_TOKENS = ["<|fin|>", "<|user|>", "<|assistant|>"]

class BPETokenizer:
    def __init__(self):
        self.special_tokens: dict[str, int] = {}
        self.merges: dict[tuple[int, int], int] = {}
        self.vocab: dict[int, bytes] = {i:bytes([i]) for i in range(256)}  # Initial vocabulary with single-byte tokens

    def train(self, text: str, vocab_size: int):
        ids = list(text.encode("utf-8"))
        num_merges = vocab_size - 256 - len(SPECIAL_TOKENS)
        for i in range(num_merges):
            stats = _get_stats(ids)
            if not stats:
                break
            best_pair = max(stats, key=stats.get)
            new_token_id = 256 + i
            self.merges[best_pair] = new_token_id
            self.vocab[new_token_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]
            ids = _merge(ids, best_pair, new_token_id)
        for tok in SPECIAL_TOKENS:
            idx = len(self.vocab)
            self.special_tokens[tok] = idx
            self.vocab[idx] = tok.encode("utf-8")


    def encode(self, text: str) -> list[int]:
        if not self.special_tokens:
            return self._encode_chunk(text)
        pattern = "(" + "|".join(re.escape(k) for k in self.special_tokens) + ")"
        chunks = re.split(pattern, text)
        ids = []
        for chunk in chunks:
            if not chunk:
                continue
            if chunk in self.special_tokens:
                ids.append(self.special_tokens[chunk])
            else:
                ids.extend(self._encode_chunk(chunk))
        return ids

    def save(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({
                "special_tokens": self.special_tokens,
                "merges": [[p0, p1, idx] for (p0, p1), idx in self.merges.items()]
                }, f, ensure_ascii=False, indent=2)
    @classmethod
    def load(cls, path: str):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        tok = cls()
        tok.merges = {(p0, p1): idx for p0, p1, idx in data["merges"]}
        tok.special_tokens = data["special_tokens"]
        for (p0, p1), idx in sorted(tok.merges.items(), key=lambda item: item[1]):
            tok.vocab[idx] = tok.vocab[p0] + tok.vocab[p1]

        for s_tok, idx in tok.special_tokens.items():
            tok.vocab[idx] = s_tok.encode("utf-8")

        return tok

    def decode(self, ids: list[int]) -> str:
        tokens = b"".join(self.vocab[i] for i in ids)
        return tokens.decode("utf-8", errors="replace")

    def _encode_chunk(self, text: str) -> list[int]:
        ids = list(text.encode("utf-8"))
        while len(ids) >= 2:
            stats = _get_stats(ids)
            if not stats:
                break
            pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            else:
                new_token_id = self.merges[pair]
                ids = _merge(ids, pair, new_token_id)
        return ids