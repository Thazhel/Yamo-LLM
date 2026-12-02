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