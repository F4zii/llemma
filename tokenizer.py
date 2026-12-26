from collections.abc import Iterable, Iterator

from cs336_basics.bpe_tokenizer import get_word_pairs
from cs336_basics.helpers import pre_tokenize
from cs336_basics.word import Word


class Tokenizer:
    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
    ):
        self.vocab = dict(vocab)
        # Longest first, so overlapping special tokens match the longer one
        self.special_tokens = sorted(special_tokens or [], key=len, reverse=True)

        # Give any special token missing from the vocab a new ID
        known_tokens = set(self.vocab.values())
        for token in self.special_tokens:
            if token.encode() not in known_tokens:
                self.vocab[max(self.vocab) + 1] = token.encode()

        # Built once, reused for every word
        self.token_to_id = {token: id for id, token in self.vocab.items()}
        self.ranks = {pair: rank for rank, pair in enumerate(merges)}
        self.cache: dict[Word, list[int]] = {}

    def encode(self, text: str) -> list[int]:
        ids = []
        for word in pre_tokenize(text, self.special_tokens):
            if word.is_special:
                ids.append(self.token_to_id[word[0]])
                continue
            if word not in self.cache:
                self.cache[word] = self._encode_word(word)
            ids.extend(self.cache[word])
        return ids

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        """Encode piece by piece (e.g. a file's lines) without loading it all."""
        for text in iterable:
            yield from self.encode(text)

    def decode(self, ids: list[int]) -> str:
        # Join the bytes first: one character can span several tokens
        data = b"".join(self.vocab[id] for id in ids)
        return data.decode("utf-8", errors="replace")

    def _encode_word(self, word: Word) -> list[int]:
        """b't', b'h', b'e', b'n'  ->  [id of b'the', id of b'n']"""
        while True:
            pairs = [pair for pair in get_word_pairs(word) if pair in self.ranks]
            if not pairs:
                break
            current_pair = min(pairs, key=lambda p: self.ranks[p])
            word = word.merge(current_pair)

        return [self.token_to_id[p] for p in word]