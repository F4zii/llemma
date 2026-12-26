from cs336_basics.tokenizer import Tokenizer

merges = [(b"t", b"h"), (b"h", b"e"), (b"th", b"e")]
vocab = {i: bytes([i]) for i in range(256)}
for a, b in merges:
    vocab[len(vocab)] = a + b

tok = Tokenizer(vocab, merges)
for text in ["then", "hen"]:
    ids = tok.encode(text)
    print(text, ids, [tok.vocab[i] for i in ids], tok.decode(ids))