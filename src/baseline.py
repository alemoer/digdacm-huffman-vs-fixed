from pathlib import Path

import numpy as np


def ascii_encode(text):
    data = text.encode("ascii")
    return np.unpackbits(np.frombuffer(data, dtype=np.uint8))


def ascii_decode(bits):
    bits = np.asarray(bits, dtype=np.uint8)
    # Intentional: ignore a trailing partial byte instead of raising, so a damaged
    # stream never crashes the decoder (same rule as decodeSource for Huffman).
    n_full = (len(bits) // 8) * 8
    data = np.packbits(bits[:n_full]).tobytes()
    return data.decode("latin-1")  # latin-1 maps every byte 0-255 to a character


if __name__ == "__main__":
    # single character
    a = ascii_encode("A")
    assert a.tolist() == [0, 1, 0, 0, 0, 0, 0, 1], a
    assert ascii_encode("AB").tolist() == [0,1,0,0,0,0,0,1, 0,1,0,0,0,0,1,0]

    # ABRACADABRA: 11 characters x 8 bits
    s = "ABRACADABRA"
    assert len(ascii_encode(s)) == 88

    # loopback on the short string and on the whole corpus
    assert ascii_decode(ascii_encode(s)) == s
    corpus_path = Path(__file__).resolve().parent.parent / "data" / "corpus.txt"
    corpus = corpus_path.read_text(encoding="ascii")
    bits = ascii_encode(corpus)
    assert len(bits) == 8 * len(corpus) == 32080, len(bits)
    assert ascii_decode(bits) == corpus

    # dtype, values, and failure on non-ASCII
    assert bits.dtype == np.uint8
    assert set(np.unique(bits).tolist()) <= {0, 1}
    try:
        ascii_encode("caf\u00e9")
        raise SystemExit("non-ASCII text should have raised an error")
    except ValueError:
        pass

    print("All baseline tests passed:", len(bits), "bits for the corpus")
