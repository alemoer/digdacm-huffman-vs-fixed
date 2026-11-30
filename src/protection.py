import numpy as np

HAMMING_SCHEME = "huffman_hamming"
VALID_SCHEMES = ("ascii", "huffman", "huffman_hamming", "huffman_markers")


def _check_scheme(scheme):
    """Fail loudly on a mistyped scheme label instead of silently skipping protection."""
    if scheme not in VALID_SCHEMES:
        raise ValueError(f"Unknown scheme {scheme!r}; expected one of {VALID_SCHEMES}")


# Generator matrix: rows = d1..d4, columns = codeword positions 1..7
_G = np.array([
    [1, 1, 1, 0, 0, 0, 0],   # d1 -> p1, p2, position 3
    [1, 0, 0, 1, 1, 0, 0],   # d2 -> p1, p3, position 5
    [0, 1, 0, 1, 0, 1, 0],   # d3 -> p2, p3, position 6
    [1, 1, 0, 1, 0, 0, 1],   # d4 -> p1, p2, p3, position 7
], dtype=np.int64)

# Parity-check matrix: row k = which positions parity k checks
_H = np.array([
    [1, 0, 1, 0, 1, 0, 1],   # s1: positions 1, 3, 5, 7
    [0, 1, 1, 0, 0, 1, 1],   # s2: positions 2, 3, 6, 7
    [0, 0, 0, 1, 1, 1, 1],   # s3: positions 4, 5, 6, 7
], dtype=np.int64)

_DATA_COLS = [2, 4, 5, 6]            # positions 3, 5, 6, 7 (0-based columns)
_SYNDROME_WEIGHTS = np.array([1, 2, 4], dtype=np.int64)


def protect(bits, scheme):
    _check_scheme(scheme)
    if scheme != HAMMING_SCHEME:
        return np.array(bits, dtype=np.uint8), 1       # new array

    bits = np.asarray(bits, dtype=np.uint8)
    pad = (-len(bits)) % 4
    if pad:
        bits = np.concatenate([bits, np.zeros(pad, dtype=np.uint8)])
    blocks = bits.reshape(-1, 4).astype(np.int64)
    coded = (blocks @ _G) % 2
    return coded.astype(np.uint8).ravel(), 4 / 7


def unprotect(bits, scheme, n_bits=None):
    _check_scheme(scheme)
    if scheme != HAMMING_SCHEME:
        return np.array(bits, dtype=np.uint8)           # new array

    bits = np.asarray(bits, dtype=np.uint8)
    n_full = (len(bits) // 7) * 7
    blocks = bits[:n_full].reshape(-1, 7).astype(np.int64)

    syndrome = ((blocks @ _H.T) % 2) @ _SYNDROME_WEIGHTS   # 0 = clean, 1..7 = position
    bad = np.nonzero(syndrome)[0]
    blocks[bad, syndrome[bad] - 1] ^= 1                      # flip the bit

    data = blocks[:, _DATA_COLS].astype(np.uint8).ravel()
    if n_bits is not None:
        data = data[:n_bits]
    return data


if __name__ == "__main__":
    import itertools
    import time

    def bits_of(s):
        return np.array([int(c) for c in s], dtype=np.uint8)

    # 1. worked example: 1011 -> 0110011
    out, rate = protect(bits_of("1011"), HAMMING_SCHEME)
    assert "".join(map(str, out)) == "0110011", out
    assert rate == 4 / 7

    # worked example: error at position 5 is corrected
    assert unprotect(bits_of("0110111"), HAMMING_SCHEME).tolist() == [1, 0, 1, 1]

    # 2. all 16 blocks: zero syndrome
    all_blocks = [np.array(b, dtype=np.uint8) for b in itertools.product([0, 1], repeat=4)]
    for d in all_blocks:
        cw, _ = protect(d, HAMMING_SCHEME)
        assert not ((cw.astype(np.int64) @ _H.T) % 2).any(), d

    # 3. all 16 x 7 = 112 single-error cases are corrected
    for d in all_blocks:
        cw, _ = protect(d, HAMMING_SCHEME)
        for pos in range(7):
            bad = cw.copy()
            bad[pos] ^= 1
            assert unprotect(bad, HAMMING_SCHEME, n_bits=4).tolist() == d.tolist()

    # 4. length check: 1001 -> 1004 -> 251 x 7 = 1757 bits, then back to 1001
    rng = np.random.default_rng(1)
    msg = rng.integers(0, 2, 1001, dtype=np.uint8)
    coded, _ = protect(msg, HAMMING_SCHEME)
    assert len(coded) == 251 * 7 == 1757
    assert np.array_equal(unprotect(coded, HAMMING_SCHEME, n_bits=1001), msg)
    assert len(unprotect(coded, HAMMING_SCHEME)) == 1004
    junk = np.concatenate([coded, bits_of("101")])
    assert np.array_equal(unprotect(junk, HAMMING_SCHEME, n_bits=1001), msg)

    # 5. other schemes: equal bits, codeRate = 1, and a NEW array (no aliasing)
    for scheme in ("ascii", "huffman", "huffman_markers"):
        out, rate = protect(msg, scheme)
        assert rate == 1 and np.array_equal(out, msg) and out is not msg
        assert out.dtype == np.uint8
        out[0] ^= 1
        assert not np.array_equal(out, msg)
        back = unprotect(msg, scheme)
        assert np.array_equal(back, msg) and back is not msg

    # inputs are never modified, Hamming included
    before = coded.copy()
    unprotect(coded, HAMMING_SCHEME, n_bits=1001)
    assert np.array_equal(coded, before)
    before = msg.copy()
    protect(msg, HAMMING_SCHEME)
    assert np.array_equal(msg, before)

    # unknown labels fail loudly in both functions
    for typo in ("huffman_hammig", "Huffman", "", "ASCII"):
        for fn in (protect, unprotect):
            try:
                fn(msg, typo)
                raise SystemExit(f"{typo!r} should have raised ValueError")
            except ValueError:
                pass

    # 6. two errors in one block are NEVER recovered: Hamming(7,4) is a perfect code,
    #    so the decoder flips a third bit and lands on a different codeword.
    #    Checked exhaustively: 16 blocks x 21 position pairs = 336 cases.
    n_cases = 0
    for d in all_blocks:
        cw, _ = protect(d, HAMMING_SCHEME)
        for i, j in itertools.combinations(range(7), 2):
            bad = cw.copy()
            bad[i] ^= 1
            bad[j] ^= 1
            res = unprotect(bad, HAMMING_SCHEME, n_bits=4)   # must not crash
            assert res.tolist() != d.tolist(), (d, i, j)
            n_cases += 1
    assert n_cases == 336

    # one random error per block over a large message is always corrected
    big = rng.integers(0, 2, 2_000_000, dtype=np.uint8)
    t0 = time.time()
    coded_big, _ = protect(big, HAMMING_SCHEME)
    n_blocks = len(coded_big) // 7
    flips = rng.integers(0, 7, n_blocks)
    coded_big[np.arange(n_blocks) * 7 + flips] ^= 1
    fixed = unprotect(coded_big, HAMMING_SCHEME, n_bits=len(big))
    assert np.array_equal(fixed, big)
    print(f"2e6-bit round trip with one error per block: {time.time() - t0:.2f} s")

    print("All protection tests passed.")