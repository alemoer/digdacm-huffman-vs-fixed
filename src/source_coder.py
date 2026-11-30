# source_coder.py
"""Source coder: static Huffman codebook, encodeSource / decodeSource, and
resynchronization markers with bit stuffing (scheme huffman_markers).

Call order in the link:  encodeSource -> protect -> channel -> unprotect -> decodeSource

Scheme labels (read as whole strings, never by prefix):
    ascii            fixed 8 bits per character (baseline.py)
    huffman          plain Huffman
    huffman_hamming  plain Huffman here; Hamming(7,4) is added/removed by protection.py only
    huffman_markers  Huffman + frames of N characters, 8-bit flags, bit stuffing

Marker stream layout (flags are shared between frames, as in HDLC):

    FLAG | frame 1 | FLAG | frame 2 | ... | FLAG | frame F | FLAG
    frame k = bit-stuffed Huffman code of characters (k-1)*N .. k*N-1

Bits are NumPy uint8 arrays of 0/1; text is a Python str. No function modifies
its input.
"""
import heapq
from collections import Counter
from math import log2
from pathlib import Path

import numpy as np

try:                                    # imported as part of a package (src.source_coder)
    from .baseline import ascii_encode, ascii_decode
except ImportError:                     # run as a script or with src/ on sys.path
    from baseline import ascii_encode, ascii_decode

VALID_SCHEMES = ("ascii", "huffman", "huffman_hamming", "huffman_markers")
HUFFMAN_SCHEMES = ("huffman", "huffman_hamming", "huffman_markers")

DEFAULT_N = 32                          # characters per frame
FLAG = "01111110"                       # frame delimiter
PAD_CHAR = "\x00"                       # fills a damaged frame that decoded short; never occurs in the corpus
CORPUS_PATH = Path(__file__).resolve().parent.parent / "data" / "corpus.txt"


def _check_scheme(scheme):
    """Fail loudly on a mistyped scheme label."""
    if scheme not in VALID_SCHEMES:
        raise ValueError(f"Unknown scheme {scheme!r}; expected one of {VALID_SCHEMES}")


# --------------------------------------------------------------------------
# Huffman codebook
# --------------------------------------------------------------------------
def build_codebook(text):
    """Return {char: bitstring}. Deterministic on every machine.

    Heap key = (frequency, smallest character code in the subtree). Two
    disjoint subtrees never share a smallest character, so keys are unique and
    ties are always resolved. The first node popped gets bit 0.
    """
    if not text:
        raise ValueError("Cannot build a Huffman codebook from empty text")
    heap = [(f, ord(c), c) for c, f in Counter(text).items()]
    heapq.heapify(heap)
    while len(heap) > 1:
        f0, m0, n0 = heapq.heappop(heap)        # first popped -> bit 0
        f1, m1, n1 = heapq.heappop(heap)        # second popped -> bit 1
        heapq.heappush(heap, (f0 + f1, min(m0, m1), (n0, n1)))
    root = heap[0][2]
    if isinstance(root, str):                   # one-symbol text: give it a 1-bit code
        return {root: "0"}
    codes, stack = {}, [(root, "")]
    while stack:
        node, prefix = stack.pop()
        if isinstance(node, str):
            codes[node] = prefix
        else:
            stack.append((node[0], prefix + "0"))
            stack.append((node[1], prefix + "1"))
    return codes


def entropy(text):
    """H = -sum p log2 p, in bits/char."""
    n = len(text)
    return -sum(c / n * log2(c / n) for c in Counter(text).values())


def average_length(codes, text):
    """L = sum p * len(code), in bits/char, measured on `text`."""
    n = len(text)
    return sum(c * len(codes[ch]) for ch, c in Counter(text).items()) / n


class HuffmanCodec:
    """Encoder and crash-proof decoder for one fixed codebook."""

    def __init__(self, codes):
        self.codes = dict(codes)
        # Decode tree. children[node] = [child0, child1]; None = no such branch,
        # positive = internal node index, negative = leaf, symbol index -(v+1).
        self._children = [[None, None]]
        self._symbols = []
        for ch, code in self.codes.items():
            node = 0
            for b in code[:-1]:
                bit = int(b)
                nxt = self._children[node][bit]
                if nxt is None:
                    self._children.append([None, None])
                    nxt = len(self._children) - 1
                    self._children[node][bit] = nxt
                node = nxt
            self._symbols.append(ch)
            self._children[node][int(code[-1])] = -len(self._symbols)

    def encode(self, text):
        """Text -> bit string ('0'/'1' characters). Raises ValueError on an unknown character."""
        try:
            return "".join([self.codes[c] for c in text])
        except KeyError as e:
            raise ValueError(f"Character {e.args[0]!r} is not in the Huffman codebook") from None

    def decode(self, bits):
        """Iterable of 0/1 -> text. Never raises on damaged input.

        An invalid branch (only possible when the code is incomplete) skips the
        bit and restarts at the root; a codeword cut off at the end is dropped.
        """
        children, symbols = self._children, self._symbols
        node, out = 0, []
        for b in bits:
            nxt = children[node][b]
            if nxt is None:
                node = 0
            elif nxt < 0:
                out.append(symbols[-nxt - 1])
                node = 0
            else:
                node = nxt
        return "".join(out)


_default_codec = None


def corpus_text():
    """Read data/corpus.txt in text mode (ASCII)."""
    with open(CORPUS_PATH, encoding="ascii") as f:
        return f.read()


def get_default_codec():
    """Codebook built once from the corpus; sender and receiver share it."""
    global _default_codec
    if _default_codec is None:
        _default_codec = HuffmanCodec(build_codebook(corpus_text()))
    return _default_codec


# --------------------------------------------------------------------------
# Bit helpers
# --------------------------------------------------------------------------
def _str_to_bits(s):
    if not s:
        return np.zeros(0, dtype=np.uint8)
    return np.frombuffer(s.encode("ascii"), dtype=np.uint8) - 48     # new, writable array


def _as_bits(bits):
    return (np.asarray(bits) != 0).astype(np.uint8)


def _check_n(N):
    if not isinstance(N, (int, np.integer)) or N < 1:
        raise ValueError(f"Frame size N must be a positive integer, got {N!r}")


# --------------------------------------------------------------------------
# Markers: framing, bit stuffing, resynchronization
# --------------------------------------------------------------------------
def _stuff(bitstr):
    """Insert a 0 after every five consecutive 1s (left to right, counter restarts after the 0)."""
    return bitstr.replace("11111", "111110")


def _encode_markers(text, N, codec):
    frames = [_stuff(codec.encode(text[i:i + N])) for i in range(0, len(text), N)]
    if not frames:
        return ""
    return FLAG + FLAG.join(frames) + FLAG


def _split_frames(bits):
    """Scan the stream: remove stuffed zeros, cut at flags. Returns a list of bit lists.

    A run of exactly six 1s followed by a 0 is a flag (its leading 0 is removed
    from the frame being built). A 0 after exactly five 1s is a stuffed bit.
    Runs of 7 or more 1s cannot occur in a clean stream; they stay in the frame
    as garbage, which the decoder truncates to N characters.
    Empty segments (before the first flag, between touching flags, after the
    last flag) carry no data and are dropped.
    """
    frames, buf, ones = [], [], 0
    for b in bits:
        if b:
            ones += 1
            buf.append(1)
        elif ones == 5:                 # stuffed zero
            ones = 0
        elif ones == 6:                 # flag
            del buf[-6:]
            if buf:
                buf.pop()               # the flag's leading 0
            if buf:
                frames.append(buf)
            buf, ones = [], 0
        else:
            ones = 0
            buf.append(0)
    if buf:
        frames.append(buf)              # bits after the last flag (final flag damaged)
    return frames


def _decode_markers(bits, N, codec):
    """Decode each frame separately. Every frame except the last is padded with
    PAD_CHAR or truncated to exactly N characters, so a damaged frame cannot
    shift the frames after it. The last frame is only truncated, because the
    text length is not a multiple of N in general and the decoder is not told
    the length."""
    frames = _split_frames(bits)
    parts = []
    for k, seg in enumerate(frames):
        s = codec.decode(seg)[:N]
        if k < len(frames) - 1:
            s = s.ljust(N, PAD_CHAR)
        parts.append(s)
    return "".join(parts)


# --------------------------------------------------------------------------
# Public interface
# --------------------------------------------------------------------------
def encodeSource(text, scheme, N=DEFAULT_N, codec=None):
    """text -> uint8 bit array. N (characters per frame) is used only by huffman_markers.

    Raises ValueError on an unknown scheme or a character missing from the
    codebook (UnicodeEncodeError, a ValueError subclass, for non-ASCII in ascii).
    """
    _check_scheme(scheme)
    if scheme == "ascii":
        return ascii_encode(text)
    codec = codec or get_default_codec()
    if scheme == "huffman_markers":
        _check_n(N)
        return _str_to_bits(_encode_markers(text, N, codec))
    return _str_to_bits(codec.encode(text))


def decodeSource(bits, scheme, N=DEFAULT_N, codec=None):
    """uint8 bit array -> text. Never crashes on a damaged stream."""
    _check_scheme(scheme)
    if scheme == "ascii":
        return ascii_decode(bits)
    codec = codec or get_default_codec()
    bits = _as_bits(bits).tolist()
    if scheme == "huffman_markers":
        _check_n(N)
        return _decode_markers(bits, N, codec)
    return codec.decode(bits)


# --------------------------------------------------------------------------
# Self-test:  python src/source_coder.py
# --------------------------------------------------------------------------
if __name__ == "__main__":
    # 1. Codebook on ABRACADABRA (hand calculation in the proposal)
    toy = "ABRACADABRA"
    codes = build_codebook(toy)
    assert codes == {"A": "0", "R": "10", "B": "110", "C": "1110", "D": "1111"}, codes
    H, L = entropy(toy), average_length(codes, toy)
    assert abs(H - 2.0404) < 5e-5 and abs(L - 23 / 11) < 1e-12 and round(L, 4) == 2.0909
    assert H <= L < H + 1
    assert build_codebook("aaaa") == {"a": "0"}                      # one-symbol edge case

    # 2. H <= L < H + 1 and prefix-free on the real corpus
    corpus = corpus_text()
    codec = get_default_codec()
    H, L = entropy(corpus), average_length(codec.codes, corpus)
    assert H <= L < H + 1, (H, L)
    cs = sorted(codec.codes.values())
    assert not any(b.startswith(a) for a, b in zip(cs, cs[1:])), "codebook is not prefix-free"
    assert build_codebook(corpus) == codec.codes                     # deterministic

    # 3. No-noise loopback, every scheme, on the toy text and the whole corpus
    toy_codec = HuffmanCodec(codes)                                  # the corpus has no capital B
    for scheme in VALID_SCHEMES:
        for text, cdc in ((toy, toy_codec), (corpus, None), ("x", None)):
            bits = encodeSource(text, scheme, codec=cdc)
            assert bits.dtype == np.uint8 and set(np.unique(bits).tolist()) <= {0, 1}
            assert decodeSource(bits, scheme, codec=cdc) == text, (scheme, text[:10])
    for N in (1, 5, 7, 32, 100, 4010, 10_000):                       # frame sizes, incl. N > len(text)
        assert decodeSource(encodeSource(corpus, "huffman_markers", N), "huffman_markers", N) == corpus, N
    for scheme in VALID_SCHEMES:                                     # empty text
        assert decodeSource(encodeSource("", scheme), scheme) == ""

    # 4. Encoder errors: unknown scheme, character missing from the codebook
    for fn, arg in ((encodeSource, "abc"), (decodeSource, np.zeros(8, dtype=np.uint8))):
        for typo in ("Huffman", "huffman_hammig", "", "huffman_marker", "ascii "):
            try:
                fn(arg, typo)
                raise SystemExit(f"{typo!r} should have raised ValueError")
            except ValueError:
                pass
    for scheme in HUFFMAN_SCHEMES:
        try:
            encodeSource("Alice \u00e9", scheme)
            raise SystemExit("character outside the codebook should have raised")
        except ValueError:
            pass
    try:
        encodeSource("Alice $", "huffman")                           # ASCII, but '$' is not in the corpus
        raise SystemExit("'$' should have raised")
    except ValueError:
        pass

    # 5. Decoder never crashes: random bits, truncated streams, empty input, all schemes
    rng = np.random.default_rng(0)
    for scheme in VALID_SCHEMES:
        for n in (0, 1, 7, 8, 9, 100, 5000):
            junk = rng.integers(0, 2, n, dtype=np.uint8)
            assert isinstance(decodeSource(junk, scheme), str)
        full = encodeSource(corpus, scheme)
        for cut in (1, 3, 17, 1001):
            assert isinstance(decodeSource(full[:-cut], scheme), str)
        assert isinstance(decodeSource(np.ones(500, dtype=np.uint8), scheme), str)
        assert isinstance(decodeSource(np.zeros(500, dtype=np.uint8), scheme), str)
    # mid-codeword end: the cut-off codeword is dropped, the rest survives
    b = encodeSource("ABRACADABRA", "huffman", codec=HuffmanCodec(codes))
    assert decodeSource(b[:-1], "huffman", codec=HuffmanCodec(codes)) == "ABRACADABR"
    # invalid code (incomplete code): skipped, no crash
    inc = HuffmanCodec({"a": "0"})
    assert inc.decode([1, 1, 0, 1, 0]) == "aa"

    # 6. Inputs are never modified; outputs are new arrays
    bits = encodeSource(corpus, "huffman_markers")
    before = bits.copy()
    out = decodeSource(bits, "huffman_markers")
    assert np.array_equal(bits, before)

    # 7. Marker scheme: bit stuffing
    assert _stuff("1111110") == "11111010"
    assert _stuff("1111111111") == "11111011111" + "0"
    assert _stuff("0111110") == "01111100"
    only_ones = HuffmanCodec({"a": "0", "b": "1"})                   # forces long runs of 1s
    t = "b" * 40 + "a" + "b" * 7 + "ab" * 3
    s = encodeSource(t, "huffman_markers", 16, codec=only_ones)
    assert decodeSource(s, "huffman_markers", 16, codec=only_ones) == t
    payload_stream = "".join(map(str, s.tolist()))
    # inside the stream, the flag must appear only at frame boundaries
    n_frames = -(-len(t) // 16)
    assert payload_stream.count(FLAG) == n_frames + 1, payload_stream.count(FLAG)
    assert "1111111" not in payload_stream

    # 8. Marker scheme: layout and overhead on the real corpus
    n_frames = -(-len(corpus) // DEFAULT_N)
    plain = len(encodeSource(corpus, "huffman"))
    marked = len(encodeSource(corpus, "huffman_markers"))
    stuffed_extra = marked - plain - 8 * (n_frames + 1)
    assert stuffed_extra >= 0
    ms = "".join(map(str, encodeSource(corpus, "huffman_markers").tolist()))
    assert ms.startswith(FLAG) and ms.endswith(FLAG)
    assert ms.count(FLAG) == n_frames + 1

    # 9. One flipped bit: decoding resumes at the next marker.
    #    Flip every single bit of the stream and compare frame by frame.
    #    Flips inside a flag can merge two frames, and a payload flip can fake a flag and
    #    split a frame; the frame count is then off by one and the frames after it shift
    #    by one position (the markers carry no sequence numbers). Both are counted below.
    stream = encodeSource(corpus, "huffman_markers")
    frames_true = [corpus[i:i + DEFAULT_N] for i in range(0, len(corpus), DEFAULT_N)]
    flag_bits, pos, spans = set(), 0, []
    for fr in frames_true:                              # bit positions of the true flags
        flag_bits.update(range(pos, pos + 8))
        n_pay = len(encodeSource(fr, "huffman_markers")) - 16
        spans.append((pos + 8, pos + 8 + n_pay))        # payload bits of this frame
        pos += 8 + n_pay
    flag_bits.update(range(pos, pos + 8))
    assert pos + 8 == len(stream)
    tot = {"flag": 0, "payload": 0}
    ok = {"flag": 0, "payload": 0}
    for pos in range(len(stream)):
        rx = stream.copy()
        rx[pos] ^= 1
        text = decodeSource(rx, "huffman_markers")
        kind = "flag" if pos in flag_bits else "payload"
        tot[kind] += 1
        if len(text) == len(corpus):                    # frame count preserved
            bad = [k for k in range(len(frames_true))
                   if text[k * DEFAULT_N:(k + 1) * DEFAULT_N] != frames_true[k]]
            ok[kind] += len(bad) <= 1                   # damage confined to one frame
    for kind in ("payload", "flag"):
        print(f"flips in {kind:7s}: {tot[kind]:6d} tried, "
              f"{ok[kind]:6d} ({100 * ok[kind] / tot[kind]:.1f} %) confined to one frame, "
              f"alignment kept")
    assert ok["payload"] / tot["payload"] > 0.95

    # one flip in the middle of frame 10: the other 125 frames come out exactly right
    lo, hi = spans[9]
    start = (lo + hi) // 2 - 20
    mid = stream.copy()
    mid[start + 20] ^= 1
    text = decodeSource(mid, "huffman_markers")
    wrong = [k for k in range(len(frames_true))
             if text[k * DEFAULT_N:(k + 1) * DEFAULT_N] != frames_true[k]]
    assert len(text) == len(corpus) and len(wrong) <= 1, wrong

    # without markers the same flip can ruin everything after it
    plain_bits = encodeSource(corpus, "huffman")
    pb = plain_bits.copy()
    pb[1000] ^= 1
    pt = decodeSource(pb, "huffman")
    first_bad = next((i for i, (x, y) in enumerate(zip(pt, corpus)) if x != y), len(corpus))
    n_bad_after = sum(x != y for x, y in zip(pt[first_bad:], corpus[first_bad:]))
    print(f"plain Huffman, flip at bit 1000: first wrong char {first_bad}, "
          f"{n_bad_after} of the next {len(corpus) - first_bad} chars differ")

    # 10. Summary numbers (for bookkeeping.py)
    print(f"H = {entropy(corpus):.4f} bits/char, L = {average_length(codec.codes, corpus):.4f} bits/char")
    print(f"bits: ascii {8 * len(corpus)}, huffman {plain}, huffman_markers {marked} "
          f"({n_frames + 1} flags = {8 * (n_frames + 1)} bits, {stuffed_extra} stuffed bits)")
    print(f"compression ratio: huffman {8 * len(corpus) / plain:.4f}, "
          f"huffman_markers {8 * len(corpus) / marked:.4f}")
    print("All source_coder tests passed.")