"""Demo: one flipped bit breaks Huffman but not ASCII, on the text ABRACADABRA.

Run from the repo root:
    python demo_abracadabra.py
    python demo_abracadabra.py --huffman-bit 1 --ascii-bit 20

Uses the toy codebook built from ABRACADABRA itself (the project corpus has no
capital B), exactly as the self-test in src/source_coder.py does.
Only public functions of the project are called, and nothing is written to disk.
"""
import argparse

import numpy as np
from rapidfuzz.distance import Levenshtein

from src.source_coder import HuffmanCodec, build_codebook, decodeSource, encodeSource

TEXT = "ABRACADABRA"


def bitstring(bits, flip=None):
    """'0101...' with the flipped position shown as [x]."""
    out = []
    for i, b in enumerate(bits.tolist()):
        out.append(f"[{b}]" if i == flip else str(b))
    return "".join(out)


def flip_bit(bits, pos):
    bad = bits.copy()
    bad[pos] ^= 1
    return bad


def damage(sent, received):
    """(edit distance, positions that differ when the two texts are lined up)."""
    edits = Levenshtein.distance(sent, received)
    lined_up = sum(a != b for a, b in zip(sent, received)) + abs(len(sent) - len(received))
    return edits, lined_up


def show(title, scheme, bits, pos, codec=None):
    rx_bits = flip_bit(bits, pos)
    out = decodeSource(rx_bits, scheme, codec=codec)
    edits, lined_up = damage(TEXT, out)
    print(f"{title}")
    print(f"  sent bits    : {bitstring(bits)}  ({len(bits)} bits)")
    print(f"  flip bit #{pos:<3d}: {bitstring(rx_bits, flip=pos)}")
    print(f"  sent text    : {TEXT}")
    print(f"  received text: {out!r}  ({len(out)} characters)")
    print(f"  edit distance (CER) = {edits} ({edits / len(TEXT):.2f}), "
          f"positions that differ when lined up = {lined_up} of {len(TEXT)}\n")
    return lined_up


def average_over_all_flips(scheme, bits, codec=None):
    edits, lined = [], []
    for pos in range(len(bits)):
        out = decodeSource(flip_bit(bits, pos), scheme, codec=codec)
        e, l = damage(TEXT, out)
        edits.append(e)
        lined.append(l)
    return float(np.mean(edits)), int(np.max(edits)), float(np.mean(lined)), int(np.max(lined))


def main():
    ap = argparse.ArgumentParser(description="One bit flip: ASCII vs Huffman")
    ap.add_argument("--huffman-bit", type=int, default=1, help="bit index to flip in the Huffman stream (0-based)")
    ap.add_argument("--ascii-bit", type=int, default=20, help="bit index to flip in the ASCII stream (0-based)")
    args = ap.parse_args()

    codec = HuffmanCodec(build_codebook(TEXT))
    print("Huffman codebook for ABRACADABRA:", dict(sorted(codec.codes.items())), "\n")

    ascii_bits = encodeSource(TEXT, "ascii")
    huff_bits = encodeSource(TEXT, "huffman", codec=codec)
    assert 0 <= args.ascii_bit < len(ascii_bits) and 0 <= args.huffman_bit < len(huff_bits)

    print(f"Compression: ASCII {len(ascii_bits)} bits, Huffman {len(huff_bits)} bits "
          f"(ratio {len(ascii_bits) / len(huff_bits):.2f})\n")

    a = show("ASCII (fixed 8 bits per character)", "ascii", ascii_bits, args.ascii_bit)
    h = show("Huffman (variable-length codewords)", "huffman", huff_bits, args.huffman_bit, codec)

    ea, ema, la, lma = average_over_all_flips("ascii", ascii_bits)
    eh, emh, lh, lmh = average_over_all_flips("huffman", huff_bits, codec)
    print("Averaged over every possible single flip:")
    print(f"  ASCII  : edit distance mean {ea:.2f} (worst {ema}); "
          f"positions that differ mean {la:.2f} (worst {lma})")
    print(f"  Huffman: edit distance mean {eh:.2f} (worst {emh}); "
          f"positions that differ mean {lh:.2f} (worst {lmh})")
    print("\nCompression saves bits, but one flipped bit shifts the codeword boundaries "
          "and the decoder misreads what follows.")
    if h <= a:
        print("(Note: this particular flip did not break Huffman more than ASCII; "
              "try another --huffman-bit.)")


if __name__ == "__main__":
    main()