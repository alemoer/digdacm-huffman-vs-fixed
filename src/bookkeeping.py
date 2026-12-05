import argparse
import csv
from fractions import Fraction
from pathlib import Path

try:                                    # imported as part of a package (src.bookkeeping)
    from .source_coder import (VALID_SCHEMES, HUFFMAN_SCHEMES, average_length, corpus_text,
                               encodeSource, entropy, get_default_codec)
    from .protection import protect
except ImportError:                     # run as a script or with src/ on sys.path
    from source_coder import (VALID_SCHEMES, HUFFMAN_SCHEMES, average_length, corpus_text,
                              encodeSource, entropy, get_default_codec)
    from protection import protect

CSV_PATH = Path(__file__).resolve().parent.parent / "results" / "compression_table.csv"


def source_numbers(text=None):
    """H, L and the best possible ratio 8/H for the corpus.

    `text` must be the corpus (the Huffman codebook is built from it).
    """
    text = corpus_text() if text is None else text
    if not text:
        raise ValueError("Empty text")
    H = entropy(text)
    L = average_length(get_default_codec().codes, text)
    return {
        "characters": len(text),
        "distinct": len(set(text)),
        "H": H,
        "L": L,
        "best_ratio": 8 / H,
        "bound_ok": H <= L < H + 1,
    }


def scheme_row(text, scheme):
    """Coded bits, ratio and code rate for one scheme. Raises ValueError on a wrong label."""
    if not text:
        raise ValueError("Empty text")
    bits = encodeSource(text, scheme)             # source-coded bits, before protect
    coded_bits = len(bits)
    protected, rate = protect(bits, scheme)       # only used for the code rate and the bits sent
    return {
        "scheme": scheme,
        "coded_bits": coded_bits,
        "bits_per_char": coded_bits / len(text),
        "ratio": 8 * len(text) / coded_bits,
        "code_rate": rate,
        "transmitted_bits": len(protected),
    }


def build_table(text=None):
    """One row per scheme, in the order of VALID_SCHEMES."""
    text = corpus_text() if text is None else text
    return [scheme_row(text, s) for s in VALID_SCHEMES]


def _rate_text(rate):
    return str(Fraction(rate).limit_denominator(100))


def print_report(src, rows):
    print(f"Corpus: {src['characters']:,} characters, {src['distinct']} distinct")
    print(f"H = {src['H']:.4f} bits/char   L = {src['L']:.4f} bits/char   "
          f"H <= L < H + 1: {'yes' if src['bound_ok'] else 'NO'}")
    print(f"Best possible ratio 8/H = {src['best_ratio']:.3f}")
    print()
    head = f"{'Scheme':<17}{'Coded bits':>11}{'Bits/char':>11}{'Ratio':>8}{'Code rate':>11}{'Sent bits':>11}"
    print(head)
    print("-" * len(head))
    for r in rows:
        print(f"{r['scheme']:<17}{r['coded_bits']:>11,}{r['bits_per_char']:>11.4f}{r['ratio']:>8.3f}"
              f"{_rate_text(r['code_rate']):>11}{r['transmitted_bits']:>11,}")
    print()
    print("Ratio = 8 x characters / coded bits before protect(). Markers included, Hamming parity excluded.")


def save_csv(rows, path=CSV_PATH):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="ascii") as f:
        w = csv.writer(f)
        w.writerow(["scheme", "coded_bits", "bits_per_char", "ratio", "code_rate", "transmitted_bits"])
        for r in rows:
            w.writerow([r["scheme"], r["coded_bits"], f"{r['bits_per_char']:.6f}",
                        f"{r['ratio']:.6f}", _rate_text(r["code_rate"]), r["transmitted_bits"]])
    return path


def _self_test(src, rows):
    by = {r["scheme"]: r for r in rows}
    assert list(by) == list(VALID_SCHEMES)
    n = src["characters"]
    assert n == 4010 and src["distinct"] == 59

    # source numbers
    assert round(src["H"], 4) == 4.4492
    assert round(src["L"], 4) == 4.4970
    assert round(src["best_ratio"], 3) == 1.798
    assert src["bound_ok"]

    # coded bits and ratios
    assert by["ascii"]["coded_bits"] == 8 * n == 32080
    assert round(by["ascii"]["ratio"], 3) == 1.000
    assert by["huffman"]["coded_bits"] == 18033
    assert round(by["huffman"]["ratio"], 3) == 1.779
    assert by["huffman_hamming"]["coded_bits"] == by["huffman"]["coded_bits"]    # parity excluded
    assert by["huffman_hamming"]["ratio"] == by["huffman"]["ratio"]
    assert by["huffman_markers"]["coded_bits"] == 19411
    assert round(by["huffman_markers"]["ratio"], 3) == 1.653
    assert by["huffman_markers"]["coded_bits"] - by["huffman"]["coded_bits"] == 1378   # flags + stuffed zeros
    assert abs(by["huffman"]["bits_per_char"] - src["L"]) < 1e-9                  # B / n equals L
    assert all(r["ratio"] <= src["best_ratio"] + 1e-12 or r["scheme"] == "ascii" for r in rows)

    # code rate and transmitted bits
    assert by["huffman_hamming"]["code_rate"] == 4 / 7
    assert all(by[s]["code_rate"] == 1 for s in ("ascii", "huffman", "huffman_markers"))
    assert by["huffman_hamming"]["transmitted_bits"] == -(-18033 // 4) * 7 == 31563
    assert all(by[s]["transmitted_bits"] == by[s]["coded_bits"]
               for s in ("ascii", "huffman", "huffman_markers"))

    # wrong label fails loudly
    for typo in ("huffman_hammig", "Huffman", ""):
        try:
            scheme_row(corpus_text(), typo)
            raise SystemExit(f"{typo!r} should have raised ValueError")
        except ValueError:
            pass
    assert set(HUFFMAN_SCHEMES) == set(VALID_SCHEMES) - {"ascii"}
    print("All bookkeeping tests passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compression table for the report")
    parser.add_argument("--csv", action="store_true", help="also save results/compression_table.csv")
    args = parser.parse_args()

    text = corpus_text()
    src, rows = source_numbers(text), build_table(text)
    print_report(src, rows)
    if args.csv:
        print(f"\nSaved {save_csv(rows)}")
    print()
    _self_test(src, rows)