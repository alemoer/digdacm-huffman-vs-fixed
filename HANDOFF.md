# Handoff notes (Angeline)

Read this before you start coding. It covers what is already done and how to call my functions.

Workflow: each person edits only their own files, and runs `git pull` before starting.

## 1. Status

Done and tested:
- `data/corpus.txt`
- `src/baseline.py` (`ascii_encode`, `ascii_decode`)
- `src/protection.py` (`protect`, `unprotect`)

Corpus numbers (use these in the report, not the proposal's 70 to 90 distinct characters):
- 4,010 characters
- 59 distinct characters
- H = 4.4492 bits/char
- 9 newlines, one paragraph per line. Plain ASCII, with LF line endings (set by `.gitattributes`).

Still mine, not started yet: `bookkeeping.py` (starts when Melanie's codebook is ready) and `README.md`.

To check my files, run `python src/baseline.py` and `python src/protection.py`. Both print a "passed" message.

## 2. Interface contract (applies to everyone)

- Bits are NumPy `uint8` arrays containing only 0 and 1.
- The scheme labels are exactly `ascii`, `huffman`, `huffman_hamming` and `huffman_markers`. Anything else raises a `ValueError`. Please do the same in your functions.
- No function modifies its input array. Each one returns a new array.
- `protect(bits, scheme)` returns `(bits_out, codeRate)`. The code rate is 4/7 for `huffman_hamming` and 1 for the others.
- `huffman_markers` also uses `codeRate = 1`. Its marker bits count in the compression ratio, not in the code rate, so do not apply 4/7 or any other rate to it.
- `unprotect(bits, scheme, n_bits=None)` takes an optional original length. For Hamming it cuts the result to `n_bits`. For the other schemes it returns the bits unchanged and ignores `n_bits`.

If any of this does not work for how you are building your part, tell me before you start coding.

## 3. Neo (`channel.py`, `pipeline.py`)

- Use the `codeRate` that `protect` returns in the noise variance: sigma^2 = 1 / (2 * codeRate * Eb/N0). Eb/N0 here is the linear value, 10^(dB/10). This assumes the symbols are +1 and -1, so the symbol energy is 1.
- The BER validation uses random bits with `codeRate = 1`.
- BPSK mapping: 0 becomes -1 and 1 becomes +1. Hard decision at 0. Convert the output back to `uint8` 0/1.
- Use a seeded generator for each run (seed 42) so results can be reproduced.
- In `pipeline.py`, save `len(bits)` before calling `protect`, and pass it to `unprotect` as `n_bits`. If you skip this, the Huffman decoder gets up to 3 extra zero bits at the end.

## 4. Melanie (`source_coder.py`)

- For the `ascii` scheme, call `ascii_encode` and `ascii_decode` from `baseline.py`.
- `decodeSource` must never crash on a damaged stream (invalid codes, or a codeword cut off at the end). `ascii_decode` follows the same rule.
- Read the corpus in text mode: `open(path, encoding="ascii")`. Do not use binary mode.
- `huffman_hamming` is plain Huffman inside `encodeSource` and `decodeSource`. Hamming is added only by `protect` and removed by `unprotect`.

## 5. Environment

Tested on Python 3.15. I have not tested other versions yet.

- numpy 2.5.5
- scipy 1.18.1
- matplotlib 3.11.2
- rapidfuzz 3.14.6

`requirements.txt` lists these versions as minimums. Install with `python -m pip install -r requirements.txt`, and tell me if the install fails.

## 6. Notes

- `ascii_decode` uses `latin-1` on purpose. After noise, a byte can go above 127. Latin-1 turns every byte into a character, so the decoder never crashes and `metrics` counts the character as an error.
- Hamming(7,4) layout inside each 7-bit block: `p1 p2 d1 p3 d2 d3 d4` (positions 1 to 7). The syndrome, read as a number, is the position of a single error.
- Hamming pads the bits with zeros up to a multiple of 4. We assume the message length is known error-free by the receiver (that is what `n_bits` represents).
- Leftover bits that do not fill a whole byte (ASCII) or a whole 7-bit block (Hamming) are ignored when decoding.
- Two errors in the same Hamming block are never fixed. The decoder flips a third bit and gives wrong data.
