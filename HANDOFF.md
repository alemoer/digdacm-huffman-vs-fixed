# Handoff notes (Angeline, updated by Melanie)

Read this before you start coding. It covers what is already done and how to call each function.

Workflow: each person edits only their own files, and runs `git pull` before starting.

## 1. Status

Done and tested:
- `data/corpus.txt`
- `src/baseline.py` (`ascii_encode`, `ascii_decode`)
- `src/protection.py` (`protect`, `unprotect`)
- `src/source_coder.py` (Huffman codebook, `encodeSource`, `decodeSource`, resync markers)
- `src/bookkeeping.py` (compression table: `python src/bookkeeping.py --csv`)
- `src/channel.py` (`channel`, BER validation)
- `src/metrics.py` (`metrics`: CER and `propLen`)
- `src/pipeline.py` (Monte Carlo runner)
- `run_all.py`
- `src/bookkeeping.py` (compression table: `python src/bookkeeping.py --csv`)
- `README.md` (to be updated after the final sweep)

Corpus numbers (use these in the report, not the proposal's 70 to 90 distinct characters):
- 4,010 characters
- 59 distinct characters
- H = 4.4492 bits/char
- 9 newlines, one paragraph per line. Plain ASCII, with LF line endings (set by `.gitattributes`).

Still to do: single-flip EPL experiment, `n_trials` = 100 and final `results/` files, Section 4 and References (Neo); fast demo mode, Sections 3 and 5, and the ZIP check (Melanie); README update, Abstract, Appendix A, whole-report check and PDF, slides 4 and 5, and the demo video (Angeline). Details are in Section 7.

To check the finished files, run `python src/baseline.py`, `python src/protection.py` and `python src/source_coder.py`. Each prints a "passed" message.

## 2. Interface contract (applies to everyone)

- Bits are NumPy `uint8` arrays containing only 0 and 1.
- The scheme labels are exactly `ascii`, `huffman`, `huffman_hamming` and `huffman_markers`. Anything else raises a `ValueError`. Please do the same in your functions.
- No function modifies its input array. Each one returns a new array.
- `protect(bits, scheme)` returns `(bits_out, codeRate)`. The code rate is 4/7 for `huffman_hamming` and 1 for the others.
- `huffman_markers` also uses `codeRate = 1`. Its marker bits count in the compression ratio, not in the code rate, so do not apply 4/7 or any other rate to it.
- `unprotect(bits, scheme, n_bits=None)` takes an optional original length. For Hamming it cuts the result to `n_bits`. For the other schemes it returns the bits unchanged and ignores `n_bits`.
- `encodeSource(text, scheme, N=32)` returns a bit array. `decodeSource(bits, scheme, N=32)` returns a string. Always pass the same `N` to both. `N` is ignored by every scheme except `huffman_markers`.

If any of this does not work for how you are building your part, tell the owner before you start coding.

## 3. Neo (`channel.py`, `metrics.py`, `pipeline.py`)

Call order for one run:

```python
tx = encodeSource(text, scheme, N)          # N = 32
n_bits = len(tx)                            # save BEFORE protect
coded, rate = protect(tx, scheme)
rx = channel(coded, ebn0_db, rate, seed)
rx = unprotect(rx, scheme, n_bits)          # pass n_bits
out = decodeSource(rx, scheme, N)
cr = 8 * len(text) / n_bits                 # compression ratio; marker bits are already in n_bits
```

- Use the `codeRate` that `protect` returns in the noise variance: sigma^2 = 1 / (2 * codeRate * Eb/N0). Eb/N0 here is the linear value, 10^(dB/10). This assumes the symbols are +1 and -1, so the symbol energy is 1.
- The BER validation uses random bits with `codeRate = 1`.
- BPSK mapping: 0 becomes -1 and 1 becomes +1. Hard decision at 0. Convert the output back to `uint8` 0/1.
- Use a seeded generator for each run (seed 42) so results can be reproduced.
- In `pipeline.py`, save `len(bits)` before calling `protect`, and pass it to `unprotect` as `n_bits`. If you skip this, the Huffman decoder gets up to 3 extra zero bits at the end.
- The decoded text can have a different length from the original (lost or extra characters). `metrics` must handle this. Edit distance already does.
- In `huffman_markers`, a damaged frame that decodes short is filled with the character `"\x00"` (`PAD_CHAR` in `source_coder.py`). It never appears in the corpus, so `metrics` counts it as an error. Do not write the raw received text to a CSV or print it to a terminal. Write counts and rates instead.

## 4. Melanie (`source_coder.py`): how it works

- For the `ascii` scheme, it calls `ascii_encode` and `ascii_decode` from `baseline.py`.
- `huffman_hamming` is plain Huffman inside `encodeSource` and `decodeSource`. Hamming is added only by `protect` and removed by `unprotect`.
- The codebook is built once from `data/corpus.txt`, read in text mode with `encoding="ascii"`. Heap key is (frequency, smallest character code in the subtree), and the first node popped gets bit 0. On the corpus: L = 4.4970 bits/char, so H <= L < H + 1.
- `encodeSource` raises a `ValueError` on a character that is not in the codebook (for example `$`, or the capital `B`, which the corpus does not contain). `ascii` raises on non-ASCII text.
- `decodeSource` never crashes on a damaged stream. A codeword cut off at the end is dropped.

Marker format (`huffman_markers`):

```
FLAG | frame 1 | FLAG | frame 2 | ... | FLAG | frame F | FLAG
```

- Frame = 32 characters, flag = `01111110`. Flags are shared between frames, and the stream starts and ends with a flag, so F frames cost (F + 1) x 8 flag bits. For the corpus: 126 frames, 127 flags, 1,016 flag bits.
- Bit stuffing: a 0 is inserted after every five consecutive 1s in the frame bits (362 extra bits on the corpus), and removed by the receiver.
- The receiver cuts the stream at each flag and decodes each frame separately.
- Decided: every frame except the last is padded with `"\x00"` or truncated to exactly N characters, so a damaged frame cannot shift the frames after it. The last frame is only truncated, never padded, because 4,010 is not a multiple of 32 and the decoder is not told the text length. This is final, so no extra length argument is needed.
- Known limit: the markers carry no sequence numbers. If a flag is damaged, two frames merge and one frame is lost. If a payload error fakes a flag, one frame splits in two. In both cases the frames after it shift by one position. Test results, flipping every single bit of the corpus stream:
  - 96.3% of payload flips (17,713 of 18,395) stay inside one frame, and all other frames are exact.
  - Nearly all flips inside a flag (1,000 of 1,016) lose a whole frame.
  - Mean edit distance per single flip: 7.4 for `huffman_markers`, 4.7 for plain `huffman` (the Huffman code recovers fast on this corpus). Expect markers to look worse than the proposal predicts. Report whatever the sweep shows.

Compression numbers for `bookkeeping.py` (corpus, 4,010 characters):

| Scheme | Coded bits | Ratio (8 x chars / bits) |
|---|---|---|
| ascii | 32,080 | 1.000 |
| huffman, huffman_hamming | 18,033 | 1.779 |
| huffman_markers | 19,411 | 1.653 |

The code rate 4/7 is reported separately and is not in these ratios. The best possible ratio is 8 / 4.4492 = 1.798.

## 5. Environment

**Python version: use 3.12 or newer, or loosen `requirements.txt` (see below).** `numpy 2.5.5` and `scipy 1.18.1` require Python 3.12+. `matplotlib 3.11.2` and `rapidfuzz 3.14.6` need 3.11+. With `numpy>=2.5` in `requirements.txt`, installing on Python 3.11 fails.

Versions tested by Angeline (Python 3.15):
- numpy 2.5.5
- scipy 1.18.1
- matplotlib 3.11.2
- rapidfuzz 3.14.6

`source_coder.py` was also run on Python 3.12.3. It uses only features that exist in Python 3.8 and later, plus NumPy calls that exist in NumPy 1.x and 2.x.

To make the project run on 3.11 as well as 3.15, change `requirements.txt` to:

```pip-requirements
numpy>=2.0
scipy>=1.11
matplotlib>=3.8
rapidfuzz>=3.0
```

pip then installs the newest version each Python can use. Install with `python -m pip install -r requirements.txt`.

Reproducibility: the same seed gives the same random numbers only for the same NumPy version. For the final `results.csv` and figures, run the full sweep once, on one machine, and use those files in the report. Do not mix results from different machines.

## 6. Notes

- `ascii_decode` uses `latin-1` on purpose. After noise, a byte can go above 127. Latin-1 turns every byte into a character, so the decoder never crashes and `metrics` counts the character as an error.
- Hamming(7,4) layout inside each 7-bit block: `p1 p2 d1 p3 d2 d3 d4` (positions 1 to 7). The syndrome, read as a number, is the position of a single error.
- Hamming pads the bits with zeros up to a multiple of 4. We assume the message length is known error-free by the receiver (that is what `n_bits` represents).
- Leftover bits that do not fill a whole byte (ASCII) or a whole 7-bit block (Hamming) are ignored when decoding.
- Two errors in the same Hamming block are never fixed. The decoder flips a third bit and gives wrong data.
- The Huffman code has no invalid codewords on the corpus (the code tree is full), so noise never produces an "invalid code". It only produces wrong characters and a cut-off last codeword.

## 7. Open points

Each owner: please read your block, fix or confirm it, and tell Angeline when it is done.

- For Neo (`metrics.py`, `pipeline.py`, results, report Section 4 and References)
    - `propLen` counts only the original characters that were replaced or deleted. Inserted characters are not counted. Example: "abc" becomes "abXc", so CER is 0.33 but `propLen` is 0.
    - Please write this in the docstring so the report's EPL definition matches the code. If you want to count insertions too, reply and we'll decide together.
    - EPL does not match the report yet. Report Section II-F and the sheet define EPL as the source characters corrupted by one flipped channel bit. `epl_per_scheme.png` plots `mean_prop_len`, the total wrong characters in a whole-corpus run (about 1,900 for `ascii` at 0 dB).
    - Please add a single-flip experiment: flip one random bit of the coded stream (seeded), decode, and take `propLen`. Average over many flips (500 or more per scheme). For `huffman_hamming`, flip the bit before `unprotect`, not after.
    - Rough values to check against (600 random flips, seed 42): `ascii` 1.00, `huffman` about 3.8, `huffman_hamming` 0.00, `huffman_markers` about 6.3 (worst case 32).
    - Relabel the current plot "characters in error per run", so it is not called EPL.
    - Please raise `n_trials` from 20 to 100 in `run_all.py` (the seed formula allows up to 100, and the run takes about 3 minutes). With 20 trials, the Hamming and `ascii` CERs at 8 and 9 dB are within statistical noise.
    - Please commit the final `results/results.csv` and the figures once the sweep is final, run once on one machine. Tell Angeline when they are in, because the Abstract quotes numbers from them.
    - Section 4 should state the EPL method (one flipped bit, then `metrics`) and the statistical noise at 9 dB.

- For Melanie (`run_all.py`, report Sections 3 and 5)
    - Fast demo mode: the sheet lists it as yours, and it does not exist yet. Angeline's video depends on it. Please add a fast mode to `run_all.py` (fewer bits, under 5 minutes, shows the BER curve) and the short ABRACADABRA example. Tell Angeline the exact command, so it goes into the README.
    - The sweep shows `huffman_markers` has the highest CER at every Eb/N0. Please report it as measured, and explain it (markers add 1,378 bits, and a flag error loses a whole frame).
    - The draft PDF still has template text: Sections III and IV, Acknowledgment, the third-author line, the stray text in reference [3], and blank references [11] and [12].

- For Neo and Melanie (shared)
    - Numbers quoted in the Abstract: 4,010 characters, ratio 1.78 (`huffman`, limit 1.80) and 1.65 (`huffman_markers`), CER at 6 dB of 0.018 (`ascii`) and 0.048 (`huffman`), markers worst at every Eb/N0, Hamming approaching `ascii` only at 8 to 9 dB, and 2 million bits for the BER validation. Tell Angeline if any of these change (new `n_trials`, new marker format, a rerun).
    - Section 4 (Neo) and Section 5 (Melanie) should say the same as the Abstract about the Hamming crossover (within statistical noise at 8 to 9 dB) and about markers not helping, so the three agree.
    - Appendix A: please each write your own paragraph (name, ID, code phases, report sections and slides) in the same style, and send it to Angeline. The page needs a signature and date line for all three of you.
    - References: new sources are numbered [11] onward by first citation, as in the draft PDF. Neo, you own the final list. (Neo, please confirm the numbering with the sheet.)
    

- For everyone (`bookkeeping.py` and the results table)
    - Show the code rate next to the compression ratio in the results table. `huffman_hamming` has the same ratio as plain Huffman because the parity bits are not counted, so without the code rate it looks free.