# Huffman vs Fixed-Length Codes over BPSK/AWGN

This project sends the same English text through four schemes over a BPSK/AWGN channel (0 to 9 dB). It checks whether compression makes the link more fragile, and whether Hamming coding or resync markers fix it.

## The four schemes

- `ascii`: fixed 8 bits per character, no compression. This is the baseline.
- `huffman`: a static Huffman code built from the corpus.
- `huffman_hamming`: the same Huffman bits, protected by Hamming(7,4). It corrects one error per 7-bit block (code rate 4/7).
- `huffman_markers`: Huffman in frames of 32 characters, with an 8-bit flag between frames and bit stuffing, so the decoder can restart after an error.

## Requirements

Python 3.12 or newer (tested). Python 3.11 should work with the minimum versions in `requirements.txt`.

```
python -m pip install -r requirements.txt
```

## How to run

```
python run_all.py                  # runs everything
python src/bookkeeping.py --csv    # makes the compression table
```

Each module has its own self-test. Each one prints a "passed" message:

```
python src/baseline.py
python src/protection.py
python src/source_coder.py
python src/metrics.py
```

Run everything from the repo root.

## What gets produced

`python run_all.py` saves these in `results/`:

- `results/results.csv`: the sweep results table.
- `results/ber_validation.png`: simulated BER against the theoretical curve.
- `results/cer_vs_ebn0.png`: CER against Eb/N0 for the four schemes.
- `results/epl_per_scheme.png`: error-propagation length for each scheme.
- `results/compression_vs_entropy.png`: compression ratio against the entropy bound.

`python src/bookkeeping.py --csv` saves:

- `results/compression_table.csv`: coded bits, compression ratio and code rate for each scheme.

## Reproducibility

- The random seed is 42.
- The sweep uses 20 trials per Eb/N0 point, 0 to 9 dB in 1 dB steps.
- The same NumPy version gives the same numbers.
- Run the final sweep once, on one machine, and use that run for the report.

## Project layout

- `data/corpus.txt`: the English text (4,010 characters, 59 distinct). Plain ASCII.
- `src/baseline.py`: `ascii_encode` and `ascii_decode`.
- `src/protection.py`: `protect` and `unprotect` (Hamming(7,4)).
- `src/source_coder.py`: the Huffman codebook, `encodeSource`, `decodeSource` and the markers.
- `src/bookkeeping.py`: H, L, compression ratio and code rate for each scheme.
- `src/channel.py`: BPSK, AWGN noise and hard decision.
- `src/metrics.py`: CER and the number of wrong characters.
- `src/pipeline.py`: chains the steps in order: `encodeSource`, `protect`, `channel`, `unprotect`, `decodeSource`, `metrics`.
- `run_all.py`: runs the whole sweep and saves the results.
- `results/`: output files.
- `HANDOFF.md`: how the modules are called between us.

## Notes and limits

- `ascii_decode` uses latin-1 on purpose. After noise, a byte can go above 127, and latin-1 still turns it into a character, so the decoder never crashes.
- Hamming pads the bits with zeros up to a multiple of 4.
- `unprotect` ignores `n_bits` for the non-Hamming schemes.
- A wrong scheme label raises a `ValueError`.

## Authors

- Melanie S. Dotollo: Huffman codebook, `encodeSource`, `decodeSource`, resync markers.
- Romela Angeline E. Galono: corpus, ASCII baseline, `protect` and `unprotect`, bookkeeping, README.
- Francis Neo Achilles Simeon: channel, Monte Carlo runner, metrics, pipeline, plots.