"""AWGN channel with BPSK modulation and hard-decision demodulation,
plus Monte Carlo BER validation against Q(sqrt(2 * Eb/N0)).
"""
from pathlib import Path

import numpy as np
from scipy.special import erfc


def channel(bits, EbN0_dB, codeRate=1.0, seed=42):
    """Simulate BPSK over AWGN with hard decision at 0.

    Parameters
    ----------
    bits : array_like
        1D array of 0s and 1s. Input array is never modified.
    EbN0_dB : float
        Energy per message bit to noise power spectral density ratio in dB.
    codeRate : float
        Channel code rate (e.g. 4/7 for Hamming(7,4), 1 for uncoded).
    seed : int or None
        Seed for numpy.random.default_rng so runs are reproducible.

    Returns
    -------
    np.ndarray
        New 1D uint8 array of 0s and 1s.
    """
    if codeRate <= 0:
        raise ValueError(f"codeRate must be positive, got {codeRate!r}")

    bits_arr = np.asarray(bits, dtype=np.uint8)
    rng = np.random.default_rng(seed)

    # BPSK mapping: 0 -> -1.0, 1 -> +1.0 (allocates a new float64 array)
    symbols = np.where(bits_arr == 0, -1.0, 1.0)

    # Linear Eb/N0 and noise variance: sigma^2 = 1 / (2 * codeRate * Eb/N0)
    ebn0_linear = 10.0 ** (float(EbN0_dB) / 10.0)
    sigma = np.sqrt(1.0 / (2.0 * float(codeRate) * ebn0_linear))

    rx_symbols = symbols + rng.normal(0.0, sigma, size=symbols.shape)
    return (rx_symbols >= 0.0).astype(np.uint8)


def theoretical_ber(EbN0_dB):
    """Q(sqrt(2 * Eb/N0)) = 0.5 * erfc(sqrt(Eb/N0))."""
    ebn0_linear = 10.0 ** (np.asarray(EbN0_dB, dtype=np.float64) / 10.0)
    return 0.5 * erfc(np.sqrt(ebn0_linear))


def validate_ber(n_bits=2_000_000, seed=42, save_plot=True):
    """Monte Carlo BER validation over 0..9 dB in 1 dB steps (codeRate = 1)."""
    ebn0_range = np.arange(0, 10, 1)  # 0 to 9 dB in 1 dB steps
    rng = np.random.default_rng(seed)
    tx_bits = rng.integers(0, 2, size=n_bits, dtype=np.uint8)

    theo = theoretical_ber(ebn0_range)
    sim = np.zeros(len(ebn0_range), dtype=np.float64)

    header = f"{'Eb/N0 (dB)':>10} | {'Theoretical BER':>16} | {'Simulated BER':>16} | {'Abs Diff':>14}"
    print(header)
    print("-" * len(header))

    for i, db in enumerate(ebn0_range):
        rx_bits = channel(tx_bits, float(db), codeRate=1.0, seed=seed + i)
        sim[i] = np.count_nonzero(tx_bits != rx_bits) / n_bits
        diff = abs(theo[i] - sim[i])
        print(f"{db:10d} | {theo[i]:16.6e} | {sim[i]:16.6e} | {diff:14.6e}")

    if save_plot:
        import matplotlib.pyplot as plt

        results_dir = Path(__file__).resolve().parent.parent / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        out_path = results_dir / "ber_validation.png"

        plt.figure(figsize=(8, 5))
        plt.semilogy(ebn0_range, theo, "k-", linewidth=2, label=r"Theoretical $Q(\sqrt{2 E_b / N_0})$")
        plt.semilogy(ebn0_range, sim, "ro--", markersize=6, label="Simulated BPSK (Monte Carlo)")
        plt.title(f"BPSK AWGN BER Validation ({n_bits:,} bits/point, seed={seed})")
        plt.xlabel(r"$E_b / N_0$ (dB)")
        plt.ylabel("Bit Error Rate (BER)")
        plt.grid(True, which="both", linestyle="--", alpha=0.6)
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_path, dpi=150)
        plt.close()
        print(f"Saved BER validation figure to {out_path}")

    return ebn0_range, theo, sim


if __name__ == "__main__":
    # 1. Input immutability, dtype, and range checks
    rng = np.random.default_rng(42)
    sample = rng.integers(0, 2, size=1000, dtype=np.uint8)
    before = sample.copy()
    rx = channel(sample, EbN0_dB=5.0, codeRate=4 / 7, seed=42)
    assert np.array_equal(sample, before), "Input array was modified"
    assert rx is not sample
    assert rx.dtype == np.uint8
    assert set(np.unique(rx).tolist()) <= {0, 1}

    # 2. Reproducibility with same seed
    rx2 = channel(sample, EbN0_dB=5.0, codeRate=4 / 7, seed=42)
    assert np.array_equal(rx, rx2), "Same seed did not reproduce identical output"

    # 3. Invalid codeRate raises ValueError
    try:
        channel(sample, EbN0_dB=5.0, codeRate=0)
        raise SystemExit("codeRate=0 should have raised ValueError")
    except ValueError:
        pass

    # 4. Monte Carlo BER validation (0-9 dB, 2e6 bits/point, seed 42)
    _, theo, sim = validate_ber(n_bits=2_000_000, seed=42, save_plot=True)
    # Check close agreement where Monte Carlo sample count is high (0..7 dB)
    assert np.allclose(theo[:8], sim[:8], rtol=0.05, atol=1e-4), "Simulated BER diverged from theory"
    print("All channel tests passed.")