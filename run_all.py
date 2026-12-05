"""Master runner script: validates all modules, runs zero-noise test,
runs 2e6-bit BER validation, and regenerates all figures and tables.
"""
import subprocess
import sys
from pathlib import Path

from src.channel import validate_ber
from src.pipeline import run_sweep, zero_noise_test
from src.source_coder import corpus_text

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"

def main():
    # 1. Run module self-tests
    test_scripts = [
        SRC / "baseline.py",
        SRC / "protection.py",
        SRC / "source_coder.py",
        SRC / "metrics.py",
    ]
    for script in test_scripts:
        print(f"--- Running {script.name} ---")
        subprocess.run([sys.executable, str(script)], check=True)

    # 2. Run 2e6-bit Monte Carlo BER validation (0-9 dB, seed 42) -> results/ber_validation.png
    print("\n--- Running BPSK BER Validation (0-9 dB, 2e6 bits/point, seed=42) ---")
    validate_ber(n_bits=2_000_000, seed=42, save_plot=True)

    # 3. Zero-noise loopback test across all 4 schemes
    print("\n--- Running Zero-Noise Test (All 4 Schemes) ---")
    corpus = corpus_text()
    zero_noise_test(corpus)

    # 4. Full Monte Carlo sweep -> results/results.csv + 3 comparison plots
    print("\n--- Running Full Monte Carlo Sweep (0-9 dB, 20 trials/point, seed=42) ---")
    run_sweep(text=corpus, ebn0_db_list=range(0, 10), n_trials=20, base_seed=42, save_outputs=True)

    print("\nAll tables and figures regenerated successfully in results/!")


if __name__ == "__main__":
    main()