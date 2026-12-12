"""Master runner script.

Default (python run_all.py):
    module self-tests, 2e6-bit BER validation, zero-noise test, the single-flip
    EPL experiment (600 flips/scheme) and the full Monte Carlo sweep (20 trials/point).
    Writes results/ (the files used in the report).

Fast demo (python run_all.py --fast):
    skips the self-tests, draws the BER curve point by point (500,000 bits per
    point), runs the zero-noise test, a 100-flip single-flip EPL test and a 3-trial sweep. Writes ONLY to
    results_fast/, so the final report files in results/ are never overwritten.
    Add --no-show to run without opening plot windows (for example on a server).
"""
import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from src.channel import channel, theoretical_ber, validate_ber
from src.pipeline import (_plot_compression_vs_entropy, _plot_cer, _plot_epl,
                          _plot_single_flip_epl, run_single_flip_epl, run_sweep,
                          zero_noise_test)
from src.source_coder import corpus_text

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"

FAST_BER_BITS = 500_000      # bits per BER point in fast mode
FAST_TRIALS = 3              # trials per sweep point in fast mode
FAST_FLIPS = 100             # single-bit flips per scheme in fast mode (report uses 600)


def run_self_tests():
    test_scripts = [
        SRC / "baseline.py",
        SRC / "protection.py",
        SRC / "source_coder.py",
        SRC / "metrics.py",
    ]
    for script in test_scripts:
        print(f"--- Running {script.name} ---")
        subprocess.run([sys.executable, str(script)], check=True)


def fast_ber_demo(out_dir, n_bits=FAST_BER_BITS, seed=42, show=True):
    """Draw the BER curve one Eb/N0 point at a time, then save it to out_dir."""
    import matplotlib.pyplot as plt

    if not show:
        plt.switch_backend("Agg")
    else:
        plt.ion()

    ebn0 = np.arange(0, 10, 1)
    theo = theoretical_ber(ebn0)
    rng = np.random.default_rng(seed)
    tx = rng.integers(0, 2, size=n_bits, dtype=np.uint8)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.semilogy(ebn0, theo, "k-", linewidth=2, label=r"Theoretical $Q(\sqrt{2E_b/N_0})$")
    line, = ax.semilogy([], [], "ro--", markersize=6, label=f"Simulated BPSK ({n_bits:,} bits/point)")
    ax.set_xlim(0, 9)
    ax.set_ylim(1e-5, 1.5e-1)
    ax.set_xlabel(r"$E_b / N_0$ (dB)")
    ax.set_ylabel("Bit Error Rate (BER)")
    ax.set_title("BPSK AWGN BER (fast demo)")
    ax.grid(True, which="both", linestyle="--", alpha=0.6)
    ax.legend()
    fig.tight_layout()
    if show:
        plt.show(block=False)
        plt.pause(0.5)

    header = f"{'Eb/N0 (dB)':>10} | {'Theoretical BER':>16} | {'Simulated BER':>16}"
    print(header)
    print("-" * len(header))
    xs, ys = [], []
    for i, db in enumerate(ebn0):
        rx = channel(tx, float(db), codeRate=1.0, seed=seed + i)
        sim = np.count_nonzero(tx != rx) / n_bits
        print(f"{db:10d} | {theo[i]:16.6e} | {sim:16.6e}")
        if sim > 0:                      # a zero cannot be drawn on a log axis
            xs.append(db)
            ys.append(sim)
            line.set_data(xs, ys)
        if show:
            fig.canvas.draw_idle()
            plt.pause(0.6)               # slow enough to see the curve grow on screen

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "ber_fast.png"
    fig.savefig(path, dpi=150)
    print(f"Saved {path}")
    if show:
        plt.pause(2.0)
    plt.close(fig)


def save_fast_csv(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {path}")


def main_full():
    run_self_tests()

    # 2e6-bit Monte Carlo BER validation (0-9 dB, seed 42) -> results/ber_validation.png
    print("\n--- Running BPSK BER Validation (0-9 dB, 2e6 bits/point, seed=42) ---")
    validate_ber(n_bits=2_000_000, seed=42, save_plot=True)

    print("\n--- Running Zero-Noise Test (All 4 Schemes) ---")
    corpus = corpus_text()
    zero_noise_test(corpus)

    # Single-flip EPL experiment -> results/single_flip_epl.csv + single_flip_epl.png
    print("\n--- Running Single-Flip EPL Experiment (600 flips/scheme, seed=42) ---")
    run_single_flip_epl(text=corpus, n_flips=600, seed=42, save_outputs=True)

    # Full Monte Carlo sweep -> results/results.csv + 3 comparison plots
    print("\n--- Running Full Monte Carlo Sweep (0-9 dB, 20 trials/point, seed=42) ---")
    run_sweep(text=corpus, ebn0_db_list=range(0, 10), n_trials=20, base_seed=42, save_outputs=True)

    print("\nAll tables and figures regenerated successfully in results/!")


def main_fast(show=True):
    t0 = time.perf_counter()
    out_dir = ROOT / "results_fast"           # never the report's results/ folder
    out_dir.mkdir(parents=True, exist_ok=True)
    print("FAST DEMO MODE: fewer bits and trials. Output goes to results_fast/, not results/.\n")

    print(f"--- BER curve ({FAST_BER_BITS:,} bits/point, seed=42) ---")
    fast_ber_demo(out_dir, show=show)

    print("\n--- Zero-Noise Test (All 4 Schemes) ---")
    corpus = corpus_text()
    zero_noise_test(corpus)

    print(f"\n--- Single-Flip EPL ({FAST_FLIPS} flips/scheme, seed=42) ---")
    epl_rows = run_single_flip_epl(text=corpus, n_flips=FAST_FLIPS, seed=42, save_outputs=False)
    epl_schemes = [r["scheme"] for r in epl_rows]
    for r in epl_rows:
        print(f"{r['scheme']:<17} mean EPL {r['mean_prop_len']:6.2f}   max {r['max_prop_len']}")
    save_fast_csv(epl_rows, out_dir / "single_flip_epl_fast.csv")
    _plot_single_flip_epl(epl_rows, epl_schemes, FAST_FLIPS, out_dir / "single_flip_epl_fast.png")

    print(f"\n--- Monte Carlo Sweep (0-9 dB, {FAST_TRIALS} trials/point, seed=42) ---")
    rows = run_sweep(text=corpus, ebn0_db_list=range(0, 10), n_trials=FAST_TRIALS,
                     base_seed=42, save_outputs=False)

    schemes = list(dict.fromkeys(r["scheme"] for r in rows))
    ebn0_list = sorted({r["EbN0_dB"] for r in rows})
    save_fast_csv(rows, out_dir / "results_fast.csv")
    _plot_cer(rows, schemes, ebn0_list, out_dir / "cer_vs_ebn0_fast.png")
    _plot_epl(rows, schemes, ebn0_list, out_dir / "epl_per_scheme_fast.png")
    _plot_compression_vs_entropy(corpus, rows, schemes, out_dir / "compression_vs_entropy_fast.png")

    print(f"\nFast demo finished in {time.perf_counter() - t0:.1f} s. "
          "These numbers are for the demo only; the report uses the full run in results/.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Run the project simulation")
    ap.add_argument("--fast", action="store_true",
                    help="quick demo (fewer bits and trials); writes to results_fast/ only")
    ap.add_argument("--no-show", action="store_true",
                    help="in --fast mode, do not open plot windows")
    args = ap.parse_args()

    if args.fast:
        main_fast(show=not args.no_show)
    else:
        main_full()