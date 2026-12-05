"""End-to-end simulation pipeline connecting source coding, channel protection,
AWGN BPSK channel, CER / EPL metrics, and report figure/table generation.
"""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

try:
    from .channel import channel
    from .metrics import metrics
    from .protection import VALID_SCHEMES, protect, unprotect
    from .source_coder import DEFAULT_N, corpus_text, decodeSource, encodeSource, entropy
except ImportError:
    from channel import channel
    from metrics import metrics
    from protection import VALID_SCHEMES, protect, unprotect
    from source_coder import DEFAULT_N, corpus_text, decodeSource, encodeSource, entropy


def _check_scheme(scheme):
    if scheme not in VALID_SCHEMES:
        raise ValueError(f"Unknown scheme {scheme!r}; expected one of {VALID_SCHEMES}")


def run_once(text, scheme, EbN0_dB, seed=42, N=DEFAULT_N):
    """Execute one end-to-end link transmission and return numeric metrics."""
    _check_scheme(scheme)

    # Exact call order specified in HANDOFF.md
    tx = encodeSource(text, scheme, N)
    n_bits = len(tx)                                # save BEFORE protect
    coded, rate = protect(tx, scheme)
    rx_coded = channel(coded, EbN0_dB, rate, seed)
    rx_unprotected = unprotect(rx_coded, scheme, n_bits=n_bits)
    out = decodeSource(rx_unprotected, scheme, N)

    cer, prop_len = metrics(text, out)
    cr = (8 * len(text) / n_bits) if n_bits > 0 else 0.0

    channel_ber = float(np.count_nonzero(coded != rx_coded) / len(coded)) if len(coded) > 0 else 0.0
    decoded_ber = float(np.count_nonzero(tx != rx_unprotected) / n_bits) if n_bits > 0 else 0.0

    return {
        "scheme": scheme,
        "EbN0_dB": float(EbN0_dB),
        "n_chars": len(text),
        "n_source_bits": n_bits,
        "n_channel_bits": len(coded),
        "code_rate": float(rate),
        "compression_ratio": float(cr),
        "channel_ber": channel_ber,
        "decoded_ber": decoded_ber,
        "cer": float(cer),
        "prop_len": int(prop_len),
    }


def zero_noise_test(text=None, N=DEFAULT_N):
    """Verify lossless loopback (CER = 0, propLen = 0) across all four schemes."""
    if text is None:
        text = corpus_text()

    for scheme in VALID_SCHEMES:
        tx = encodeSource(text, scheme, N)
        n_bits = len(tx)
        coded, rate = protect(tx, scheme)
        rx_unprotected = unprotect(coded, scheme, n_bits=n_bits)
        out = decodeSource(rx_unprotected, scheme, N)
        cer, prop_len = metrics(text, out)
        assert out == text and cer == 0.0 and prop_len == 0, (
            f"Zero-noise test failed for {scheme}: cer={cer}, propLen={prop_len}"
        )
    print("Zero-noise test passed for all 4 schemes.")


def run_sweep(
    text=None,
    schemes=VALID_SCHEMES,
    ebn0_db_list=range(0, 10),
    n_trials=20,
    base_seed=42,
    N=DEFAULT_N,
    save_outputs=True,
):
    """Run Monte Carlo sweep across all schemes and Eb/N0 values, saving results.csv and figures."""
    if text is None:
        text = corpus_text()

    for s in schemes:
        _check_scheme(s)

    summary_rows = []
    results_dir = Path(__file__).resolve().parent.parent / "results"
    if save_outputs:
        results_dir.mkdir(parents=True, exist_ok=True)

    for s_idx, scheme in enumerate(schemes):
        for db_idx, db in enumerate(ebn0_db_list):
            trial_results = []
            for t in range(n_trials):
                run_seed = base_seed + s_idx * 10_000 + db_idx * 100 + t
                trial_results.append(run_once(text, scheme, float(db), seed=run_seed, N=N))

            sample = trial_results[0]
            summary_rows.append({
                "scheme": scheme,
                "EbN0_dB": float(db),
                "n_trials": n_trials,
                "n_chars": sample["n_chars"],
                "n_source_bits": sample["n_source_bits"],
                "n_channel_bits": sample["n_channel_bits"],
                "code_rate": sample["code_rate"],
                "compression_ratio": sample["compression_ratio"],
                "mean_channel_ber": float(np.mean([r["channel_ber"] for r in trial_results])),
                "mean_decoded_ber": float(np.mean([r["decoded_ber"] for r in trial_results])),
                "mean_cer": float(np.mean([r["cer"] for r in trial_results])),
                "std_cer": float(np.std([r["cer"] for r in trial_results])),
                "mean_prop_len": float(np.mean([r["prop_len"] for r in trial_results])),
                "std_prop_len": float(np.std([r["prop_len"] for r in trial_results])),
            })

    if save_outputs:
        csv_path = results_dir / "results.csv"
        fieldnames = list(summary_rows[0].keys())
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summary_rows)
        print(f"Saved sweep table to {csv_path}")

        ebn0_list = list(ebn0_db_list)
        _plot_cer(summary_rows, schemes, ebn0_list, results_dir / "cer_vs_ebn0.png")
        _plot_epl(summary_rows, schemes, ebn0_list, results_dir / "epl_per_scheme.png")
        _plot_compression_vs_entropy(text, summary_rows, schemes, results_dir / "compression_vs_entropy.png")

    return summary_rows


def _plot_cer(summary_rows, schemes, ebn0_list, out_path):
    """Plot 2: CER vs. Eb/N0 across schemes."""
    plt.figure(figsize=(8.5, 5.2))
    styles = {
        "ascii": ("k-o", "ASCII (8-bit uncoded)"),
        "huffman": ("b-s", "Huffman (uncoded)"),
        "huffman_hamming": ("g-^", "Huffman + Hamming(7,4)"),
        "huffman_markers": ("r-d", "Huffman + Markers (N=32)"),
    }
    for scheme in schemes:
        rows = sorted([r for r in summary_rows if r["scheme"] == scheme], key=lambda r: r["EbN0_dB"])
        xs = [r["EbN0_dB"] for r in rows]
        ys = [max(r["mean_cer"], 1e-6) for r in rows]
        style, label = styles.get(scheme, ("-o", scheme))
        plt.semilogy(xs, ys, style, linewidth=1.8, markersize=6, label=label)

    plt.title("Character Error Rate (CER) vs. $E_b/N_0$")
    plt.xlabel(r"$E_b / N_0$ (dB)")
    plt.ylabel("Mean Character Error Rate (CER, log scale)")
    plt.xticks(ebn0_list)
    plt.grid(True, which="both", linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved figure: {out_path}")


def _plot_epl(summary_rows, schemes, ebn0_list, out_path):
    """Plot 3: Error Propagation Length (EPL / propLen) per scheme vs. Eb/N0."""
    plt.figure(figsize=(8.5, 5.2))
    styles = {
        "ascii": ("k-o", "ASCII (8-bit uncoded)"),
        "huffman": ("b-s", "Huffman (uncoded)"),
        "huffman_hamming": ("g-^", "Huffman + Hamming(7,4)"),
        "huffman_markers": ("r-d", "Huffman + Markers (N=32)"),
    }
    for scheme in schemes:
        rows = sorted([r for r in summary_rows if r["scheme"] == scheme], key=lambda r: r["EbN0_dB"])
        xs = [r["EbN0_dB"] for r in rows]
        ys = [r["mean_prop_len"] for r in rows]
        style, label = styles.get(scheme, ("-o", scheme))
        plt.plot(xs, ys, style, linewidth=1.8, markersize=6, label=label)

    plt.title("Error Propagation Length (EPL) per Scheme vs. $E_b/N_0$")
    plt.xlabel(r"$E_b / N_0$ (dB)")
    plt.ylabel("Mean Error Propagation Length (wrong characters)")
    plt.xticks(ebn0_list)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved figure: {out_path}")


def _plot_compression_vs_entropy(text, summary_rows, schemes, out_path):
    """Plot 4: Source Compression Ratio vs. Shannon Entropy Bound."""
    H = entropy(text)
    entropy_bound_cr = 8.0 / H  # theoretical maximum compression ratio relative to 8-bit ASCII

    labels_map = {
        "ascii": "ASCII\n(8 bits/char)",
        "huffman": "Huffman\n(uncoded)",
        "huffman_hamming": "Huffman + Hamming\n(source CR)",
        "huffman_markers": "Huffman + Markers\n(N=32)",
    }
    colors = ["#4a4a4a", "#1f77b4", "#2ca02c", "#d62728"]

    names = []
    ratios = []
    for scheme in schemes:
        row = next(r for r in summary_rows if r["scheme"] == scheme)
        names.append(labels_map.get(scheme, scheme))
        ratios.append(row["compression_ratio"])

    plt.figure(figsize=(8.2, 5.0))
    bars = plt.bar(names, ratios, color=colors[:len(schemes)], width=0.52, edgecolor="black")
    plt.axhline(
        entropy_bound_cr,
        color="darkorange",
        linestyle="--",
        linewidth=2.0,
        label=f"Shannon Entropy Bound ($8 / H = {entropy_bound_cr:.3f}$, $H = {H:.4f}$ bits/char)",
    )

    for bar, val in zip(bars, ratios):
        plt.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.03,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    plt.title("Source Compression Ratio vs. Entropy Bound (Corpus: 4,010 chars)")
    plt.xlabel("Coding Scheme")
    plt.ylabel("Compression Ratio (8 × chars / source bits)")
    plt.ylim(0, max(entropy_bound_cr, max(ratios)) * 1.18)
    plt.grid(True, axis="y", linestyle="--", alpha=0.6)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved figure: {out_path}")


if __name__ == "__main__":
    corpus = corpus_text()
    zero_noise_test(corpus)

    try:
        run_once(corpus, "invalid_scheme", EbN0_dB=5.0)
        raise SystemExit("Invalid scheme should have raised ValueError")
    except ValueError:
        pass

    rows = run_sweep(text=corpus, ebn0_db_list=range(0, 10), n_trials=20, base_seed=42, save_outputs=True)
    print(f"Pipeline sweep completed ({len(rows)} rows).")