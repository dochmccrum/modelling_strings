"""
BFR Analysis — Single File
===========================
Analyses fret buzz on one recording: C note, 3rd fret of A string (C3 = 130.81 Hz).

Usage:
    python bfr_single.py path/to/recording.wav

Requires:
    pip install librosa soundfile numpy scipy matplotlib
"""

import sys
import os
import glob
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.backends.backend_pdf import PdfPages
import librosa

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

FUNDAMENTAL_HZ   = 130.81       # C3 — A string, 3rd fret
SAMPLE_RATE      = 44100        # Must match your recording

SUSTAIN_START_MS = 100          # Start the analysis window exactly 100ms after the strongest pluck
SUSTAIN_DURATION_MS = 500       # Analyse this much of the sustain

FUND_WINDOW_HZ   = 50           # ±Hz around fundamental counted as signal
BUZZ_BAND_HZ     = (2000, 8000) # Where fret buzz energy concentrates


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2 — BFR EXTRACTION
# ─────────────────────────────────────────────────────────────────────────────

def load_sustain(filepath):
    """Load the sustain window, skipping the attack transient relative to the actual pluck."""
    y, file_sr = librosa.load(filepath, sr=None, mono=True)
    if file_sr != SAMPLE_RATE:
        y = librosa.resample(y, orig_sr=file_sr, target_sr=SAMPLE_RATE)

    # Detect onset (start of the pluck)
    # We find all onsets, then pick the FIRST one whose strength is at least 20% of the maximum
    onset_env = librosa.onset.onset_strength(y=y, sr=SAMPLE_RATE)
    onsets = librosa.onset.onset_detect(onset_envelope=onset_env, sr=SAMPLE_RATE, units='samples', backtrack=True)
    
    if len(onsets) > 0:
        # Convert onset sample indices to frame indices for the envelope array
        onsets_frames = librosa.time_to_frames(librosa.samples_to_time(onsets, sr=SAMPLE_RATE), sr=SAMPLE_RATE)
        strengths = onset_env[onsets_frames]
        max_str = np.max(strengths)
        
        # Pick the first onset that punches through 20% of the maximum onset strength
        valid_onsets = [o for o, s in zip(onsets, strengths) if s > 0.20 * max_str]
        onset_sample = valid_onsets[0] if valid_onsets else onsets[0]
    else:
        onset_sample = 0

    start_offset = int(SUSTAIN_START_MS / 1000 * SAMPLE_RATE)
    start = onset_sample + start_offset
    length = int(SUSTAIN_DURATION_MS / 1000 * SAMPLE_RATE)

    if start + length > len(y):
        if start >= len(y):
            raise ValueError("Detected onset is too close to the end of the file.")
        print(f"Warning: Recording too short after onset. Stopping at end of file.")
        sustain = y[start:]
    else:
        sustain = y[start : start + length]

    return y, sustain, onset_sample


def compute_bfr(sustain):
    """
    Compute Buzz-to-Fundamental Ratio in dB.

        BFR = 10 * log10(E_buzz / E_fundamental)

    More negative = cleaner note. Near 0 or positive = significant buzz.
    """
    N     = len(sustain)
    window = np.hanning(N)
    fft   = np.abs(np.fft.rfft(sustain * window))
    freqs = np.fft.rfftfreq(N, d=1.0 / SAMPLE_RATE)

    fund_mask = (freqs >= FUNDAMENTAL_HZ - FUND_WINDOW_HZ) & \
                (freqs <= FUNDAMENTAL_HZ + FUND_WINDOW_HZ)
    buzz_mask = (freqs >= BUZZ_BAND_HZ[0]) & (freqs <= BUZZ_BAND_HZ[1])

    E_fund = np.sum(fft[fund_mask] ** 2)
    E_buzz = np.sum(fft[buzz_mask] ** 2)

    if E_fund == 0:
        raise ValueError(
            f"No energy found near {FUNDAMENTAL_HZ} Hz. "
            "Check the recording and FUNDAMENTAL_HZ setting."
        )

    bfr_db = 10 * np.log10(E_buzz / E_fund)
    return bfr_db, E_fund, E_buzz, fft, freqs


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3 — SPECTROGRAM + SPECTRUM PLOT
# ─────────────────────────────────────────────────────────────────────────────

def plot_analysis(filepath, full_signal, sustain, bfr_db, fft, freqs, onset_sample):
    """
    Four-panel figure:
      Top-left  : full waveform with sustain window marked
      Top-right : spectrogram of the full recording
      Bottom-left : power spectrum of the sustain window with annotated bands
      Bottom-right: BFR result summary
    """
    fig = plt.figure(figsize=(14, 8))
    fig.suptitle(
        f"BFR Analysis — C3 ({FUNDAMENTAL_HZ} Hz), A string 3rd fret\n{filepath}",
        fontsize=11, y=0.98
    )
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.42, wspace=0.32)

    t_full    = np.linspace(0, len(full_signal) / SAMPLE_RATE, len(full_signal))
    t_onset   = onset_sample / SAMPLE_RATE
    t_start   = t_onset + (SUSTAIN_START_MS / 1000)
    t_end     = t_start + (len(sustain) / SAMPLE_RATE)

    # ── Panel 1: Waveform
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(t_full, full_signal, color="#4a7fb5", linewidth=0.5, alpha=0.85)
    ax1.axvline(t_onset, color="#e9c46a", linewidth=1.5, linestyle=":", label="Detected onset")
    ax1.axvspan(t_start, t_end, color="#f4a261", alpha=0.25, label="Sustain window analysed")
    ax1.axvline(t_start, color="#e76f51", linewidth=1.0, linestyle="--")
    ax1.axvline(t_end,   color="#e76f51", linewidth=1.0, linestyle="--")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Amplitude")
    ax1.set_title("Full waveform")
    ax1.legend(fontsize=8, loc="upper right")
    ax1.grid(True, alpha=0.25)

    # ── Panel 2: Spectrogram
    ax2 = fig.add_subplot(gs[0, 1])
    D = librosa.amplitude_to_db(
        np.abs(librosa.stft(full_signal, n_fft=2048, hop_length=512)),
        ref=np.max
    )
    librosa.display.specshow(
        D, sr=SAMPLE_RATE, hop_length=512,
        x_axis="time", y_axis="hz",
        ax=ax2, cmap="magma"
    )
    ax2.set_yscale("log")
    ax2.set_ylim(10, 10000)
    ax2.axvline(t_onset, color="#e9c46a", linewidth=1.5, linestyle=":", label="Onset")
    ax2.axvline(t_start, color="#f4a261", linewidth=1.2, linestyle="--", label="Sustain window")
    ax2.axvline(t_end,   color="#f4a261", linewidth=1.2, linestyle="--")
    ax2.axhline(FUNDAMENTAL_HZ, color="#2dd4a3", linewidth=1.0,
                linestyle=":", alpha=0.9, label=f"Fundamental ({FUNDAMENTAL_HZ} Hz)")
    ax2.axhspan(*BUZZ_BAND_HZ, color="white", alpha=0.07, label=f"Buzz band")
    ax2.set_title("Spectrogram (dB)")
    ax2.legend(fontsize=7, loc="upper right")
    fig.colorbar(ax2.collections[0], ax=ax2, label="dB", pad=0.02)

    # ── Panel 3: Power spectrum of sustain window
    ax3 = fig.add_subplot(gs[1, 0])
    psd_db = 20 * np.log10(fft + 1e-12)          # convert magnitude to dB

    # Plot only up to 10 kHz for readability
    mask_plot = freqs <= 10000
    ax3.plot(freqs[mask_plot], psd_db[mask_plot],
             color="#4a7fb5", linewidth=0.7, alpha=0.9, label="Spectrum")

    # Shade bands
    fund_lo = FUNDAMENTAL_HZ - FUND_WINDOW_HZ
    fund_hi = FUNDAMENTAL_HZ + FUND_WINDOW_HZ
    ax3.axvspan(fund_lo, fund_hi, color="#2dd4a3", alpha=0.30,
                label=f"Fundamental band ({fund_lo:.0f}–{fund_hi:.0f} Hz)")
    ax3.axvspan(*BUZZ_BAND_HZ, color="#e76f51", alpha=0.18,
                label=f"Buzz band ({BUZZ_BAND_HZ[0]}–{BUZZ_BAND_HZ[1]} Hz)")

    # Mark fundamental
    ax3.axvline(FUNDAMENTAL_HZ, color="#2dd4a3", linewidth=1.2, linestyle="--")

    ax3.set_xlabel("Frequency (Hz)")
    ax3.set_ylabel("Magnitude (dB)")
    ax3.set_title("Power spectrum — sustain window")
    ax3.legend(fontsize=7.5)
    ax3.grid(True, alpha=0.25)
    ax3.set_xscale("log")
    ax3.set_xlim(10, 10000)

    # ── Panel 4: BFR result
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.axis("off")

    # Colour-coded verdict
    if bfr_db < -15:
        verdict      = "CLEAN"
        verdict_col  = "#2a9d8f"
        description  = "Minimal fret buzz detected."
    elif bfr_db < -5:
        verdict      = "MARGINAL"
        verdict_col  = "#e9c46a"
        description  = "Some buzz present. Borderline."
    else:
        verdict      = "BUZZY"
        verdict_col  = "#e76f51"
        description  = "Significant fret buzz detected."

    metrics = [
        ("Note",             f"C3 — A string, fret 3"),
        ("Fundamental",      f"{FUNDAMENTAL_HZ} Hz"),
        ("Onset",            f"{onset_sample / SAMPLE_RATE * 1000:.1f} ms"),
        ("Sustain window",   f"+{SUSTAIN_START_MS}–+{SUSTAIN_START_MS + len(sustain) / SAMPLE_RATE * 1000:.0f} ms from onset"),
        ("Fundamental band", f"±{FUND_WINDOW_HZ} Hz of fundamental"),
        ("Buzz band",        f"{BUZZ_BAND_HZ[0]}–{BUZZ_BAND_HZ[1]} Hz"),
        ("",                 ""),
        ("BFR",              f"{bfr_db:+.2f} dB"),
        ("Verdict",          verdict),
    ]

    y_pos = 0.97
    for label, value in metrics:
        if label == "":
            y_pos -= 0.04
            continue
        colour = verdict_col if label == "Verdict" else "#222"
        weight = "bold"       if label in ("BFR", "Verdict") else "normal"
        size   = 12           if label in ("BFR", "Verdict") else 10
        ax4.text(0.03, y_pos, f"{label}:", transform=ax4.transAxes,
                 fontsize=size, fontweight=weight, color="#555", va="top")
        ax4.text(0.42, y_pos, value,      transform=ax4.transAxes,
                 fontsize=size, fontweight=weight, color=colour, va="top")
        y_pos -= 0.10

    ax4.text(0.03, y_pos - 0.05, description, transform=ax4.transAxes,
             fontsize=9, color=verdict_col, style="italic", va="top")

    ax4.set_title("Result")
    ax4.set_facecolor("#f9f9f9")
    for spine in ax4.spines.values():
        spine.set_visible(False)

    return fig


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    if len(sys.argv) < 2:
        print("Usage: python bfr_single.py path/to/recording.wav OR path/to/recordings_folder/")
        sys.exit(1)

    input_path = sys.argv[1]
    
    if os.path.isdir(input_path):
        files_to_analyse = sorted(glob.glob(os.path.join(input_path, "*.wav")))
        if not files_to_analyse:
            print(f"No .wav files found in {input_path}")
            sys.exit(1)
        
        # When analysing a folder, create a single multi-page PDF summary
        pdf_out_path = os.path.join(input_path, "bfr_comparison_summary.pdf")
        pdf_pages = PdfPages(pdf_out_path)
    else:
        files_to_analyse = [input_path]
        pdf_pages = None

    results = []

    for filepath in files_to_analyse:
        print(f"\n" + "="*60)
        print(f"Analysing: {filepath}")
        print(f"Note: C3 ({FUNDAMENTAL_HZ} Hz) — A string, 3rd fret")

        try:
            full_signal, sustain, onset_sample = load_sustain(filepath)
            bfr_db, E_fund, E_buzz, fft, freqs = compute_bfr(sustain)

            print(f"\nFundamental energy : {E_fund:.4e}")
            print(f"Buzz band energy   : {E_buzz:.4e}")
            print(f"BFR                : {bfr_db:+.2f} dB")
            
            fig = plot_analysis(filepath, full_signal, sustain, bfr_db, fft, freqs, onset_sample)
            
            if pdf_pages is not None:
                pdf_pages.savefig(fig, bbox_inches="tight")
                print(f"Added to summary PDF.")
            else:
                out_path = filepath.rsplit(".", 1)[0] + "_bfr_analysis.pdf"
                fig.savefig(out_path, bbox_inches="tight", dpi=150)
                print(f"Figure saved: {out_path}")
            
            plt.close(fig)
            
            results.append((os.path.basename(filepath), bfr_db))
        except Exception as e:
            print(f"Error analysing {filepath}: {e}")
            
    if pdf_pages is not None:
        pdf_pages.close()
        print(f"\nSaved multi-recording summary to: {pdf_out_path}")
            
    # Print comparison table at the end if evaluating a directory
    if len(files_to_analyse) > 1:
        print("\n" + "="*60)
        print("COMPARISON SUMMARY")
        print("="*60)
        print(f"{'Recording':<40} | {'BFR (dB)':>10}")
        print("-" * 53)
        # Sort by BFR score (lowest to highest = cleanest to buzziest)
        results.sort(key=lambda x: x[1])
        for name, bfr in results:
            verdict = "CLEAN" if bfr < -15 else ("MARGINAL" if bfr < -5 else "BUZZY")
            print(f"{name:<40} | {bfr:>7.2f} dB   ({verdict})")
        print("="*60)
        print("  (more negative = cleaner note; near 0 or positive = significant buzz)")

if __name__ == "__main__":
    main()
