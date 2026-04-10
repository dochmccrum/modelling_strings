"""
BFR Calibration Script
===========================
Analyses a dataset of recordings to ascertain the optimal threshold for fret buzz detection.

Expected Naming Convention:
Place all dataset recordings in a folder. Name them as:
  [StringName]_[FretNumber]_[Label].wav

Examples:
  A2_3_clean.wav
  E2_5_buzz.wav
  G3_12_clean.wav

String Names: E2, A2, D3, G3, B3, E4
Labels: clean, buzz
"""

import sys
import os
import glob
import numpy as np
import matplotlib.pyplot as plt
import librosa
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

SAMPLE_RATE      = 44100        
SUSTAIN_START_MS = 100          # Skip attack transient (ms)
SUSTAIN_DURATION_MS = 500       # Duration of analysis window (ms)

FUND_WINDOW_HZ   = 50           # ±Hz around fundamental
BUZZ_BAND_HZ     = (2000, 8000) # Buzz energy block

# Standard tuning open string fundamental frequencies
OPEN_STRINGS = {
    "E2": 82.41,
    "A2": 110.00,
    "D3": 146.83,
    "G3": 196.00,
    "B3": 246.94,
    "E4": 329.63
}

# ─────────────────────────────────────────────────────────────────────────────
# CORE FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def get_fundamental(string_name, fret_number):
    """Calculate fundamental frequency for a specific string and fret using equal temperament."""
    if string_name not in OPEN_STRINGS:
        raise ValueError(f"Unknown string: {string_name}")
    open_freq = OPEN_STRINGS[string_name]
    return open_freq * (2 ** (fret_number / 12.0))

def load_sustain(filepath):
    """Load audio and isolate exactly SUSTAIN_DURATION_MS after the primary attack transient."""
    y, file_sr = librosa.load(filepath, sr=None, mono=True)
    if file_sr != SAMPLE_RATE:
        y = librosa.resample(y, orig_sr=file_sr, target_sr=SAMPLE_RATE)

    onset_env = librosa.onset.onset_strength(y=y, sr=SAMPLE_RATE)
    onsets = librosa.onset.onset_detect(onset_envelope=onset_env, sr=SAMPLE_RATE, units='samples', backtrack=True)
    
    if len(onsets) > 0:
        onsets_frames = librosa.time_to_frames(librosa.samples_to_time(onsets, sr=SAMPLE_RATE), sr=SAMPLE_RATE)
        strengths = onset_env[onsets_frames]
        max_str = np.max(strengths)
        valid_onsets = [o for o, s in zip(onsets, strengths) if s > 0.20 * max_str]
        onset_sample = valid_onsets[0] if valid_onsets else onsets[0]
    else:
        onset_sample = 0

    start_offset = int(SUSTAIN_START_MS / 1000 * SAMPLE_RATE)
    start = onset_sample + start_offset
    length = int(SUSTAIN_DURATION_MS / 1000 * SAMPLE_RATE)

    if start + length > len(y):
        sustain = y[start:]
    else:
        sustain = y[start : start + length]

    return sustain

def compute_bfr(sustain, fundamental_hz):
    """Compute Buzz-to-Fundamental Ratio (BFR)."""
    N = len(sustain)
    window = np.hanning(N)
    fft   = np.abs(np.fft.rfft(sustain * window))
    freqs = np.fft.rfftfreq(N, d=1.0 / SAMPLE_RATE)

    fund_mask = (freqs >= fundamental_hz - FUND_WINDOW_HZ) & \
                (freqs <= fundamental_hz + FUND_WINDOW_HZ)
    buzz_mask = (freqs >= BUZZ_BAND_HZ[0]) & (freqs <= BUZZ_BAND_HZ[1])

    E_fund = np.sum(fft[fund_mask] ** 2)
    E_buzz = np.sum(fft[buzz_mask] ** 2)

    if E_fund == 0:
        return 0

    return 10 * np.log10(E_buzz / E_fund)

# ─────────────────────────────────────────────────────────────────────────────
# CALIBRATION
# ─────────────────────────────────────────────────────────────────────────────

def calibrate(dataset_path):
    files = glob.glob(os.path.join(dataset_path, "*.wav"))
    if not files:
        print(f"No WAV files found in {dataset_path}")
        return

    features = []
    labels = []  # 0 for clean, 1 for buzz
    names = []

    print(f"Extracting features from {len(files)} files...")
    for f in files:
        basename = os.path.basename(f).replace(".wav", "")
        parts = basename.split("_")
        if len(parts) != 3:
            print(f"Skipping {basename} (invalid naming. Use String_Fret_Label.wav)")
            continue
        
        string_name, fret_num_str, label_str = parts
        label_str = label_str.lower()
        if label_str not in ["clean", "buzz"]:
            print(f"Skipping {basename} (label must be 'clean' or 'buzz')")
            continue
            
        is_buzz = 1 if label_str == "buzz" else 0
        try:
            fret_num = int(fret_num_str)
            fund_hz = get_fundamental(string_name, fret_num)
        except Exception as e:
            print(f"Skipping {basename} (invalid string/fret formatting: {e})")
            continue

        try:
            sustain = load_sustain(f)
            bfr = compute_bfr(sustain, fund_hz)
            
            features.append(bfr)
            labels.append(is_buzz)
            names.append(basename)
            print(f"  {basename:<15} : Fun={fund_hz:6.1f}Hz | BFR {bfr:6.2f} dB")
        except Exception as e:
            print(f"Error processing {basename}: {e}")

    features = np.array(features)
    labels = np.array(labels)

    if len(features) == 0:
        print("No valid recordings processed.")
        return

    # Search for optimal threshold
    min_bfr = np.min(features)
    max_bfr = np.max(features)
    thresholds = np.linspace(min_bfr, max_bfr, 1000)
    
    best_acc = 0
    best_thresh = 0
    
    for t in thresholds:
        preds = (features >= t).astype(int) # Greater than threshold = buzz (1)
        acc = accuracy_score(labels, preds)
        
        if acc > best_acc:
            best_acc = acc
            best_thresh = t

    print("\n" + "="*60)
    print("CALIBRATION RESULTS")
    print("="*60)
    print(f"Total Samples Analysed : {len(features)}")
    print(f"Optimal BFR Threshold  : {best_thresh:.2f} dB")
    print(f"Maximum Accuracy       : {best_acc*100:.1f} %")
    
    # ── PLOT RESULTS
    clean_bfrs = features[labels == 0]
    buzz_bfrs  = features[labels == 1]
    
    plt.figure(figsize=(10, 6))
    
    # Scatter points loosely along y-axis to visualize overlap easily
    plt.scatter(clean_bfrs, np.random.normal(0, 0.05, len(clean_bfrs)), color="#2a9d8f", label="Clean", alpha=0.7)
    plt.scatter(buzz_bfrs, np.random.normal(0.5, 0.05, len(buzz_bfrs)), color="#e76f51", label="Buzz", alpha=0.7)
    
    plt.axvline(best_thresh, color="black", linestyle="--", label=f"Threshold ({best_thresh:.1f} dB)")
    plt.yticks([0, 0.5], ["Clean", "Buzz"])
    plt.xlabel("Buzz-to-Fundamental Ratio (dB)")
    plt.title("BFR Calibration: Clean vs Buzzy Dataset Distribution")
    plt.legend()
    plt.grid(True, alpha=0.25)
    
    out_path = os.path.join(dataset_path, "calibration_results.pdf")
    plt.savefig(out_path, bbox_inches="tight")
    print(f"\nCalibration scatter plot saved to {out_path}")
    plt.close()

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python bfr_calibrate.py path/to/dataset_folder/")
        sys.exit(1)
    calibrate(sys.argv[1])
