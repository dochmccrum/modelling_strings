"""
Synthetic Dataset Generator
============================
Generates 144 .wav files: clean and buzzy versions of each note
across 6 guitar strings × 12 frets.

Output filenames: {string}_{fret}_{condition}.wav
Examples: E2_3_clean.wav, A2_7_buzzy.wav, e4_12_clean.wav

Usage:
    python generate_dataset.py [output_dir]
    (output_dir defaults to ./recordings)

Requires:
    pip install numpy soundfile
"""

import os
import sys
import numpy as np
import soundfile as sf

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────

SAMPLE_RATE      = 44100
DURATION_S       = 1.5      # total recording length in seconds
ATTACK_MS        = 20       # short attack to avoid clicks
DECAY_TAU_S      = 0.8      # exponential decay time constant (plucked string feel)

# Open string frequencies (Hz) — standard tuning
STRINGS = {
    "E2":  82.41,
    "A2": 110.00,
    "D3": 146.83,
    "G3": 196.00,
    "B3": 246.94,
    "e4": 329.63,
}

FRETS = range(1, 13)        # frets 1–12

# Buzz band — broadband noise added here for buzzy notes
BUZZ_BAND_HZ = (2000, 8000)
BUZZ_LEVEL   = 0.18         # amplitude of buzz noise relative to fundamental


# ─────────────────────────────────────────────────────────────────────────────
# SYNTHESIS
# ─────────────────────────────────────────────────────────────────────────────

def fret_frequency(open_hz, fret):
    """Each fret raises pitch by one semitone: f * 2^(1/12)."""
    return open_hz * (2 ** (fret / 12))


def envelope(n_samples, sr=SAMPLE_RATE, attack_ms=ATTACK_MS, tau_s=DECAY_TAU_S):
    """Short linear attack followed by exponential decay — models a plucked string."""
    env   = np.zeros(n_samples)
    attack_samples = int(attack_ms / 1000 * sr)

    # Attack
    env[:attack_samples] = np.linspace(0, 1, attack_samples)

    # Exponential decay
    t_decay = np.arange(n_samples - attack_samples) / sr
    env[attack_samples:] = np.exp(-t_decay / tau_s)

    return env


def synthesise_clean(fundamental_hz, n_samples, sr=SAMPLE_RATE):
    """
    Clean note: fundamental + 5 harmonics with decreasing amplitudes.
    Harmonic amplitudes follow 1/n (plucked string approximation).
    """
    t   = np.arange(n_samples) / sr
    sig = np.zeros(n_samples)

    for n in range(1, 6):
        harmonic_hz = fundamental_hz * n
        if harmonic_hz >= sr / 2:
            break                           # above Nyquist, skip
        amplitude = 1.0 / n
        sig += amplitude * np.sin(2 * np.pi * harmonic_hz * t)

    sig *= envelope(n_samples, sr)
    return sig / np.max(np.abs(sig)) * 0.8  # normalise to 80% full scale


def synthesise_buzzy(fundamental_hz, n_samples, sr=SAMPLE_RATE,
                     buzz_band=BUZZ_BAND_HZ, buzz_level=BUZZ_LEVEL):
    """
    Buzzy note: clean signal plus bandpass noise in the buzz band,
    with amplitude-modulated rattling to mimic string-fret contact.
    """
    sig = synthesise_clean(fundamental_hz, n_samples, sr)

    # Generate white noise then bandpass-filter it to the buzz band
    rng        = np.random.default_rng(seed=int(fundamental_hz * 100))
    noise      = rng.standard_normal(n_samples)
    noise      = bandpass(noise, buzz_band[0], buzz_band[1], sr)

    # Modulate the buzz noise with the string envelope so it decays naturally
    env        = envelope(n_samples, sr, attack_ms=5, tau_s=0.3)
    buzz       = noise * env * buzz_level

    # Add a low-frequency rattle modulation (~60 Hz) — mimics string-fret impact
    t          = np.arange(n_samples) / sr
    rattle     = 0.5 * (1 + np.sin(2 * np.pi * 60 * t))
    buzz       *= rattle

    combined   = sig + buzz
    return combined / np.max(np.abs(combined)) * 0.8


def bandpass(signal, low_hz, high_hz, sr=SAMPLE_RATE):
    """Simple FFT-domain bandpass filter."""
    spectrum = np.fft.rfft(signal)
    freqs    = np.fft.rfftfreq(len(signal), d=1.0 / sr)
    mask     = (freqs < low_hz) | (freqs > high_hz)
    spectrum[mask] = 0
    return np.fft.irfft(spectrum, n=len(signal))


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    out_dir  = sys.argv[1] if len(sys.argv) > 1 else "./calibration_dataset"
    os.makedirs(out_dir, exist_ok=True)

    n_samples = int(DURATION_S * SAMPLE_RATE)
    total     = len(STRINGS) * len(list(FRETS)) * 2
    count     = 0

    print(f"Generating {total} files into {out_dir}/\n")

    for string_name, open_hz in STRINGS.items():
        for fret in FRETS:
            freq = fret_frequency(open_hz, fret)

            for condition, synth_fn in [("clean", synthesise_clean),
                                        ("buzzy", synthesise_buzzy)]:
                filename = f"{string_name}_{fret}_{condition}.wav"
                filepath = os.path.join(out_dir, filename)

                audio = synth_fn(freq, n_samples)
                sf.write(filepath, audio, SAMPLE_RATE, subtype="PCM_24")

                count += 1
                print(f"  [{count:3d}/{total}]  {filename:30s}  {freq:.2f} Hz")

    print(f"\nDone. {count} files written to {out_dir}/")


if __name__ == "__main__":
    main()
