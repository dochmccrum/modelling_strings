import librosa
import numpy as np

def test_onset(f):
    y, sr = librosa.load(f, sr=44100, mono=True)
    
    # Method 1: Amplitude threshold
    max_amp = np.max(np.abs(y))
    threshold = 0.05 * max_amp
    amp_onset_sample = np.argmax(np.abs(y) > threshold)
    
    # Method 2: Librosa onset with threshold
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    onsets = librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr, backtrack=True, units='samples')
    onsets_frames = librosa.time_to_frames(librosa.samples_to_time(onsets, sr=sr), sr=sr)
    
    if len(onsets) > 0:
        strengths = onset_env[onsets_frames]
        max_str = np.max(strengths)
        # Find first onset that is at least 20% of the max strength
        valid_onsets = [o for o, s in zip(onsets, strengths) if s > 0.2 * max_str]
        lib_onset = valid_onsets[0] if valid_onsets else onsets[0]
    else:
        lib_onset = 0

    print(f"{f}:")
    print(f"  Amp threshold (5%): {amp_onset_sample/sr:.3f}s")
    print(f"  Librosa threshold (20%): {lib_onset/sr:.3f}s")
    print(f"  Max amp time: {np.argmax(np.abs(y))/sr:.3f}s")
    
for f in ["recordings/C-human-buzz.wav", "recordings/C-human-clean.wav"]:
    test_onset(f)
