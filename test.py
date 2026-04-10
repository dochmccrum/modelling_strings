import librosa
import numpy as np

for f in ["recordings/C-human-buzz.wav", "recordings/C-human-clean.wav"]:
    y, sr = librosa.load(f, sr=44100, mono=True)
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    onsets = librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr, units='samples', backtrack=True)
    onsets_frames = librosa.time_to_frames(librosa.samples_to_time(onsets, sr=sr), sr=sr)
    best = onsets[np.argmax(onset_env[onsets_frames])] if len(onsets) > 0 else 0
    print(f, best, best/sr)

