"""
LibROSA feature extractor — 46-dim vector matching RAVDESS training.
Features: 40 mel-band means + spectral centroid + bandwidth + ZCR + RMS + f0_mean + f0_std
"""
import numpy as np
from typing import Optional


def extract_features(audio_path) -> Optional[np.ndarray]:
    """Return 46-dim float32 feature vector, or None on failure.

    Accepts a file path (str/Path) or a pre-loaded numpy ndarray (assumed sr=22050).
    """
    if isinstance(audio_path, np.ndarray):
        return extract_features_from_array(audio_path, sr=22050)
    try:
        import librosa
        y, sr = librosa.load(str(audio_path), sr=22050, duration=3.0, mono=True)
        # mono=True handles stereo automatically; still guard for edge cases
        if y.ndim == 2:
            y = y.mean(axis=0)
        if len(y) == 0 or len(y) < sr // 4:
            return None

        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=40)
        mel_mean = mel.mean(axis=1)
        centroid = librosa.feature.spectral_centroid(y=y, sr=sr).mean()
        bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr).mean()
        zcr = librosa.feature.zero_crossing_rate(y).mean()
        rms = librosa.feature.rms(y=y).mean()

        try:
            f0, _, _ = librosa.pyin(y, fmin=50, fmax=400, sr=sr)
            f0_valid = f0[~np.isnan(f0)]
            f0_mean = float(f0_valid.mean()) if len(f0_valid) else 0.0
            f0_std = float(f0_valid.std()) if len(f0_valid) else 0.0
        except Exception:
            f0_mean, f0_std = 0.0, 0.0

        features = np.concatenate([mel_mean, [centroid, bandwidth, zcr, rms, f0_mean, f0_std]]).astype(np.float32)
        features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
        return features
    except Exception:
        return None


def extract_features_from_array(y: np.ndarray, sr: int = 22050) -> Optional[np.ndarray]:
    """Extract from an audio array already in memory."""
    try:
        import librosa
        # Ensure mono
        if y.ndim == 2:
            y = y.mean(axis=0)
        if len(y) == 0:
            return None
        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=40)
        mel_mean = mel.mean(axis=1)
        centroid = librosa.feature.spectral_centroid(y=y, sr=sr).mean()
        bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr).mean()
        zcr = librosa.feature.zero_crossing_rate(y).mean()
        rms = librosa.feature.rms(y=y).mean()
        f0_mean, f0_std = 0.0, 0.0
        try:
            f0, _, _ = librosa.pyin(y, fmin=50, fmax=400, sr=sr)
            f0_valid = f0[~np.isnan(f0)]
            f0_mean = float(f0_valid.mean()) if len(f0_valid) else 0.0
            f0_std = float(f0_valid.std()) if len(f0_valid) else 0.0
        except Exception:
            pass
        features = np.concatenate([mel_mean, [centroid, bandwidth, zcr, rms, f0_mean, f0_std]]).astype(np.float32)
        features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
        return features
    except Exception:
        return None
