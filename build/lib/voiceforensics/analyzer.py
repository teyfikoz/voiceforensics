"""Rule-based fallback analyzer for voice forensics (no librosa required)."""
import pathlib
import struct
import math
from .schemas import EmotionResult, ForensicsResult, EMOTIONS


def _read_wav_samples(path: str):
    """Minimal WAV reader — returns (samples_float, sample_rate) or (None, None)."""
    try:
        with open(path, "rb") as f:
            header = f.read(44)
        riff, size, wave = header[:4], header[4:8], header[8:12]
        if riff != b"RIFF" or wave != b"WAVE":
            return None, None
        sample_rate = struct.unpack_from("<I", header, 24)[0]
        bits = struct.unpack_from("<H", header, 34)[0]
        with open(path, "rb") as f:
            f.seek(44)
            raw = f.read()
        if bits == 16:
            n = len(raw) // 2
            samples = [struct.unpack_from("<h", raw, i * 2)[0] / 32768.0 for i in range(min(n, 22050 * 3))]
        else:
            samples = None
        return samples, sample_rate
    except Exception:
        return None, None


def _rms(samples) -> float:
    if not samples:
        return 0.0
    return math.sqrt(sum(x * x for x in samples) / len(samples))


def _zero_crossing_rate(samples) -> float:
    if len(samples) < 2:
        return 0.0
    crossings = sum(1 for i in range(1, len(samples)) if samples[i - 1] * samples[i] < 0)
    return crossings / len(samples)


def rule_analyze(audio_path: str) -> ForensicsResult:
    p = pathlib.Path(audio_path)
    if not p.exists():
        return ForensicsResult(is_deepfake=False, deepfake_confidence=0.0, anomaly_score=0.0,
                               warnings=["File not found"])

    samples, sr = _read_wav_samples(audio_path)
    if samples is None:
        return ForensicsResult(is_deepfake=False, deepfake_confidence=0.0, anomaly_score=0.0,
                               warnings=["Could not parse WAV; install librosa for full support"])

    rms = _rms(samples)
    zcr = _zero_crossing_rate(samples)

    # Rough heuristic: very low RMS + very high ZCR = suspicious
    anomaly = 0.0
    if rms < 0.005:
        anomaly += 30
    if zcr > 0.3:
        anomaly += 20
    anomaly = min(anomaly, 100.0)

    # Rough emotion from ZCR + RMS
    if rms > 0.1 and zcr > 0.15:
        emotion_name = "angry"
    elif rms < 0.02:
        emotion_name = "neutral"
    elif zcr < 0.08:
        emotion_name = "sad"
    else:
        emotion_name = "calm"

    emotion = EmotionResult(emotion=emotion_name, confidence=0.5,
                            all_scores={emotion_name: 0.5}, source="rule")
    is_fake = anomaly > 50

    return ForensicsResult(
        is_deepfake=is_fake,
        deepfake_confidence=anomaly / 100.0,
        anomaly_score=anomaly,
        emotion=emotion,
        source="rule",
    )
