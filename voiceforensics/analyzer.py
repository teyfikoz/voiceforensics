"""Rule-based fallback analyzer for voice forensics (no librosa required)."""
import pathlib
import struct
import math
import wave as _wave
from .schemas import EmotionResult, ForensicsResult, EMOTIONS


def _read_wav_samples(path: str):
    """Robust WAV reader using stdlib wave — handles LIST/JUNK chunks correctly."""
    try:
        with _wave.open(path, 'rb') as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)
        if sampwidth == 2:
            n = len(raw) // 2
            limit = min(n, 22050 * 3)
            all_samples = [struct.unpack_from("<h", raw, i * 2)[0] / 32768.0 for i in range(limit)]
            # Mix to mono if stereo
            if n_channels == 2:
                samples = [(all_samples[i] + all_samples[i + 1]) / 2.0
                           for i in range(0, len(all_samples) - 1, 2)]
            else:
                samples = all_samples
        else:
            samples = None
        return samples, framerate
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
    # anomaly is capped at 50 by the two checks above; '> 50' was unreachable
    is_fake = anomaly >= 50

    return ForensicsResult(
        is_deepfake=is_fake,
        deepfake_confidence=anomaly / 100.0,
        anomaly_score=anomaly,
        emotion=emotion,
        source="rule",
    )
