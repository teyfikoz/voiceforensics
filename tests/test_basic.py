def test_version():
    import voiceforensics
    assert voiceforensics.__version__ == "1.0.3"


def test_import():
    from voiceforensics import VoiceForensics
    assert VoiceForensics is not None


def test_emotions_list():
    from voiceforensics import EMOTIONS
    assert len(EMOTIONS) == 8
    assert "angry" in EMOTIONS


def test_nonexistent_file():
    from voiceforensics import VoiceForensics
    vf = VoiceForensics()
    result = vf.analyze("/tmp/does_not_exist.wav")
    assert isinstance(result, dict)
    assert "is_deepfake" in result or "warnings" in result


def test_emotion_classifier():
    from voiceforensics import EmotionClassifier
    ec = EmotionClassifier()
    assert ec is not None


def _write_wav(path, samples, sr=22050):
    import struct
    import wave

    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes(b"".join(struct.pack("<h", int(max(-1.0, min(1.0, x)) * 32767)) for x in samples))


def test_rule_deepfake_flag_reachable(tmp_path):
    """Quiet, high-ZCR audio hits both heuristics (anomaly 50) and must be flagged.
    The threshold used to be '> 50', which the capped score could never exceed."""
    from voiceforensics.analyzer import rule_analyze

    path = tmp_path / "noise.wav"
    _write_wav(path, [0.003 * (1 if i % 2 else -1) for i in range(22050)])
    result = rule_analyze(str(path))
    assert result.anomaly_score == 50.0
    assert result.is_deepfake is True


def test_rule_normal_tone_not_flagged(tmp_path):
    import math

    from voiceforensics.analyzer import rule_analyze

    path = tmp_path / "tone.wav"
    _write_wav(path, [0.3 * math.sin(2 * math.pi * 220 * i / 22050) for i in range(22050)])
    result = rule_analyze(str(path))
    assert result.anomaly_score == 0.0
    assert result.is_deepfake is False
