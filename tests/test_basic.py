def test_version():
    import voiceforensics
    assert voiceforensics.__version__ == "1.0.2"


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
