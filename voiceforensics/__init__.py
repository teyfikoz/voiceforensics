"""VoiceForensics — Emotion recognition & deepfake detection for audio files."""
from .version import __version__
from .schemas import EmotionResult, ForensicsResult, EMOTIONS
from .analyzer import rule_analyze


class VoiceForensics:
    """Main interface for voice forensics analysis."""

    def analyze(self, audio_path: str) -> dict:
        """Analyze audio for emotion and deepfake signals.

        Returns combined ML + rule result. Falls back to rule-only if
        librosa or ONNX model is unavailable.
        """
        try:
            from .feature_extractor import extract_features
            from .ml_model import predict_emotion

            features = extract_features(audio_path)
            if features is not None:
                emotion_result = predict_emotion(features) or {}
                rule = rule_analyze(audio_path)
                emotion_val = emotion_result.get("emotion") or "unknown"
                return {
                    "emotion": str(emotion_val),
                    "emotion_confidence": float(emotion_result.get("confidence", 0.0)),
                    "all_emotion_scores": emotion_result.get("all_scores", {}),
                    "is_deepfake": rule.is_deepfake,
                    "deepfake_confidence": float(rule.deepfake_confidence),
                    "anomaly_score": float(rule.anomaly_score),
                    "warnings": rule.warnings,
                    "source": "onnx+rule",
                }
        except Exception:
            pass

        result = rule_analyze(audio_path)
        d = result.to_dict()
        # Guarantee emotion is always a str
        raw_emotion = d.get("emotion")
        if isinstance(raw_emotion, dict):
            d["emotion"] = str(raw_emotion.get("emotion", "unknown"))
        elif raw_emotion is None:
            d["emotion"] = "unknown"
        else:
            d["emotion"] = str(raw_emotion)
        return d

    def classify_emotion(self, audio_path: str) -> str:
        result = self.analyze(audio_path)
        return result.get("emotion", "unknown")

    def detect_deepfake(self, audio_path: str) -> bool:
        result = self.analyze(audio_path)
        return result.get("is_deepfake", False)

    def batch_analyze(self, paths: list) -> list:
        return [self.analyze(p) for p in paths]


class EmotionClassifier:
    def __init__(self):
        self._vf = VoiceForensics()

    def predict(self, audio_path: str) -> str:
        return self._vf.classify_emotion(audio_path)

    def predict_batch(self, paths: list) -> list:
        return [self.predict(p) for p in paths]


class DeepfakeDetector:
    def __init__(self):
        self._vf = VoiceForensics()

    def is_fake(self, audio_path: str) -> bool:
        return self._vf.detect_deepfake(audio_path)


__all__ = ["VoiceForensics", "EmotionClassifier", "DeepfakeDetector",
           "EmotionResult", "ForensicsResult", "EMOTIONS", "__version__"]
