from dataclasses import dataclass, field
from typing import List, Optional

EMOTIONS = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]


@dataclass
class EmotionResult:
    emotion: str
    confidence: float
    all_scores: dict = field(default_factory=dict)
    source: str = "rule"

    def to_dict(self) -> dict:
        return {
            "emotion": self.emotion,
            "confidence": round(self.confidence, 4),
            "all_scores": {k: round(v, 4) for k, v in self.all_scores.items()},
            "source": self.source,
        }


@dataclass
class ForensicsResult:
    is_deepfake: bool
    deepfake_confidence: float
    anomaly_score: float
    emotion: Optional[EmotionResult] = None
    warnings: List[str] = field(default_factory=list)
    source: str = "rule"

    def to_dict(self) -> dict:
        return {
            "is_deepfake": self.is_deepfake,
            "deepfake_confidence": round(self.deepfake_confidence, 4),
            "anomaly_score": round(self.anomaly_score, 4),
            "emotion": self.emotion.to_dict() if self.emotion else None,
            "warnings": self.warnings,
            "source": self.source,
        }
