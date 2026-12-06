"""
VoiceForensics ML Model — RAVDESS-trained emotion classifier (91.32% acc).
Lazy-loads ONNX from HuggingFace Hub.
"""
from __future__ import annotations
import json
import pathlib
from typing import Optional

HF_REPO = "teyfikoz/voiceforensics-audio-model"
CACHE_DIR = pathlib.Path.home() / ".cache" / "voiceforensics"
EMOTION_ONNX = CACHE_DIR / "emotion_classifier.onnx"
META_FILE = CACHE_DIR / "metadata.json"

EMOTIONS = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]

_session = None
_meta: Optional[dict] = None


def _ensure_model():
    global _session, _meta
    if _session is not None:
        return _session, _meta
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if not EMOTION_ONNX.exists():
        try:
            from huggingface_hub import hf_hub_download
            hf_hub_download(repo_id=HF_REPO, filename="emotion_classifier.onnx",
                            local_dir=str(CACHE_DIR))
            hf_hub_download(repo_id=HF_REPO, filename="metadata.json",
                            local_dir=str(CACHE_DIR))
        except Exception:
            return None, None
    try:
        import onnxruntime as ort
        _session = ort.InferenceSession(str(EMOTION_ONNX), providers=["CPUExecutionProvider"])
        _meta = json.loads(META_FILE.read_text()) if META_FILE.exists() else {}
    except Exception:
        _session = None
    return _session, _meta


def predict_emotion(features) -> dict:
    """Predict emotion from 46-dim feature vector."""
    import numpy as np
    session, meta = _ensure_model()
    if session is None:
        return {}
    try:
        X = np.array([features], dtype=np.float32)
        outputs = session.run(None, {"float_input": X})
        pred_idx = int(outputs[0][0])
        emotion = EMOTIONS[pred_idx] if pred_idx < len(EMOTIONS) else "unknown"

        all_scores = {}
        if len(outputs) > 1 and hasattr(outputs[1][0], 'items'):
            raw = dict(outputs[1][0])
            total = sum(raw.values()) or 1
            all_scores = {EMOTIONS[int(k)]: v / total for k, v in raw.items() if int(k) < len(EMOTIONS)}
            confidence = all_scores.get(emotion, 0.5)
        else:
            confidence = 0.85  # default for GBM without probas
            all_scores = {emotion: confidence}

        return {
            "emotion": str(emotion),
            "confidence": float(confidence),
            "all_scores": {k: float(v) for k, v in all_scores.items()},
            "source": "onnx",
        }
    except Exception:
        return {}
