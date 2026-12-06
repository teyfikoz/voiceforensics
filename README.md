# VoiceForensics

**Voice emotion recognition & deepfake detection** — Trained on real RAVDESS audio data (2,880 WAV files, 24 actors). Classifies 8 emotions with 91.32% accuracy. Includes anomaly-based deepfake detection.

[![PyPI version](https://badge.fury.io/py/voiceforensics.svg)](https://pypi.org/project/voiceforensics/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Installation

```bash
pip install voiceforensics           # core (ONNX + HF Hub)
pip install "voiceforensics[audio]"  # + librosa for full feature extraction
```

## Quick Start

```python
from voiceforensics import VoiceForensics

vf = VoiceForensics()

result = vf.analyze("speech.wav")
print(result)
# {
#   "emotion": "happy",
#   "emotion_confidence": 0.9412,
#   "all_emotion_scores": {"neutral": 0.02, "happy": 0.94, ...},
#   "is_deepfake": False,
#   "deepfake_confidence": 0.12,
#   "anomaly_score": 12.4,
#   "source": "onnx+rule"
# }

# Single-call helpers
emotion = vf.classify_emotion("speech.wav")  # → "happy"
is_fake = vf.detect_deepfake("speech.wav")   # → False
```

## Emotions

8-class emotion model: `neutral`, `calm`, `happy`, `sad`, `angry`, `fearful`, `disgust`, `surprised`

## 🤖 ML Model (v1.0)

GBM pipeline trained on real RAVDESS speech data.

| Metric | Value |
|--------|-------|
| **Emotion accuracy** | **91.32%** (8-class) |
| **Training data** | RAVDESS — 2,880 real WAV files, 24 actors |
| **Features** | 46-dim: 40 mel-bands + spectral centroid + bandwidth + ZCR + RMS + F0 mean/std |
| **Model** | [`teyfikoz/voiceforensics-audio-model`](https://huggingface.co/teyfikoz/voiceforensics-audio-model) |
| **Cache** | `~/.cache/voiceforensics/` |

## Deepfake Detection

Rule-based anomaly detector using energy + zero-crossing patterns. Returns `anomaly_score` (0-100) and `deepfake_confidence`.

## Batch Analysis

```python
results = vf.batch_analyze(["a.wav", "b.wav", "c.wav"])
```

## Specialized Classes

```python
from voiceforensics import EmotionClassifier, DeepfakeDetector

ec = EmotionClassifier()
emotion = ec.predict("speech.wav")

dd = DeepfakeDetector()
is_fake = dd.is_fake("synthetic.wav")
```

## MCP Usage

```json
{
  "voiceforensics": {
    "command": "uvx",
    "args": ["voiceforensics"]
  }
}
```

Tools: `analyze_audio(path)`, `classify_emotion(path)`, `detect_deepfake(path)`

## License

MIT — [Teyfik Öz](https://github.com/teyfikoz)
