# VoiceForensics

**Voice emotion recognition & deepfake detection** — Trained on real RAVDESS audio data (2,880 WAV files, 24 actors). Classifies 8 emotions with 91.32% accuracy. Includes anomaly-based deepfake detection.

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Installation

VoiceForensics is **not published on PyPI** (see [Training data license](#training-data-license)).
Install from GitHub:

```bash
pip install "voiceforensics @ git+https://github.com/teyfikoz/voiceforensics"          # core (ONNX + HF Hub)
pip install "voiceforensics[audio] @ git+https://github.com/teyfikoz/voiceforensics"   # + librosa (needed for the ML emotion model)
```

## Quick Start

<!-- readme-test: skip -->
```python
from voiceforensics import VoiceForensics

vf = VoiceForensics()

result = vf.analyze("speech.wav")
print(result)
# Shape of the result with the [audio] extra (values depend on the file):
# {'emotion': 'happy', 'emotion_confidence': 0.94,
#  'all_emotion_scores': {'neutral': 0.02, 'calm': 0.01, 'happy': 0.94, ...},
#  'is_deepfake': False, 'deepfake_confidence': 0.0, 'anomaly_score': 0.0,
#  'warnings': [], 'source': 'onnx+rule'}

# Single-call helpers
emotion = vf.classify_emotion("speech.wav")  # → e.g. "happy"
is_fake = vf.detect_deepfake("speech.wav")   # → e.g. False
```

Without librosa (core install) the ML emotion model is not used: `analyze()` falls back to a
rule-based result (`'source': 'rule'`) whose emotion is a rough RMS/zero-crossing guess with
confidence 0.5. Only 16-bit PCM WAV files are supported by the fallback reader.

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

A simple rule-based heuristic, **not a trained deepfake model**: it adds 30 points for very
low energy (RMS < 0.005) and 20 for a very high zero-crossing rate (> 0.3), so
`anomaly_score` is 0, 20, 30 or 50; `is_deepfake` is `True` only when both fire (score 50)
and `deepfake_confidence` is `anomaly_score / 100`. Treat it as a signal-quality flag, not
as evidence that audio is synthetic.

## Batch Analysis

<!-- readme-test: skip -->
```python
results = vf.batch_analyze(["a.wav", "b.wav", "c.wav"])
```

## Specialized Classes

<!-- readme-test: skip -->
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
    "args": ["--from", "voiceforensics[audio,mcp] @ git+https://github.com/teyfikoz/voiceforensics",
             "python", "-m", "voiceforensics.mcp_server"]
  }
}
```

Tools: `analyze_audio(path)`, `classify_emotion(path)`, `detect_deepfake(path)`

## Training data license

The emotion model was trained on the [RAVDESS](https://zenodo.org/records/1188976) dataset
(Livingstone & Russo, 2018), which is licensed **CC BY-NC-SA 4.0** (non-commercial,
share-alike). The model weights downloaded from
[`teyfikoz/voiceforensics-audio-model`](https://huggingface.co/teyfikoz/voiceforensics-audio-model)
are derived from that data and are therefore for **non-commercial use only**. The MIT
license below covers this package's source code, not the RAVDESS-derived model weights.

## License

MIT — [Teyfik Öz](https://github.com/teyfikoz) (source code; see the training data note above for the model weights)
