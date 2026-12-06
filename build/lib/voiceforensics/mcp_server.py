from mcp.server.fastmcp import FastMCP
from . import VoiceForensics

mcp = FastMCP("voiceforensics")
_vf = VoiceForensics()


@mcp.tool()
def analyze_audio(audio_path: str) -> dict:
    """Analyze an audio file for emotion and deepfake signals."""
    return _vf.analyze(audio_path)


@mcp.tool()
def classify_emotion(audio_path: str) -> str:
    """Classify the emotion in an audio file."""
    return _vf.classify_emotion(audio_path)


@mcp.tool()
def detect_deepfake(audio_path: str) -> bool:
    """Detect if an audio file is a deepfake/synthetic voice."""
    return _vf.detect_deepfake(audio_path)


if __name__ == "__main__":
    mcp.run(transport="stdio")
