#!/usr/bin/env python3
"""Speech Emotion Recognition & Audio Event Detection using SenseVoiceSmall."""
import argparse
import os
import re
from pathlib import Path

os.environ.setdefault("HF_HOME", "/run/media/meg/A460501D604FF498/hf-models")

from funasr import AutoModel

TAG_RE = re.compile(r"<\|([^|]+)\|>")


def find_sensevoice_dir() -> str:
    base = Path(os.environ["HF_HOME"]) / "hub" / "models--FunAudioLLM--SenseVoiceSmall" / "snapshots"
    if base.exists():
        snaps = sorted(base.iterdir())
        if snaps:
            return str(snaps[-1])
    return "FunAudioLLM/SenseVoiceSmall"


class EmotionDetector:
    """Detects speaker emotion and non-speech audio events (laughter, sighs, etc.)."""

    def __init__(self, device: str = "cpu") -> None:
        self.model = AutoModel(
            model=find_sensevoice_dir(),
            hub="hf",
            device=device,
            disable_update=True,
            log_level="ERROR",
        )

    def analyze(self, audio_path: str) -> dict:
        res = self.model.generate(
            input=audio_path,
            cache={},
            language="auto",
            use_itn=False,
            batch_size_s=60,
        )
        raw = res[0].get("text", "") if res else ""
        tags = TAG_RE.findall(raw)
        # SenseVoice emits tags like: <|en|><|HAPPY|><|Speech|><|woitn|>
        lang = tags[0] if len(tags) >= 1 else "unknown"
        emotion = tags[1] if len(tags) >= 2 else "NEUTRAL"
        event = tags[2] if len(tags) >= 3 else "Speech"
        clean_text = TAG_RE.sub("", raw).strip()
        return {
            "language": lang,
            "emotion": emotion,
            "event": event,
            "raw_tags": tags,
            "text": clean_text,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect emotion and audio events from speech.")
    parser.add_argument("audio", help="Path to audio file")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = parser.parse_args()

    detector = EmotionDetector(device=args.device)
    result = detector.analyze(args.audio)
    print(f"Emotion: {result['emotion']} | Event: {result['event']} | Lang: {result['language']}")
    if result["text"]:
        print(f"Text: {result['text']}")


if __name__ == "__main__":
    main()
