#!/usr/bin/env python3
"""Fast & accurate Arabic + English Speech-to-Text using faster-whisper large-v3-turbo."""
import argparse
import ctypes
import os
import sys
import time

os.environ.setdefault("HF_HOME", "/run/media/meg/A460501D604FF498/hf-models")

for _cublas in (
    "/home/meg/indextts-2.5/.venv/lib/python3.11/site-packages/nvidia/cublas/lib/libcublas.so.12",
    "/home/meg/.local/lib/ollama/cuda_v12/libcublas.so.12",
):
    if os.path.exists(_cublas):
        ctypes.CDLL(_cublas, mode=ctypes.RTLD_GLOBAL)
        break

import torch
from faster_whisper import WhisperModel


def main() -> None:
    parser = argparse.ArgumentParser(description="Transcribe Arabic/English audio with Whisper Large-v3-Turbo.")
    parser.add_argument("audio", help="Path to audio/video file (wav, mp3, m4a, ogg, mp4, etc.)")
    parser.add_argument("-l", "--language", default=None, help="Language code ('ar', 'en', or omit for auto-detect)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", choices=["cuda", "cpu"])
    parser.add_argument("--compute-type", default=None, help="e.g. int8_float16, float16, int8")
    parser.add_argument("--timestamps", action="store_true", help="Print segment timestamps")
    parser.add_argument("-o", "--output", default=None, help="Optional output .txt file path")
    args = parser.parse_args()

    compute_type = args.compute_type or ("int8_float16" if args.device == "cuda" else "int8")

    t0 = time.time()
    model = WhisperModel("deepdml/faster-whisper-large-v3-turbo-ct2", device=args.device, compute_type=compute_type)
    segments, info = model.transcribe(
        args.audio,
        language=args.language,
        beam_size=5,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500},
    )

    lines = []
    for seg in segments:
        text = seg.text.strip()
        if args.timestamps:
            line = f"[{seg.start:6.2f}s -> {seg.end:6.2f}s] {text}"
        else:
            line = text
        lines.append(line)
        print(line)

    elapsed = time.time() - t0
    print(f"\n[Detected: {info.language} ({info.language_probability:.0%}) | Audio: {info.duration:.2f}s | Done in {elapsed:.2f}s]", file=sys.stderr)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
