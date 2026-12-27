#!/usr/bin/env python3
"""Bilingual Arabic & English TTS with voice cloning using SILMA TTS v1."""
import argparse
import os
import time

os.environ.setdefault("HF_HOME", "/run/media/meg/A460501D604FF498/hf-models")

from silma_tts.api import SilmaTTS


DEFAULT_REF_AUDIO = "/home/meg/speech-models/test_en.wav"
DEFAULT_REF_TEXT = "Hello, this is a quick test of Kokoro Text to Speech running locally on your laptop."


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthesize natural Arabic/English speech with SILMA TTS v1.")
    parser.add_argument("text", help="Arabic or English text (or mixed) to speak")
    parser.add_argument("-o", "--output", default="silma_out.wav", help="Output WAV path")
    parser.add_argument("--ref-audio", default=DEFAULT_REF_AUDIO, help="Reference voice WAV (3-8s)")
    parser.add_argument("--ref-text", default=DEFAULT_REF_TEXT, help="Transcript of the reference voice WAV")
    parser.add_argument("--speed", type=float, default=1.0, help="Speech speed (e.g. 0.8 - 1.3)")
    parser.add_argument("--no-tashkeel", action="store_true", help="Disable automatic Arabic diacritization")
    parser.add_argument("--no-normalizer", action="store_true", help="Disable NeMo number/text normalizer")
    args = parser.parse_args()

    t0 = time.time()
    tts = SilmaTTS(
        hf_cache_dir="/run/media/meg/A460501D604FF498/hf-models/hub",
        enable_normalizer=not args.no_normalizer,
        force_tashkeel=not args.no_tashkeel,
    )
    tts.infer(
        ref_file=args.ref_audio,
        ref_text=args.ref_text,
        gen_text=args.text,
        speed=args.speed,
        file_wave=args.output,
        normalize_numbers=not args.no_normalizer,
        force_tashkeel=not args.no_tashkeel,
    )
    print(f"Saved {args.output} in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
