#!/usr/bin/env python3
"""Ultra-fast natural English TTS using Kokoro-82M."""
import argparse
import os
import time

os.environ.setdefault("HF_HOME", "/run/media/meg/A460501D604FF498/hf-models")

import numpy as np
import soundfile as sf
from kokoro import KPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthesize natural English speech with Kokoro-82M.")
    parser.add_argument("text", help="English text to speak")
    parser.add_argument("-o", "--output", default="kokoro_out.wav", help="Output WAV path")
    parser.add_argument("-v", "--voice", default="af_heart", help="Voice ID (e.g. af_heart, af_bella, am_adam, bf_emma, bm_george)")
    parser.add_argument("-s", "--speed", type=float, default=1.0, help="Speech speed (0.5 - 2.0)")
    parser.add_argument("--lang", default="a", help="'a' for American English, 'b' for British English")
    args = parser.parse_args()

    t0 = time.time()
    pipeline = KPipeline(lang_code=args.lang, repo_id="hexgrad/Kokoro-82M")
    chunks = []
    for _, _, audio in pipeline(args.text, voice=args.voice, speed=args.speed):
        chunks.append(audio)

    full_audio = np.concatenate(chunks) if chunks else np.array([], dtype=np.float32)
    sf.write(args.output, full_audio, 24000)
    dur = len(full_audio) / 24000.0
    print(f"Saved {args.output} ({dur:.2f}s audio generated in {time.time() - t0:.2f}s)")


if __name__ == "__main__":
    main()
