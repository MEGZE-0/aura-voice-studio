#!/usr/bin/env python3
"""Expressive Arabic & English TTS with emotion control using Chatterbox Multilingual."""
import argparse
import os
import time

os.environ.setdefault("HF_HOME", "/run/media/meg/A460501D604FF498/hf-models")

import perth
import soundfile as sf
import torch
from chatterbox.mtl_tts import ChatterboxMultilingualTTS

if getattr(perth, "PerthImplicitWatermarker", None) is None:
    class _NoOpWatermarker:
        def apply_watermark(self, wav, sample_rate=None):
            return wav
    perth.PerthImplicitWatermarker = _NoOpWatermarker


def main() -> None:
    parser = argparse.ArgumentParser(description="Expressive Arabic/English TTS with Chatterbox Multilingual.")
    parser.add_argument("text", help="Text to speak")
    parser.add_argument("-l", "--language", default="en", help="Language code: 'en', 'ar', etc.")
    parser.add_argument("-o", "--output", default="chatterbox_out.wav", help="Output WAV path")
    parser.add_argument("--ref-audio", default=None, help="Optional reference voice WAV for zero-shot cloning")
    parser.add_argument("--exaggeration", type=float, default=0.6, help="Emotion/expressiveness (0.25 calm -> 0.5 natural -> 1.2+ dramatic)")
    parser.add_argument("--cfg-weight", type=float, default=0.5, help="Pacing/adherence (0.3-0.7; lower = slower/more expressive)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", choices=["cuda", "cpu"])
    args = parser.parse_args()

    t0 = time.time()
    model = ChatterboxMultilingualTTS.from_pretrained(device=args.device)

    kwargs = {
        "language_id": args.language,
        "exaggeration": args.exaggeration,
        "cfg_weight": args.cfg_weight,
    }
    if args.ref_audio:
        kwargs["audio_prompt_path"] = args.ref_audio

    wav = model.generate(args.text, **kwargs)
    audio_np = wav.squeeze(0).detach().cpu().numpy()
    sf.write(args.output, audio_np, model.sr)
    dur = len(audio_np) / model.sr
    print(f"Saved {args.output} ({dur:.2f}s audio generated in {time.time() - t0:.2f}s)")


if __name__ == "__main__":
    main()
