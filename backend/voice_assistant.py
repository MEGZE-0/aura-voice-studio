#!/usr/bin/env python3
"""
Local Emotion-Aware Arabic/English Voice Assistant with Computer-Use Tools.

Pipeline:
  1. Mic + Silero VAD (CPU) -> segments speech turns automatically
  2. Whisper Large-v3-Turbo (CUDA) -> accurate Arabic & English transcription
  3. SenseVoiceSmall (CPU) -> detects user emotion & audio events from voice
  4. Ollama LLM (wukong-4b-pro / qwen3-8b-pro) -> warm, human-like replies + computer-use tools
  5. Chatterbox Multilingual / Kokoro -> speaks back with matching emotional exaggeration
"""
import argparse
import ctypes
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from typing import Any

os.environ.setdefault("HF_HOME", "/run/media/meg/A460501D604FF498/hf-models")

for _cublas in (
    "/home/meg/indextts-2.5/.venv/lib/python3.11/site-packages/nvidia/cublas/lib/libcublas.so.12",
    "/home/meg/.local/lib/ollama/cuda_v12/libcublas.so.12",
):
    if os.path.exists(_cublas):
        ctypes.CDLL(_cublas, mode=ctypes.RTLD_GLOBAL)
        break

import numpy as np
import perth
import requests
import sounddevice as sd
import soundfile as sf
import torch
from faster_whisper import WhisperModel
from silero_vad import load_silero_vad

from emotion_detect import EmotionDetector

if getattr(perth, "PerthImplicitWatermarker", None) is None:
    class _NoOpWatermarker:
        def apply_watermark(self, wav, sample_rate=None):
            return wav
    perth.PerthImplicitWatermarker = _NoOpWatermarker

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"

EMOTION_TO_EXAGGERATION = {
    "calm": 0.35,
    "neutral": 0.50,
    "warm": 0.65,
    "empathetic": 0.70,
    "excited": 0.90,
    "happy": 0.85,
    "playful": 0.85,
    "serious": 0.45,
}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "open_app",
            "description": "Launch a desktop application on Linux (e.g. firefox, brave-browser, code, nautilus, gnome-terminal, spotify, vlc).",
            "parameters": {
                "type": "object",
                "properties": {
                    "app_name": {"type": "string", "description": "Application binary or desktop name"}
                },
                "required": ["app_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "Run a bash command on the user's Linux laptop (check files, system info, control volume, list processes, etc.).",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute"}
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "open_url",
            "description": "Open a website or URL in the default browser.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Full URL starting with http:// or https://"}
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "type_text",
            "description": "Type text into the currently focused window on screen.",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "Text to type"}
                },
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "press_hotkey",
            "description": "Press a keyboard shortcut (e.g. ['ctrl', 'c'] or ['alt', 'tab']).",
            "parameters": {
                "type": "object",
                "properties": {
                    "keys": {"type": "array", "items": {"type": "string"}}
                },
                "required": ["keys"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "mouse_click",
            "description": "Click the mouse at (x, y) screen coordinates.",
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "integer"},
                    "y": {"type": "integer"},
                    "button": {"type": "string", "enum": ["left", "right", "middle"]}
                },
                "required": ["x", "y"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_system_stats",
            "description": "Get live CPU, RAM, GPU VRAM, and disk usage of the laptop.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files and folders in a directory.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Directory path"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_text_file",
            "description": "Read the contents of a text file (up to 4000 chars).",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_text_file",
            "description": "Write or create a text file on disk.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"}
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "manage_volume",
            "description": "Control system audio volume (up, down, mute, unmute, or set percentage 0-100).",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["up", "down", "mute", "unmute", "set"]},
                    "percent": {"type": "integer"}
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "take_screenshot",
            "description": "Take a screenshot of the current desktop screen.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]

SYSTEM_PROMPT = """You are a warm, natural, emotionally intelligent local AI companion running on the user's laptop.
You speak both Arabic and English fluently—always reply in the same language the user spoke.
You receive:
- The user's transcribed words
- The user's detected voice emotion (e.g., HAPPY, SAD, ANGRY, NEUTRAL, Laughter, Sigh)

Respond like a real, caring human: concise (1-3 natural sentences for voice), expressive, and empathetic to their mood.
When the user asks you to do something on their computer (open apps/URLs, run commands, type, check system status), use the provided tools.
Start EVERY final spoken reply with a mood tag in brackets so your voice matches your feeling, choosing one of:
[MOOD: warm], [MOOD: excited], [MOOD: empathetic], [MOOD: calm], [MOOD: playful], [MOOD: serious]
Example: "[MOOD: warm] Hey! I'm doing great, and it's awesome to hear you sounding so happy today!"
"""


def execute_tool(name: str, args: dict[str, Any]) -> str:
    try:
        if name == "open_app":
            app = args["app_name"].strip()
            subprocess.Popen(app.split(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return f"Launched {app}"
        if name == "run_shell":
            res = subprocess.run(
                args["command"], shell=True, capture_output=True, text=True, timeout=15
            )
            out = (res.stdout + "\n" + res.stderr).strip()
            return out[:1500] if out else f"Exit code {res.returncode}"
        if name == "open_url":
            subprocess.Popen(["xdg-open", args["url"]], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return f"Opened {args['url']}"
        if name == "type_text":
            import pyautogui
            pyautogui.write(args["text"], interval=0.02)
            return f"Typed text ({len(args['text'])} chars)"
        if name == "press_hotkey":
            import pyautogui
            pyautogui.hotkey(*args["keys"])
            return f"Pressed {'+'.join(args['keys'])}"
        if name == "mouse_click":
            import pyautogui
            pyautogui.click(x=int(args["x"]), y=int(args["y"]), button=args.get("button", "left"))
            return f"Clicked ({args['x']}, {args['y']})"
        if name == "get_system_stats":
            res = subprocess.run(
                "free -h && echo '---' && nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader && echo '---' && df -h / /run/media/meg/WORK",
                shell=True, capture_output=True, text=True, timeout=10,
            )
            return res.stdout.strip()[:1500]
        if name == "list_files":
            p = os.path.expanduser(args["path"])
            items = sorted(os.listdir(p))[:60]
            return "\n".join(items) if items else "(empty directory)"
        if name == "read_text_file":
            with open(os.path.expanduser(args["path"]), "r", encoding="utf-8", errors="replace") as f:
                return f.read(4000)
        if name == "write_text_file":
            p = os.path.expanduser(args["path"])
            os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
            with open(p, "w", encoding="utf-8") as f:
                f.write(args["content"])
            return f"Saved {p}"
        if name == "manage_volume":
            act = args["action"]
            cmd_map = {
                "up": "pactl set-sink-volume @DEFAULT_SINK@ +10%",
                "down": "pactl set-sink-volume @DEFAULT_SINK@ -10%",
                "mute": "pactl set-sink-mute @DEFAULT_SINK@ 1",
                "unmute": "pactl set-sink-mute @DEFAULT_SINK@ 0",
                "set": f"pactl set-sink-volume @DEFAULT_SINK@ {int(args.get('percent', 50))}%",
            }
            subprocess.run(cmd_map[act], shell=True, check=False)
            return f"Volume action '{act}' applied"
        if name == "take_screenshot":
            import pyautogui
            out = "/tmp/signalorb_screen.png"
            img = pyautogui.screenshot()
            img.save(out)
            return f"Screenshot saved to {out} ({img.width}x{img.height})"
    except Exception as e:
        return f"Tool error: {e}"
    return "Unknown tool"


def chat_ollama(model: str, messages: list[dict[str, Any]], use_tools: bool = True) -> tuple[str, str]:
    payload_base: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
        "think": False,
        "keep_alive": "10m",
        "options": {"num_ctx": 4096, "num_predict": 220},
    }
    if use_tools:
        payload_base["tools"] = TOOLS
    for _ in range(4):
        resp = requests.post(OLLAMA_URL, json=payload_base, timeout=60)
        if resp.status_code == 400 and "think" in payload_base:
            payload_base.pop("think", None)
            resp = requests.post(OLLAMA_URL, json=payload_base, timeout=60)
        resp.raise_for_status()
        msg = resp.json()["message"]
        messages.append(msg)

        tool_calls = msg.get("tool_calls") or []
        if not tool_calls:
            content = msg.get("content", "").strip()
            mood = "warm"
            m = re.match(r"^\[MOOD:\s*([a-zA-Z]+)\]\s*", content, re.IGNORECASE)
            if m:
                mood = m.group(1).lower()
                content = content[m.end():].strip()
            return content, mood

        for tc in tool_calls:
            fn = tc["function"]
            fn_name = fn["name"]
            fn_args = fn.get("arguments", {})
            if isinstance(fn_args, str):
                fn_args = json.loads(fn_args)
            print(f"  [Tool] {fn_name}({fn_args})")
            result = execute_tool(fn_name, fn_args)
            messages.append({"role": "tool", "content": result})

    return "Done.", "warm"


def record_utterance_vad(vad_model, sample_rate: int = 16000) -> np.ndarray:
    """Listen on microphone using Silero VAD until user finishes speaking."""
    chunk_size = 512  # Silero VAD requires 512 samples at 16kHz (32ms)
    ring_pre: list[np.ndarray] = []
    speech_chunks: list[np.ndarray] = []
    speaking = False
    silence_chunks = 0
    max_silence_chunks = int(0.85 * sample_rate / chunk_size)  # 0.85s pause ends turn

    print("\n🎤 Listening... (speak in Arabic or English, Ctrl+C to quit)")
    with sd.InputStream(samplerate=sample_rate, channels=1, dtype="float32", blocksize=chunk_size) as stream:
        while True:
            audio_chunk, _ = stream.read(chunk_size)
            mono = audio_chunk[:, 0].copy()
            prob = vad_model(torch.from_numpy(mono), sample_rate).item()

            if not speaking:
                ring_pre.append(mono)
                if len(ring_pre) > 10:
                    ring_pre.pop(0)
                if prob > 0.55:
                    speaking = True
                    speech_chunks.extend(ring_pre)
                    speech_chunks.append(mono)
                    silence_chunks = 0
                    print("  🗣️  Hearing you...", end="\r", flush=True)
            else:
                speech_chunks.append(mono)
                if prob < 0.35:
                    silence_chunks += 1
                    if silence_chunks >= max_silence_chunks:
                        break
                else:
                    silence_chunks = 0

    return np.concatenate(speech_chunks)


def play_audio(audio: np.ndarray, sr: int) -> None:
    try:
        sd.play(audio, sr)
        sd.wait()
    except Exception:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            sf.write(tmp.name, audio, sr)
            subprocess.run(["aplay", "-q", tmp.name], check=False)
            os.unlink(tmp.name)


class Speaker:
    def __init__(self, backend: str, device: str, ref_audio: str | None = None) -> None:
        self.backend = backend
        self.device = device
        self.ref_audio = ref_audio
        if backend == "chatterbox":
            from chatterbox.mtl_tts import ChatterboxMultilingualTTS
            self.model = ChatterboxMultilingualTTS.from_pretrained(device=device)
        elif backend == "kokoro":
            from kokoro import KPipeline
            self.model = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", device=device)
        else:
            raise ValueError(f"Unsupported backend: {backend}")

    def speak(self, text: str, lang: str, mood: str, out_path: str | None = None) -> None:
        if self.backend == "chatterbox":
            exag = EMOTION_TO_EXAGGERATION.get(mood, 0.6)
            lang_id = "ar" if lang == "ar" else "en"
            kwargs: dict[str, Any] = {"language_id": lang_id, "exaggeration": exag, "cfg_weight": 0.5}
            if self.ref_audio:
                kwargs["audio_prompt_path"] = self.ref_audio
            wav = self.model.generate(text, **kwargs)
            audio_np = wav.squeeze(0).detach().cpu().numpy()
            sr = self.model.sr
        else:
            chunks = [a for _, _, a in self.model(text, voice="af_heart", speed=1.0)]
            audio_np = np.concatenate(chunks) if chunks else np.zeros(1, dtype=np.float32)
            sr = 24000

        if out_path:
            sf.write(out_path, audio_np, sr)
        else:
            play_audio(audio_np, sr)


def main() -> None:
    parser = argparse.ArgumentParser(description="Live Emotion-Aware Arabic/English Voice Assistant.")
    parser.add_argument("--llm", default="wukong-4b-pro:latest", help="Ollama model name (e.g. wukong-4b-pro:latest, qwen3-8b-pro:latest)")
    parser.add_argument("--tts", default="chatterbox", choices=["chatterbox", "kokoro"], help="TTS engine")
    parser.add_argument("--ref-audio", default=None, help="Optional reference voice WAV for Chatterbox voice cloning")
    parser.add_argument("--audio-file", default=None, help="Process a single WAV/MP3 file instead of live mic")
    parser.add_argument("--out-wav", default=None, help="Save spoken reply to WAV instead of playing on speakers")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading models (device={device}, llm={args.llm}, tts={args.tts})...")
    vad_model = load_silero_vad(onnx=True)
    stt_model = WhisperModel("deepdml/faster-whisper-large-v3-turbo-ct2", device=device, compute_type="int8_float16" if device == "cuda" else "int8")
    emotion_model = EmotionDetector(device="cpu")
    speaker = Speaker(args.tts, device=device, ref_audio=args.ref_audio)

    messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]

    while True:
        try:
            if args.audio_file:
                wav_path = args.audio_file
                cleanup = False
            else:
                audio_np = record_utterance_vad(vad_model)
                tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
                sf.write(tmp.name, audio_np, 16000)
                wav_path = tmp.name
                cleanup = True

            t0 = time.time()
            segments, info = stt_model.transcribe(wav_path, beam_size=5, vad_filter=True)
            user_text = " ".join(s.text.strip() for s in segments).strip()
            emo = emotion_model.analyze(wav_path)
            if cleanup:
                os.unlink(wav_path)

            if not user_text:
                if args.audio_file:
                    break
                continue

            print(f"  You ({info.language}, {emo['emotion']}/{emo['event']}): {user_text}")
            messages.append({
                "role": "user",
                "content": f"[Voice language={info.language}, emotion={emo['emotion']}, event={emo['event']}] {user_text}",
            })

            reply_text, mood = chat_ollama(args.llm, messages)
            print(f"  Assistant [mood={mood}, {time.time() - t0:.1f}s]: {reply_text}")
            speaker.speak(reply_text, lang=info.language, mood=mood, out_path=args.out_wav)

            if args.audio_file:
                break
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break


if __name__ == "__main__":
    main()
