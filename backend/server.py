#!/usr/bin/env python3
"""Local HTTP bridge connecting SignalOrb Desktop App to Whisper, SenseVoice, Ollama & TTS."""
import asyncio
import base64
import os
import subprocess
import tempfile
import traceback
from typing import Any

os.environ.setdefault("HF_HOME", "/run/media/meg/A460501D604FF498/hf-models")

import torch
import uvicorn
from faster_whisper import WhisperModel
from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from emotion_detect import EmotionDetector
from voice_assistant import SYSTEM_PROMPT, Speaker, chat_ollama

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
STT_MODEL = None
EMO_MODEL = None
SPEAKERS: dict[str, Speaker] = {}
MESSAGES: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]


def get_stt() -> WhisperModel:
    global STT_MODEL
    if STT_MODEL is None:
        STT_MODEL = WhisperModel(
            "deepdml/faster-whisper-large-v3-turbo-ct2",
            device=DEVICE,
            compute_type="int8" if DEVICE == "cuda" else "int8",
            local_files_only=True,
        )
    return STT_MODEL


def get_emo() -> EmotionDetector:
    global EMO_MODEL
    if EMO_MODEL is None:
        EMO_MODEL = EmotionDetector(device="cpu")
    return EMO_MODEL


def get_speaker(backend: str) -> Speaker:
    if backend not in SPEAKERS:
        # Keep Kokoro on CPU (0 MB VRAM, ~0.4s) so GPU VRAM stays free for Ollama + Whisper
        dev = "cpu" if backend == "kokoro" else DEVICE
        SPEAKERS[backend] = Speaker(backend, device=dev)
    return SPEAKERS[backend]


def resolve_tts(tts_backend: str, lang: str) -> str:
    if tts_backend == "auto":
        return "chatterbox" if lang == "ar" else "kokoro"
    return tts_backend


def infer_text_emotion(text: str) -> str:
    low = text.lower()
    if any(w in low for w in ("!", "happy", "awesome", "great", "love", "excited", "سعيد", "رائع", "ممتاز")):
        return "HAPPY"
    if any(w in low for w in ("sad", "sorry", "tired", "upset", "حزين", "تعبان", "آسف")):
        return "SAD"
    if any(w in low for w in ("angry", "hate", "fuck", "shit", "annoyed", "غاضب", "زعلان")):
        return "ANGRY"
    return "NEUTRAL"


def synth_b64(text: str, lang: str, mood: str, tts_backend: str) -> str:
    chosen = resolve_tts(tts_backend, lang)
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.close()
    try:
        get_speaker(chosen).speak(text, lang=lang, mood=mood, out_path=tmp.name)
        with open(tmp.name, "rb") as f:
            return base64.b64encode(f.read()).decode("ascii")
    finally:
        if os.path.exists(tmp.name):
            os.unlink(tmp.name)
        if chosen == "chatterbox" and torch.cuda.is_available():
            torch.cuda.empty_cache()


async def health(_request: Request) -> JSONResponse:
    return JSONResponse({"ok": True, "device": DEVICE})


def get_laptop_specs() -> dict[str, Any]:
    specs: dict[str, Any] = {
        "cpu": os.cpu_count() or 1,
        "ram_total_gb": 22.0,
        "gpu_name": "CPU Only",
        "vram_total_mb": 0,
        "vram_free_mb": 0,
        "work_free_gb": 0.0,
        "ollama_models": [],
    }
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    specs["ram_total_gb"] = round(int(line.split()[1]) / (1024 * 1024), 1)
                    break
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
            text=True, timeout=5,
        ).strip().splitlines()[0]
        name, tot, free = [x.strip() for x in out.split(",")]
        specs["gpu_name"] = name
        specs["vram_total_mb"] = int(tot)
        specs["vram_free_mb"] = int(free)
    except Exception:
        pass
    try:
        st = os.statvfs("/run/media/meg/WORK" if os.path.exists("/run/media/meg/WORK") else "/")
        specs["work_free_gb"] = round((st.f_bavail * st.f_frsize) / (1024 ** 3), 1)
    except Exception:
        pass
    try:
        ol = subprocess.check_output(["ollama", "list"], text=True, timeout=5).strip().splitlines()[1:]
        specs["ollama_models"] = [line.split()[0] for line in ol if line.strip()]
    except Exception:
        pass
    return specs


async def system_specs_endpoint(_request: Request) -> JSONResponse:
    return JSONResponse(get_laptop_specs())


def estimate_model_fit(model_id: str, vram_gb: float, ram_gb: float) -> tuple[str, float] | None:
    """Return (fit_label, est_gb) if compatible with this PC, or None if too heavy."""
    import re
    low = model_id.lower()
    is_quant = any(k in low for k in ("gguf", "q4", "q5", "q8", "int4", "int8", "awq", "gptq", "mlx", "ct2", "onnx"))
    m = re.search(r"(\d+(?:\.\d+)?)\s*b\b", low)
    params_b = float(m.group(1)) if m else None

    if params_b is not None:
        # Rough runtime footprint: ~0.65 GB/B for 4-bit quant, ~2.1 GB/B for fp16
        est_gb = round(params_b * (0.65 if is_quant else 2.1), 1)
    elif any(k in low for k in ("large-v3-turbo", "large-v3", "large")):
        est_gb = 1.6 if is_quant else 3.2
    elif any(k in low for k in ("medium", "base", "small", "tiny", "mini", "nano", "lite", "kokoro", "sensevoice")):
        est_gb = 0.8
    else:
        est_gb = 2.0

    # Strict hardware compatibility check against this PC's GPU VRAM and system RAM
    if vram_gb >= 1.5 and est_gb <= max(1.0, vram_gb - 0.6):
        return "Fits GPU", est_gb
    if est_gb <= max(2.0, ram_gb * 0.65):
        return "CPU / Offload", est_gb
    return None


async def hf_search_endpoint(request: Request) -> JSONResponse:
    try:
        from huggingface_hub import HfApi
        q = (request.query_params.get("q") or "").strip()
        task = (request.query_params.get("task") or "").strip() or None
        only_compatible = (request.query_params.get("compatible", "1") != "0")
        specs = get_laptop_specs()
        vram_gb = specs["vram_total_mb"] / 1024.0
        ram_gb = specs["ram_total_gb"]

        api = HfApi()
        models = list(api.list_models(search=q or None, filter=task, sort="downloads", limit=50))
        results = []
        for m in models:
            mid = m.id
            fitted = estimate_model_fit(mid, vram_gb, ram_gb)
            if fitted is None:
                if only_compatible:
                    continue
                fit, est_gb = "Too Heavy", 99.0
            else:
                fit, est_gb = fitted

            results.append({
                "id": mid,
                "downloads": getattr(m, "downloads", 0) or 0,
                "likes": getattr(m, "likes", 0) or 0,
                "task": getattr(m, "pipeline_tag", None) or task or "multimodal",
                "fit": fit,
                "est_gb": est_gb,
            })
            if len(results) >= 15:
                break
        return JSONResponse({"specs": specs, "results": results})
    except Exception as e:
        traceback.print_exc()
        return JSONResponse({"error": str(e)}, status_code=500)


async def hf_download_endpoint(request: Request) -> JSONResponse:
    prev_offline = os.environ.pop("HF_HUB_OFFLINE", None)
    try:
        from huggingface_hub import snapshot_download
        body = await request.json()
        repo_id = (body.get("repo_id") or "").strip()
        if not repo_id:
            return JSONResponse({"error": "Missing repo_id"}, status_code=400)
        dest_home = "/run/media/meg/WORK/hf-models" if os.path.exists("/run/media/meg/WORK") else os.environ["HF_HOME"]
        os.makedirs(dest_home, exist_ok=True)
        path = snapshot_download(repo_id=repo_id, cache_dir=os.path.join(dest_home, "hub"), local_files_only=False)
        return JSONResponse({"ok": True, "repo_id": repo_id, "path": path})
    except Exception as e:
        traceback.print_exc()
        return JSONResponse({"error": str(e)}, status_code=500)
    finally:
        if prev_offline is not None:
            os.environ["HF_HUB_OFFLINE"] = prev_offline


TOOL_HINTS = (
    "open", "launch", "start", "run", "exec", "shell", "bash", "terminal", "command",
    "file", "folder", "dir", "read", "write", "save", "create", "delete", "list",
    "volume", "mute", "unmute", "sound", "screenshot", "screen", "click", "type", "press",
    "hotkey", "cpu", "ram", "gpu", "vram", "disk", "space", "system", "stats", "browser",
    "url", "website", "youtube", "google", "افتح", "شغل", "ملف", "مجلد", "صوت", "شاشة", "لقطة", "نظام", "مساحة", "متصفح",
)


def needs_tools(text: str) -> bool:
    low = text.lower()
    return any(k in low for k in TOOL_HINTS)


async def speak_endpoint(request: Request) -> JSONResponse:
    try:
        body = await request.json()
        text = (body.get("text") or "").strip()
        tts = body.get("tts") or "auto"
        mood = body.get("mood") or "warm"
        if not text:
            return JSONResponse({"error": "Empty text"}, status_code=400)
        lang = "ar" if any("\u0600" <= ch <= "\u06FF" for ch in text) else "en"
        audio_b64 = await asyncio.to_thread(synth_b64, text, lang, mood, tts)
        return JSONResponse({"reply": text, "mood": mood, "lang": lang, "audio_b64": audio_b64})
    except Exception as e:
        traceback.print_exc()
        return JSONResponse({"error": str(e)}, status_code=500)


async def chat_endpoint(request: Request) -> JSONResponse:
    try:
        body = await request.json()
        text = (body.get("text") or "").strip()
        llm = body.get("llm") or "qwen2.5:3b"
        tts = body.get("tts") or "auto"
        if not text:
            return JSONResponse({"error": "Empty text"}, status_code=400)

        lang = "ar" if any("\u0600" <= ch <= "\u06FF" for ch in text) else "en"
        emotion = infer_text_emotion(text)
        MESSAGES.append({"role": "user", "content": f"[User emotion={emotion}] {text}"})
        use_tools = needs_tools(text)
        reply, mood = await asyncio.to_thread(chat_ollama, llm, MESSAGES, use_tools)
        audio_b64 = await asyncio.to_thread(synth_b64, reply, lang, mood, tts)
        return JSONResponse({"reply": reply, "mood": mood, "emotion": emotion, "lang": lang, "audio_b64": audio_b64})
    except Exception as e:
        traceback.print_exc()
        return JSONResponse({"error": str(e)}, status_code=500)


async def voice_turn_endpoint(request: Request) -> JSONResponse:
    in_tmp = None
    wav_tmp = None
    try:
        form = await request.form()
        upload = form.get("audio")
        llm = str(form.get("llm") or "qwen2.5:3b")
        tts = str(form.get("tts") or "auto")
        if upload is None:
            return JSONResponse({"error": "Missing audio"}, status_code=400)

        raw_bytes = await upload.read()
        in_tmp = tempfile.NamedTemporaryFile(suffix=".webm", delete=False)
        in_tmp.write(raw_bytes)
        in_tmp.close()

        wav_tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        wav_tmp.close()

        def _process_voice():
            subprocess.run(
                ["ffmpeg", "-y", "-i", in_tmp.name, "-ar", "16000", "-ac", "1", wav_tmp.name],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
            )
            segments, info = get_stt().transcribe(wav_tmp.name, beam_size=5, vad_filter=True)
            transcript = " ".join(s.text.strip() for s in segments).strip()
            emo = get_emo().analyze(wav_tmp.name)
            if not transcript:
                return {"transcript": "", "emotion": emo["emotion"], "reply": "", "mood": "calm"}

            MESSAGES.append({
                "role": "user",
                "content": f"[Voice language={info.language}, emotion={emo['emotion']}, event={emo['event']}] {transcript}",
            })
            reply, mood = chat_ollama(llm, MESSAGES, needs_tools(transcript))
            audio_b64 = synth_b64(reply, lang=info.language, mood=mood, tts_backend=tts)
            return {
                "transcript": transcript,
                "emotion": f"{emo['emotion']} ({emo['event']})",
                "reply": reply,
                "mood": mood,
                "lang": info.language,
                "audio_b64": audio_b64,
            }

        payload = await asyncio.to_thread(_process_voice)
        return JSONResponse(payload)
    except Exception as e:
        traceback.print_exc()
        return JSONResponse({"error": str(e)}, status_code=500)
    finally:
        for p in (in_tmp.name if in_tmp else None, wav_tmp.name if wav_tmp else None):
            if p and os.path.exists(p):
                os.unlink(p)


app = Starlette(
    routes=[
        Route("/health", health, methods=["GET"]),
        Route("/system-specs", system_specs_endpoint, methods=["GET"]),
        Route("/hf/search", hf_search_endpoint, methods=["GET"]),
        Route("/hf/download", hf_download_endpoint, methods=["POST"]),
        Route("/speak", speak_endpoint, methods=["POST"]),
        Route("/chat", chat_endpoint, methods=["POST"]),
        Route("/voice-turn", voice_turn_endpoint, methods=["POST"]),
    ]
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8787)
