# Local Arabic & English Speech Models (STT + Expressive TTS)

All model weights are stored in `/run/media/meg/A460501D604FF498/hf-models` (`HF_HOME`), and the Python 3.11 CUDA environment is at `/home/meg/speech-models/.venv`.

## 1. Speech-to-Text (Arabic + English)
**Model:** `deepdml/faster-whisper-large-v3-turbo-ct2` (CTranslate2, `int8_float16` on Quadro RTX 3000 CUDA)

```bash
cd /home/meg/speech-models
./.venv/bin/python transcribe.py audio.mp3                  # auto-detect Arabic or English
./.venv/bin/python transcribe.py audio.wav -l ar            # force Arabic
./.venv/bin/python transcribe.py audio.wav -l en --timestamps -o transcript.txt
```

## 2. Expressive Arabic & English TTS (with Feelings + Voice Cloning)
**Model:** `ResembleAI/chatterbox` (Multilingual, 23 languages including `ar` and `en`)

Control emotional expressiveness with `--exaggeration` (`0.25` calm → `0.5` natural → `0.85–1.3` expressive/emotional) and optionally clone any voice with `--ref-audio`:

```bash
cd /home/meg/speech-models
./.venv/bin/python speak_chatterbox.py "أهلاً بكم! أنا سعيد جداً بتجربة هذا الصوت المعبر." -l ar --exaggeration 0.85 -o out_ar.wav
./.venv/bin/python speak_chatterbox.py "I am so excited to run expressive speech locally!" -l en --exaggeration 0.85 -o out_en.wav
./.venv/bin/python speak_chatterbox.py "مرحباً!" -l ar --ref-audio my_voice.wav -o cloned_ar.wav
```

## 3. Lightweight Bilingual Arabic & English TTS (with Tashkeel & Voice Cloning)
**Model:** `silma-ai/silma-tts` (150M parameters, automatic Arabic diacritization/Tashkeel)

```bash
cd /home/meg/speech-models
./.venv/bin/python speak_silma.py "مرحبا! هذا اختبار سريع باللغة العربية." --ref-audio my_voice.wav --ref-text "Transcript of my_voice.wav" -o silma_ar.wav
```

## 4. Ultra-Fast Natural English TTS
**Model:** `hexgrad/Kokoro-82M` (82M parameters, ultra-fast)

```bash
cd /home/meg/speech-models
./.venv/bin/python speak_kokoro.py "Hello! This is Kokoro running locally." -v af_heart -o kokoro_en.wav
```

## 5. Speech Emotion Recognition (`SenseVoiceSmall`)
```bash
cd /home/meg/speech-models
./.venv/bin/python emotion_detect.py audio.wav
```

## 6. Live Emotion-Aware Voice Assistant + Computer Use
Combines **Silero VAD** (mic turn-taking) + **Whisper Turbo** (AR/EN STT) + **SenseVoiceSmall** (voice emotion) + **Ollama** (`wukong-4b-pro` / `qwen3-8b-pro` with `run_shell`, `open_url`, `type_text`, `press_hotkey` tools) + **Chatterbox Multilingual** (expressive voice reply):

```bash
cd /home/meg/speech-models
./.venv/bin/python voice_assistant.py
# Or with qwen3-8b-pro, custom cloned voice, or ultra-fast Kokoro English TTS:
./.venv/bin/python voice_assistant.py --llm qwen3-8b-pro:latest --ref-audio my_voice.wav
./.venv/bin/python voice_assistant.py --tts kokoro
```
