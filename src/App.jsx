import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Check,
  Copy,
  Cpu,
  Download,
  Mic,
  MicOff,
  Pause,
  Play,
  RotateCcw,
  Search,
  Send,
  SlidersHorizontal,
  Sparkles,
  Volume2,
  X,
} from 'lucide-react';
import SignalOrb from './SignalOrb';

const STATE_HINTS = {
  idle: 'Ready · Click the orb or mic to talk',
  listening: 'Listening · Hearing your voice and emotion',
  thinking: 'Thinking · Reasoning & running computer tools',
  speaking: 'Speaking · Expressive Arabic & English voice',
};

const PRESETS = [
  { name: 'Cobalt Sky', color: '#2852f5', highlight: '#7ec9ff' },
  { name: 'Aurora Emerald', color: '#0ea572', highlight: '#6ef3c5' },
  { name: 'Sunset Ember', color: '#e84825', highlight: '#ffb36b' },
  { name: 'Amethyst Pulse', color: '#7c3aed', highlight: '#d8b4fe' },
  { name: 'Solar Gold', color: '#d97706', highlight: '#fde68a' },
  { name: 'Glacier Rose', color: '#db2777', highlight: '#93c5fd' },
];

const DEFAULT_SETTINGS = {
  userName: 'Meg',
  greetOnStart: true,
  color: '#2852f5',
  highlight: '#7ec9ff',
  size: 260,
  speed: 1,
  intensity: 1,
  sensitivity: 1,
  followPointer: true,
  paused: false,
  useManualLevel: false,
  manualLevel: 0.45,
  llmModel: 'qwen2.5:3b',
  ttsEngine: 'auto',
  backendUrl: 'http://127.0.0.1:8787',
};

function loadSettings() {
  try {
    const raw = localStorage.getItem('signalorb_studio_settings_v2');
    return raw ? { ...DEFAULT_SETTINGS, ...JSON.parse(raw) } : DEFAULT_SETTINGS;
  } catch {
    return DEFAULT_SETTINGS;
  }
}

export default function App() {
  const [settings, setSettings] = useState(loadSettings);
  const [orbState, setOrbState] = useState('idle');
  const [liveLevel, setLiveLevel] = useState(undefined);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [backendOnline, setBackendOnline] = useState(false);
  const [prompt, setPrompt] = useState('');
  const [transcript, setTranscript] = useState('');
  const [reply, setReply] = useState('');
  const [detectedEmotion, setDetectedEmotion] = useState('NEUTRAL');
  const [assistantMood, setAssistantMood] = useState('warm');
  const [recording, setRecording] = useState(false);
  const [modelsOpen, setModelsOpen] = useState(false);
  const [modelsTab, setModelsTab] = useState('hf');
  const [specs, setSpecs] = useState(null);
  const [hfQuery, setHfQuery] = useState('qwen2.5 3b gguf');
  const [hfTask, setHfTask] = useState('');
  const [hfOnlyCompatible, setHfOnlyCompatible] = useState(true);
  const [hfResults, setHfResults] = useState([]);
  const [hfLoading, setHfLoading] = useState(false);
  const [downloadingId, setDownloadingId] = useState('');
  const [downloadMsg, setDownloadMsg] = useState('');
  const [copiedPrompt, setCopiedPrompt] = useState(false);
  const [updateInfo, setUpdateInfo] = useState(null);
  const greetedRef = useRef(false);

  useEffect(() => {
    const off = window.desktopEnv?.onUpdateStatus?.((payload) => {
      setUpdateInfo(payload);
    });
    return () => off?.();
  }, []);

  const mediaRecorderRef = useRef(null);
  const audioChunksRef = useRef([]);
  const audioCtxRef = useRef(null);
  const rafRef = useRef(0);
  const currentAudioRef = useRef(null);

  useEffect(() => {
    try {
      localStorage.setItem('signalorb_studio_settings_v2', JSON.stringify(settings));
    } catch {
      // ignore storage quota errors
    }
  }, [settings]);

  useEffect(() => {
    let active = true;
    const check = async () => {
      try {
        const res = await fetch(`${settings.backendUrl}/health`, { signal: AbortSignal.timeout(1500) });
        if (active) setBackendOnline(res.ok);
      } catch {
        if (active) setBackendOnline(false);
      }
    };
    check();
    const id = setInterval(check, 6000);
    return () => {
      active = false;
      clearInterval(id);
    };
  }, [settings.backendUrl]);

  const stopMeter = useCallback(() => {
    cancelAnimationFrame(rafRef.current);
    rafRef.current = 0;
    setLiveLevel(undefined);
  }, []);

  const playAudioWithLevel = useCallback(
    async (base64Wav) => {
      stopMeter();
      if (currentAudioRef.current) {
        currentAudioRef.current.pause();
      }
      const bytes = Uint8Array.from(atob(base64Wav), (c) => c.charCodeAt(0));
      const blob = new Blob([bytes], { type: 'audio/wav' });
      const url = URL.createObjectURL(blob);
      const audio = new Audio(url);
      currentAudioRef.current = audio;

      const ctx = audioCtxRef.current || new AudioContext();
      audioCtxRef.current = ctx;
      if (ctx.state === 'suspended') await ctx.resume();

      const src = ctx.createMediaElementSource(audio);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 256;
      src.connect(analyser);
      analyser.connect(ctx.destination);

      const data = new Uint8Array(analyser.frequencyBinCount);
      setOrbState('speaking');

      const tick = () => {
        if (audio.paused || audio.ended) return;
        analyser.getByteFrequencyData(data);
        let sum = 0;
        for (let i = 0; i < data.length; i++) sum += data[i];
        const avg = sum / (data.length * 255);
        setLiveLevel(Math.min(1, avg * 2.4));
        rafRef.current = requestAnimationFrame(tick);
      };

      audio.onplay = () => {
        rafRef.current = requestAnimationFrame(tick);
      };
      audio.onended = () => {
        stopMeter();
        URL.revokeObjectURL(url);
        setOrbState('idle');
      };
      await audio.play();
    },
    [stopMeter]
  );

  useEffect(() => {
    if (!backendOnline || !settings.greetOnStart || greetedRef.current) return;
    greetedRef.current = true;
    const name = (settings.userName || '').trim();
    const greeting = name ? `Hi ${name}! I'm ready whenever you are.` : `Hi! I'm ready whenever you are.`;
    setReply(greeting);
    setAssistantMood('warm');
    setOrbState('thinking');

    fetch(`${settings.backendUrl}/speak`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text: greeting, tts: settings.ttsEngine, mood: 'warm' }),
    })
      .then((r) => r.json())
      .then((data) => {
        if (data.audio_b64) return playAudioWithLevel(data.audio_b64);
        setOrbState('idle');
      })
      .catch(() => setOrbState('idle'));
  }, [backendOnline, settings.greetOnStart, settings.userName, settings.backendUrl, settings.ttsEngine, playAudioWithLevel]);

  const sendTextTurn = async (e) => {
    e?.preventDefault();
    const text = prompt.trim();
    if (!text) return;
    setPrompt('');
    setTranscript(text);
    setOrbState('thinking');

    if (!backendOnline) {
      setReply('Backend offline — start server.py in /home/meg/speech-models to talk with your local AI.');
      setOrbState('idle');
      return;
    }

    try {
      const res = await fetch(`${settings.backendUrl}/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          text,
          llm: settings.llmModel,
          tts: settings.ttsEngine,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || res.statusText);
      if (data.emotion) setDetectedEmotion(data.emotion);
      setReply(data.reply || '');
      setAssistantMood(data.mood || 'warm');
      if (data.audio_b64) {
        await playAudioWithLevel(data.audio_b64);
      } else {
        setOrbState('idle');
      }
    } catch (err) {
      setReply(`Error: ${err.message}`);
      setOrbState('idle');
    }
  };

  const toggleMic = async () => {
    if (recording) {
      mediaRecorderRef.current?.stop();
      setRecording(false);
      stopMeter();
      setOrbState('thinking');
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const ctx = audioCtxRef.current || new AudioContext();
      audioCtxRef.current = ctx;
      if (ctx.state === 'suspended') await ctx.resume();

      const src = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 256;
      src.connect(analyser);
      const data = new Uint8Array(analyser.frequencyBinCount);

      setOrbState('listening');
      setRecording(true);
      audioChunksRef.current = [];

      const mr = new MediaRecorder(stream);
      mediaRecorderRef.current = mr;

      const tick = () => {
        if (mr.state !== 'recording') return;
        analyser.getByteFrequencyData(data);
        let sum = 0;
        for (let i = 0; i < data.length; i++) sum += data[i];
        setLiveLevel(Math.min(1, (sum / (data.length * 255)) * 2.8));
        rafRef.current = requestAnimationFrame(tick);
      };

      mr.ondataavailable = (ev) => {
        if (ev.data.size > 0) audioChunksRef.current.push(ev.data);
      };
      mr.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop());
        stopMeter();
        if (!backendOnline) {
          setReply('Voice captured, but backend server.py is offline.');
          setOrbState('idle');
          return;
        }
        setOrbState('thinking');
        const blob = new Blob(audioChunksRef.current, { type: mr.mimeType || 'audio/webm' });
        const form = new FormData();
        form.append('audio', blob, 'mic.webm');
        form.append('llm', settings.llmModel);
        form.append('tts', settings.ttsEngine);

        try {
          const res = await fetch(`${settings.backendUrl}/voice-turn`, { method: 'POST', body: form });
          const data = await res.json();
          setTranscript(data.transcript || '');
          setDetectedEmotion(data.emotion || 'NEUTRAL');
          setReply(data.reply || '');
          setAssistantMood(data.mood || 'warm');
          if (data.audio_b64) {
            await playAudioWithLevel(data.audio_b64);
          } else {
            setOrbState('idle');
          }
        } catch (err) {
          setReply(`Voice turn failed: ${err.message}`);
          setOrbState('idle');
        }
      };

      mr.start();
      rafRef.current = requestAnimationFrame(tick);
    } catch (err) {
      setReply(`Microphone error: ${err.message}`);
      setRecording(false);
      setOrbState('idle');
    }
  };

  const updateSetting = (key, value) => setSettings((prev) => ({ ...prev, [key]: value }));
  const effectiveLevel = settings.useManualLevel ? settings.manualLevel : liveLevel;

  const openModelsModal = async () => {
    setModelsOpen(true);
    if (!backendOnline) return;
    try {
      const r = await fetch(`${settings.backendUrl}/system-specs`);
      if (r.ok) setSpecs(await r.json());
    } catch {
      // ignore
    }
  };

  const searchHfModels = async (e) => {
    e?.preventDefault();
    if (!backendOnline) return;
    setHfLoading(true);
    setDownloadMsg('');
    try {
      const params = new URLSearchParams({
        q: hfQuery,
        task: hfTask,
        compatible: hfOnlyCompatible ? '1' : '0',
      });
      const r = await fetch(`${settings.backendUrl}/hf/search?${params.toString()}`);
      const data = await r.json();
      if (data.specs) setSpecs(data.specs);
      setHfResults(data.results || []);
    } catch (err) {
      setDownloadMsg(`Search error: ${err.message}`);
    } finally {
      setHfLoading(false);
    }
  };

  const downloadHfModel = async (repoId) => {
    if (!backendOnline || downloadingId) return;
    setDownloadingId(repoId);
    setDownloadMsg(`Downloading ${repoId} to WORK drive...`);
    try {
      const r = await fetch(`${settings.backendUrl}/hf/download`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ repo_id: repoId }),
      });
      const data = await r.json();
      if (!r.ok) throw new Error(data.error || r.statusText);
      setDownloadMsg(`Downloaded ${repoId} -> ${data.path}`);
    } catch (err) {
      setDownloadMsg(`Download failed: ${err.message}`);
    } finally {
      setDownloadingId('');
    }
  };

  const aiSetupPrompt = `You are helping me extend my local SignalOrb Voice Studio setup on Ubuntu Linux.
Hardware specs:
- GPU: ${specs?.gpu_name || 'NVIDIA Quadro RTX 3000'} (${specs?.vram_total_mb || 6144} MiB VRAM)
- RAM: ${specs?.ram_total_gb || 22} GB | CPU threads: ${specs?.cpu || 12}
- Free space on WORK drive: ${specs?.work_free_gb || 49} GB (/run/media/meg/WORK)

Current architecture:
- Backend & Python venv: /home/meg/speech-models/server.py (port 8787) and /home/meg/speech-models/voice_assistant.py
- STT: deepdml/faster-whisper-large-v3-turbo-ct2 (Arabic & English)
- Emotion: FunAudioLLM/SenseVoiceSmall (CPU)
- TTS: Kokoro-82M (CPU EN) + ResembleAI/chatterbox (AR) + silma-ai/silma-tts
- Brain (Ollama): ${settings.llmModel} (installed: ${(specs?.ollama_models || ['qwen2.5:3b', 'wukong-4b-pro:latest']).join(', ')})
- Desktop App (Electron + React + SignalOrb): /run/media/meg/WORK/signal-orb-desktop

Task: Please finish or enhance the setup by:
1. [Describe what you want: e.g. integrate a new downloaded Hugging Face model, add a custom computer-use tool, or optimize a workflow]
2. Rebuild the Ubuntu .deb / desktop app in /run/media/meg/WORK/signal-orb-desktop and verify server.py.`;

  const copyAiPrompt = async () => {
    try {
      await navigator.clipboard.writeText(aiSetupPrompt);
      setCopiedPrompt(true);
      setTimeout(() => setCopiedPrompt(false), 2000);
    } catch {
      // ignore
    }
  };

  return (
    <div
      className="studio-shell"
      style={{
        '--orb-color': settings.color,
        '--orb-highlight': settings.highlight,
      }}
    >
      <div className="ambient-backdrop" aria-hidden="true" />

      {updateInfo && (updateInfo.status === 'available' || updateInfo.status === 'downloading' || updateInfo.status === 'downloaded') && (
        <div className="update-banner" role="status">
          <span>
            {updateInfo.status === 'downloaded'
              ? `Update v${updateInfo.version} is ready!`
              : updateInfo.status === 'downloading'
              ? `Downloading update... ${updateInfo.percent ?? 0}%`
              : `Update v${updateInfo.version} available — downloading...`}
          </span>
          {updateInfo.status === 'downloaded' && (
            <button
              type="button"
              className="icon-btn active"
              onClick={() => window.desktopEnv?.installUpdate?.()}
            >
              Restart &amp; Update
            </button>
          )}
        </div>
      )}

      <header className="studio-header">
        <div className="brand-lockup">
          <span className="brand-dot" />
          <span className="brand-title">AURA</span>
          <span className={`status-pill ${backendOnline ? 'online' : 'offline'}`}>
            {backendOnline ? 'Local AI Connected' : 'Orb Studio Mode'}
          </span>
        </div>

        <div className="header-actions">
          <button
            type="button"
            className={`icon-btn ${modelsOpen ? 'active' : ''}`}
            onClick={openModelsModal}
          >
            <Cpu size={16} />
            <span>Models &amp; AI Prompt</span>
          </button>

          <button
            type="button"
            className="icon-btn"
            onClick={() => updateSetting('paused', !settings.paused)}
            title={settings.paused ? 'Resume animation' : 'Pause animation'}
          >
            {settings.paused ? <Play size={16} /> : <Pause size={16} />}
            <span>{settings.paused ? 'Resume' : 'Pause'}</span>
          </button>

          <button
            type="button"
            className={`icon-btn ${drawerOpen ? 'active' : ''}`}
            onClick={() => setDrawerOpen((v) => !v)}
          >
            <SlidersHorizontal size={16} />
            <span>Customize</span>
          </button>
        </div>
      </header>

      <div className="studio-body">
        <main className="stage">
          <div className="auto-state-pill" aria-live="polite">
            <span className={`auto-state-dot state-${orbState}`} />
            <span className="auto-state-label">{orbState}</span>
          </div>

          <div className="orb-stage">
            <SignalOrb
              state={orbState}
              level={effectiveLevel}
              size={settings.size}
              color={settings.color}
              highlight={settings.highlight}
              speed={settings.speed}
              intensity={settings.intensity}
              sensitivity={settings.sensitivity}
              followPointer={settings.followPointer}
              paused={settings.paused}
              onClick={toggleMic}
              ariaLabel={`SignalOrb assistant (${orbState})`}
            />
          </div>

          <div className="stage-meta">
            <p className="state-hint">{STATE_HINTS[orbState]}</p>
            <div className="telemetry-row">
              <span className="telemetry-chip">
                <Sparkles size={13} /> Voice Emotion: <strong>{detectedEmotion}</strong>
              </span>
              <span className="telemetry-chip">
                <Volume2 size={13} /> Reply Mood: <strong>{assistantMood}</strong>
              </span>
            </div>
          </div>

          {(transcript || reply) && (
            <section className="conversation-strip" aria-live="polite">
              {transcript && (
                <p className="msg msg-user">
                  <span className="msg-label">You</span> {transcript}
                </p>
              )}
              {reply && (
                <p className="msg msg-ai">
                  <span className="msg-label">AI</span> {reply}
                </p>
              )}
            </section>
          )}

          <form className="composer" onSubmit={sendTextTurn}>
            <button
              type="button"
              className={`mic-btn ${recording ? 'recording' : ''}`}
              onClick={toggleMic}
              aria-label={recording ? 'Stop listening' : 'Start listening'}
            >
              {recording ? <MicOff size={18} /> : <Mic size={18} />}
            </button>
            <input
              type="text"
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              placeholder="Speak or type in Arabic or English... (e.g. افتح المتصفح / How are you?)"
              dir="auto"
            />
            <button type="submit" className="send-btn" aria-label="Send message">
              <Send size={16} />
            </button>
          </form>
        </main>

        {drawerOpen && (
          <aside className="studio-drawer" aria-label="SignalOrb customization">
            <div className="drawer-head">
              <h2>Orb &amp; Voice Controls</h2>
              <div className="drawer-head-actions">
                <button
                  type="button"
                  className="ghost-btn"
                  onClick={() => setSettings(DEFAULT_SETTINGS)}
                  title="Reset defaults"
                >
                  <RotateCcw size={14} /> Reset
                </button>
                <button
                  type="button"
                  className="ghost-btn mobile-close"
                  onClick={() => setDrawerOpen(false)}
                  aria-label="Close settings"
                >
                  <X size={16} />
                </button>
              </div>
            </div>

            <div className="control-group">
              <span className="group-label">Personalization</span>
              <label className="select-field">
                <span>Your Name</span>
                <input
                  type="text"
                  className="text-input"
                  value={settings.userName}
                  onChange={(e) => updateSetting('userName', e.target.value)}
                  placeholder="Enter your name"
                />
              </label>
              <label className="toggle-row">
                <span>Say Hi on Startup</span>
                <input
                  type="checkbox"
                  checked={settings.greetOnStart}
                  onChange={(e) => updateSetting('greetOnStart', e.target.checked)}
                />
              </label>
            </div>

            <div className="control-group">
              <span className="group-label">Color Presets</span>
              <div className="preset-grid">
                {PRESETS.map((p) => (
                  <button
                    key={p.name}
                    type="button"
                    className={`preset-chip ${
                      settings.color === p.color && settings.highlight === p.highlight ? 'active' : ''
                    }`}
                    onClick={() => setSettings((prev) => ({ ...prev, color: p.color, highlight: p.highlight }))}
                  >
                    <span
                      className="preset-swatch"
                      style={{ background: `linear-gradient(135deg, ${p.highlight}, ${p.color})` }}
                    />
                    <span>{p.name}</span>
                  </button>
                ))}
              </div>
            </div>

            <div className="control-row two-col">
              <label className="color-field">
                <span>Cloud Color</span>
                <div className="color-input-wrap">
                  <input
                    type="color"
                    value={settings.color}
                    onChange={(e) => updateSetting('color', e.target.value)}
                  />
                  <code>{settings.color}</code>
                </div>
              </label>

              <label className="color-field">
                <span>Sky Highlight</span>
                <div className="color-input-wrap">
                  <input
                    type="color"
                    value={settings.highlight}
                    onChange={(e) => updateSetting('highlight', e.target.value)}
                  />
                  <code>{settings.highlight}</code>
                </div>
              </label>
            </div>

            <div className="control-group">
              <RangeControl
                label="Orb Size"
                value={settings.size}
                min={96}
                max={340}
                step={4}
                unit="px"
                onChange={(v) => updateSetting('size', v)}
              />
              <RangeControl
                label="Current Speed"
                value={settings.speed}
                min={0.2}
                max={2.5}
                step={0.05}
                unit="x"
                onChange={(v) => updateSetting('speed', v)}
              />
              <RangeControl
                label="Cloud Intensity"
                value={settings.intensity}
                min={0.4}
                max={2.0}
                step={0.05}
                onChange={(v) => updateSetting('intensity', v)}
              />
              <RangeControl
                label="Audio Sensitivity"
                value={settings.sensitivity}
                min={0.2}
                max={2.5}
                step={0.05}
                onChange={(v) => updateSetting('sensitivity', v)}
              />
            </div>

            <div className="control-group">
              <label className="toggle-row">
                <span>Follow Pointer</span>
                <input
                  type="checkbox"
                  checked={settings.followPointer}
                  onChange={(e) => updateSetting('followPointer', e.target.checked)}
                />
              </label>
              <label className="toggle-row">
                <span>Freeze / Pause</span>
                <input
                  type="checkbox"
                  checked={settings.paused}
                  onChange={(e) => updateSetting('paused', e.target.checked)}
                />
              </label>
              <label className="toggle-row">
                <span>Manual Audio Level</span>
                <input
                  type="checkbox"
                  checked={settings.useManualLevel}
                  onChange={(e) => updateSetting('useManualLevel', e.target.checked)}
                />
              </label>
              {settings.useManualLevel && (
                <RangeControl
                  label="Simulated Level"
                  value={settings.manualLevel}
                  min={0}
                  max={1}
                  step={0.02}
                  onChange={(v) => updateSetting('manualLevel', v)}
                />
              )}
            </div>

            <div className="control-group">
              <span className="group-label">Local AI Engine</span>
              <label className="select-field">
                <span>Brain (Ollama)</span>
                <select
                  value={settings.llmModel}
                  onChange={(e) => updateSetting('llmModel', e.target.value)}
                >
                  <option value="qwen2.5:3b">qwen2.5:3b (Fastest + AR/EN + Tools)</option>
                  <option value="wukong-4b-pro:latest">wukong-4b-pro (4B)</option>
                  <option value="qwen3-8b-pro:latest">qwen3-8b-pro (Smart 8B)</option>
                </select>
              </label>
              <label className="select-field">
                <span>Voice (TTS)</span>
                <select
                  value={settings.ttsEngine}
                  onChange={(e) => updateSetting('ttsEngine', e.target.value)}
                >
                  <option value="auto">Auto (Fast EN + Expressive AR)</option>
                  <option value="chatterbox">Chatterbox (AR/EN + Feelings)</option>
                  <option value="kokoro">Kokoro-82M (Ultra-Fast EN)</option>
                </select>
              </label>
              <button
                type="button"
                className="icon-btn"
                onClick={() => window.desktopEnv?.checkForUpdates?.()}
              >
                Check for App Updates
              </button>
              {updateInfo?.status === 'up-to-date' && (
                <span className="state-hint">You are on the latest version.</span>
              )}
              {updateInfo?.status === 'error' && (
                <span className="state-hint">{updateInfo.message}</span>
              )}
            </div>
          </aside>
        )}
      </div>

      {modelsOpen && (
        <div className="modal-backdrop" role="dialog" aria-modal="true" aria-label="Models and AI Setup Prompt">
          <div className="modal-card">
            <div className="drawer-head">
              <h2>Compatible Models &amp; AI Setup</h2>
              <button type="button" className="ghost-btn" onClick={() => setModelsOpen(false)}>
                <X size={16} /> Close
              </button>
            </div>

            {specs && (
              <div className="specs-bar">
                <span>GPU: <strong>{specs.gpu_name}</strong> ({specs.vram_total_mb} MiB)</span>
                <span>RAM: <strong>{specs.ram_total_gb} GB</strong></span>
                <span>WORK Free: <strong>{specs.work_free_gb} GB</strong></span>
              </div>
            )}

            <div className="modal-tabs">
              <button
                type="button"
                className={`state-tab ${modelsTab === 'hf' ? 'active' : ''}`}
                onClick={() => setModelsTab('hf')}
              >
                Hugging Face Model Finder
              </button>
              <button
                type="button"
                className={`state-tab ${modelsTab === 'prompt' ? 'active' : ''}`}
                onClick={() => setModelsTab('prompt')}
              >
                Ask Codex / Claude / Antigravity
              </button>
            </div>

            {modelsTab === 'hf' ? (
              <div className="modal-section">
                <form className="hf-search-bar" onSubmit={searchHfModels}>
                  <input
                    type="text"
                    className="text-input"
                    value={hfQuery}
                    onChange={(e) => setHfQuery(e.target.value)}
                    placeholder="Search Hugging Face (e.g. qwen gguf, whisper, arabic tts)..."
                  />
                  <select className="text-input" value={hfTask} onChange={(e) => setHfTask(e.target.value)}>
                    <option value="">All Tasks</option>
                    <option value="text-generation">LLM (Text Generation)</option>
                    <option value="automatic-speech-recognition">Speech-to-Text</option>
                    <option value="text-to-speech">Text-to-Speech</option>
                    <option value="audio-classification">Voice Emotion / Audio</option>
                  </select>
                  <button type="submit" className="icon-btn" disabled={hfLoading || !backendOnline}>
                    <Search size={15} /> {hfLoading ? 'Searching...' : 'Search'}
                  </button>
                </form>

                <label className="toggle-row">
                  <span>Only show models compatible with this PC</span>
                  <input
                    type="checkbox"
                    checked={hfOnlyCompatible}
                    onChange={(e) => setHfOnlyCompatible(e.target.checked)}
                  />
                </label>

                {downloadMsg && <p className="download-status">{downloadMsg}</p>}

                <div className="hf-results">
                  {hfResults.length === 0 ? (
                    <p className="state-hint">
                      {backendOnline
                        ? 'Click Search to find Hugging Face models rated for your 6 GB VRAM laptop.'
                        : 'Start the local server to search and download Hugging Face models.'}
                    </p>
                  ) : (
                    hfResults.map((m) => (
                      <div key={m.id} className="hf-row">
                        <div className="hf-info">
                          <strong>{m.id}</strong>
                          <span className="hf-meta">
                            {m.task} · ~{m.est_gb} GB · {m.downloads.toLocaleString()} downloads
                          </span>
                        </div>
                        <div className="hf-actions">
                          <span
                            className={`fit-badge ${
                              m.fit === 'Fits GPU' ? 'fit-good' : m.fit === 'Too Heavy' ? 'fit-heavy' : 'fit-cpu'
                            }`}
                          >
                            {m.fit}
                          </span>
                          <button
                            type="button"
                            className="ghost-btn"
                            disabled={Boolean(downloadingId) || m.fit === 'Too Heavy'}
                            onClick={() => downloadHfModel(m.id)}
                          >
                            <Download size={13} /> {downloadingId === m.id ? 'Downloading...' : 'Download'}
                          </button>
                        </div>
                      </div>
                    ))
                  )}
                </div>
              </div>
            ) : (
              <div className="modal-section">
                <p className="state-hint">
                  Copy this ready-made prompt into <strong>Antigravity</strong>, <strong>Claude</strong>, or{' '}
                  <strong>Codex</strong> so any AI knows your exact hardware, paths, and models:
                </p>
                <textarea className="prompt-box" readOnly value={aiSetupPrompt} rows={12} />
                <div className="prompt-actions">
                  <button type="button" className="icon-btn active" onClick={copyAiPrompt}>
                    {copiedPrompt ? <Check size={15} /> : <Copy size={15} />}
                    <span>{copiedPrompt ? 'Copied!' : 'Copy Setup Prompt'}</span>
                  </button>
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

function RangeControl({ label, value, min, max, step, unit = '', onChange }) {
  return (
    <label className="range-field">
      <div className="range-head">
        <span>{label}</span>
        <code>
          {value}
          {unit}
        </code>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(parseFloat(e.target.value))}
      />
    </label>
  );
}
