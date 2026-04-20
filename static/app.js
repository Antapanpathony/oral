'use strict';

/* ═══════════════════════════════════════════════════════
   App State
   ═══════════════════════════════════════════════════════ */
const S = {
  mode:         '朗读',
  level:        'P5',
  model:        'gemma4:e4b',
  audioCapable: new Set(['gemma4:e4b', 'gemma4:e2b', 'gemma4e:e4b', 'gemma4e:e2b']),
  showPinyin:   false,
  prompt:       null,
  qIdx:         0,
  transcript:   '',   // filled from model's JSON response
  feedback:     null,
  capture:      null, // AudioCapture instance
};

/* ═══════════════════════════════════════════════════════
   Utilities
   ═══════════════════════════════════════════════════════ */
function esc(s) {
  return String(s ?? '')
    .replace(/&/g,'&amp;').replace(/</g,'&lt;')
    .replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}
function stars(n) {
  n = Math.round(Math.max(0, Math.min(5, n)));
  return '⭐'.repeat(n) + '☆'.repeat(5 - n);
}
function isAudioModel(model) {
  return S.audioCapable.has(model.split(':').slice(0,2).join(':')) ||
         S.audioCapable.has(model);
}

/* Ruby-annotated or plain Chinese text block */
function zhBlock(chinese, pinyinStr) {
  if (!chinese) return '';
  if (!S.showPinyin || !pinyinStr) {
    return `<div class="zh-text">${esc(chinese)}</div>`;
  }
  const chars     = [...chinese];
  const syllables = pinyinStr.trim().split(/\s+/).filter(Boolean);
  let si = 0, html = '<div class="ruby-wrap">';
  for (const ch of chars) {
    if (/[\u4e00-\u9fff]/.test(ch)) {
      html += `<ruby>${esc(ch)}<rt>${esc(syllables[si++] ?? '')}</rt></ruby>`;
    } else {
      html += `<span class="zh-punct">${esc(ch)}</span>`;
    }
  }
  return html + '</div>';
}

/* Blob → base64 string (strips the data URL prefix) */
function blobToBase64(blob) {
  return new Promise((res, rej) => {
    const reader = new FileReader();
    reader.onload  = () => res(reader.result.split(',')[1]);
    reader.onerror = rej;
    reader.readAsDataURL(blob);
  });
}

/* ═══════════════════════════════════════════════════════
   Screen helpers
   ═══════════════════════════════════════════════════════ */
function showScreen(id) {
  document.querySelectorAll('.screen').forEach(s => s.classList.remove('active'));
  const el = document.getElementById(id);
  if (el) { el.classList.add('active'); window.scrollTo(0, 0); }
}
function showLoading(msg = '正在思考… Please wait…') {
  document.getElementById('loading-msg').textContent = msg;
  document.getElementById('loading').classList.remove('hidden');
}
function hideLoading() {
  document.getElementById('loading').classList.add('hidden');
}
function toast(msg, type = 'error') {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.className = `toast toast-${type}`;
  el.classList.remove('hidden');
  clearTimeout(el._tid);
  el._tid = setTimeout(() => el.classList.add('hidden'), 5500);
}

/* ═══════════════════════════════════════════════════════
   API helpers
   ═══════════════════════════════════════════════════════ */
async function apiGet(path) {
  const r = await fetch(path);
  if (!r.ok) { const e = await r.json().catch(() => ({})); throw new Error(e.detail || r.statusText); }
  return r.json();
}
async function apiPost(path, body) {
  const r = await fetch(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!r.ok) { const e = await r.json().catch(() => ({})); throw new Error(e.detail || r.statusText); }
  return r.json();
}

/* ═══════════════════════════════════════════════════════
   Text-to-Speech (for reading passages / questions aloud)
   ═══════════════════════════════════════════════════════ */
function speakZh(text, rate = 0.82) {
  if (!window.speechSynthesis) return;
  window.speechSynthesis.cancel();
  const utt = new SpeechSynthesisUtterance(text);
  utt.lang  = 'zh-CN';
  utt.rate  = rate;
  utt.pitch = 1;
  const voices  = window.speechSynthesis.getVoices();
  const zhVoice = voices.find(v => v.lang === 'zh-CN') || voices.find(v => v.lang.startsWith('zh'));
  if (zhVoice) utt.voice = zhVoice;
  window.speechSynthesis.speak(utt);
}
function stopSpeaking() { window.speechSynthesis?.cancel(); }

/* ═══════════════════════════════════════════════════════
   AudioCapture — MediaRecorder + Web Audio VAD visualizer
   Uses Gemma 4's native audio encoder instead of Web Speech API.
   ═══════════════════════════════════════════════════════ */
class AudioCapture {
  constructor() {
    this.active       = false;
    this.stream       = null;
    this.audioCtx     = null;
    this.analyser     = null;
    this.recorder     = null;
    this.chunks       = [];
    this.animId       = null;
    this.silenceStart = 0;
    this.hadSound     = false;
    this.SILENCE_MS   = 2500;  // auto-stop after 2.5 s of silence post-speech
    this.RMS_THRESH   = 14;    // RMS level considered "speech"
    this.callbacks    = {};
    this.mime         = 'audio/webm;codecs=opus';
  }

  async start(cb) {
    this.callbacks = cb;
    this.chunks    = [];
    this.active    = true;
    this.hadSound  = false;
    this.silenceStart = Date.now();

    this.stream = await navigator.mediaDevices.getUserMedia({ audio: true, video: false });

    /* Web Audio for VAD visualization only */
    this.audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    const src = this.audioCtx.createMediaStreamSource(this.stream);
    this.analyser = this.audioCtx.createAnalyser();
    this.analyser.fftSize = 256;
    src.connect(this.analyser);

    /* Choose a supported MIME type */
    const mimes = [
      'audio/webm;codecs=opus',
      'audio/webm',
      'audio/ogg;codecs=opus',
      'audio/mp4',
    ];
    this.mime = mimes.find(m => MediaRecorder.isTypeSupported(m)) || '';

    this.recorder = new MediaRecorder(this.stream, this.mime ? { mimeType: this.mime } : {});
    this.recorder.ondataavailable = e => { if (e.data.size > 0) this.chunks.push(e.data); };
    this.recorder.onstop = async () => {
      const blob = new Blob(this.chunks, { type: this.mime || 'audio/webm' });
      const b64  = await blobToBase64(blob);
      cb.onAudio?.(b64, this.mime || 'audio/webm');
    };

    this.recorder.start(100);   // collect chunks every 100 ms
    this._vadLoop();
  }

  _vadLoop() {
    const buf = new Uint8Array(this.analyser.frequencyBinCount);
    const tick = () => {
      if (!this.active) return;
      this.analyser.getByteFrequencyData(buf);
      const rms = Math.sqrt(buf.reduce((s, v) => s + v * v, 0) / buf.length);
      this.callbacks.onVolume?.(Math.min(rms / 45, 1));

      if (rms > this.RMS_THRESH) {
        this.hadSound     = true;
        this.silenceStart = Date.now();
      } else if (this.hadSound && Date.now() - this.silenceStart > this.SILENCE_MS) {
        this.stop('auto');
        return;
      }
      this.animId = requestAnimationFrame(tick);
    };
    this.animId = requestAnimationFrame(tick);
  }

  stop(reason = 'manual') {
    if (!this.active) return;
    this.active = false;
    cancelAnimationFrame(this.animId);
    if (this.recorder?.state !== 'inactive') this.recorder.stop();
    this.stream?.getTracks().forEach(t => t.stop());
    this.audioCtx?.close().catch(() => {});
    this.callbacks.onStop?.(reason);
  }
}

/* ═══════════════════════════════════════════════════════
   VAD canvas visualizer
   ═══════════════════════════════════════════════════════ */
function drawVolume(canvas, vol, recording = false) {
  const ctx = canvas?.getContext('2d');
  if (!ctx) return;
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  const bars = 22, gap = 3;
  const barW = (W - bars * gap) / bars;
  ctx.fillStyle = recording ? '#e53935' : '#bdbdbd';
  for (let i = 0; i < bars; i++) {
    const noise = 0.6 + Math.random() * 0.4;
    const barH  = Math.max(4, vol * H * noise);
    const x = i * (barW + gap), y = (H - barH) / 2;
    ctx.beginPath();
    if (ctx.roundRect) ctx.roundRect(x, y, barW, barH, 3);
    else ctx.rect(x, y, barW, barH);
    ctx.fill();
  }
}

/* ═══════════════════════════════════════════════════════
   Welcome Screen
   ═══════════════════════════════════════════════════════ */
async function initWelcome() {
  /* Ollama health */
  const statusEl = document.getElementById('ollama-status');
  try {
    const h = await apiGet('/api/health');
    statusEl.textContent = h.ollama
      ? '✅ Ollama connected — ready!'
      : '❌ Ollama not running — run: ollama serve';
    statusEl.className = `status-bar ${h.ollama ? 'status-ok' : 'status-err'}`;
  } catch(_) {
    statusEl.textContent = '❌ Cannot reach server — is server.py running?';
    statusEl.className   = 'status-bar status-err';
  }

  /* Models */
  try {
    const data = await apiGet('/api/models');
    if (data.audio_capable) {
      S.audioCapable = new Set(data.audio_capable);
    }
    const sel = document.getElementById('model-select');
    if (data.models?.length) {
      sel.innerHTML = data.models.map(m => {
        const label = isAudioModel(m) ? `${esc(m)} ✨ native audio` : esc(m);
        return `<option value="${esc(m)}" ${m === S.model ? 'selected' : ''}>${label}</option>`;
      }).join('');
      S.model = sel.value;
    }
  } catch(_) { /* keep default */ }

  /* Mode cards */
  document.getElementById('mode-cards').addEventListener('click', e => {
    const card = e.target.closest('.mode-card');
    if (!card) return;
    document.querySelectorAll('.mode-card').forEach(c => {
      c.classList.remove('selected');
      c.setAttribute('aria-pressed', 'false');
    });
    card.classList.add('selected');
    card.setAttribute('aria-pressed', 'true');
    S.mode = card.dataset.mode;
  });

  /* Level buttons */
  document.getElementById('level-buttons').addEventListener('click', e => {
    const btn = e.target.closest('.level-btn');
    if (!btn) return;
    document.querySelectorAll('.level-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    S.level = btn.dataset.level;
  });

  document.getElementById('model-select').addEventListener('change', e => { S.model = e.target.value; });
  document.getElementById('start-btn').addEventListener('click', onStart);
}

/* ═══════════════════════════════════════════════════════
   Generate prompt
   ═══════════════════════════════════════════════════════ */
async function onStart() {
  const topic = document.getElementById('topic-input').value.trim();
  showLoading('正在生成题目… Generating your activity…');
  try {
    S.prompt     = await apiPost('/api/generate', { mode: S.mode, level: S.level, model: S.model, topic });
    S.qIdx       = 0;
    S.transcript = '';
    S.feedback   = null;
    hideLoading();
    renderPractice();
    showScreen('screen-practice');
  } catch(e) {
    hideLoading();
    toast(e.message);
  }
}

/* ═══════════════════════════════════════════════════════
   Practice Screen
   ═══════════════════════════════════════════════════════ */
function renderPractice() {
  const p  = S.prompt;
  const el = document.getElementById('practice-content');
  const pinyinBtn = `
    <button class="icon-btn${S.showPinyin ? ' active' : ''}" id="btn-pinyin">
      🅐 ${S.showPinyin ? '隐藏拼音' : '显示拼音'}
    </button>`;

  if (p.type === '朗读') {
    el.innerHTML = `
      <div class="practice-header">
        <span class="badge badge-mode">📖 朗读短文</span>
        <span class="badge badge-level">${esc(S.level)}</span>
      </div>
      <div class="passage-title">${esc(p.title)}</div>
      <div class="ctrl-row">
        <button class="icon-btn" id="btn-tts">🔊 听范读</button>
        ${pinyinBtn}
      </div>
      <div class="passage-card">${zhBlock(p.content, p.pinyin)}</div>
      ${vocabHtml(p.vocabulary)}
      ${p.tip ? `<div class="tip-box">💡 ${esc(p.tip)}</div>` : ''}
    `;
    document.getElementById('btn-tts').addEventListener('click', () => speakZh(p.content));
  } else {
    const q = p.questions?.[S.qIdx];
    el.innerHTML = `
      <div class="practice-header">
        <span class="badge badge-mode">🗣️ 看图说话</span>
        <span class="badge badge-level">${esc(S.level)}</span>
      </div>
      <div class="scene-card">
        <div class="scene-label">🖼️ 情景 Scene</div>
        <div class="scene-body">${zhBlock(p.scene, p.scene_pinyin)}</div>
        <div class="ctrl-row" style="margin-bottom:0">
          <button class="icon-btn" id="btn-tts-scene">🔊 朗读</button>
          ${pinyinBtn}
        </div>
      </div>
      ${q ? `
      <div class="question-card">
        <div class="question-num">问题 ${S.qIdx + 1} / ${p.questions.length}</div>
        <div class="question-body">${zhBlock(q.question, q.pinyin)}</div>
        ${q.hint ? `<div class="question-hint">💬 ${esc(q.hint)}</div>` : ''}
        <button class="icon-btn" id="btn-tts-q">🔊 听题目</button>
      </div>` : ''}
    `;
    document.getElementById('btn-tts-scene').addEventListener('click', () => speakZh(p.scene));
    if (q) document.getElementById('btn-tts-q').addEventListener('click', () => speakZh(q.question));
  }

  document.getElementById('btn-pinyin')?.addEventListener('click', () => {
    S.showPinyin = !S.showPinyin;
    renderPractice();
  });

  renderRecArea();
}

function vocabHtml(vocab) {
  if (!vocab?.length) return '';
  return `
    <div class="vocab-section">
      <div class="section-label">📚 重点词语</div>
      <div class="vocab-list">
        ${vocab.map(v => `
          <div class="vocab-item">
            <span class="vocab-word">${esc(v.word)}</span>
            <span class="vocab-pinyin">${esc(v.pinyin)}</span>
            <span class="vocab-meaning">${esc(v.meaning)}</span>
          </div>`).join('')}
      </div>
    </div>`;
}

/* ═══════════════════════════════════════════════════════
   Recording Area
   ═══════════════════════════════════════════════════════ */
function renderRecArea(state = 'idle') {
  // state: 'idle' | 'recording' | 'processing'
  const area       = document.getElementById('recording-area');
  const isRec      = state === 'recording';
  const isProc     = state === 'processing';
  const nativeAudio = isAudioModel(S.model);

  const instructions = {
    idle:       nativeAudio
                  ? '准备好了吗？按下麦克风，用普通话回答！'
                  : '按下麦克风开始录音 (text fallback mode)',
    recording:  '🔴 正在录音… 说完后稍等片刻会自动停止',
    processing: '⏳ Gemma 正在分析你的声音…',
  }[state];

  area.innerHTML = `
    <div class="rec-instruction${isRec ? ' listening' : ''}">${instructions}</div>
    ${nativeAudio ? `<div class="audio-badge">🎙️ Gemma 4 native audio</div>` : ''}
    <canvas id="vad-canvas" width="320" height="52" aria-hidden="true"></canvas>
    <button class="mic-btn${isRec ? ' is-recording' : ''}${isProc ? ' is-processing' : ''}"
            id="mic-btn"
            aria-label="${isRec ? '停止录音' : '开始录音'}"
            ${isProc ? 'disabled' : ''}>
      ${isProc ? '⌛' : isRec ? '⏹' : '🎤'}
    </button>
    ${S.transcript ? `
    <div class="transcript-preview">
      <span class="tp-label">识别结果：</span>${esc(S.transcript)}
    </div>` : ''}
    <div class="rec-footer-row">
      <button class="ghost-btn" id="btn-home">🏠 返回主页</button>
      ${S.transcript && !isRec && !isProc
        ? `<button class="ghost-btn" id="btn-resubmit">📤 重新提交</button>` : ''}
    </div>
  `;

  document.getElementById('mic-btn')?.addEventListener('click', toggleRec);
  document.getElementById('btn-home')?.addEventListener('click', () => {
    S.capture?.stop('manual');
    S.capture = null;
    stopSpeaking();
    showScreen('screen-welcome');
  });
  document.getElementById('btn-resubmit')?.addEventListener('click', () => {
    // re-use last transcript as text fallback
    submitTextFeedback(S.transcript);
  });

  if (!isRec) drawVolume(document.getElementById('vad-canvas'), 0, false);
}

/* ═══════════════════════════════════════════════════════
   Recording toggle
   ═══════════════════════════════════════════════════════ */
async function toggleRec() {
  if (S.capture?.active) {
    S.capture.stop('manual');
    S.capture = null;
    return;
  }
  await startRec();
}

async function startRec() {
  stopSpeaking();
  S.transcript = '';

  const cap  = new AudioCapture();
  S.capture  = cap;
  renderRecArea('recording');

  try {
    await cap.start({
      onVolume(vol) {
        const cv = document.getElementById('vad-canvas');
        if (cv) drawVolume(cv, vol, true);
      },
      onStop(reason) {
        S.capture = null;
        // recorder.onstop fires async → onAudio called next
      },
      async onAudio(b64, mime) {
        if (!b64) {
          renderRecArea('idle');
          toast('没有录到声音，请再试！', 'warn');
          return;
        }
        renderRecArea('processing');
        await submitAudioFeedback(b64, mime);
      },
    });
  } catch(e) {
    S.capture = null;
    renderRecArea('idle');
    toast(`麦克风错误: ${e.message}`);
  }
}

/* ═══════════════════════════════════════════════════════
   Submit to Gemma 4 (native audio path)
   ═══════════════════════════════════════════════════════ */
async function submitAudioFeedback(b64, mime) {
  const p = S.prompt;
  const q = p.type === '对话' ? (p.questions?.[S.qIdx]?.question ?? '') : '';
  showLoading('🎙️ Gemma 正在聆听和分析… Analysing audio…');
  try {
    const result = await apiPost('/api/feedback-audio', {
      mode:       p.type === '朗读' ? '朗读' : '对话',
      passage:    p.type === '朗读' ? p.content : p.scene,
      question:   q,
      audio_b64:  b64,
      audio_mime: mime,
      model:      S.model,
    });
    // Pull transcription out of model response
    S.transcript = result.transcription ?? '';
    S.feedback   = result;
    hideLoading();
    renderFeedback();
    showScreen('screen-feedback');
  } catch(e) {
    hideLoading();
    renderRecArea('idle');
    // On Gemma 4 audio crash, offer a retry
    if (e.message.includes('crashed') || e.message.includes('audio')) {
      toast(`${e.message} — 按麦克风再试。`, 'warn');
    } else {
      toast(e.message);
    }
  }
}

/* Text-only fallback (model non-audio capable or retry) */
async function submitTextFeedback(text) {
  const p = S.prompt;
  const q = p.type === '对话' ? (p.questions?.[S.qIdx]?.question ?? '') : '';
  showLoading('老师正在批改… Getting feedback…');
  try {
    S.feedback = await apiPost('/api/feedback', {
      mode:          p.type === '朗读' ? '朗读' : '对话',
      passage:       p.type === '朗读' ? p.content : p.scene,
      transcription: text,
      question:      q,
      model:         S.model,
    });
    S.feedback.transcription = text;
    hideLoading();
    renderFeedback();
    showScreen('screen-feedback');
  } catch(e) {
    hideLoading();
    renderRecArea('idle');
    toast(e.message);
  }
}

/* ═══════════════════════════════════════════════════════
   Feedback Screen
   ═══════════════════════════════════════════════════════ */
function renderFeedback() {
  const fb = S.feedback;
  const p  = S.prompt;

  const scoreEntries = Object.entries(fb.scores ?? {});
  const avg = scoreEntries.length
    ? Math.round(scoreEntries.reduce((s,[,v]) => s + v, 0) / scoreEntries.length)
    : 0;

  const scoreLabel = {
    pronunciation:'发音', fluency:'流利', expression:'表达', accuracy:'准确',
    relevance:'相关', vocabulary:'词汇', grammar:'语法',
  };

  const hasMore = p.type === '对话' && S.qIdx < (p.questions?.length ?? 1) - 1;

  if (fb.cheer) setTimeout(() => speakZh(fb.cheer), 400);

  document.getElementById('feedback-content').innerHTML = `
    <div class="fb-header">
      <div class="fb-cheer">${esc(fb.cheer ?? '做得好！')}</div>
      <div class="fb-stars">${stars(avg)}</div>
    </div>

    ${S.transcript ? `
    <div class="fb-transcript">
      <div class="section-label">🎤 Gemma 听到了 · What Gemma heard</div>
      <div class="fb-transcript-text">${esc(S.transcript)}</div>
    </div>` : ''}

    <div class="scores-grid">
      ${scoreEntries.map(([k,v]) => `
        <div class="score-card">
          <div class="score-label">${esc(scoreLabel[k] ?? k)}</div>
          <div class="score-stars">${stars(v)}</div>
          <div class="score-num">${v} / 5</div>
        </div>`).join('')}
    </div>

    <div class="fb-section">
      <div class="fb-section-title">💬 老师评语 · Comment</div>
      <p class="fb-overall">${esc(fb.overall ?? '')}</p>
    </div>

    ${fb.strengths?.length ? `
    <div class="fb-section">
      <div class="fb-section-title">✅ 做得好！</div>
      ${fb.strengths.map(s => `<div class="fb-item fb-strength">✓ ${esc(s)}</div>`).join('')}
    </div>` : ''}

    ${fb.improvements?.length ? `
    <div class="fb-section">
      <div class="fb-section-title">💡 改进建议</div>
      ${fb.improvements.map(imp => {
        const tip = typeof imp === 'string' ? imp : (imp.tip ?? '');
        const ex  = typeof imp === 'object'  ? (imp.example ?? '') : '';
        return `<div class="fb-item fb-improvement">
          • ${esc(tip)}
          ${ex ? `<div class="fb-example">例: ${esc(ex)}</div>` : ''}
        </div>`;
      }).join('')}
    </div>` : ''}

    ${fb.sounds_to_practice?.length ? `
    <div class="fb-section">
      <div class="fb-section-title">🗣️ 发音练习</div>
      ${fb.sounds_to_practice.map(s => `<div class="fb-item">${esc(s)}</div>`).join('')}
    </div>` : ''}

    ${fb.sample_answer ? `
    <div class="sample-section">
      <div class="fb-section-title">📝 参考答案</div>
      <div class="sample-text">${zhBlock(fb.sample_answer, fb.sample_pinyin)}</div>
      <button class="icon-btn" id="btn-speak-sample">🔊 朗读</button>
    </div>` : ''}

    <div class="fb-actions">
      <button class="action-btn btn-retry" id="btn-retry">🔄 再试一次</button>
      ${hasMore ? `<button class="action-btn btn-next" id="btn-next">➡️ 下一题</button>` : ''}
      <button class="action-btn btn-new"   id="btn-new">🏠 新题目</button>
    </div>
  `;

  document.getElementById('btn-speak-sample')?.addEventListener('click', () => speakZh(fb.sample_answer));
  document.getElementById('btn-retry')?.addEventListener('click', () => {
    S.transcript = ''; S.feedback = null;
    renderPractice(); showScreen('screen-practice');
  });
  document.getElementById('btn-next')?.addEventListener('click', () => {
    S.qIdx++; S.transcript = ''; S.feedback = null;
    renderPractice(); showScreen('screen-practice');
  });
  document.getElementById('btn-new')?.addEventListener('click', () => {
    S.transcript = ''; S.feedback = null; S.prompt = null;
    showScreen('screen-welcome');
  });
}

/* ═══════════════════════════════════════════════════════
   Init
   ═══════════════════════════════════════════════════════ */
async function init() {
  if (window.speechSynthesis) {
    window.speechSynthesis.getVoices();
    window.speechSynthesis.addEventListener('voiceschanged', () => window.speechSynthesis.getVoices());
  }
  await initWelcome();
  showScreen('screen-welcome');
}

init();
