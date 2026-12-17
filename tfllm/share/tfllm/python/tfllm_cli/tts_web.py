"""Buildless, same-origin streaming PCM demo. Assets ship with the Python SDK."""

HTML = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Breeze · 实时语音</title><link rel="icon" href="/demo/icon.svg" type="image/svg+xml">
<style>
:root{color-scheme:light;--ink:#172c3b;--muted:#536976;--line:#dbe4e9;--accent:#087b65;--soft:#edf7f3}
*{box-sizing:border-box}body{margin:0;background:#f4f7f9;color:var(--ink);font:16px/1.6 system-ui,-apple-system,"PingFang SC",sans-serif}
button,input,textarea{font:inherit}button,a,input,textarea{outline-offset:4px}button{cursor:pointer}button:disabled{cursor:default;opacity:.5}
.wrap{max-width:1140px;margin:auto;padding:30px 30px 24px}header{display:flex;justify-content:space-between;align-items:center;gap:20px}
.brand{display:flex;align-items:center;gap:12px;font-weight:750;letter-spacing:.04em}.mark{width:38px;height:38px;border-radius:12px;background:var(--ink);display:flex;align-items:center;justify-content:center;gap:3px}.mark i{display:block;width:3px;background:#8ce2c3;border-radius:4px}.mark i:nth-child(1),.mark i:nth-child(4){height:10px}.mark i:nth-child(2){height:21px}.mark i:nth-child(3){height:28px}
.connection{font-size:14px;color:var(--muted)}.connection[data-ok=true]{color:var(--accent)}.intro{margin:42px 0 28px}.eyebrow{color:var(--accent);font-size:14px;font-weight:700;letter-spacing:.1em}h1{font-size:36px;line-height:1.3;letter-spacing:-.03em;margin:10px 0}p{margin:0;color:var(--muted)}
main{display:grid;grid-template-columns:minmax(0,1.35fr) minmax(0,1fr);gap:24px;align-items:start}.card{background:#fff;border:1px solid var(--line);border-radius:20px;padding:26px;box-shadow:0 8px 30px #17334205}.field{margin-bottom:23px}.labelrow{display:flex;justify-content:space-between;align-items:center;margin-bottom:10px}label,.section-title{font-weight:700}.counter,.hint{font-size:14px;color:var(--muted)}textarea{width:100%;resize:vertical;border:1px solid #cbd8e0;border-radius:12px;padding:14px;color:var(--ink);background:#fcfdfe;line-height:1.75;display:block}textarea:focus,input:focus{border-color:var(--accent)}#text{min-height:196px}#instruction{min-height:96px}.presets{display:flex;flex-wrap:wrap;gap:7px;margin-top:10px}.chip{border:1px solid var(--line);background:white;border-radius:20px;padding:5px 12px;font-size:14px;color:var(--muted)}.chip:hover{color:var(--accent);border-color:var(--accent)}
.actions{display:flex;gap:10px;margin-top:26px}.primary,.secondary{border-radius:11px;padding:11px 21px;border:1px solid transparent;font-weight:650;display:inline-flex;align-items:center;justify-content:center;gap:9px}.primary{background:var(--accent);color:white;flex:1}.primary:hover:not(:disabled){background:#066c58}.secondary{background:white;border-color:#cbd8e0;color:var(--ink)}.caption{font-size:14px;color:var(--muted);margin-top:13px}.player{background:var(--ink);border-color:var(--ink);color:white}.player p{color:#b9ccd6}.playerhead{display:flex;justify-content:space-between;align-items:center}.tag{border:1px solid #ffffff38;border-radius:20px;padding:3px 10px;font-size:13px;color:#c2e7dc}#status{font-size:23px;font-weight:700;margin-top:20px}#statusDetail{font-size:14px;min-height:46px;margin-top:6px}canvas{display:block;width:100%;height:110px;margin:12px 0}.timebar{height:4px;background:#ffffff20;border-radius:5px;overflow:hidden}.timebar div{height:100%;width:0;background:#77e0b9;transition:width .15s linear}.times{display:flex;justify-content:space-between;font-size:14px;color:#c4d3dc;margin-top:9px}.download{display:inline-block;color:#94eac9;margin-top:19px;font-size:14px;text-underline-offset:4px}
.metrics{display:grid;grid-template-columns:1fr 1fr;gap:0;margin-top:20px;border:1px solid var(--line);border-radius:16px;background:white;overflow:hidden}.metric{padding:16px 18px}.metric:nth-child(odd){border-right:1px solid var(--line)}.metric:nth-child(-n+2){border-bottom:1px solid var(--line)}.metric span{font-size:14px;color:var(--muted);display:block}.metric strong{display:block;font-size:23px;margin-top:3px;letter-spacing:-.02em}.smallnote{font-size:14px;color:var(--muted);padding:15px 3px}.error{background:#fff0ef;color:#9b2d26;border:1px solid #edc0bc;border-radius:10px;padding:12px;margin-top:15px;white-space:pre-wrap}details{border-top:1px solid var(--line);margin-top:22px;padding-top:16px;font-size:14px;color:var(--muted)}summary{cursor:pointer}input{display:block;width:100%;padding:9px 11px;border-radius:8px;border:1px solid #cbd8e0;margin-top:8px}.advanced label{display:block;margin-top:12px;font-size:14px}footer{display:flex;justify-content:space-between;gap:20px;font-size:13px;color:var(--muted);margin-top:24px}code{font-family:ui-monospace,monospace;font-size:13px}[hidden]{display:none!important}
@media(max-width:760px){.wrap{padding:22px 18px}main{grid-template-columns:1fr}.intro{margin-top:30px}h1{font-size:29px}.card{padding:21px}footer{flex-direction:column;gap:4px}.connection{max-width:50%;text-align:right}.metrics{margin-top:16px}}
</style></head><body><div class="wrap">
<header><div class="brand"><span class="mark" aria-hidden="true"><i></i><i></i><i></i><i></i></span>BREEZE <span style="font-weight:400;color:var(--muted)">/ 语音</span></div><span class="connection" id="connection" role="status">正在连接服务…</span></header>
<section class="intro"><div class="eyebrow">STREAMING VOICE STUDIO</div><h1>让文字，直接变成声音。</h1><p>描述你想要的声音，点击播放。第一块音频到达，就开始听。</p></section>
<main><form id="form" class="card">
<div class="field"><div class="labelrow"><label for="text">要说的文字</label><span class="counter" id="counter"></span></div><textarea id="text" required maxlength="20000" spellcheck="false">你好，我们正在测试实时语音对话。希望能尽快听到声音，并且后续播放保持流畅。</textarea><div class="presets"><button type="button" class="chip" id="example">试一段长文</button><span class="hint" style="padding:5px">⌘ / Ctrl + Enter 播放</span></div></div>
<div class="field"><div class="labelrow"><label for="instruction">声音与表达指令</label><span class="hint">音色 · 情绪 · 语气</span></div><textarea id="instruction" maxlength="2400" spellcheck="false">年轻女性，声音清晰自然，语气亲切。</textarea><div class="presets"><button type="button" class="chip" data-voice="年轻女性，声音清晰自然，语气亲切。">亲切女声</button><button type="button" class="chip" data-voice="成年男性，声音沉稳自然，语速适中。">沉稳男声</button><button type="button" class="chip" data-voice="声音轻柔温暖，用轻松自然的语气讲述故事。">温柔讲述</button></div></div>
<div class="actions"><button class="primary" id="play" type="submit"><span aria-hidden="true">▶</span> 播放语音</button><button class="secondary" id="stop" type="button" disabled>停止</button></div>
<div class="caption">流式播放 · 不等待整段生成 · 无额外启动缓冲</div><div class="error" id="error" role="alert" hidden></div>
<details class="advanced" id="advanced"><summary>连接设置</summary><label for="apiKey">API Key（仅服务配置了密钥时填写）</label><input id="apiKey" type="password" autocomplete="off" placeholder="可留空"><div class="hint" id="model" style="margin-top:10px">模型连接中</div></details>
</form><aside><section class="card player"><div class="playerhead"><span class="section-title">实时播放</span><span class="tag">24 kHz · 单声道</span></div><div id="status" role="status" aria-live="polite">等待播放</div><p id="statusDetail">第一包 PCM 到达后直接送入浏览器音频队列。</p><canvas id="wave" aria-label="实时音频波形"></canvas><div class="timebar" role="progressbar" aria-label="已接收音频的播放进度" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0"><div id="progress"></div></div><div class="times"><span id="played">已播放 0.00 s</span><span id="received">已接收 0.00 s</span></div><a class="download" id="download" hidden download="breeze.wav">下载本次音频 WAV</a></section>
<section class="metrics" aria-label="实时性能"><div class="metric"><span>首 PCM 延迟</span><strong id="first">—</strong></div><div class="metric"><span>首帧排程延迟</span><strong id="scheduled">—</strong></div><div class="metric"><span>生成 RTF</span><strong id="rtf">—</strong></div><div class="metric"><span>播放断粮</span><strong id="gaps">0 次</strong></div></section><p class="smallnote">延迟从点击播放开始计算。首帧排程后，浏览器和声卡仍有少量输出延迟。RTF 越小，生成余量越大。</p><details><summary>延迟明细</summary><div>服务端首 PCM（含排队）：<span id="serverFirst">—</span></div><div>浏览器收到响应头：<span id="responseAt">—</span></div><div>音频设备就绪：<span id="audioReady">—</span></div><div>播放器版本：20261120.2</div></details></aside></main>
<footer><span>TFLLM · Breeze-TTS-2</span><span id="footerStatus">音频在生成过程中持续输出</span></footer></div><script type="module" src="/demo/app.js"></script></body></html>'''

PLAYER = r'''
// Keep the page's output device alive between turns. Reopening it for every
// utterance can introduce browser/device delays unrelated to model inference.
export class AudioDevice {
  constructor(Audio) { this.Audio = Audio; this.context = null; this.analyser = null; }
  acquire() {
    if (!this.context || this.context.state === 'closed') {
      this.context = new this.Audio({ latencyHint: 'interactive' });
      this.analyser = this.context.createAnalyser();
      this.analyser.fftSize = 2048; this.analyser.connect(this.context.destination);
    }
    return { context: this.context, analyser: this.analyser };
  }
  resume() {
    const { context } = this.acquire();
    return context.state === 'running' ? Promise.resolve() : context.resume();
  }
  close() {
    const context = this.context; this.context = this.analyser = null;
    return context && context.state !== 'closed' ? context.close() : Promise.resolve();
  }
}

export class Pcm16Decoder {
  constructor() { this.carry = null; }
  push(bytes) {
    if (this.carry !== null) {
      const joined = new Uint8Array(bytes.length + 1);
      joined[0] = this.carry; joined.set(bytes, 1); bytes = joined; this.carry = null;
    }
    if (bytes.length % 2) this.carry = bytes[bytes.length - 1];
    const samples = new Float32Array(Math.floor(bytes.length / 2));
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    for (let i = 0; i < samples.length; i++) samples[i] = view.getInt16(i * 2, true) / 32768;
    return samples;
  }
  finish() { if (this.carry !== null) throw new Error('PCM 数据不完整：末尾缺少一个字节。'); }
}

// AudioBufferSource resamples 24 kHz PCM to the actual audio device rate.
// This works on ordinary LAN HTTP too, without a secure-context AudioWorklet.
export class StreamPlayer {
  constructor(context, destination, { onFirst = () => {}, onDone = () => {} } = {}) {
    this.context = context; this.destination = destination; this.onFirst = onFirst; this.onDone = onDone;
    this.sources = new Set(); this.timeline = []; this.head = 0; this.completed = 0;
    this.nextStart = null; this.total = 0; this.gaps = 0; this.gapMs = 0; this.ended = false; this.closed = false;
  }
  feed(samples) {
    if (this.closed || !samples.length) return;
    const ctx = this.context, now = ctx.currentTime, lead = 128 / ctx.sampleRate;
    const first = this.nextStart === null;
    const start = first ? now + lead : Math.max(this.nextStart, now);
    if (!first && start > this.nextStart + 0.000001) { this.gaps++; this.gapMs += (start - this.nextStart) * 1000; }
    const buffer = ctx.createBuffer(1, samples.length, 24000); buffer.copyToChannel(samples, 0);
    const source = ctx.createBufferSource(); source.buffer = buffer; source.connect(this.destination);
    this.sources.add(source); this.timeline.push({ start, end: start + buffer.duration });
    this.total += buffer.duration; this.nextStart = start + buffer.duration;
    source.onended = () => { source.disconnect(); this.sources.delete(source); this.checkDone(); };
    source.start(start);
    if (first) this.onFirst(start);
  }
  played() {
    const now = this.context.currentTime;
    while (this.head < this.timeline.length && this.timeline[this.head].end <= now) {
      const segment = this.timeline[this.head++]; this.completed += segment.end - segment.start;
    }
    const segment = this.timeline[this.head];
    return this.completed + (segment ? Math.max(0, Math.min(now, segment.end) - segment.start) : 0);
  }
  finish() { this.ended = true; this.checkDone(); }
  checkDone() { if (!this.closed && this.ended && !this.sources.size) { this.closed = true; this.onDone(); } }
  cancel() { this.closed = true; for (const source of this.sources) { source.stop(); source.disconnect(); } this.sources.clear(); }
}

export function wavBlob(parts, size) {
  const header = new ArrayBuffer(44), view = new DataView(header);
  const ascii = (offset, value) => [...value].forEach((c, i) => view.setUint8(offset + i, c.charCodeAt(0)));
  ascii(0, 'RIFF'); view.setUint32(4, size + 36, true); ascii(8, 'WAVE'); ascii(12, 'fmt ');
  view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, 24000, true); view.setUint32(28, 48000, true); view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  ascii(36, 'data'); view.setUint32(40, size, true); return new Blob([header, ...parts], { type: 'audio/wav' });
}
'''

APP = r'''
import { AudioDevice, Pcm16Decoder, StreamPlayer, wavBlob } from '/demo/player.js';
const $ = id => document.getElementById(id);
let current = null, downloadUrl = null, health = null, device = null;
const headers = () => $('apiKey').value.trim() ? { Authorization: 'Bearer ' + $('apiKey').value.trim() } : {};
function status(title, detail) { $('status').textContent = title; $('statusDetail').textContent = detail; }
function error(message) { $('error').textContent = message; $('error').hidden = !message; }
async function connect() {
  try {
    const response = await fetch('/health', { headers: headers(), cache: 'no-store' });
    if (response.status === 401) { $('advanced').open = true; throw new Error('请在连接设置填写 API Key'); }
    if (!response.ok) throw new Error('服务暂不可用');
    health = await response.json();
    $('connection').textContent = '服务已连接'; $('connection').dataset.ok = 'true';
    $('model').textContent = '模型：' + health.model;
    $('footerStatus').textContent = health.dialogue_pipeline ? '对话流水线 · 首包即播' : '服务已连接 · 流式 PCM';
  } catch (e) { health = null; $('connection').textContent = e.message; $('connection').dataset.ok = 'false'; }
}
function resetDownload() { if (downloadUrl) URL.revokeObjectURL(downloadUrl); downloadUrl = null; $('download').hidden = true; }
function stop() {
  const run = current; if (!run) return;
  current = null; run.controller.abort(); run.player.cancel(); cancelAnimationFrame(run.raf);
  $('play').disabled = false; $('stop').disabled = true;
  status('已停止', '已停止本地播放，并取消本次音频请求。');
}
function draw(run) {
  if (current !== run) return;
  const played = Math.min(run.player.total, run.player.played()), total = run.player.total;
  $('played').textContent = '已播放 ' + played.toFixed(2) + ' s'; $('received').textContent = '已接收 ' + total.toFixed(2) + ' s';
  $('gaps').textContent = run.player.gaps + ' 次'; $('gaps').title = '累计断粮 ' + run.player.gapMs.toFixed(1) + ' ms';
  const pct = total ? played / total * 100 : 0; $('progress').style.width = pct + '%';
  document.querySelector('[role=progressbar]').setAttribute('aria-valuenow', Math.round(pct));
  if (total) $('rtf').textContent = (((run.fetchEnd || performance.now()) - run.start) / 1000 / total).toFixed(3);
  const canvas = $('wave'), pen = canvas.getContext('2d'), ratio = window.devicePixelRatio || 1;
  const width = Math.round(canvas.clientWidth * ratio), height = Math.round(canvas.clientHeight * ratio);
  if (canvas.width !== width || canvas.height !== height) { canvas.width = width; canvas.height = height; }
  run.analyser.getFloatTimeDomainData(run.wave);
  pen.clearRect(0, 0, width, height); pen.strokeStyle = '#85e4bf'; pen.lineWidth = 1.5 * ratio; pen.beginPath();
  for (let i = 0; i < run.wave.length; i++) { const x = i / (run.wave.length - 1) * width, y = height * (.5 - run.wave[i] * .65); if (!i) pen.moveTo(x, y); else pen.lineTo(x, y); }
  pen.stroke(); run.raf = requestAnimationFrame(() => draw(run));
}
function done(run) {
  if (current !== run) return;
  draw(run); cancelAnimationFrame(run.raf); current = null;
  $('play').disabled = false; $('stop').disabled = true;
  status('播放完毕', run.player.gaps ? '本次出现 ' + run.player.gaps + ' 次断粮，共 ' + run.player.gapMs.toFixed(0) + ' ms。' : '全部音频已播放完成，未检测到播放断粮。');
}
$('form').addEventListener('submit', async event => {
  event.preventDefault(); if (current) return;
  const start = performance.now(), text = $('text').value.trim(); if (!text) return;
  error(''); resetDownload(); $('play').disabled = true; $('stop').disabled = false;
  for (const id of ['first', 'scheduled', 'rtf', 'serverFirst', 'responseAt', 'audioReady']) $(id).textContent = '—';
  $('gaps').textContent = '0 次'; $('played').textContent = '已播放 0.00 s'; $('received').textContent = '已接收 0.00 s'; $('progress').style.width = '0%';
  let run, requestController;
  try {
    const Audio = window.AudioContext || window.webkitAudioContext;
    if (!Audio) throw new Error('当前浏览器不支持 Web Audio，请使用 Chrome、Edge 或 Safari。');
    // Start inference while the browser opens its audio device; resume remains
    // in this click gesture. Neither path waits for the other to initialize.
    requestController = new AbortController();
    const responsePromise = fetch('/v1/audio/speech', { method: 'POST', headers: { 'Content-Type': 'application/json', ...headers() }, signal: requestController.signal,
      body: JSON.stringify({ ...(health ? { model: health.model } : {}), input: text, instructions: $('instruction').value, response_format: 'pcm' }) });
    responsePromise.catch(() => {});
    if (!device) device = new AudioDevice(Audio);
    const { context, analyser } = device.acquire();
    run = { start, context, analyser, wave: new Float32Array(analyser.fftSize), controller: requestController, parts: [], pending: [], deviceReady: false, size: 0, fetchEnd: null };
    run.player = new StreamPlayer(context, analyser, { onFirst: scheduled => {
      $('scheduled').textContent = Math.round(performance.now() - start + Math.max(0, scheduled - context.currentTime) * 1000) + ' ms';
      status('正在播放', '音频持续到达，正在边生成边播放。');
    }, onDone: () => done(run) });
    current = run;
    // Resume during the click gesture, before waiting for any network response.
    const ready = device.resume().then(() => {
      if (current !== run) return;
      if (context.state !== 'running') throw new Error('浏览器未启用音频，请再次点击播放。');
      run.deviceReady = true;
      $('audioReady').textContent = Math.round(performance.now() - start) + ' ms';
      for (const pcm of run.pending) run.player.feed(pcm);
      run.pending = [];
      if (run.fetchEnd !== null) run.player.finish();
    });
    ready.catch(e => {
      if (current !== run) return;
      stop(); error(e.message || String(e)); status('播放未完成', '音频设备未能就绪，请重试。');
    });
    status('正在生成', '等待第一包 PCM，收到后立即播放…'); draw(run);
    const response = await responsePromise;
    if (current !== run) { response.body?.cancel().catch(() => {}); return; }
    $('responseAt').textContent = Math.round(performance.now() - start) + ' ms';
    const serverFirst = response.headers.get('X-TTS-First-PCM-Ms');
    $('serverFirst').textContent = serverFirst === null ? '服务未提供' : Math.round(Number(serverFirst)) + ' ms';
    if (!response.ok) { const body = await response.json().catch(() => ({})); throw new Error(body.error || '请求失败：HTTP ' + response.status); }
    if (response.headers.get('X-Audio-Sample-Rate') !== '24000' || !response.body) throw new Error('服务未返回预期的 24 kHz PCM 流。');
    const reader = response.body.getReader(), decoder = new Pcm16Decoder();
    let first = true;
    while (true) {
      const { value, done: ended } = await reader.read();
      if (current !== run) { await reader.cancel(); return; }
      if (ended) break;
      const pcm = decoder.push(value);
      if (pcm.length) {
        // Measure delivery before awaiting the audio device. A delayed resume
        // must show up as a scheduling delay, not a fictitious network delay.
        if (first) { $('first').textContent = Math.round(performance.now() - start) + ' ms'; first = false; }
        if (run.deviceReady) run.player.feed(pcm);
        else { run.pending.push(pcm); status('音频已到达', '正在等待浏览器音频设备就绪…'); }
      }
      run.parts.push(value); run.size += value.byteLength;
    }
    decoder.finish(); if (!run.size) throw new Error('服务没有返回音频。');
    run.fetchEnd = performance.now(); downloadUrl = URL.createObjectURL(wavBlob(run.parts, run.size));
    $('download').href = downloadUrl; $('download').hidden = false;
    if (run.deviceReady) { status('正在播放', '生成已完成，正在播放剩余音频。'); run.player.finish(); }
  } catch (e) {
    if (run && current !== run) return;
    requestController?.abort();
    stop(); error(e.message || String(e)); status('播放未完成', '请检查连接或输入后重试。');
    $('play').disabled = false; $('stop').disabled = true;
  }
});
$('stop').addEventListener('click', stop);
$('apiKey').addEventListener('change', connect);
$('text').addEventListener('input', () => { $('counter').textContent = $('text').value.length + ' 字'; });
$('text').dispatchEvent(new Event('input'));
document.querySelectorAll('[data-voice]').forEach(button => button.addEventListener('click', () => { $('instruction').value = button.dataset.voice; }));
$('example').addEventListener('click', () => {
  $('text').value = '你好，欢迎收听今天的语音测试。我们正在验证长文本的实时语音合成，重点观察句子之间是否流畅，以及声音能否保持一致。请想象自己正在阅读一篇完整的文章，前面的句子已经开始播放，后面的内容仍在继续生成。第一包声音到达后就会开始播放，后面的音频也需要及时送到浏览器。每一次新的数据到达，都会接在已经排好的声音后面。即使整篇文章还没有合成完成，你也能够从头开始收听。这个实验会记录第一段声音出现的时间，以及后续播放时是否缺少数据。除了速度之外，发音清晰程度和段落之间的语调衔接，也可以通过实际试听来判断。感谢你收听这段测试音频。';
  $('text').dispatchEvent(new Event('input'));
});
document.addEventListener('keydown', e => { if ((e.ctrlKey || e.metaKey) && e.key === 'Enter' && !current) $('form').requestSubmit(); });
window.addEventListener('pagehide', () => { stop(); resetDownload(); device?.close().catch(() => {}); });
connect();
'''

ASSETS = {
    '/': ('text/html; charset=utf-8', HTML),
    '/demo': ('text/html; charset=utf-8', HTML),
    '/demo/': ('text/html; charset=utf-8', HTML),
    '/demo/player.js': ('text/javascript; charset=utf-8', PLAYER),
    '/demo/app.js': ('text/javascript; charset=utf-8', APP),
    '/demo/icon.svg': ('image/svg+xml', '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 40 40"><rect width="40" height="40" rx="12" fill="#172c3b"/><path d="M12 16v8m6-14v20m6-24v28m6-18v8" stroke="#8ce2c3" stroke-width="3" stroke-linecap="round"/></svg>'),
}
