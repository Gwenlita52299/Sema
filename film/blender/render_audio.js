// 把 blind-sync.html 里 Web Audio 合成的配乐离线渲染成 WAV。用法: node render_audio.js out.wav
const { chromium } = require('playwright'), fs = require('fs'), path = require('path');
(async () => {
  const b = await chromium.launch(), p = await b.newPage(); p.on('pageerror', e => { console.error(e); process.exitCode = 1 });
  await p.goto('file://' + path.join(__dirname, '..', 'blind-sync.html'));
  const u = await p.evaluate(async () => {
    const SR = 44100, D = 80, s = blindSync.score, ac = new OfflineAudioContext(2, D * SR, SR), A = window.AudioContext;
    window.AudioContext = function () { return ac }; s.ac = null; s.init(); window.AudioContext = A;
    for (const e of s.ev) e.f(s, e.t + .01, e.d);
    const r = await ac.startRendering(), ch = [r.getChannelData(0), r.getChannelData(1)], n = D * SR, v = new DataView(new ArrayBuffer(44 + n * 4)), W = (o, t) => [...t].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
    W(0, 'RIFF'); v.setUint32(4, 36 + n * 4, true); W(8, 'WAVEfmt '); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 2, true); v.setUint32(24, SR, true); v.setUint32(28, SR * 4, true); v.setUint16(32, 4, true); v.setUint16(34, 16, true); W(36, 'data'); v.setUint32(40, n * 4, true);
    let pk = 0; for (let i = 0; i < n; i++) for (let c = 0; c < 2; c++) { const x = ch[c][i]; pk = Math.max(pk, Math.abs(x)); v.setInt16(44 + i * 4 + c * 2, Math.max(-1, Math.min(1, x)) * 32767, true) }
    const url = await new Promise(k => { const f = new FileReader(); f.onload = () => k(f.result); f.readAsDataURL(new Blob([v.buffer])) }); return { url, pk };
  });
  fs.writeFileSync(process.argv[2], Buffer.from(u.url.split(',')[1], 'base64')); console.log(process.argv[2], 'peak', u.pk.toFixed(3)); await b.close();
})();
