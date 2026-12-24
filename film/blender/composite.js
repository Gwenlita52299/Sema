// 合成：Blender 底片 + 2D 版的特效层（黑烟、Retry、迷雾、全息、气泡、HUD、字幕、辉光）→ 逐帧 JPEG 流 → ffmpeg
// 用法: node composite.js plates out.mp4 [起始帧 结束帧]      预览: node composite.js plates sheet.jpg --frames 60,189,...
const { chromium } = require('playwright'), fs = require('fs'), path = require('path'), { spawn } = require('child_process');
const [plates, out, ...rest] = process.argv.slice(2), J = 4, html = 'file://' + path.join(__dirname, '..', 'blind-sync.html');
const url = (f, k) => { const p = path.join(plates, k + String(f).padStart(4, '0') + (k === 'p' ? '.jpg' : '.png')); return `data:image/${k === 'p' ? 'jpeg' : 'png'};base64,` + fs.readFileSync(p).toString('base64') };
(async () => {
  const b = await chromium.launch(), pages = [];
  for (let i = 0; i < J; i++) {
    const p = await (await b.newContext()).newPage(); p.on('pageerror', e => { console.error('PAGE', e.message); process.exitCode = 1 }); await p.goto(html);
    await p.evaluate(() => { window.shot = async (f, a, b, w) => { const L = async u => { const i = new Image(); i.src = u; await i.decode(); return i }; blindSync.plate = { img: await L(a), cut: await L(b) }; blindSync.render(f / 24); const c = document.getElementById('film'); if (!w) return c.toDataURL('image/jpeg', .94); const o = document.createElement('canvas'); o.width = w; o.height = w * 9 / 16; o.getContext('2d').drawImage(c, 0, 0, w, w * 9 / 16); return o.toDataURL('image/jpeg', .9) } });
    pages.push(p);
  }
  const shot = (i, f, w) => pages[i].evaluate(([f, a, b, w]) => shot(f, a, b, w), [f, url(f, 'p'), url(f, 'k'), w]);
  if (rest[0] === '--frames') {
    const fr = rest[1].split(',').map(Number), im = []; await Promise.all(pages.map(async (_, i) => { for (let k = i; k < fr.length; k += J) im[k] = await shot(i, fr[k], 960) }));
    const u = await pages[0].evaluate(async im => { const n = im.length, c = document.createElement('canvas'), C = n > 1 ? 2 : 1; c.width = 960 * C; c.height = 540 * Math.ceil(n / C); const x = c.getContext('2d'); for (let i = 0; i < n; i++) { const q = new Image(); q.src = im[i]; await q.decode(); x.drawImage(q, i % C * 960, Math.floor(i / C) * 540) } return c.toDataURL('image/jpeg', .88) }, im);
    fs.writeFileSync(out, Buffer.from(u.split(',')[1], 'base64'));
  } else {
    const a = +(rest[0] ?? 0), z = +(rest[1] ?? 1920);
    const ff = spawn('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'image2pipe', '-c:v', 'mjpeg', '-framerate', '24', '-i', '-', '-c:v', 'libx264', '-preset', 'medium', '-crf', '18', '-pix_fmt', 'yuv420p', '-threads', '2', out], { stdio: ['pipe', 'inherit', 'inherit'] });
    const done = new Promise(r => ff.on('close', r));
    for (let f = a; f < z; f += J) for (const u of await Promise.all(pages.map((_, i) => f + i < z ? shot(i, f + i) : null))) if (u && !ff.stdin.write(Buffer.from(u.split(',')[1], 'base64'))) await new Promise(r => ff.stdin.once('drain', r));
    ff.stdin.end(); process.exitCode = process.exitCode || await done;
  }
  await b.close();
})();
