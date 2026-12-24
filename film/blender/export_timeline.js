// 把 blind-sync.html 的每一帧（机位 / 角色骨架 / 机关状态）导出成 timeline.json，供 Blender 复用。
// 用法: node export_timeline.js [输出文件]    依赖: playwright
const { chromium } = require('playwright'), fs = require('fs'), path = require('path');
(async () => {
  const out = process.argv[2] || path.join(__dirname, 'timeline.json');
  const b = await chromium.launch(), J = 4;
  const parts = await Promise.all([...Array(J).keys()].map(async j => {
  const p = await (await b.newContext()).newPage();
  p.on('pageerror', e => { console.error(e); process.exitCode = 1 });
  await p.goto('file://' + path.join(__dirname, '..', 'blind-sync.html'));
  return p.evaluate(([j, J]) => {
    const B = blindSync, FPS = 24, N = 80 * FPS, r = (v, d = 1) => { const k = 10 ** d; return Math.round(v * k) / k };
    const ids = new Map(Object.entries(B.levels).map(([k, v]) => [v, k])), levels = {};
    for (const [k, lv] of Object.entries(B.levels)) levels[k] = { th: lv.th, props: lv.props.map(q => Object.fromEntries(Object.entries(q).filter(([, v]) => typeof v !== 'function'))) };
    const frames = [];
    for (let f = j; f < N; f += J) {
      const t = f / FPS, views = []; let cur = null;
      B.probe = {
        view(o, x0, x1, s) {
          const c = o.cam, st = o.lv.props.map(q => {
            const a = {};
            if (q.v) a.v = r(q.v(t), 3); if (q.py) a.py = r(q.py(t)); if (q.bx) a.bx = r(q.bx(t));
            if (q.on) a.on = q.on(t); if (q.k === 'laser') a.end = r(B.props.laser.end(q, t)); if (q.gone && t >= q.gone) a.gone = 1;
            return a;
          });
          const amb = (o.amb || '').match(/\d+/g);
          cur = { lv: ids.get(o.lv), s: r(s, 4), x0: r(x0), x1: r(x1), cx: r(c.x, 2), cy: r(c.y, 2), z: r(c.zoom, 4), rot: r(c.rot + (c.sr || 0), 5), px: r(c.vx + c.sx, 2), py: r(c.vy + c.sy, 2), amb: amb && amb.map(Number), fog: r(o.fog || 0, 2), spots: o.fog > .98 ? (o.spots || []).filter(q => (q.a ?? 1) > .01).map(q => [r(q.x), r(q.y), r(q.r)]) : undefined, st, kids: [] };
          views.push(cur);
        },
        kid(P, o, tail, lag) {
          if (cur.kids.some(k => k.k === P.kind)) return;
          const e = P.ex;
          cur.kids.push({ k: P.kind, x: r(P.x), y: r(P.y), rot: r(P.rot, 3), sx: r(P.scale * P.sx * (1 + P.sq * .8) * P.face, 3), sy: r(P.scale * P.sy * (1 - P.sq), 3), sc: r(P.scale, 3), a: r(P.alpha, 2), heat: r(P.heat, 2),
            hx: r(o.hx), hy: r(o.hy), hip: r(o.hip), bx: r(o.bx), ft: o.feet.map(v => r(v)), hd: o.hd.slice(0, 4).map(v => r(v)), sw: r(-P.vx * P.face * .012, 1),
            ex: [e.open, e.pup, e.a, e.b, e.w, e.o, e.c, e.eye].map(v => r(v, 2)), lk: P.look.map(v => r(v, 2)), bl: r(P.bl, 2), lag: lag.map(v => r(v)), tail: tail && tail.flat().map(v => r(v)) });
        }
      };
      B.render(t); frames.push(views);
    }
    B.probe = null; return { fps: FPS, levels, frames };
  }, [j, J]);
  }));
  const data = { ...parts[0], frames: [] };
  for (let i = 0; i < 1920; i++) data.frames.push(parts[i % J].frames[Math.floor(i / J)]);
  fs.writeFileSync(out, JSON.stringify(data)); console.log(out, data.frames.length, 'frames', (fs.statSync(out).size / 1e6).toFixed(1) + ' MB');
  await b.close();
})();
