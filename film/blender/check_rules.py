"""规则检查：逐帧确认角色没有穿进地形 / 石门 / 箱子 / 激光，活着时没有碰到禁忌液体。用法: python3 check_rules.py timeline.json"""
import json, sys, collections
tl = json.load(open(sys.argv[1])); hit = collections.defaultdict(list)
DEAD = {('F', 'water'), ('W', 'lava'), ('F', 'goo'), ('W', 'goo')}
for f, fr in enumerate(tl['frames']):
    for v in fr:
        P = tl['levels'][v['lv']]['props']
        for k in v['kids']:
            if k['a'] < .5: continue
            low = k['hy'] > -80   # 滑铲 / 坐下时身体更矮
            X0, X1, Y0, Y1 = k['x'] - 18, k['x'] + 18, k['y'] - (80 if low else 118) * k['sc'], k['y'] - 14
            for i, (p, s) in enumerate(zip(P, v['st'])):
                q = None; kd = p['k']
                if kd == 'pool':
                    if (k['k'], p['kind']) in DEAD and p['x'] + 6 < k['x'] < p['x'] + p['w'] - 6 and p['y'] + 14 < k['y'] < p['y'] + p['h']: hit[(v['lv'], k['k'], 'DEADLY ' + p['kind'], i)].append(f)
                elif kd == 'solid':
                    if any(o['k'] == 'pool' and o['x'] < k['x'] < o['x'] + o['w'] and p['y'] - 5 <= o['y'] <= p['y'] + 60 for o in P) and Y0 < p['y']: continue
                    q = (p['x'], p['x'] + p['w'], p['y'], p['y'] + p['h'])
                elif kd == 'gate': w = p.get('w', 70) / 2; q = (p['x'] - w, p['x'] + w, p['y'] - p['h'], p['y'] - s['v'])
                elif kd == 'box': z = p.get('z', 120); x = s.get('bx', p.get('x')); q = (x - z / 2 + 8, x + z / 2 - 8, p['y'] - z, p['y'])
                elif kd == 'slab': q = (p['x'], p['x'] + p['w'], s['v'] - p['h'], s['v'])
                elif kd == 'lift': q = (p['x'], p['x'] + p['w'], s['py'] + 4, s['py'] + 28)
                elif kd == 'laser' and s['on'] > .3: x = s.get('bx', p['x']); q = (x - 3, x + 3, p['y0'], s['end'])
                if q and X1 > q[0] and X0 < q[1] and Y1 > q[2] and Y0 < q[3]: hit[(v['lv'], k['k'], kd, i)].append(f)
for k, v in hit.items(): print(*k, f'{len(v)} frames', f'{v[0] / 24:.2f}s - {v[-1] / 24:.2f}s')
print('OK: no violations' if not hit else f'{len(hit)} finding(s)'); sys.exit(bool(hit))
