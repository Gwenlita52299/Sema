"""《盲域默契 Blind Sync》3D 版 —— Blender 场景生成 + 逐帧渲染

机位、角色骨架、机关状态全部来自 timeline.json（由 blind-sync.html 导出），
所以 3D 版与 2D 版的时间轴、走位、机关规则完全一致，这里只负责建模 / 打光 / 渲染。

  python blind_sync_3d.py --render 0 1920 --out plates [--res 960 --spp 16]
  python blind_sync_3d.py --blend blind_sync_3d.blend --frame 1620
（python 需装有 bpy / numpy / pillow / OpenEXR；坐标约定：100 像素 = 1 单位，表演平面 y=0，镜头在 -y）
"""
import bpy, sys, os, json, math, base64, zlib, time
import numpy as np
from mathutils import Matrix

TAU = math.pi * 2
FRONT, WALL = -1.3, 3.9          # 舞台剖面前沿 / 后墙的纵深
clamp = lambda v, a=0., b=1.: a if v < a else b if v > b else v
lerp = lambda a, b, u: a + (b - a) * u
inv = lambda a, b, v: clamp((v - a) / (b - a))
smooth = lambda u: u * u * (3 - 2 * u)
io2 = lambda u: 2 * u * u if u < .5 else 1 - (2 - 2 * u) ** 2 / 2
def hsh(n):
    s = math.sin(n * 127.1 + 311.7) * 43758.5453
    return s - math.floor(s)
def vnoise(x):
    i = math.floor(x); f = x - i; u = f * f * (3 - 2 * f)
    return lerp(hsh(i), hsh(i + 1), u) * 2 - 1
def lin(c):
    if isinstance(c, str):
        c = [int(c[i:i + 2], 16) for i in (1, 3, 5)] if c[0] == '#' else [float(v) for v in c.split(',')]
    return tuple((v / 255 / 12.92) if v / 255 <= .04045 else ((v / 255 + .055) / 1.055) ** 2.4 for v in c)
mul = lambda c, k: tuple(v * k for v in c)
mixc = lambda a, b, u: tuple(lerp(x, y, u) for x, y in zip(a, b))

COL = dict(fire='255,126,64', ice='84,228,200', gold='255,205,105')
THEME = {
    'temple': dict(wall=(112, 64, 54), stone=(190, 136, 104), cap=(112, 150, 134), dark=(28, 16, 20), moss=None, gear='#c08a3e', rune='255,205,105', torch='255,170,90', key=(1, .86, .70), haze=(.040, .022, .020), amb=(.21, .17, .16)),
    'obsid': dict(wall=(64, 55, 92), stone=(96, 84, 128), cap=(142, 126, 188), dark=(15, 12, 24), moss=None, rune='190,90,255', torch='200,90,255', key=(.72, .62, 1), haze=(.022, .014, .045), amb=(.13, .11, .22)),
    'final': dict(wall=(48, 68, 106), stone=(84, 106, 150), cap=(214, 178, 96), dark=(10, 16, 30), moss=None, rune='255,205,105', torch='110,170,255', key=(.80, .86, 1), haze=(.014, .024, .050), amb=(.13, .17, .26)),
}

# ---------------------------------------------------------------- 网格工具
class MB:
    """把大量小零件合并成一个网格；Col = 颜色（发光件可以大于 1）"""
    def __init__(s): s.v = []; s.f = []; s.c = []; s.n = 0
    def add(s, v, f, c):
        v = np.asarray(v, float); s.v.append(v); s.f += [tuple(i + s.n for i in q) for q in f]
        c = np.asarray(c, float); s.c.append(np.broadcast_to(c, (len(v), 3)) if c.ndim == 1 else c); s.n += len(v)
    def box(s, c, h, col, b=.03, M=None):
        b = min(b, *(q * .45 for q in h)); v = []
        for sx, sy, sz in CORN: v += [(sx * h[0], sy * (h[1] - b), sz * (h[2] - b)), (sx * (h[0] - b), sy * h[1], sz * (h[2] - b)), (sx * (h[0] - b), sy * (h[1] - b), sz * h[2])]
        v = np.array(v)
        if M is not None: v = v @ np.array(M).T
        s.add(v + np.array(c), BOXF, col)
    def tube(s, pts, rad, col, sides=8, flat=1.):
        v, f = tube(np.asarray(pts, float), np.asarray(rad, float), sides, flat); s.add(v, f, col)
    def lathe(s, c, prof, col, sides=16):
        v = [(c[0] + r * math.cos(a), c[1] + r * math.sin(a), c[2] + z) for z, r in prof for a in np.arange(sides) / sides * TAU]
        s.add(v, gridf(len(prof), sides, True), col)
    def ball(s, c, r, col, seg=12):
        r = (r, r, r) if np.isscalar(r) else r
        v, f = sphere(seg, seg // 2 + 2); s.add(v * np.array(r) + np.array(c), f, col)
    def obj(s, name, mat, coll, loc=(0, 0, 0), smooth_=False, glow=False):
        if not s.n: return None
        me = bpy.data.meshes.new(name); me.from_pydata(np.concatenate(s.v).tolist(), [], s.f)
        at = me.attributes.new('Col', 'FLOAT_COLOR', 'POINT'); c = np.concatenate(s.c)
        at.data.foreach_set('color', np.c_[c, np.ones(len(c))].astype(np.float32).ravel())
        if smooth_: me.polygons.foreach_set('use_smooth', [True] * len(me.polygons))
        me.materials.append(mat); me.update()
        o = bpy.data.objects.new(name, me); o.location = loc; coll.objects.link(o)
        if glow: dim(o)
        return o
def dim(o):   # 发光体只负责“看起来亮”，真正照明交给灯光，低采样也不会有噪点
    o.visible_diffuse = o.visible_shadow = False
CORN = [(a, b, c) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]
def _boxf():
    idx = {k: i * 3 for i, k in enumerate(CORN)}; F = []
    for ax in range(3):
        o = [q for q in range(3) if q != ax]
        for sg in (-1, 1):
            q = []
            for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                k = [0] * 3; k[ax] = sg; k[o[0]] = a; k[o[1]] = b; q.append(idx[tuple(k)] + ax)
            F.append(tuple(q) if (sg > 0) != (ax == 1) else tuple(q[::-1]))
        for a in (-1, 1):
            for b in (-1, 1):
                k = [0] * 3; k[o[0]] = a; k[o[1]] = b; k0 = list(k); k1 = list(k); k0[ax] = -1; k1[ax] = 1
                i0, i1 = idx[tuple(k0)], idx[tuple(k1)]; F.append((i0 + o[0], i1 + o[0], i1 + o[1], i0 + o[1]))
    for k in CORN: i = idx[k]; F.append((i, i + 1, i + 2))
    return F
BOXF = _boxf()
def gridf(n, m, wrap):
    return [(i * m + j, i * m + (j + 1) % m, (i + 1) * m + (j + 1) % m, (i + 1) * m + j) for i in range(n - 1) for j in range(m if wrap else m - 1)]
def tube(P, R, sides=8, flat=1.):
    T = np.gradient(P, axis=0); T[:, 1] *= .3; L = np.hypot(T[:, 0], T[:, 2]); L[L < 1e-6] = 1
    nx, nz = -T[:, 2] / L, T[:, 0] / L; deg = (np.hypot(T[:, 0], T[:, 2]) < 1e-6); nx[deg] = 1; nz[deg] = 0
    a = np.arange(sides) / sides * TAU; ca, sa = np.cos(a), np.sin(a)
    V = np.stack([P[:, 0:1] + (nx * R)[:, None] * ca, P[:, 1:2] + (R * flat)[:, None] * sa, P[:, 2:3] + (nz * R)[:, None] * ca], -1)
    return V.reshape(-1, 3), gridf(len(P), sides, True)
def sphere(seg=16, rings=10):
    v = [(math.sin(p) * math.cos(a), math.sin(p) * math.sin(a), math.cos(p)) for p in np.linspace(0, math.pi, rings) for a in np.arange(seg) / seg * TAU]
    return np.array(v), gridf(rings, seg, True)
def W3(x, y, d=0.): return (x / 100, d, -y / 100)

# ---------------------------------------------------------------- 材质
class Nodes:
    def __init__(s, m): s.t = m.node_tree; s.t.nodes.clear()
    def __call__(s, kind, _in=None, **kw):
        n = s.t.nodes.new(kind)
        for k, v in kw.items(): setattr(n, k, v)
        for k, v in (_in or {}).items():
            if isinstance(v, bpy.types.NodeSocket): s.t.links.new(v, n.inputs[k])
            else: n.inputs[k].default_value = v
        return n
def new_mat(name):
    m = bpy.data.materials.new(name)
    if not m.node_tree: m.use_nodes = True
    return m, Nodes(m)
def mask(N, v): N('ShaderNodeOutputAOV', {'Value': v}, aov_name='kid')
MAT = {}
def build_materials():
    m, N = new_mat('stone')
    a = N('ShaderNodeAttribute', attribute_name='Col'); g = N('ShaderNodeNewGeometry')
    n1 = N('ShaderNodeTexNoise', {'Vector': g.outputs['Position'], 'Scale': 3.2, 'Detail': 4.}); n2 = N('ShaderNodeTexNoise', {'Vector': g.outputs['Position'], 'Scale': 14., 'Detail': 2.})
    r = N('ShaderNodeMapRange', {'Value': n1.outputs[0], 'From Min': .3, 'From Max': .7, 'To Min': .62, 'To Max': 1.25})
    c = N('ShaderNodeVectorMath', {0: a.outputs['Color'], 1: r.outputs[0]}, operation='MULTIPLY')
    bp = N('ShaderNodeBump', {'Strength': .45, 'Distance': .05, 'Height': n2.outputs[0]})
    b = N('ShaderNodeBsdfDiffuse', {'Color': c.outputs[0], 'Normal': bp.outputs[0]}); N('ShaderNodeOutputMaterial', {'Surface': b.outputs[0]}); MAT['stone'] = m
    m, N = new_mat('prop')    # 金属 / 木头 / 苔藓
    a = N('ShaderNodeAttribute', attribute_name='Col'); b = N('ShaderNodeBsdfPrincipled', {'Base Color': a.outputs['Color'], 'Roughness': .5, 'Coat Weight': .15}); N('ShaderNodeOutputMaterial', {'Surface': b.outputs[0]}); MAT['prop'] = m
    m, N = new_mat('glow')    # 自发光：亮度 = Col * 物体颜色
    a = N('ShaderNodeAttribute', attribute_name='Col'); oi = N('ShaderNodeObjectInfo'); lw = N('ShaderNodeLayerWeight', {'Blend': .5})
    c = N('ShaderNodeVectorMath', {0: a.outputs['Color'], 1: oi.outputs['Color']}, operation='MULTIPLY')
    k = N('ShaderNodeMapRange', {'Value': lw.outputs['Facing'], 'To Min': 1.15, 'To Max': .55})
    e = N('ShaderNodeEmission', {'Color': c.outputs[0], 'Strength': k.outputs[0]}); N('ShaderNodeOutputMaterial', {'Surface': e.outputs[0]}); MAT['glow'] = m
    m, N = new_mat('gem')     # 宝石 / 水晶：抛光切面 + 内发光
    a = N('ShaderNodeAttribute', attribute_name='Col'); oi = N('ShaderNodeObjectInfo'); lw = N('ShaderNodeLayerWeight', {'Blend': .35})
    c = N('ShaderNodeVectorMath', {0: a.outputs['Color'], 1: oi.outputs['Color']}, operation='MULTIPLY'); k = N('ShaderNodeMapRange', {'Value': lw.outputs['Facing'], 'To Min': .35, 'To Max': 1.9})
    b = N('ShaderNodeBsdfPrincipled', {'Base Color': a.outputs['Color'], 'Roughness': .08, 'Coat Weight': 1., 'Emission Color': c.outputs[0], 'Emission Strength': k.outputs[0]}); N('ShaderNodeOutputMaterial', {'Surface': b.outputs[0]}); MAT['gem'] = m
    m, N = new_mat('kid')     # 角色：软胶质感 + 自发光 + 轮廓光
    a = N('ShaderNodeAttribute', attribute_name='Col'); em = N('ShaderNodeAttribute', attribute_name='Em'); lw = N('ShaderNodeLayerWeight', {'Blend': .28})
    rim = N('ShaderNodeMath', {0: lw.outputs['Facing'], 1: 3.2}, operation='POWER'); k = N('ShaderNodeMath', {0: rim.outputs[0], 1: 1.1, 2: em.outputs['Fac']}, operation='MULTIPLY_ADD')
    b = N('ShaderNodeBsdfPrincipled', {'Base Color': a.outputs['Color'], 'Roughness': .34, 'Coat Weight': .55, 'Coat Roughness': .12, 'Emission Color': a.outputs['Color'], 'Emission Strength': k.outputs[0]})
    N('ShaderNodeOutputMaterial', {'Surface': b.outputs[0]}); mask(N, 1.); MAT['kid'] = m
    m, N = new_mat('flame')   # 火焰发：中心亮黄、边缘赤红
    a = N('ShaderNodeAttribute', attribute_name='Col'); lw = N('ShaderNodeLayerWeight', {'Blend': .5})
    mx = N('ShaderNodeMix', {'Factor': lw.outputs['Facing']}, data_type='RGBA'); N.t.links.new(a.outputs['Color'], mx.inputs[6])
    dk = N('ShaderNodeVectorMath', {0: a.outputs['Color'], 1: (.72, .30, .16)}, operation='MULTIPLY'); N.t.links.new(dk.outputs[0], mx.inputs[7])
    e = N('ShaderNodeEmission', {'Color': mx.outputs[2], 'Strength': 1.25}); N('ShaderNodeOutputMaterial', {'Surface': e.outputs[0]}); mask(N, 1.); MAT['flame'] = m
    m, N = new_mat('shell')   # 贝壳：半透水感（粗糙度 / IOR / 透射取自用户提供的水材质参数）
    a = N('ShaderNodeAttribute', attribute_name='Col'); lw = N('ShaderNodeLayerWeight', {'Blend': .3}); k = N('ShaderNodeMapRange', {'Value': lw.outputs['Facing'], 'To Min': .22, 'To Max': 1.1})
    b = N('ShaderNodeBsdfPrincipled', {'Base Color': a.outputs['Color'], 'Roughness': .08, 'IOR': 1.333, 'Transmission Weight': .65, 'Coat Weight': .6, 'Emission Color': a.outputs['Color'], 'Emission Strength': k.outputs[0]}); N('ShaderNodeOutputMaterial', {'Surface': b.outputs[0]}); mask(N, 1.); MAT['shell'] = m
    for kind in ('lava', 'water', 'goo'):
        m, N = new_mat(kind); a = N('ShaderNodeAttribute', attribute_name='Col'); g = N('ShaderNodeNewGeometry'); tm = N('ShaderNodeValue'); tm.name = 'time'
        cv = N('ShaderNodeCombineXYZ', {0: tm.outputs[0], 2: tm.outputs[0]}); p = N('ShaderNodeVectorMath', {0: g.outputs['Position'], 1: cv.outputs[0]}, operation='ADD')
        nz = N('ShaderNodeTexNoise', {'Vector': p.outputs[0], 'Scale': 1.5 if kind == 'lava' else 2.4, 'Detail': 3., 'Distortion': .8})
        if kind == 'lava':
            rp = N('ShaderNodeValToRGB', {0: nz.outputs[0]}); cr = rp.color_ramp; cr.elements[0].position = .34; cr.elements[0].color = (.16, .010, .002, 1); cr.elements[1].position = .72; cr.elements[1].color = (2.6, 1.25, .20, 1)
            for pos, c in ((.45, (.95, .09, .008, 1)), (.58, (1.7, .36, .02, 1))): cr.elements.new(pos).color = c
            c = N('ShaderNodeVectorMath', {0: rp.outputs[0], 1: a.outputs['Color']}, operation='MULTIPLY'); s = N('ShaderNodeEmission', {'Color': c.outputs[0], 'Strength': 1.})
        else:
            k = N('ShaderNodeMapRange', {'Value': nz.outputs[0], 'From Min': .35, 'From Max': .68, 'To Min': .10, 'To Max': .75}); bp = N('ShaderNodeBump', {'Strength': .5, 'Distance': .12, 'Height': nz.outputs[0]})
            s = N('ShaderNodeBsdfPrincipled', {'Base Color': a.outputs['Color'], 'Roughness': .08 if kind == 'water' else .22, 'Coat Weight': .6, 'Normal': bp.outputs[0], 'Emission Color': a.outputs['Color'], 'Emission Strength': k.outputs[0]})
        N('ShaderNodeOutputMaterial', {'Surface': s.outputs[0]}); MAT[kind] = m

# ---------------------------------------------------------------- 灯光
class Lamps:
    """灯池：每帧只启用镜头附近的灯，保持低采样也干净"""
    def __init__(s, coll, n=18):
        s.o = []
        for i in range(n):
            l = bpy.data.lights.new(f'lamp{i}', 'POINT'); o = bpy.data.objects.new(l.name, l); coll.objects.link(o); o.visible_camera = False; s.o.append(o)
        s.q = []
    def add(s, pos, rgb, w, r=.25): s.q.append((pos, rgb, w, r))
    def flush(s, cx, cz, half):
        def score(q): d = max(0, abs(q[0][0] - cx) - half) ** 2 + (q[0][2] - cz) ** 2 * .1 + 4; return q[2] / d
        q = sorted((k for k in s.q if k[2] > .5 and abs(k[0][0] - cx) < half + 7), key=score, reverse=True)
        for i, o in enumerate(s.o):
            o.hide_render = i >= len(q)
            if i < len(q): p, c, w, r = q[i]; o.location = p; o.data.color = c; o.data.energy = w; o.data.shadow_soft_size = r; o.visible_glossy = r < .45
        s.q = []

# ---------------------------------------------------------------- 静态建筑
def blocks(mb, x0, x1, z0, z1, y0, y1, col, bw, bh, seed, keep=None, jit=.045, bev=.045, shade=.3):
    """砌石：每块砖都是真实倒角几何体"""
    rows = max(1, round((z1 - z0) / bh)); h = (z1 - z0) / rows
    for r in range(rows):
        x = x0; k = 0; first = True
        while x < x1 - 1e-6:
            w = bw * (.75 + .6 * hsh(seed + r * 13.3 + k * 3.7)) * (.55 if first and r % 2 else 1); first = False
            if x1 - x - w < bw * .4: w = x1 - x
            cx, cz = x + w / 2, z1 - (r + .5) * h
            if keep is None or keep(cx, cz):
                q = hsh(seed * 3.1 + r * 7.7 + k * 1.9); c = mul(col, 1 - shade / 2 + shade * q)
                if hsh(seed + r * 5.1 + k * 9.3) > .86: c = mixc(c, mul(col, .45), .6)
                f = y0 + (hsh(seed + r + k * 11.3) - .5) * 2 * jit
                mb.box((cx, (f + y1) / 2, cz), (w / 2 - .012, (y1 - f) / 2, h / 2 - .012), c, bev)
            x += w; k += 1
def rune(mb, x, z, r, seed, col, y, w=.018):
    P = lambda i: (x + ((i % 3) - 1) * r * .62, z - ((i // 3) - 1) * r * .62)
    seg = [(P(int(hsh(seed * 7 + k) * 9)), P(int(hsh(seed * 13 + k * 3 + 1) * 9))) for k in range(5)]
    if hsh(seed) > .4: q = [(x + math.cos(a) * r, z + math.sin(a) * r) for a in np.linspace(0, TAU, 17)]
    else: q = [(x - r, z - r), (x + r, z - r), (x + r, z + r), (x - r, z + r), (x - r, z - r)]
    for a, b in seg + list(zip(q, q[1:])):
        L = math.hypot(b[0] - a[0], b[1] - a[1])
        if L < 1e-4: continue
        an = math.atan2(b[1] - a[1], b[0] - a[0]); mb.box(((a[0] + b[0]) / 2, y, (a[1] + b[1]) / 2), (L / 2 + w, .02, w), col, .004, Matrix.Rotation(-an, 3, 'Y'))
def split_rects(sol, pools):
    """把液体池从石台里挖出来，剩下的部分才是实体"""
    R = [(sol['x'], sol['x'] + sol['w'], sol['y'], sol['y'] + sol['h'], not sol.get('nocap'))]
    for p in pools:
        a, b, t, d = p['x'], p['x'] + p['w'], p['y'] - 8, p['y'] + p['h']; out = []
        for x0, x1, y0, y1, cap in R:
            if b <= x0 + 1 or a >= x1 - 1 or t < y0 - 20 or t > y1 or t > y0 + 60: out.append((x0, x1, y0, y1, cap)); continue
            if a > x0 + 4: out.append((x0, a, y0, y1, cap))
            if b < x1 - 4: out.append((b, x1, y0, y1, cap))
            if d < y1 - 4: out.append((max(a, x0), min(b, x1), d, y1, False))
        R = out
    return R

def gear(mb, R, n, th, c):   # 传动齿轮，轴向 y
    mb.tube([(math.cos(a) * R * .76, 0, math.sin(a) * R * .76) for a in np.linspace(0, TAU, 41)], [R * .17] * 41, c, 6, th / (R * .17))
    for i in range(n): a = i / n * TAU; mb.box((math.cos(a) * R * .94, 0, math.sin(a) * R * .94), (R * .11, th, R * .085 * 12 / n), mul(c, 1.1), .02 * R, Matrix.Rotation(-a, 3, 'Y'))
    for i in range(5): a = i / 5 * TAU; mb.box((math.cos(a) * R * .38, 0, math.sin(a) * R * .38), (R * .34, th * .6, R * .06), mul(c, .85), .01 * R, Matrix.Rotation(-a, 3, 'Y'))
    mb.box((0, 0, 0), (R * .16, th * 1.5, R * .16), mul(c, 1.25), .05 * R)

class Level:
    def __init__(s, key, lv, box):
        s.key, s.th, s.T, s.props, s.upd = key, lv['th'], THEME[lv['th']], lv['props'], []; s.gears = []
        s.coll = bpy.data.collections.new('LV_' + key); bpy.context.scene.collection.children.link(s.coll)
        s.x0, s.x1, s.z0, s.z1 = box; T = s.T; stone, wall, cap = lin(T['stone_s']), lin(T['wall_s']), lin(T['cap_s'])
        mb, tr, moss, ru = MB(), MB(), MB(), MB(); pools = [p for p in s.props if p['k'] == 'pool']
        # 后墙 + 壁龛 + 石柱
        bay = range(math.floor((s.x0 - 4) / 7.6), math.ceil((s.x1 + 4) / 7.6) + 1); ax = [i * 7.6 + 1.2 for i in bay]
        def keep(x, z):
            for a in ax:
                if abs(x - a) < 1.5 and z < -3.0: return False
                if (x - a) ** 2 + (z + 3.0) ** 2 < 2.4: return False
            return True
        top = -2 if key == 'J' else s.z1
        blocks(mb, s.x0, s.x1, s.z0, min(s.z1, 6.4 if key == 'J' else s.z1), WALL, WALL + .8, wall, 1.25, .62, 11, keep, .06, .06, .45)
        mb.box(((s.x0 + s.x1) / 2, WALL + 1.9, (s.z0 + s.z1) / 2), ((s.x1 - s.x0) / 2, .1, (s.z1 - s.z0) / 2), mul(wall, .32), .01)
        for i, a in zip(bay, ax):
            for k in range(11):
                q = math.pi * k / 10; M = Matrix.Rotation(-(q - math.pi / 2), 3, 'Y')
                mb.box((a + math.cos(q) * 1.62, WALL - .1 - .03 * (k % 2), -3.0 + math.sin(q) * 1.62), (.25, .3, .2), mul(cap, .62 + .2 * hsh(i * 7 + k)), .04, M)
            z = -3.3
            while z > max(s.z0, -14): [mb.box((a + d * 1.62, WALL - .075 - .03 * hsh(z * 3 + d), z), (.2, .3, .28), mul(cap, .55 + .22 * hsh(z + i + d)), .04) for d in (-1, 1)]; z -= .6
            for k in range(3): rune(ru, a + (k - 1) * .85, -3.5 if k == 1 else -4.6, .24, i * 3 + k + 40, mul(lin(T['rune']), 1.1), WALL + 1.7, .02)
            c = a + 3.8; zt = min(s.z1, 6.4) if key == 'J' else s.z1
            mb.lathe((c, WALL - .35, 0), [(s.z0, .56), (zt, .56)], mul(stone, .55), 18)
            z = math.ceil(s.z0 / 1.6) * 1.6
            while z < zt: mb.lathe((c, WALL - .35, z), [(-.09, .56), (-.06, .66), (.06, .66), (.09, .56)], mul(cap, .5), 18); z += 1.6
            if T['moss']:
                for k in range(4):
                    vx, L = a - 1.4 + hsh(i * 9 + k) * 2.8, 1.2 + hsh(i * 5 + k) * 2.4; n = int(L / .16); g = lin('#46662a')
                    for j in range(n):
                        z = -.6 - L * j / n; x = vx + math.sin(j * .5 + k) * .07; M = Matrix.Rotation((.7 if j % 2 else -.7) + hsh(j + k) * .4, 3, 'Y')
                        moss.box((x + (.08 if j % 2 else -.08), WALL - .45, z), (.1, .02, .05), mul(g, .6 + .8 * hsh(j * 3 + k + i)), .015, M)
            if T.get('gear'):
                for q, (gx, gy, gz, R, n, sp) in enumerate(((-.45, WALL + .75, -2.95, 1.12, 14, .35), (.95, WALL + .85, -1.95, .68, 9, -.544), (2.45, WALL - .16, -1.1, .85, 11, .3), (2.45, WALL - .16, -4.6, .55, 8, -.5))):
                    if key == 'J' and q > 1: continue
                    g = MB(); gear(g, R, n, .09, mul(lin(T['gear']), .8)); s.gears.append((g.obj(f'gear_{key}{i}_{q}', MAT['prop'], s.coll, (a + gx, gy, gz)), sp, i))
        # 石台
        for si, p in enumerate(q for q in s.props if q['k'] == 'solid'):
            for x0, x1, y0, y1, hascap in split_rects(p, pools):
                X0, X1 = max(x0 / 100, s.x0 - 1), min(x1 / 100, s.x1 + 1); Z1, Z0 = min(-y0 / 100, s.z1 + .5), max(-y1 / 100, s.z0 - .5)
                if X1 - X0 < .05 or Z1 - Z0 < .05: continue
                blocks(mb, X0, X1, Z0, Z1, FRONT, WALL + .2, stone, 1.02, .5 if Z1 - Z0 > .7 else Z1 - Z0, si * 17 + x0, None, .04, .05, .4)
                if not hascap: continue
                n = max(1, round((X1 - X0) / .76)); w = (X1 - X0) / n
                for i in range(n):
                    x, q = X0 + (i + .5) * w, hsh(x0 + i * 3.7)
                    tr.box((x, (FRONT - .1 + WALL) / 2, Z1 - .05 - q * .015), (w / 2 - .01, (WALL - FRONT + .1) / 2, .10), mul(cap, .8 + .35 * q), .035)
                    if T['moss'] and hsh(i + x0 * .7) > .42:
                        g = lin(T['moss'])
                        for k in range(5): moss.ball((x + (hsh(i * 9 + k) - .5) * w, FRONT - .12 + hsh(i + k * 7) * .12, Z1 - .01 - hsh(i * 7 + k) * .14), (.05 + .10 * hsh(k + i), .035, .03 + .05 * hsh(k * 3 + i)), mul(g, .6 + .7 * hsh(i * 3 + k)), 8)
                        for k in range(3): moss.ball((x + (hsh(i * 5 + k) - .5) * w, hsh(i + k * 3) * 3 - .6, Z1 + .04), (.16 + .16 * hsh(k + i * 2), .2, .035), mul(g, .55 + .5 * hsh(i * 2 + k)), 8)
        if key == 'J': s.dome(mb, tr, ru, stone, cap)
        mb.obj('stone_' + key, MAT['stone'], s.coll); tr.obj('caps_' + key, MAT['stone'], s.coll); moss.obj('moss_' + key, MAT['prop'], s.coll, smooth_=True); ru.obj('runes_' + key, MAT['glow'], s.coll, glow=True)
        for i, p in enumerate(s.props):
            f = getattr(s, 'p_' + p['k'], None)
            if f: s.upd.append((i, f(p, f'{key}_{p["k"]}{i}')))
    def dome(s, mb, tr, ru, stone, cap):   # 第九镜：穹顶天窗（星空由合成阶段透过石环补上）
        cx, cz, rx, rz = 9.6, 14.0, 8.9, 4.9
        out = lambda x, z: ((x - cx) / (rx + .5)) ** 2 + ((z - cz) / (rz + .5)) ** 2 > 1
        blocks(mb, s.x0, s.x1, 6.3, s.z1, .5, 1.4, mul(stone, .55), 1.3, .62, 77, out, .07, .06, .5)
        mb.box((cx, .5, 5.75), ((s.x1 - s.x0) / 2, .7, .3), mul(cap, .5), .05); mb.box((cx, .4, 6.12), ((s.x1 - s.x0) / 2, .85, .12), mul(cap, .85), .04)
        for i in range(60): mb.box((-6 + i * .55, -.25, 5.75), (.16, .12, .16), mul(cap, .4), .03)
        for i in range(56):
            a = i / 56 * TAU; x, z = cx + math.cos(a) * (rx + .28), cz + math.sin(a) * (rz + .28); t = math.atan2(math.cos(a) * rz, -math.sin(a) * rx)
            tr.box((x, .1, z), (.42, .55, .24), mul(cap, .7 + .4 * hsh(i * 3.3)), .05, Matrix.Rotation(-t, 3, 'Y'))
        for i in range(32): a = i / 32 * TAU; rune(ru, cx + math.cos(a) * (rx + .85), cz + math.sin(a) * (rz + .85), .15, i + 90, mul(lin(COL['gold']), 1.6), .4, .02)
    # ------------------------------------------------ 机关：每个函数建模并返回 update(state, s)
    def p_pool(s, p, nm):
        kind, x0, w, y, h = p['kind'], p['x'], p['w'], p['y'], p['h']; nx, ny = max(8, w // 14), 12; D = np.linspace(FRONT + .02, WALL, ny); X = np.linspace(0, w, nx)
        top, bot = {'lava': ((1.15,) * 3, (.35,) * 3), 'water': ((.05, .55, 1.), lin('#082a6e')), 'goo': (lin('#a4f03c'), lin('#14520a'))}[kind]
        mb = MB(); mb.add(np.zeros((nx * ny, 3)), gridf(ny, nx, False), top); mb.add(np.zeros((nx * 6, 3)), gridf(6, nx, False), np.repeat([mixc(top, bot, k / 5) for k in range(6)], nx, 0))
        o = mb.obj(nm, MAT[kind], s.coll, smooth_=True, glow=kind == 'lava'); XX, DD = np.meshgrid(X, D); rgb = {'lava': (1, .28, .05), 'water': (.10, .45, 1), 'goo': (.35, 1, .12)}[kind]
        rim = MB(); rim.add(np.zeros((nx * 6, 3)), gridf(nx, 6, True), mul(lin({'lava': '#ffd070', 'water': '#c8f4ff', 'goo': '#dcff80'}[kind]), 1.5)); ro = rim.obj(nm + '_rim', MAT['glow'], s.coll, smooth_=True, glow=True)
        bub = None
        if kind == 'goo':
            nb = max(4, w // 34); bub = [MB() for _ in range(nb)]; [b.ball((0, 0, 0), 1, mul(lin('#c8ff6a'), .55), 10) for b in bub]; bub = [b.obj(f'{nm}_b{i}', MAT['gem'], s.coll, smooth_=True) for i, b in enumerate(bub)]
        def up(st, t, L):
            sf = lambda x, d: np.sin(x * .035 + t * 2.2 + d * .9) * 3.2 + np.sin(x * .071 - t * 3.1 + x0 + d * 1.7) * 2 + np.sin(x * .013 + t * 1.1 - d) * 2.2
            z = -(y + 7 + sf(XX, DD)) / 100; V1 = np.stack([(x0 + XX) / 100, DD, z], -1).reshape(-1, 3); zf = z[0]; zb = -(y + h) / 100
            V2 = np.concatenate([np.stack([(x0 + X) / 100, np.full(nx, FRONT + .02), lerp(zf, zb, k / 5)], -1) for k in range(6)])
            o.data.vertices.foreach_set('co', np.concatenate([V1, V2]).astype(np.float32).ravel()); o.data.update()
            ro.data.vertices.foreach_set('co', tube(np.stack([(x0 + X) / 100, np.full(nx, FRONT), zf], -1), np.full(nx, .022), 6)[0].astype(np.float32).ravel()); ro.data.update()
            n = max(1, round(w / 170)); pw = {'lava': 150, 'water': 45, 'goo': 34}[kind]
            for i in range(n): L.add(((x0 + w * (i + .5) / n) / 100, .6, -(y - 45) / 100), rgb, pw * (.92 + .08 * math.sin(t * 3 + i * 2)), .5)
            for i, b in enumerate(bub or []):
                per = 1 + hsh(i * 11 + x0) * 1.4; q = (t + hsh(i) * 9) / per; u = q - math.floor(q); cy = math.floor(q); r = (.03 + hsh(i + cy) * .09) * min(1, u * 3) * (1 if u < .92 else (1 - u) * 12)
                b.location = ((x0 + 12 + hsh(i * 17 + cy) * (w - 24)) / 100, -1.2 + hsh(i * 5 + cy) * 2.6, -(y + lerp(h * .3, 4, u)) / 100); b.scale = (r,) * 3
        return up
    def p_torch(s, p, nm):
        x, y, rgb = p['x'], p['y'], lin(p.get('rgb', s.T['torch'])); mb = MB(); w = lin('#6b4a22'); d = WALL - 1.15
        mb.tube([W3(x, y + 46, WALL + 1.7), W3(x, y + 44, WALL), W3(x, y + 40, d), W3(x, y, d)], [.05, .05, .055, .06], w); mb.lathe(W3(x, y, d), [(-.06, .0), (-.06, .15), (.06, .2), (.09, .17), (.09, 0)], lin('#b98d46'), 14); mb.obj(nm, MAT['prop'], s.coll, smooth_=True)
        fl = MB(); hot = mixc(rgb, (1, .85, .45), .5)
        for k, (R, H, c) in enumerate(((.17, .62, mul(rgb, 1.5)), (.11, .42, mul(hot, 2.6)))):
            z = np.linspace(0, 1, 9); fl.lathe((0, -.1 * k, 0), [(q * H, R * math.sin(math.pi * min(1, q * .8 + .2)) ** .8 * (1 - q) ** .35 if q < 1 else 0) for q in z], c, 12)
        f = fl.obj(nm + '_f', MAT['glow'], s.coll, W3(x, y - 8, d), True, True)
        def up(st, t, L):
            n = vnoise(t * 7 + x); f.scale = (1 + .12 * vnoise(t * 9 + x + 5), 1, 1 + .2 * n); f.rotation_euler = (0, .16 * vnoise(t * 5 + x * 2), 0); L.add(W3(x, y - 34, d - .55), rgb, 95 * (1 + .14 * n), .12)
        return up
    def p_circle(s, p, nm):
        mb = MB(); c = mul(lin(COL['gold']), 2.2)
        for r in (1.5, 1.22): mb.tube([(math.cos(a) * r, math.sin(a) * r * .62, 0) for a in np.linspace(0, TAU, 65)], [.026] * 65, c, 6, .4)
        for o0 in (0, TAU / 6):
            q = [(math.cos(o0 + i * TAU / 3) * 1.22, math.sin(o0 + i * TAU / 3) * 1.22 * .62, 0) for i in range(4)]
            for a, b in zip(q, q[1:]): mb.tube(np.linspace(a, b, 8), [.022] * 8, c, 6, .4)
        o = mb.obj(nm, MAT['glow'], s.coll, W3(p['x'], p['y'] - 12, 0), glow=True)
        def up(st, t, L): v = st['v']; o.hide_render = v < .02; o.scale = (max(v, .01),) * 3; o.color = (v, v, v, 1); L.add(W3(p['x'], p['y'] - 60, -.4), (1, .75, .4), 80 * v, .6)
        return up
    def p_lever(s, p, nm):
        d = .42; mb = MB(); g = lin('#8a8296'); mb.box((0, 0, .06), (.46, .3, .06), mul(g, .6), .02); mb.box((0, 0, .18), (.34, .22, .08), g, .04); mb.obj(nm, MAT['prop'], s.coll, W3(p['x'], p['y'], d))
        st_ = MB(); st_.tube([(0, 0, z) for z in np.linspace(0, .74, 5)], [.055] * 5, lin('#a87440')); o = st_.obj(nm + '_s', MAT['prop'], s.coll, W3(p['x'], p['y'] - 14, d), True)
        bl = MB(); bl.ball((0, 0, .78), .15, mul(lin(p['rgb']), 1.1), 16); b = bl.obj(nm + '_b', MAT['gem'], s.coll, o.location, True); led = MB(); led.ball((0, -.25, .0), .07, (1, 1, 1), 10); l = led.obj(nm + '_l', MAT['glow'], s.coll, W3(p['x'], p['y'] - 16, d), True, True)
        def up(st, t, L):
            v = st['v']; o.rotation_euler = b.rotation_euler = (0, v * .72, 0); b.color = (1.6,) * 3 + (1,); l.color = (.25, 2.2, .5, 1) if v > 0 else (2.2, .18, .14, 1)
            L.add((p['x'] / 100 + math.sin(v * .72) * .78, d - .5, -(p['y'] - 14) / 100 + math.cos(v * .72) * .78), lin(p['rgb']), 26, .15)
        return up
    def p_button(s, p, nm):
        mb = MB(); mb.box((0, 0, .03), (.5, .5, .05), lin('#4a4356'), .02); mb.obj(nm, MAT['prop'], s.coll, W3(p['x'], p['y'], 0)); c = lin(p['rgb'])
        k = MB(); k.box((0, 0, .1), (.37, .37, .09), mul(c, .8), .035); o = k.obj(nm + '_c', MAT['gem'], s.coll, W3(p['x'], p['y'], 0))
        def up(st, t, L): v = st['v']; o.location.z = -p['y'] / 100 - .11 * v; o.color = (.5 + 1.6 * v,) * 3 + (1,); L.add(W3(p['x'], p['y'] - 30, -.55), c, 12 + 40 * v, .2)
        return up
    def p_bridge(s, p, nm):
        n = p.get('n', 6); w = p['w'] / n; dr = p.get('dir', 1); c = lin(p['rgb']); A, B = [], []
        for i in range(n):
            m = MB(); m.box((w / 200, 0, -.12), (w / 200 - .012, .72, .11), mul(c, .42), .03); [m.box((w / 200, q, -.02), (w / 200 - .03, .05, .035), mul(c, .8), .01) for q in (-.6, .6)]; A.append(m.obj(f'{nm}_{i}', MAT['prop'], s.coll))
            g = MB(); g.box((w / 200, -.735, -.1), (w / 200 - .06, .02, .035), mul(c, 1.9), .006); g.box((w / 200, 0, .005), (w / 200 - .06, .4, .008), mul(c, .8), .002); B.append(g.obj(f'{nm}_g{i}', MAT['glow'], s.coll, glow=True))
        def up(st, t, L):
            v = st['v']; x, y = (p['x'] if dr > 0 else p['x'] + p['w']), p['y']
            for i in range(n):
                u = io2(clamp(v * n * .55 - i * .55 * .8)); a = (1 - u) * math.pi * .5; sg = -1 if i % 2 else 1
                for o in (A[i], B[i]): o.location = W3(x, y, 0); o.rotation_euler = (0, a * sg if dr > 0 else math.pi - a * sg, 0)
                B[i].color = (.35 + .9 * u,) * 3 + (1,); x += math.cos(a) * w * dr; y += math.sin(a) * w * (-1 if i % 2 and u < 1 else 1)
            L.add(W3(p['x'] + p['w'] / 2, p['y'] - 40, -.9), c, 60 * v, .5)
        return up
    def p_lift(s, p, nm):
        w = p['w'] / 200; c = lin(p['rgb']); m = MB(); m.box((w, 0, -.14), (w, .75, .14), mul(c, .5), .05); m.box((w, 0, -.02), (w - .08, .66, .03), mul(c, .8), .01); m.box((w, .3, -3.2), (.07, .07, 3.0), lin('#8a7a50'), .02); o = m.obj(nm, MAT['prop'], s.coll)
        g = MB(); g.box((w, -.77, -.14), (w - .1, .02, .05), mul(c, 2.2), .006); b = g.obj(nm + '_g', MAT['glow'], s.coll, glow=True)
        def up(st, t, L): o.location = b.location = W3(p['x'], st['py'], 0); L.add(W3(p['x'] + p['w'] / 2, st['py'] - 30, -.9), c, 42, .4)
        return up
    def p_box(s, p, nm):
        z = p.get('z', 120) / 200; m = MB(); d = lambda a: mul(lin('#b27c40'), a)
        for i in range(4): m.box((0, 0, z / 2 * (i * 1. - 1.5) + z), (z - .07, z - .07, z / 4 - .008), d(.75 + .35 * hsh(i * 3 + 1)), .02)
        e = z - .055
        for a in (-1, 1):
            for b in (-1, 1): m.box((a * e, b * e, z), (.075, .075, z), d(1.35), .02); m.box((a * e, 0, z + b * e), (.07, z, .07), d(1.25), .02); m.box((0, a * e, z + b * e), (z, .07, .07), d(1.3), .02)
        L_ = math.hypot(2 * e, 2 * e) / 2 - .05; m.box((0, -e, z), (L_, .045, .065), d(1.2), .02, Matrix.Rotation(-math.pi / 4, 3, 'Y'))
        for a in (-1, 1):
            for b in (-1, 1): m.ball((a * e, -e - .075, z + b * e), .032, lin('#e8c98a'), 8)
        o = m.obj(nm, MAT['prop'], s.coll)
        def up(st, t, L): o.location = W3(st.get('bx', p.get('x', 0)), p['y'], 0)
        return up
    def p_gem(s, p, nm):
        m = MB(); gear(m, .27, 8, .045, lin(p['rgb'])); o = m.obj(nm, MAT['gem'], s.coll); o.color = (1.5,) * 3 + (1,)
        def up(st, t, L):
            o.hide_render = bool(st.get('gone')); o.location = W3(p['x'], p['y'] + math.sin(t * 2.4 + p['x']) * 6, 0); o.rotation_euler = (0, 0, t * 1.6 + p['x'])
            if not st.get('gone'): L.add(W3(p['x'], p['y'], -.45), lin(p['rgb']), 14, .15)
        return up
    def p_gate(s, p, nm):
        w, h = p.get('w', 70) / 200, p['h'] / 100; T = s.T; c = lin(T['stone_s']); cp = lin(T['cap_s']); hd = MB(); hd.box((0, .3, .16), (w + .2, 1.45, .2), mul(cp, .8), .05); hd.box((0, .3, .4), (w + .28, 1.52, .06), cp, .03)
        for d in (-1, 1): hd.box((d * (w + .1), .9, -h / 2), (.08, .7, h / 2), mul(c, .6), .02)
        hd.obj(nm, MAT['stone'], s.coll, W3(p['x'], p['y'] - p['h']))
        m = MB(); blocks(m, -w, w, -h, 0, -.55, .55, mul(c, .9), w * 1.3, .42, p['x'], None, .02, .04); m.box((0, 0, -h + .08), (w - .02, .58, .08), cp, .03); o = m.obj(nm + '_d', MAT['stone'], s.coll, W3(p['x'], p['y'] - p['h']))
        g = MB(); rgb = lin(p.get('rgb', COL['gold'])); [rune(g, 0, -h * (.75 - k * .25), .17, p['x'] * .01 + k + 1, mul(rgb, 2.), -.62, .025) for k in range(3)]; r = g.obj(nm + '_r', MAT['glow'], s.coll, o.location, glow=True)
        def up(st, t, L):
            k = clamp(1 - st['v'] / p['h'], .0, 1); hid = k < .03; o.hide_render = r.hide_render = hid; o.scale.z = r.scale.z = max(k, .01)
            L.add(W3(p['x'] - w * 100 - 40, p['y'] - p['h'] / 2, -1.1), rgb, 34, .3)
            if st['v'] > 4: L.add(W3(p['x'] + 50, p['y'] - p['h'] / 2, .8), rgb, 90 * (1 - k), .5)
        return up
    def p_slab(s, p, nm):
        w, h = p['w'] / 200, p['h'] / 100; m = MB(); blocks(m, 0, 2 * w, 0, h, FRONT - .05, WALL, lin('#3a3152'), 1.6, 1.3, 5, None, .05, .07, .5); o = m.obj(nm, MAT['gem'], s.coll); o.color = (.02, .02, .03, 1)
        g = MB(); [rune(g, w, .9 + k * 1.9, .27, k + 20, mul(lin('255,50,90'), 2.2), FRONT - .12, .03) for k in range(7)]; r = g.obj(nm + '_r', MAT['glow'], s.coll, glow=True)
        def up(st, t, L): o.location = r.location = (p['x'] / 100, 0, -st['v'] / 100); L.add((p['x'] / 100 + w, FRONT - .8, -st['v'] / 100 + 1.6), (1, .08, .16), 60 + 20 * math.sin(t * 3), .4)
        return up
    def p_laser(s, p, nm):
        E_ = []; g = lin('#6a627a')
        for y, d in ((p['y0'], -1), (p['y1'], 1)): m = MB(); m.lathe((0, 0, 0), [(0, 0), (0, .3), (d * .1, .3), (d * .26, .15), (d * .26, 0)], g, 16); E_.append((m.obj(f'{nm}_{d}', MAT['prop'], s.coll, smooth_=False), y))
        b = MB(); b.lathe((0, 0, 0), [(0, .028), (1, .028)], (3.4, 2.0, 1.7), 10); o = b.obj(nm + '_c', MAT['glow'], s.coll, glow=True); a = MB()
        for k in range(3): a.lathe((0, 0, 0), [(0, .075), (1, .075)], mul(lin('255,60,50'), 1.3), 10); break
        q = a.obj(nm + '_h', MAT['halo'], s.coll, glow=True)
        def up(st, t, L):
            x = st.get('bx', p['x']) / 100; on = st['on']; f = on * (.88 + .12 * math.sin(t * 50)); z1, z0 = -(p['y0'] + 24) / 100, -st['end'] / 100
            for e, y in E_: e.location = (x, 0, -y / 100)
            for e in (o, q): e.hide_render = on <= .01; e.location = (x, 0, z0); e.scale.z = z1 - z0; e.color = (f, f, f, 1)
            for k in range(3): L.add((x, -.5, lerp(z0 + .3, z1 - .5, k / 2)), (1, .06, .04), 42 * on, .3)
        return up
    def p_crystal(s, p, nm):
        m = MB(); ring = lambda r, z: [(math.cos(a) * r, math.sin(a) * r, z) for a in np.arange(6) / 6 * TAU]; v = [(0, 0, .56)] + ring(.28, .16) + ring(.2, -.4) + [(0, 0, -.56)]
        m.add(v, [(0, 1 + i, 1 + (i + 1) % 6) for i in range(6)] + [(1 + i, 7 + i, 7 + (i + 1) % 6, 1 + (i + 1) % 6) for i in range(6)] + [(13, 7 + (i + 1) % 6, 7 + i) for i in range(6)], lin(p['rgb'])); o = m.obj(nm, MAT['gem'], s.coll)
        def up(st, t, L): v = st['v']; o.location = W3(p['x'], p['y'] + math.sin(t * 2 + p['x']) * 7, 0); o.rotation_euler = (0, 0, t * .9); o.color = (1.4 + 4 * v,) * 3 + (1,); L.add(W3(p['x'], p['y'], -.7), lin(p['rgb']), 60 + 900 * v, .5)
        return up
    def p_pedal(s, p, nm):
        m = MB(); m.box((0, 0, -.06), (.52, .4, .06), mul(lin(p['rgb']), 1.8), .03); o = m.obj(nm, MAT['glow'], s.coll, W3(p['x'], p['y'], 0), glow=True)
        def up(st, t, L): v = st['v']; o.hide_render = v < .02; o.color = (v,) * 3 + (1,); L.add(W3(p['x'], p['y'] + 30, 0), lin(p['rgb']), 90 * v, .4)
        return up
    def p_exit(s, p, nm):
        w, h, F = p.get('w', 110) / 100, p.get('h', 160) / 100, p['kind'] == 'F'; d = .95; cap = lin('#6fb7a2'); r = w / 2; zc = h - r; m = MB(); at = W3(p['x'], p['y'], d)
        n = 11
        for k in range(n): q = math.pi * k / (n - 1); m.box((math.cos(q) * (r + .1), -.012 * (k % 2), zc + math.sin(q) * (r + .1)), (.17 * max(1, r), .28, .12), mul(cap, .8 + .4 * hsh(k * 3)), .03, Matrix.Rotation(-(q - math.pi / 2), 3, 'Y'))
        z = zc - .14
        while z > .02: [m.box((g * (r + .1), .02 + .012 * hsh(z * 5), z), (.13, .28, .14), mul(cap, .8 + .4 * hsh(z * 7 + g)), .03) for g in (-1, 1)]; z -= .3
        m.box((0, -.05, .03), (r + .3, .45, .05), cap, .02); m.obj(nm, MAT['stone'], s.coll, at)
        shape = [(0, 0), (r, 0), (r, zc)] + [(math.cos(a) * r, zc + math.sin(a) * r) for a in np.linspace(0, math.pi / 2, 9)[1:]]
        base, inn = lin('#8a3a4a' if F else '#4a3f96'), lin('#c8604e' if F else '#7466cc'); doors = []
        for g in (-1, 1):   # 双开门：铰链在外侧，向内推开
            q = MB(); N_ = len(shape); pts = [(g * (x - r), y_, z) for y_ in (-.06, .06) for x, z in shape]; q.add(pts, [tuple(range(N_)), tuple(range(N_, 2 * N_))] + [(i, (i + 1) % N_, N_ + (i + 1) % N_, N_ + i) for i in range(N_)], base)
            for z0, z1 in ((.12 * h, .42 * h), (.48 * h, .74 * h)): q.box((-g * r * .5, -.08, (z0 + z1) / 2), (r * .33, .03, (z1 - z0) / 2), inn, .02)
            q.ball((-g * r * .88, -.12, h * .45), .045 * max(1, w), lin('#ffd58a'), 10); doors.append((g, q.obj(f'{nm}_d{g}', MAT['prop'], s.coll, (at[0] + g * r, d + .02, at[2]))))
        e = MB(); R = w * .17; c = lin('#ffb85a' if F else '#a8ffe4')
        e.tube([(math.cos(a) * R * 1.35, 0, math.sin(a) * R * 1.35) for a in np.linspace(0, TAU, 33)], [R * .14] * 33, mul(c, 1.7), 8)
        if F:
            for k in range(8): a = k / 8 * TAU; e.tube([(math.cos(a) * R * q, 0, math.sin(a) * R * q) for q in (.4, .65, .9)], [R * .13] * 3, mul(c, 1.7), 8)
        else:
            for q in (-.5, 0, .5): e.tube([(x * R, 0, (q + .2 * math.sin(x * 3.7)) * R) for x in np.linspace(-.85, .85, 13)], [R * .12] * 13, mul(c, 1.7), 8)
        em = e.obj(nm + '_e', MAT['glow'], s.coll, (at[0], d - .13, at[2] + h * .55), True, True); em.scale = (1, .35, 1)
        gl = MB(); arc = shape + [(-x, z) for x, z in shape[::-1]]; gl.add([(x, .35, z) for x, z in arc], [tuple(range(len(arc)))], (1.25, .80, .34)); go = gl.obj(nm + '_g', MAT['glow'], s.coll, at, glow=True); lk = lin(COL['fire'] if F else COL['ice'])
        def up(st, t, L):
            o = st['v']
            for g, q in doors: q.rotation_euler = (0, 0, -g * o * 1.9)
            em.hide_render = o > .02; go.color = (o,) * 3 + (1,) if o > 0 else (.004, .004, .004, 1); L.add((at[0], d - .75, at[2] + h * .55), lk, 22 * (1 - o), .2)
            if o > 0: L.add((at[0], d - .3, at[2] + h * .6), (1, .72, .36), 300 * o, .7)
        return up

# ---------------------------------------------------------------- 角色（全部顶点由骨架解析计算，拓扑固定）
CF = dict(rim='#3a1622', skin=['#fffbe2', '#ffdc8e', '#f08a4c'], lid='#f3ad62', limb='#5b4657', hand='#c9b4c0', iris=['#e0562e', '#5a1220'], brow='#6a2430', mouth='#7a2430', cheek='#ff6a4a', b0='#ff8d5c', b1='#b23a5e')
CW = dict(rim='#123a44', skin=['#f6fff8', '#bdf4de', '#62c9b4'], lid='#8fdcc6', limb='#3fa898', hand='#d6fff0', iris=['#9a78ff', '#2c1670'], brow='#246066', mouth='#1b4a52', cheek='#ff8f84', b0='#8f7be6', b1='#4a3a9c')
RX, RY, RD = 37., 35.5, 34.
SPH, SPHF = sphere(28, 18); SPL, SPLF = sphere(12, 8)
HT = np.array([6, 7, 8, 8.8, 9.4, 10, 10.4, 10.6, 9])   # 围巾宽度
def qbez(a, b, c, n):
    u = np.linspace(0, 1, n)[:, None]; return (1 - u) ** 2 * a + 2 * u * (1 - u) * b + u * u * c
class Kid:
    """局部坐标沿用 2D 版像素坐标：x 朝脸的方向，y 向下，第三轴为纵深（负 = 朝镜头）"""
    def __init__(s, kind, coll):
        s.k = kind; s.C = CF if kind == 'F' else CW; s.first = True; s.V = []; s.F = []; s.Cc = []; s.Em = []; s.Mi = []; s.n = 0; s.pose(IDLE); me = bpy.data.meshes.new('kid_' + kind)
        me.from_pydata(np.concatenate(s.V).tolist(), [], s.F); me.materials.append(MAT['kid']); me.materials.append(MAT['flame']); me.materials.append(MAT['shell'])
        me.attributes.new('Col', 'FLOAT_COLOR', 'POINT').data.foreach_set('color', np.c_[np.concatenate(s.Cc), np.ones(s.n)].astype(np.float32).ravel()); me.attributes.new('Em', 'FLOAT', 'POINT').data.foreach_set('value', np.concatenate(s.Em).astype(np.float32))
        me.polygons.foreach_set('material_index', s.Mi); me.polygons.foreach_set('use_smooth', [True] * len(s.F)); s.o = bpy.data.objects.new(me.name, me); coll.objects.link(s.o); s.o.visible_diffuse = False; s.first = False
    def put(s, v, f, col, em=.12, mat=0):
        s.V.append(v)
        if s.first:
            c = np.asarray(lin(col) if isinstance(col, str) else col, float); s.Cc.append(np.broadcast_to(c, (len(v), 3)) if c.ndim == 1 else c); s.F += [tuple(i + s.n for i in q) for q in f]; s.Mi += [mat] * len(f); s.Em.append(np.broadcast_to(np.asarray(em, float), (len(v),))); s.n += len(v)
    def tb(s, P, R, col, em=.12, mat=0, sides=8, flat=1.):
        P = np.asarray(P, float); v, f = tube(P[:, [0, 2, 1]], np.asarray(R, float), sides, flat); s.put(v[:, [0, 2, 1]], f, col, em, mat)
    def bl(s, c, r, col, em=.12, big=False): V, F_ = (SPH, SPHF) if big else (SPL, SPLF); s.put(V[:, [0, 2, 1]] * np.array(r) + np.array(c), F_, col, em)
    def on(s, u, v, eps):   # 贴到头部椭球表面
        q = np.clip(1 - (u / RX) ** 2 - (v / RY) ** 2, .03, 1); return np.stack([s.h[0] + u, s.h[1] + v, -np.sqrt(q) * RD - eps], -1)
    def disc(s, cx, cy, rx, ry, eps, col, em, clip=None, show=True, rings=4, seg=18):
        r = np.repeat(np.linspace(0, 1, rings), seg); a = np.tile(np.arange(seg) / seg * TAU, rings); u, v = cx + np.cos(a) * r * rx, cy + np.sin(a) * r * ry
        if clip: ex, ey, ax, ay = clip; q = np.maximum(1, np.hypot((u - ex) / ax, (v - ey) / ay) * 1.03); u, v = ex + (u - ex) / q, ey + (v - ey) / q
        P = s.on(u, v, eps(u, v) if callable(eps) else eps)
        if not show: P[:] = s.h
        s.put(P, gridf(rings, seg, True), col(r) if callable(col) else col, em)
    def ink(s, u, v, r, col, eps=1.2, show=True, em=.05):
        P = s.on(np.asarray(u, float), np.asarray(v, float), eps); R = np.full(len(P), r); R[0] = R[-1] = r * .35
        if not show: P = np.tile(s.h, (len(P), 1)) + np.array([0, 0, 1.]) * np.arange(len(P))[:, None] * .01; R[:] = 0
        s.tb(P, R, col, em, 0, 6)
    def limb(s, a, b, bend, w):
        a, b = np.array(a, float), np.array(b, float); d = b - a; L = math.hypot(d[0], d[1]) or 1; m = (a + b) / 2 + np.array([-d[1] / L * bend, d[0] / L * bend, 0]); s.tb(qbez(a, m, b, 8), [w * .55] * 8, s.C['limb'], .14)
    def pose(s, d):
        s.V = []; C, F = s.C, s.k == 'F'; hx, hy, hip, bx = d['hx'], d['hy'], d['hip'], d['bx']; ft, hd, lag, t = d['ft'], d['hd'], d['lag'], d['s']; s.h = np.array([hx, hy, 0.]); sk = [np.array(lin(c)) for c in C['skin']]
        # 头：颜色沿用 2D 版的径向渐变，光照再叠加真实体积
        V = SPH[:, [0, 2, 1]] * [RX, RY, RD]; q = np.hypot(V[:, 0] - 7, V[:, 1] - 9) / 40 + np.clip(V[:, 2] / RD, 0, 1) * .6; col = np.where(q[:, None] < .55, sk[0] + (sk[1] - sk[0]) * np.clip(q / .55, 0, 1)[:, None], sk[1] + (sk[2] - sk[1]) * np.clip((q - .55) / .45, 0, 1)[:, None]); s.put(V + s.h, SPHF, col, .30 if F else .10)
        # 躯干：阿烬 = 锯齿边斗篷，阿汐 = 圆筒潜水服
        ny = hy + 27; n = 9; u = np.linspace(0, 1, n); nx = bx + (hx - bx) * .6; cx = lerp(nx, bx + (d['sw'] if F else 0), u); bot = hip + (8 if F else 12)
        R = np.r_[0, 11 + 19 * u ** 1.15, 22] if F else np.r_[0, np.interp(u, [0, .25, .6, .9, 1], [12, 19, 22.5, 20, 13]), 0]; yy = np.r_[ny, lerp(ny, bot, u), bot - (6 if F else -.5)]; cx = np.r_[cx[0], cx, cx[-1]]
        a = np.arange(32) / 32 * TAU; Y = np.repeat(yy[:, None], 32, 1)
        if F: Y[-2] += np.abs((np.arange(32) % 4) - 2) * 3.6 - 3.6
        V = np.stack([cx[:, None] + R[:, None] * np.cos(a), Y, R[:, None] * .84 * np.sin(a)], -1).reshape(-1, 3); cc = np.repeat([mixc(lin(C['b0']), lin(C['b1']), clamp((y - ny) / (bot - ny))) for y in yy], 32, 0) if s.first else None; s.put(V, gridf(n + 2, 32, True), cc, .12)
        s.bl((bx + 3 + (hx - bx) * .4, (ny + hip) / 2 + 5, -19 if F else -18.5), (4.8, 4.8, 3.2), '#ffd98a' if F else '#fff1dc', .5)
        # 四肢
        sh = -55 + (hy + 93) * .8
        s.limb((bx - 6, hip, 6), (ft[0], ft[1] - 6, 8), -5 if ft[0] < -4 else 5, 11); s.limb((bx + 6, hip, -6), (ft[2], ft[3] - 6, -8), 5, 11)
        for x, y, w in ((ft[0], ft[1], 8), (ft[2], ft[3], -8)): s.bl((x + 4, y - 6.5, w), (13.5, 7, 9.5), C['hand'], .1)
        s.limb((bx - 11, sh, 8), (hd[0], hd[1], -16), -13 if hd[1] < -60 else 8, 9.5); s.limb((bx + 11, sh, -9), (hd[2], hd[3], -24), 13 if hd[3] < -60 else -8, 9.5)
        s.bl((hd[0], hd[1], -17), (8.8,) * 3, C['hand'], .12); s.bl((hd[2], hd[3], -25), (8.8,) * 3, C['hand'], .12)
        (s.hairF if F else s.hairW)(d, hx, hy, lag, t); s.face(d, F, C)
    def lt(s, c, prof, col, em=.1, seg=24, rot=0., mat=0):   # 绕竖轴旋成体，prof = [(y, 半径)]
        a = np.arange(seg) / seg * TAU; y, r = np.array(prof, float).T; V = np.stack([r[:, None] * np.cos(a), np.repeat(y[:, None], seg, 1), r[:, None] * np.sin(a)], -1).reshape(-1, 3); s.put(s.rz(V, rot) + np.array(c, float), gridf(len(prof), seg, True), col, em, mat)
    @staticmethod
    def rz(V, r): c, n = math.cos(r), math.sin(r); V = np.asarray(V, float); return np.stack([c * V[:, 0] - n * (V[:, 1] + 18), n * V[:, 0] + c * (V[:, 1] + 18) - 18, V[:, 2]], -1)
    def hairF(s, d, hx, hy, lag, t):   # 铸铁灯盖：双层檐 + 提环 + 灯芯火苗；灯罩竹骨与底座
        lx, ly = lag; H = d['heat']; r = clamp(lx * -.002, -.13, .13); up = np.array([hx, hy + min(0, ly * .1), 0]); iron, dark, brass = '#6b5474', '#4c3a58', '#e0a94e'
        s.lt(up, [(-57, 0), (-57, 9), (-56, 12.5), (-47.5, 24), (-45.5, 24.5), (-43.5, 21.5), (-37, 21)], iron, .10, 28, r); s.lt(up, [(-37, 21), (-36, 22), (-26.5, 36.5), (-23.5, 37.5), (-20, 34), (-20, 0)], dark, .12, 28, r)
        s.lt(up, [(-42, 21), (-41.5, 22.8), (-39, 22.8), (-38.5, 21)], '#ffb868', .9, 28, r)
        a = np.linspace(0, TAU, 21); s.tb(s.rz(np.stack([np.cos(a) * 10, -66 + np.sin(a) * 10, a * 0], -1), r) + up, [2.7] * 21, brass, .2, 0, 8)
        u = np.linspace(0, 1, 8); prof = np.array([.5, .95, 1, .84, .6, .36, .15, 0]); cs = [(.9, .12, .02), (.95, .40, .03), (1., .72, .05), lin('#fff2b8')]; b0 = s.rz([[0, -70, 0]], r)[0] + up   # 橙红 → 亮黄渐变，取自用户提供的火焰材质
        for li, (ln, w, dep, c0, c1) in enumerate(((44, 11, 5, cs[1], cs[0]), (33, 8, 0, cs[2], cs[1]), (20, 5.2, -5, cs[3], cs[2]))):
            q = ln * (.9 + .28 * vnoise(t * 6 + li * 3) + .12 * vnoise(t * 13 + li)) * H; b = b0 + [0, 0, dep]; e = b + np.array([lx * .55 + vnoise(t * 4.4 + li * 5) * 7, -q + ly * .3, 0]); m = (b + e) / 2 + np.array([-lx * .12 + vnoise(t * 7 + li) * 5, 0, 0])
            s.tb(qbez(b, m, e, 8), prof * w, np.repeat([mul_arr(mixc(c0, c1, k), 1.3 + .2 * li) for k in u], 8, 0) if s.first else None, 0, 1)
        for k in (-.9, -.62, .92): v = np.linspace(-31, 31, 12); s.ink(RX * k * np.sqrt(1 - (v / RY) ** 2), v, 1.15, '#d06a2c', .5, True, .2)
        s.lt((hx, hy, 0), [(27, 0), (27, 17), (29, 20), (36, 20), (38, 17), (38, 0)], iron, .1)
    def hairW(s, d, hx, hy, lag, t):   # 螺旋贝壳 + 珍珠触角 + 围巾
        lx, ly = lag; n = 64; a = np.linspace(0, TAU * 2.3, n); R = 33 * 2.4 ** ((a - a[-1]) / TAU); c0, c1, c2 = lin('#a78df2'), lin('#6a50c0'), lin('#ffe6cc')
        P = np.stack([hx - 31 + np.cos(a - 1.2) * R, hy - 27 + np.sin(a - 1.2) * R, 2 - 16 * (1 - R / 33)], -1)
        s.tb(P, R * .44, np.repeat([c2 if k % 5 == 0 else mixc(c1, c0, .5 + .5 * math.sin(k * .8)) for k in range(n)], 14, 0) if s.first else None, .13, 2, 14, 1.)
        for x, k in ((6, -1), (22, 1)):
            b = np.array([hx + x, hy - 28, -9. + k * 3]); e = np.array([hx + x + 4 + k * 5 + lx * .4, hy - 62 + ly * .3 + math.sin(t * 3.2 + k) * 2.5 + (6 if k > 0 else 0), -10. + k * 4]); s.tb(qbez(b, np.array([hx + x - 2, hy - 48, b[2]]), e, 8), np.linspace(3.4, 2.2, 8), '#6fd0ba', .15); s.bl(e, (6.4,) * 3, '#fff1dc', .5)
        nx = d['bx'] + (hx - d['bx']) * .6; s.lt((nx, hy + 32, 0), [(-6, 15), (-7, 20), (-3, 24), (2, 24.5), (6, 21), (7, 15)], '#ff8468', .12)
        N = np.array(d['tail']).reshape(-1, 2); P = np.c_[N, np.linspace(10, 20, 9)]; k = np.linspace(0, 8, 25); P = np.stack([np.interp(k, range(9), P[:, q]) for q in range(3)], -1); s.tb(P, np.interp(k, range(9), HT), np.repeat([lin('#ffd9c2') if q in (15, 16, 21, 22) else lin('#ff8468') for q in range(25)], 10, 0), .12, 0, 10, .4)
    def face(s, d, F, C):
        op0, pup, ea, eb, ew, eo, ec, ee = d['ex']; lx, ly = d['lk']; i0, i1 = np.array(lin(C['iris'][0])), np.array(lin(C['iris'][1]))
        for g in (-1, 1):
            x, y = 6 + g * 14.5 + (1 if g > 0 else 0), 3.; big = 1 + (op0 - 1) * .55 if op0 > 1 else 1; rx, ry = 11.5 * (1 if g < 0 else .94) * math.sqrt(big), 15 * big; op = clamp(min(1, op0) * d['bl']); E = ee < .5; cl = (x, y, rx, ry)
            bul = lambda e: (lambda u, v: e + 3 * np.clip(1 - ((u - x) / rx) ** 2 - ((v - y) / ry) ** 2, 0, 1)); ix, iy = x + lx * 5.2, y + ly * 6; ir = 8.6 * min(1.12, pup + .12)
            s.disc(x, y, rx, ry, bul(.6), '#ffffff', .45, None, E, 5); s.disc(ix, iy, ir, ir, bul(1.0), lambda r: i0 * .8 + (i1 - i0 * .8) * (r ** 1.2)[:, None], .22, cl, E); s.disc(ix, iy, 4.9 * pup, 4.9 * pup, bul(1.4), '#0c0508', 0, cl, E, 3, 14)
            hk = clamp(pup * 1.05, .3, 1); s.disc(ix - 2.8 * hk, iy - 3.6 * hk, 2.7 * hk, 2.7 * hk, bul(1.8), '#ffffff', 1.4, cl, E, 3, 10); s.disc(ix + 3 * hk, iy + 2.8 * hk, 1.4 * hk, 1.4 * hk, bul(1.8), '#ffffff', 1.2, cl, E, 3, 8)
            U = np.linspace(-1, 1, 14); top = y - ry * np.sqrt(np.clip(1 - U ** 2, 0, 1)) - .6; yl = y - ry + (1 - op) * ry * 1.9 + U * ea * 11 * g; low = np.clip(yl, top, 2 * y - top); lid = E and op < .98; G = np.linspace(0, 1, 5)
            P = s.on(np.tile(x + U * (rx + .5), 5), np.concatenate([lerp(top, low, q) for q in G]), np.concatenate([np.full(14, 4.6)] * 5))
            if not lid: P[:] = s.h
            s.put(P, gridf(5, 14, False), C['lid'], .16); s.ink(x + U * (rx + 1), low, 1.7, C['rim'], 4.9, lid)
            a = np.linspace(0, TAU, 25); s.ink(x + np.cos(a) * rx, y + np.sin(a) * ry, 1.35, C['rim'], .9, E and op > .3)
            q = np.linspace(-8, 8, 6); s.ink(x + q, y + q, 2.7, C['mouth'], 1.6, ee == 1); s.ink(x + q, y - q, 2.7, C['mouth'], 1.6, ee == 1); a = np.linspace(math.pi * 1.12, math.pi * 1.88, 9); s.ink(x + np.cos(a) * 9.5, y + 5 + np.sin(a) * 9.5, 2.4, C['mouth'], 1.4, ee == 2)
            by = y - 21 - ((op0 - 1) * 9 if op0 > 1 else 0) + eb * .8; tl = ea * 20 * g; B = qbez(np.array([x - 8, by - tl * .5]), np.array([x, by - 3.4]), np.array([x + 8, by + tl * .5]), 7); s.ink(B[:, 0], B[:, 1], 2.3, C['brow'], 2.6)
        for x, r in ((-17, 6.5), (30, 4.4)): s.disc(x, 17, r, 4, .5, C['cheek'], .25, None, True, 3, 14)
        my, w, O = 22., ew, eo >= .08; h = eo * 9; c1 = qbez(np.array([6 - w, my - ec * 2.5]), np.array([7, my + ec * 7]), np.array([6 + w, my - ec * 3.5]), 11); s.ink(c1[:, 0], c1[:, 1], 1.7, C['mouth'], 1.1, not O)
        U = np.linspace(-1, 1, 15); ty = my - ec * 2 + (1 - U ** 2) * (-(h * (.1 if ec > .5 else .75) + ec * 1.5) + ec * 2) * .5; by = my - ec * 2 + (h * 1.35 + ec * 2) * np.sqrt(np.clip(1 - np.abs(U) ** 2.4, 0, 1)); G = np.linspace(0, 1, 5); P = s.on(np.tile(6 + U * w, 5), np.concatenate([lerp(ty, by, q) for q in G]), .9)
        if not O: P[:] = s.h
        s.put(P, gridf(5, 15, False), '#4a0a12', .05); tu = U * .62; tb = np.interp(tu, U, by) - .8; tt = np.maximum(np.interp(tu, U, ty), my + h * 1.35 - h * .6 * np.sqrt(np.clip(1 - U ** 2, 0, 1))); tt = np.minimum(tt, tb); P = s.on(np.tile(6 + tu * w, 4), np.concatenate([lerp(tt, tb, q) for q in np.linspace(0, 1, 4)]), 1.5)
        if not O: P[:] = s.h
        s.put(P, gridf(4, 15, False), '#ff7f86', .2); s.ink(np.r_[6 + U * w, 6 + U[::-1] * w, 6 - w], np.r_[ty, by[::-1], ty[0]], 1.3, C['mouth'], 1.2, O)
    def update(s, d, lane):
        s.o.hide_render = d is None or d['a'] < .3
        if s.o.hide_render: return
        s.pose(d); V = np.concatenate(s.V); sc = d['sc']; px, py = V[:, 0] * d['sx'], V[:, 1] * d['sy'] + 60 * sc; c, n = math.cos(d['rot']), math.sin(d['rot'])
        X, Y = d['x'] + c * px - n * py, d['y'] - 60 * sc + n * px + c * py; D = V[:, 2] * sc / 100 + lane
        s.o.data.vertices.foreach_set('co', np.stack([X / 100, D, -Y / 100], -1).astype(np.float32).ravel()); s.o.data.update()
mul_arr = lambda a, k: np.asarray(a) * k
IDLE = dict(hx=0, hy=-93, hip=-31, bx=0, ft=[-11, 0, 11, 0], hd=[-23, -33, 23, -33], lag=[0, 0], s=0, heat=1, sw=0, ex=[1, 1, 0, 0, 9, 0, .5, 0], lk=[.3, 0], bl=1, tail=[v for i in range(9) for v in (-10 - i * 8.2, -63 - i * 2.2 + i * i * .62)])

# ---------------------------------------------------------------- 场景与逐帧
SWAY = [(0, -.16, .13), (4, .10, .15), (7.3, -.10, .17), (9, .10, .17), (10.7, 0, .16), (12, -.10, .16), (14.9, .14, .10), (18, -.12, .16), (24, .06, .17), (36, -.05, .17), (48, .06, .14), (56, .05, .16), (67.35, -.16, .10), (69, .16, .05), (72, -.10, .16), (74.6, .08, .13), (77.5, 0, .0), (80, 0, .0)]
def sway(t):
    for a, b in zip(SWAY, SWAY[1:]):
        if t < b[0]: u = smooth((t - a[0]) / (b[0] - a[0])); return lerp(a[1], b[1], u), lerp(a[2], b[2], u)
    return SWAY[-1][1:]
def visible(v):
    """盲域里视野圈之外是纯黑迷雾，只渲染看得见的包围盒"""
    x0, x1, y0, y1 = v['x0'], v['x1'], 0, 1080
    if v.get('spots'):
        c, n = math.cos(v['rot']), math.sin(v['rot']); q = []
        for x, y, r in v['spots']:
            a, b, r = (x - v['cx']) * v['z'], (y - v['cy']) * v['z'], r * v['z'] * 1.04 + 6; X, Y = v['px'] + c * a - n * b, v['py'] + n * a + c * b
            if X + r > x0 and X - r < x1 and Y + r > 0 and Y - r < 1080: q.append((X - r, X + r, Y - r, Y + r))
        if q: x0, x1, y0, y1 = max(x0, min(k[0] for k in q)), min(x1, max(k[1] for k in q)), max(0, min(k[2] for k in q)), min(1080, max(k[3] for k in q))
    return x0 / 1920, max(x1, x0 + 8) / 1920, 1 - max(y1, y0 + 8) / 1080, 1 - y0 / 1080
class Film:
    def __init__(s, tl, only=None):
        bpy.ops.wm.read_factory_settings(use_empty=True); s.tl = tl; sc = s.sc = bpy.context.scene; build_materials()
        m, N = new_mat('halo'); oi = N('ShaderNodeObjectInfo'); a = N('ShaderNodeAttribute', attribute_name='Col'); c = N('ShaderNodeVectorMath', {0: a.outputs['Color'], 1: oi.outputs['Color']}, operation='MULTIPLY'); e = N('ShaderNodeEmission', {'Color': c.outputs[0], 'Strength': .5}); ad = N('ShaderNodeAddShader', {0: e.outputs[0], 1: N('ShaderNodeBsdfTransparent').outputs[0]}); N('ShaderNodeOutputMaterial', {'Surface': ad.outputs[0]}); MAT['halo'] = m
        for T in THEME.values():
            for k in ('wall', 'stone', 'cap'): T[k + '_s'] = ','.join(map(str, T[k]))
        ext = {}
        for fr in tl['frames']:
            for v in fr:
                w, h = 1920 / v['z'] / 100, 1080 / v['z'] / 100; off = (960 - v['px']) / v['z'] / 100; cx, cz = v['cx'] / 100, -v['cy'] / 100; e = ext.setdefault(v['lv'], [1e9, -1e9, 1e9, -1e9]); m = .72
                ext[v['lv']] = [min(e[0], cx + min(0, off) - w * m), max(e[1], cx + max(0, off) + w * m), min(e[2], cz - h * m), max(e[3], cz + h * (m + .1))]
        kc = bpy.data.collections.new('CAST'); sc.collection.children.link(kc); s.kids = {k: Kid(k, kc) for k in 'FW'}; s.lamps = Lamps(kc)
        s.lv = {k: Level(k, tl['levels'][k], b) for k, b in ext.items() if not only or k in only}
        cam = bpy.data.cameras.new('cam'); s.cam = bpy.data.objects.new('cam', cam); kc.objects.link(s.cam); sc.camera = s.cam; cam.clip_end = 200
        def area(n, size): l = bpy.data.lights.new(n, 'AREA'); l.size = size; o = bpy.data.objects.new(n, l); kc.objects.link(o); return o
        s.key, s.fill = area('key', 7), area('fill', 14)
        w = bpy.data.worlds.new('w'); sc.world = w
        if not w.node_tree: w.use_nodes = True
        s.bg = next(n for n in w.node_tree.nodes if n.type == 'BACKGROUND')
    def apply(s, f, vi=0):
        fr = s.tl['frames'][f]; v = fr[min(vi, len(fr) - 1)]; t = f / s.tl['fps']; T = s.lv[v['lv']].T; st = v['s']
        for k, l in s.lv.items(): l.coll.hide_render = l.coll.hide_viewport = k != v['lv']
        # 机位：镜头抬高 / 横移制造纵深，再用移轴把表演平面精确对回 2D 构图
        z = v['z']; w = 1920 / z / 100; D = w * 1.28; ax, ah = sway(t); cx, cz = v['cx'] / 100, -v['cy'] / 100; ax += .03 * math.sin(st * .4); A = (cx + ax * D, cz + ah * D); r = -v['rot']; c, n = math.cos(r), math.sin(r)
        s.cam.location = (A[0], -D, A[1]); s.cam.rotation_mode = 'XYZ'; s.cam.matrix_world = Matrix.Translation((A[0], -D, A[1])) @ Matrix.Rotation(r, 4, 'Y').inverted() @ Matrix.Rotation(math.pi / 2, 4, 'X')
        dx, dz = A[0] - cx, A[1] - cz; ux, uz = c * dx - n * dz, n * dx + c * dz   # 光轴落点在画面上的位置
        ppx = (v['px'] - 960) / 1920 + ux / w; ppy = -(v['py'] - 540) / 1920 + uz / w; cd = s.cam.data; cd.sensor_width = 36; cd.lens = 36 * D / w; cd.shift_x = -ppx; cd.shift_y = -ppy; vx = cx + (960 - v['px']) / z / 100
        for i, up in s.lv[v['lv']].upd: up(v['st'][i], st, s.lamps)
        for o, sp, k in s.lv[v['lv']].gears: o.rotation_euler = (0, st * sp + k, 0)
        for m in ('lava', 'water', 'goo'): MAT[m].node_tree.nodes['time'].outputs[0].default_value = st * (.10 if m == 'lava' else .16)
        K = {k['k']: dict(k, s=st) for k in v['kids']}; sep = 0
        if len(K) == 2: sep = .40 * smooth(1 - inv(70, 150, abs(K['F']['x'] - K['W']['x']))) * (1 - inv(60, 130, abs(K['F']['y'] - K['W']['y'])))   # 没有碰撞体积：重叠时一前一后穿过
        for k, o in s.kids.items():
            d = K.get(k); lane = (sep if k == 'F' else -sep) + ((1 - d['sc']) * 3.4 if d else 0); o.update(d, lane)
            if d: e = d['heat'] * d['a']; s.lamps.add((d['x'] / 100, lane - 1.05, -d['y'] / 100 + 1.25), (1, .60, .28) if k == 'F' else (.45, 1, .85), 46 * e, .35); s.lamps.add((d['x'] / 100, lane + 1.1, -d['y'] / 100 + 1.7), (1, .5, .16) if k == 'F' else (.25, .9, .75), 75 * e, .3)
        s.lamps.flush(vx, cz, w / 2)
        amb = T['amb']; k = 1.
        if v['amb']: q = [x / 104 for x in v['amb']]; m0 = sum(q) / 3; amb = tuple(a * lerp(1, x / max(m0, .01), .7) * m0 for a, x in zip(amb, q)); k = m0
        s.bg.inputs[0].default_value = (*amb, 1); s.bg.inputs[1].default_value = .34; g = (w / 12) ** 2
        for o, p, e in ((s.key, (cx - .28 * w, -.55 * w, cz + .55 * w), 520), (s.fill, (cx + .45 * w, -.75 * w, cz + .1 * w), 90)):
            d = np.array([cx, .8, cz - .5]) - np.array(p); o.location = p; o.rotation_euler = __import__('mathutils').Vector(d).to_track_quat('-Z', 'Y').to_euler(); o.data.color = T['key']; o.data.energy = e * g * k; o.data.size = w * .5
        s.view = v; s.D = D; return v
    def setup(s, res, spp):
        sc = s.sc; r = sc.render; r.engine = 'CYCLES'; r.resolution_x, r.resolution_y, r.resolution_percentage = res, res * 9 // 16, 100; c = sc.cycles; c.device = 'CPU'; c.samples = spp; c.use_adaptive_sampling = False; c.use_denoising = True; c.denoiser = 'OPENIMAGEDENOISE'
        try: c.denoising_input_passes = 'RGB_ALBEDO_NORMAL'; c.denoising_prefilter = 'FAST'; c.denoising_quality = 'BALANCED'
        except Exception as e: print(e)
        c.max_bounces = 3; c.diffuse_bounces = 1; c.glossy_bounces = 2; c.transparent_max_bounces = 4; c.transmission_bounces = 2; c.caustics_reflective = c.caustics_refractive = False; c.sample_clamp_indirect = 2; c.sample_clamp_direct = 12; c.use_light_tree = True; c.seed = 7; r.use_persistent_data = True
        vl = sc.view_layers[0]; vl.use_pass_mist = True; a = vl.aovs.add(); a.name = 'kid'; a.type = 'VALUE'; w = sc.world.mist_settings; w.falloff = 'LINEAR'; w.depth = 30
        im = r.image_settings
        if hasattr(im, 'media_type'): im.media_type = 'MULTI_LAYER_IMAGE'
        im.file_format = 'OPEN_EXR_MULTILAYER'; im.color_depth = '16'; im.exr_codec = 'ZIPS'; r.use_border = True; r.use_crop_to_border = False; r.film_transparent = False
    def shoot(s, f, out, tmp):
        import OpenEXR
        from PIL import Image
        img = al = None
        for vi, v in enumerate(s.tl['frames'][f]):
            s.apply(f, vi); s.sc.world.mist_settings.start = s.D - .5; r = s.sc.render; r.border_min_x, r.border_max_x, r.border_min_y, r.border_max_y = visible(v); r.filepath = tmp; bpy.ops.render.render(write_still=True)
            ch = {k: c.pixels for q in OpenEXR.File(tmp).parts for k, c in q.channels.items()}   # 每个通道是独立的 part
            g = lambda q: next(c for k, c in ch.items() if f'.{q}' in k)
            rgb = np.nan_to_num(g('Combined')[..., :3].astype(np.float32)); kid = g('kid').astype(np.float32); mist = g('Mist').astype(np.float32); kid = kid[..., 0] if kid.ndim == 3 else kid; mist = mist[..., 0] if mist.ndim == 3 else mist
            hz = np.array(THEME[s.lv[v['lv']].th]['haze'], np.float32); m = (np.clip(mist, 0, 1) * .85 * (1 - np.clip(kid, 0, 1)))[..., None] * 3.2; m = np.clip(m, 0, .5); rgb = rgb * (1 - m) + hz * 1.1 * m
            x0, x1 = round(v['x0'] / 1920 * rgb.shape[1]), round(v['x1'] / 1920 * rgb.shape[1]); sel = np.zeros(rgb.shape[:2], np.float32); sel[:, x0:x1] = 1; img = rgb * sel[..., None] if img is None else img + rgb * sel[..., None]; al = kid * sel if al is None else al + kid * sel
        x = 1 - np.exp(-1.12 * np.clip(img, 0, 50)); x = np.where(x <= .0031308, x * 12.92, 1.055 * np.maximum(x, 1e-6) ** (1 / 2.4) - .055); q = (np.clip(x, 0, 1) * 255 + .5).astype(np.uint8)
        Image.fromarray(q).save(f'{out}/p{f:04d}.jpg', quality=95, subsampling=0); a = (np.clip(al, 0, 1) * 255 + .5).astype(np.uint8); Image.fromarray(np.dstack([q, a])).save(f'{out}/k{f:04d}.png', compress_level=3)

def main():
    av = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]; arg = lambda k, d=None, n=1: (av[av.index(k) + 1] if n == 1 else av[av.index(k) + 1:av.index(k) + 1 + n]) if k in av else d
    here = os.path.dirname(os.path.abspath(__file__)); tl = json.load(open(arg('--timeline', os.path.join(here, 'timeline.json')))); out = arg('--out', os.path.join(here, 'plates')); tmp = arg('--tmp', '/dev/shm/bs3d_%d.exr' % os.getpid()); res, spp = int(arg('--res', 960)), int(arg('--spp', 16))
    fr = list(map(int, arg('--frames').split(','))) if '--frames' in av else list(range(*map(int, arg('--render', None, 2)))) if '--render' in av else None
    if fr is not None:
        os.makedirs(out, exist_ok=True); fr = [f for f in fr if not os.path.exists(f'{out}/k{f:04d}.png')]
        if not fr: return
        t0 = time.time(); F = Film(tl, {v['lv'] for f in fr for v in tl['frames'][f]}); F.setup(res, spp); print('build %.1fs' % (time.time() - t0), flush=True)
        for i, f in enumerate(fr):
            t1 = time.time(); F.shoot(f, out, tmp); print(f'FRAME {f} {time.time() - t1:.2f}s  {i + 1}/{len(fr)}', flush=True)
        os.path.exists(tmp) and os.remove(tmp)
    if '--blend' in av:
        F = Film(tl); F.setup(1920, 64); sc = F.sc; sc.frame_start, sc.frame_end = 0, len(tl['frames']) - 1; sc.render.fps = 24; f = int(arg('--frame', 1620)); F.apply(f); sc.render.use_border = False; im = sc.render.image_settings
        if hasattr(im, 'media_type'): im.media_type = 'IMAGE'
        im.file_format = 'PNG'; sc.render.filepath = '//'; sc.frame_set(f); bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(arg('--blend')), compress=True)
if __name__ == '__main__': main()
