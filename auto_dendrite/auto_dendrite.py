"""auto_dendrite.py -- seeded automatic dendrite tracing for SNT (prototype v0.4.0)

Usage
    In an IDE: edit CELL_FOLDER (and optionally OUT_DIR / PARAMS) at the bottom of this file and run it.
    Command line:
        python auto_dendrite.py CELL_FOLDER                       # finds the .tif, starter.traces, *manual*.traces
        python auto_dendrite.py IMAGE.tif STARTER.traces [OUT.traces] [--manual MANUAL.traces]
        options: --out-dir DIR   --params params.json   --engine adaptive|classic   --spacing X Y Z

No starter is needed with the adaptive engine: leave starter.traces out of the folder, or give only the image.
Output: <cell>_auto.swc (soma 1, axon 2, dendrite 3, radii in um) and <cell>_auto.traces (the same tree for SNT).
    From Python: run(image, starter, out=None, params=None, manual=None, out_dir=None, engine='adaptive')

Engines
    adaptive (default)  v0.4: finds the soma(ta) itself, labels the axon, measures radii, writes SWC (adaptive_engine.py)
    classic             v0.2.1 algorithm, unchanged (fixed intensity thresholds; DEFAULTS below apply only to it)

Starter conventions (SNT path types):
    soma     (swctype 1)  one path through the soma
    axon     (swctype 2)  axons in the image (own or passing); excluded from tracing and output
    dendrite (any other type) ALL primary dendrites (plus optional extras), attached to the soma path;
                          kept as-is. New branches attach only to these (soma_branching=False).

    Several cells in one image: draw one soma path per cell and that cell's primary dendrites (adaptive engine).
    Each cell is written to its own file: <cell>_auto_cell1.traces, <cell>_auto_cell2.traces, ...

Output: one tree = starter soma + starter dendrites + new dendrite paths (swctype 3), no axons.

Requires: numpy, scipy, scikit-image, tifffile, numba
"""
import argparse, gzip, json, sys, time
import xml.etree.ElementTree as ET
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
import numba

DEFAULTS = dict(
    sigma_um=0.35,          # Gaussian smoothing
    T_fg=450,               # foreground threshold (background-subtracted intensity)
    T_dark=300,             # below this a voxel counts as "dark" (gap) during pruning
    halo_um=1.5,            # tracer may step this far outside foreground (bridges small gaps)
    I_ref=2000.0,           # typical dendrite intensity; cost = (I_ref / I)^2
    cost_cap=2000.0,
    # axon exclusion
    T_axon=1100,            # bright core of the axon
    axon_r_um=(3.0, 3.5, 3.5),   # (z, y, x) radius of the search cylinder around axon paths (y, x used)
    axon_zreach_um=12.0,    # z reach of that cylinder (axon core is found inside it)
    axon_pad_um=0.8,
    par_r_um=(2.0, 3.0, 3.0),    # (z, y, x) zone around the axon core for the along-axon test
    par_len_um=10.0,        # traced runs longer than this inside the zone are blocked and re-routed
    block_pad_um=1.0,
    reroute_iters=4,
    # soma
    soma_r_um=15.0, soma_open_um=2.0, soma_pad_um=1.0, soma_keep_um=8.0,
    soma_branching=False,   # False: new branches may only attach to starter dendrites (all primaries in starter)
    halo_extra_um=3.0,      # tips within this distance of the soma body are ignored
    # pruning
    gap_max_um=3.0,         # cut subtrees reached through a dark run longer than this
    spur_min_um=5.0,        # remove terminal branches shorter than this
    spur_iters=4,
)


# ----------------------------------------------------------------------------- I/O
def read_traces(fn):
    raw = open(fn, 'rb').read()
    if raw[:2] == b'\x1f\x8b':
        raw = gzip.decompress(raw)
    root = ET.fromstring(raw)
    ss = root.find('samplespacing').attrib; im = root.find('imagesize').attrib
    paths = []
    for p in root.findall('path'):
        a = dict(p.attrib)
        a['pts'] = np.array([[float(q.get('x')), float(q.get('y')), float(q.get('z'))] for q in p.findall('point')])
        paths.append(a)
    return dict(spacing=(float(ss['x']), float(ss['y']), float(ss['z'])), units=ss.get('units', 'µm'),
                size=(int(im['width']), int(im['height']), int(im['depth'])), paths=paths,
                header=raw.decode('utf-8')[:raw.decode('utf-8').index('<tracings>')])


def write_traces(fn, starter, soma, dend, new_paths, shape):
    sx, sy, sz = starter['spacing']; W, H, D = starter['size']
    common = 'color="None" channel="1" frame="1" spines="0" usefitted="false"'
    pt = lambda x, y, z: '    <point x="%d" y="%d" z="%d" xd="%r" yd="%r" zd="%r"/>' % (
        x, y, z, float(x * sx), float(y * sy), float(z * sz))
    out = [starter['header'] + '<tracings>',
           '  <samplespacing x="%r" y="%r" z="%r" units="%s"/>' % (sx, sy, sz, starter['units']),
           '  <imagesize width="%d" height="%d" depth="%d"/>' % (W, H, D)]
    Y, X = shape[1], shape[2]
    newid = {q['id']: i + 1 for i, q in enumerate(soma + dend)}
    loc = {}
    blocks = []
    for q in soma + dend:
        pid = newid[q['id']]
        v = np.round(q['pts']).astype(int)
        for k, (x, y, z) in enumerate(v):
            loc.setdefault((z * Y + y) * X + x, (pid, k))
        a = ' primary="true"'
        if q.get('startson') in newid:
            a = ' startson="%d" startsindex="%s" startx="%s" starty="%s" startz="%s"' % (
                newid[q['startson']], q['startsindex'], q['startx'], q['starty'], q['startz'])
        blocks.append(('  <path id="%d" swctype="%s" %s%s name="Path (%d)">' % (pid, q['swctype'], common, a, pid),
                       [pt(*r) for r in v]))
    pid = len(newid)
    pending = list(new_paths)
    while pending:
        rest = []
        for att, seq in pending:
            if att not in loc:
                rest.append((att, seq)); continue
            pid += 1
            par, idx = loc[att]
            az, ay, ax = np.unravel_index(att, shape)
            pts = [(ax, ay, az)]
            for k, f in enumerate(seq):
                z, y, x = np.unravel_index(f, shape)
                pts.append((x, y, z)); loc[f] = (pid, k + 1)
            a = ' startson="%d" startsindex="%d" startx="%r" starty="%r" startz="%r"' % (
                par, idx, float(ax * sx), float(ay * sy), float(az * sz))
            blocks.append(('  <path id="%d" swctype="3" %s%s name="Path (%d)">' % (pid, common, a, pid),
                           [pt(*r) for r in pts]))
        if len(rest) == len(pending):
            raise RuntimeError('%d paths could not be attached' % len(rest))
        pending = rest
    for h, pts in blocks:
        out.append(h); out.extend(pts); out.append('  </path>')
    out.append('</tracings>\n')
    with gzip.open(fn, 'wb') as f:
        f.write('\n'.join(out).encode('utf-8'))
    return pid


def load_image(fn):
    import tifffile
    a = tifffile.imread(fn)
    if a.ndim != 3:
        raise ValueError('expected a single-channel z-stack (Z, Y, X); got shape %s' % (a.shape,))
    return a


# ----------------------------------------------------------------------------- geodesic (numba)
@numba.njit(cache=True)
def _geodesic(cost, sz, sy, sx, seeds, dist, parent):
    Z, Y, X = cost.shape
    cf = cost.ravel(); df = dist.ravel(); pf = parent.ravel()
    df[:] = np.inf; pf[:] = -2
    cap = 1 << 20
    hd = np.empty(cap, np.float32); hi = np.empty(cap, np.int64); n = 0
    offs = np.empty((26, 3), np.int64); L = np.empty(26, np.float32); k = 0
    for a in range(-1, 2):
        for b in range(-1, 2):
            for c in range(-1, 2):
                if a == 0 and b == 0 and c == 0:
                    continue
                offs[k, 0] = a; offs[k, 1] = b; offs[k, 2] = c
                L[k] = np.sqrt(a * a * sz * sz + b * b * sy * sy + c * c * sx * sx); k += 1
    for s in seeds:
        df[s] = 0.0; pf[s] = -1
        # push
        if n == cap:
            cap *= 2; hd2 = np.empty(cap, np.float32); hi2 = np.empty(cap, np.int64)
            hd2[:n] = hd[:n]; hi2[:n] = hi[:n]; hd = hd2; hi = hi2
        j = n; n += 1
        while j > 0:
            pj = (j - 1) // 2
            if hd[pj] <= 0.0:
                break
            hd[j] = hd[pj]; hi[j] = hi[pj]; j = pj
        hd[j] = 0.0; hi[j] = s
    while n > 0:
        d = hd[0]; u = hi[0]
        n -= 1; ld = hd[n]; li = hi[n]; j = 0
        while True:
            c = 2 * j + 1
            if c >= n:
                break
            if c + 1 < n and hd[c + 1] < hd[c]:
                c += 1
            if hd[c] >= ld:
                break
            hd[j] = hd[c]; hi[j] = hi[c]; j = c
        hd[j] = ld; hi[j] = li
        if d > df[u]:
            continue
        z = u // (Y * X); y = (u // X) % Y; x = u % X; cu = cf[u]
        for k in range(26):
            zz = z + offs[k, 0]; yy = y + offs[k, 1]; xx = x + offs[k, 2]
            if zz < 0 or yy < 0 or xx < 0 or zz >= Z or yy >= Y or xx >= X:
                continue
            v = (zz * Y + yy) * X + xx
            cv = cf[v]
            if not np.isfinite(cv):
                continue
            nd = d + np.float32(0.5) * (cu + cv) * L[k]
            if nd < df[v]:
                df[v] = nd; pf[v] = u
                if n == cap:
                    cap *= 2; hd2 = np.empty(cap, np.float32); hi2 = np.empty(cap, np.int64)
                    hd2[:n] = hd[:n]; hi2[:n] = hi[:n]; hd = hd2; hi = hi2
                j = n; n += 1
                while j > 0:
                    pj = (j - 1) // 2
                    if hd[pj] <= nd:
                        break
                    hd[j] = hd[pj]; hi[j] = hi[pj]; j = pj
                hd[j] = nd; hi[j] = v


# ----------------------------------------------------------------------------- helpers
def ellipsoid(r_um, sp):
    rz, ry, rx = [int(np.ceil(r_um[i] / sp[i])) for i in range(3)]
    z, y, x = np.ogrid[-rz:rz + 1, -ry:ry + 1, -rx:rx + 1]
    return (z * sp[0] / r_um[0]) ** 2 + (y * sp[1] / r_um[1]) ** 2 + (x * sp[2] / r_um[2]) ** 2 <= 1


def dilate_box(mask, r_um, sp):
    size = [2 * int(round(r_um[i] / sp[i])) + 1 for i in range(3)]
    return ndi.maximum_filter(mask.view(np.uint8), size=size).view(bool)


def rasterize(paths, shape):
    m = np.zeros(shape, bool)
    for P in paths:
        v = np.round(P).astype(int); m[v[:, 2], v[:, 1], v[:, 0]] = True
    return m


def stamp(paths, shape, r_um, sp):
    m = np.zeros(shape, bool)
    if not paths:
        return m
    se = ellipsoid(r_um, sp); c = np.array(se.shape) // 2
    offs = np.argwhere(se) - c
    pts = np.unique(np.vstack([np.round(P[:, [2, 1, 0]]).astype(int) for P in paths]), axis=0)
    for o in offs:
        q = pts + o
        q = q[np.all((q >= 0) & (q < np.array(shape)), axis=1)]
        m[q[:, 0], q[:, 1], q[:, 2]] = True
    return m


# ----------------------------------------------------------------------------- tracing
def preprocess(img, p):
    sp = p['spacing']
    sm = ndi.gaussian_filter(img.astype(np.float32), [p['sigma_um'] / s for s in sp])
    return sm - np.median(sm.reshape(sm.shape[0], -1), axis=1)[:, None, None]


def trace(norm, starter, p, log=print):
    sp = p['spacing']; shape = norm.shape; Z, Y, X = shape
    paths = starter['paths']
    ax = [q['pts'] for q in paths if q['swctype'] == '2']
    soma = [q for q in paths if q['swctype'] == '1']
    dend = [q for q in paths if q['swctype'] not in ('1', '2')]   # tagged or untagged dendrites
    if not soma:
        raise ValueError('starter has no soma path (swctype 1)')

    fg = norm > p['T_fg']
    domain = dilate_box(fg, (p['halo_um'],) * 3, sp)

    # soma body
    soma_pts = [q['pts'] for q in soma]
    reach = stamp(soma_pts, shape, (p['soma_r_um'],) * 3, sp)
    bbs = ndi.find_objects(reach.astype(np.uint8))[0]
    body = ndi.binary_opening(fg[bbs] & reach[bbs], ellipsoid((p['soma_open_um'],) * 3, sp))
    lb, _ = ndi.label(body)
    sl = rasterize(soma_pts, shape)[bbs]
    ids = np.unique(lb[sl & body]); ids = ids[ids > 0]
    capsule = np.zeros(shape, bool); capsule[bbs] = np.isin(lb, ids) | sl
    capsule = dilate_box(capsule, (p['soma_pad_um'],) * 3, sp)
    near_soma = stamp(soma_pts, shape, (p['soma_keep_um'],) * 3, sp)

    # axon core mask
    if ax:
        cyl = stamp(ax, shape, (p['axon_zreach_um'], p['axon_r_um'][1], p['axon_r_um'][2]), sp)
        core = (norm > p['T_axon']) & cyl
        lab_c, _ = ndi.label(core, structure=np.ones((3, 3, 3)))
        near_c = stamp(ax, shape, (2.0, 1.5, 1.5), sp)
        ids = np.unique(lab_c[near_c & core]); ids = ids[ids > 0]
        axm = dilate_box(np.isin(lab_c, ids), (p['axon_pad_um'],) * 3, sp) & cyl
        del lab_c, core, cyl
        axm &= ~near_soma
        ax_zone = dilate_box(axm, p['par_r_um'], sp) & ~near_soma
    else:
        axm = np.zeros(shape, bool); ax_zone = None

    seed_vox = {}
    seed_paths = dend if (dend and not p['soma_branching']) else soma + dend
    for q in seed_paths:
        for x, y, z in np.round(q['pts']).astype(int):
            seed_vox.setdefault((z, y, x), 1)
    seeds = np.array(list(seed_vox.keys()))
    domain[tuple(seeds.T)] = True; axm[tuple(seeds.T)] = False
    seeds_flat = (seeds[:, 0].astype(np.int64) * Y + seeds[:, 1]) * X + seeds[:, 2]
    seedset = set(int(s) for s in seeds_flat)

    base = np.minimum((p['I_ref'] / np.clip(norm, 1.0, None)) ** 2, p['cost_cap']).astype(np.float32)
    base[~domain] = np.inf
    if not p['soma_branching']:
        base[capsule] = np.inf                      # soma body impassable ...
        base[tuple(seeds.T)] = np.minimum(base[tuple(seeds.T)], p['cost_cap'])  # ... except starter voxels
    tipfree = dilate_box(capsule, (p['halo_extra_um'],) * 3, sp)
    dist = np.empty(shape, np.float32); par = np.empty(shape, np.int64)

    for it in range(p['reroute_iters']):
        cost = base.copy(); cost[axm] = np.inf
        _geodesic(cost, sp[0], sp[1], sp[2], seeds_flat, dist, par)
        del cost
        rf = fg & np.isfinite(dist) & ~axm
        bb = ndi.find_objects(rf.astype(np.uint8))[0]
        ends = np.argwhere(skeletonize(rf[bb])) + np.array([b.start for b in bb])
        ends = ends[~tipfree[ends[:, 0], ends[:, 1], ends[:, 2]]]
        ends = ends[np.argsort(-dist[ends[:, 0], ends[:, 1], ends[:, 2]])]
        pf = par.ravel(); parent = {}
        for z, y, x in ends:
            cur = int((z * Y + y) * X + x)
            while cur not in parent and cur not in seedset:
                nxt = int(pf[cur])
                if nxt < 0:
                    break
                parent[cur] = nxt; cur = nxt
        if ax_zone is None:
            break
        nodes = np.fromiter(parent.keys(), np.int64)
        close = ax_zone.ravel()[nodes]
        cl = set(int(n) for n in nodes[close])
        root = {n: n for n in cl}
        def find(a):
            while root[a] != a:
                root[a] = root[root[a]]; a = root[a]
            return a
        for n in cl:
            if parent[n] in cl:
                ra, rb = find(n), find(parent[n])
                if ra != rb:
                    root[ra] = rb
        comp = {}
        for n in cl:
            comp.setdefault(find(n), []).append(n)
        block = [c for c in comp.values() if len(c) * 0.45 > p['par_len_um']]
        if not block:
            break
        bm = np.zeros(shape, bool)
        bm.ravel()[np.concatenate([np.array(c) for c in block])] = True
        axm |= dilate_box(bm, (p['block_pad_um'],) * 3, sp) & ~near_soma
        log('  re-route %d: blocked %d along-axon runs' % (it + 1, len(block)))
    return dict(parent=parent, seedset=seedset, soma=soma, dend=dend, shape=shape, capsule=capsule)


def prune(T, norm, p):
    shape = T['shape']; sp = np.array(p['spacing'])
    parent = dict(T['parent']); seedset = T['seedset']
    nf = norm.ravel()
    co = lambda i: np.array(np.unravel_index(i, shape))
    step = lambda a, b: float(np.linalg.norm((co(a) - co(b)) * sp))
    dark = lambda i: nf[i] < p['T_dark']

    def children(par):
        ch = {}
        for c, q in par.items():
            ch.setdefault(q, []).append(c)
        return ch

    def remove_subtree(par, v):
        ch = children(par); st = [v]
        while st:
            u = st.pop(); st.extend(ch.get(u, [])); par.pop(u, None)

    # long dark gaps
    ch = children(parent); cut = []
    st = [(r, 0.0) for r in seedset if r in ch]
    while st:
        v, r = st.pop()
        for c in ch.get(v, []):
            rc = r + step(c, v) if dark(c) else 0.0
            if rc > p['gap_max_um']:
                cut.append(c)
            else:
                st.append((c, rc))
    for c in cut:
        remove_subtree(parent, c)

    # dark tips and short spurs
    for _ in range(p['spur_iters']):
        ch = children(parent)
        changed = False
        for lf in [v for v in parent if v not in ch]:
            v = lf
            while v in parent and dark(v) and v not in ch:
                q = parent.pop(v); changed = True; ch[q].remove(v)
                if ch[q]:
                    break
                v = q
            if v not in parent:
                continue
            seg = [v]; L = 0.0; u = v
            while True:
                q = parent[u]; L += step(u, q)
                if q in seedset or len(ch.get(q, [])) > 1 or q not in parent:
                    break
                seg.append(q); u = q
            if L < p['spur_min_um']:
                for s in seg:
                    parent.pop(s, None)
                changed = True
        if not changed:
            break
    return parent


def decompose(parent, seedset):
    ch = {}
    for c, q in parent.items():
        ch.setdefault(q, []).append(c)
    roots = [s for s in seedset if s in ch]
    order = []; st = list(roots)
    while st:
        v = st.pop(); order.append(v); st.extend(ch.get(v, []))
    depth = {}
    for v in reversed(order):
        depth[v] = 1 + max((depth[c] for c in ch.get(v, [])), default=0)
    out = []; queue = [(r, c) for r in roots for c in ch[r]]
    while queue:
        att, v = queue.pop(); seq = [v]
        while v in ch:
            kids = sorted(ch[v], key=lambda c: -depth[c])
            queue.extend((v, k) for k in kids[1:])
            v = kids[0]; seq.append(v)
        out.append((att, seq))
    return out


# ----------------------------------------------------------------------------- scoring
def score(auto_paths, gt_paths, sp, capsule, tol=3.0):
    from scipy.spatial import cKDTree
    def dens(paths):
        out = []
        for P in paths:
            v = np.round(P).astype(int); keep = ~capsule[v[:, 2], v[:, 1], v[:, 0]]
            C = P * np.array(sp)
            for a, b, ka, kb in zip(C[:-1], C[1:], keep[:-1], keep[1:]):
                if ka and kb:
                    n = max(1, int(np.ceil(np.linalg.norm(b - a) / 0.5)))
                    out.append(a + np.linspace(0, 1, n, endpoint=False)[:, None] * (b - a))
        return np.vstack(out)
    A, G = dens(auto_paths), dens(gt_paths)
    pr = (cKDTree(G).query(A)[0] <= tol).mean(); rc = (cKDTree(A).query(G)[0] <= tol).mean()
    return pr, rc, 2 * pr * rc / (pr + rc)


# ----------------------------------------------------------------------------- main
def find_inputs(folder):
    """Locate inputs in a cell folder: exactly one *.tif, optional starter.traces, optional *manual*.traces."""
    from pathlib import Path
    folder = Path(folder)
    tifs = sorted(folder.glob('*.tif')) + sorted(folder.glob('*.tiff'))
    if len(tifs) != 1:
        raise FileNotFoundError('expected exactly one .tif in %s, found %d' % (folder, len(tifs)))
    starter = folder / 'starter.traces'
    manual = sorted(folder.glob('*manual*.traces'))
    return str(tifs[0]), (str(starter) if starter.exists() else None), (str(manual[0]) if manual else None)


def image_spacing(fn):
    """voxel size (x, y, z) in um from an ImageJ TIFF; refuses to guess"""
    import tifffile
    with tifffile.TiffFile(fn) as t:
        m = t.imagej_metadata or {}; tag = t.pages[0].tags; v = [tag[k].value if k in tag else None for k in ('XResolution', 'YResolution')]
    unit = str(m.get('unit', '')).lower().replace('\\u00b5', 'u').replace('\xb5', 'u').replace('\u03bc', 'u')
    if any(not q or not q[0] for q in v) or not m.get('spacing') or unit not in ('um', 'micron', 'microns', 'micrometer', 'micrometers'):
        raise ValueError('no complete voxel size in %s (unit %r, z step %r): give it with --spacing X Y Z (um)' % (fn, m.get('unit'), m.get('spacing')))
    return v[0][1] / v[0][0], v[1][1] / v[1][0], float(m['spacing'])


def write_swc(fn, tree, image, spacing):
    """standard SWC: um, one root (soma), parents before children"""
    from pathlib import Path
    head = ['# %s, traced with auto_dendrite v0.4.0 (adaptive engine)' % Path(image).name,
            '# units um; voxel size (x,y,z): %.6g, %.6g, %.6g' % tuple(spacing), '# types: 1 soma, 2 axon, 3 dendrite',
            '# radius: half width in the image plane, corrected for blur. Radii below ~%.2f um are not resolved in this image' % tree['r_limit'],
            '# id type x y z radius parent']
    row = ['%d %d %.4f %.4f %.4f %.4f %d' % (i + 1, k, *q, r, a + 1 if a >= 0 else -1)
           for i, (k, q, r, a) in enumerate(zip(tree['type'], tree['xyz'], tree['r'], tree['parent']))]
    with open(fn, 'w') as f:
        f.write('\n'.join(head + row) + '\n')


def write_tree_traces(fn, tree, spacing, size):
    """the same tree as an SNT .traces file"""
    par, typ, S = tree['parent'], tree['type'], np.array(spacing); n = len(par); depth = np.zeros(n); best = np.full(n, -1)
    for i in range(n - 1, 0, -1):
        d = depth[i] + np.linalg.norm(tree['xyz'][i] - tree['xyz'][par[i]])
        if d > depth[par[i]] or best[par[i]] < 0:
            depth[par[i]] = d; best[par[i]] = i
    vox = np.clip(np.round(tree['xyz'] / S), 0, np.array(size) - 1).astype(int)
    out = ['<?xml version="1.0" encoding="UTF-8"?>', '<!DOCTYPE tracings [', '  <!ELEMENT tracings       (samplespacing,imagesize,path*,fill*)>',
           '  <!ELEMENT imagesize      EMPTY>', '  <!ELEMENT samplespacing  EMPTY>', '  <!ELEMENT path           (point+)>', '  <!ELEMENT point          EMPTY>', ']>',
           '<tracings>', '  <samplespacing x="%r" y="%r" z="%r" units="um"/>' % tuple(float(v) for v in spacing), '  <imagesize width="%d" height="%d" depth="%d"/>' % tuple(size)]
    pt = lambda i: '    <point x="%d" y="%d" z="%d" xd="%.5f" yd="%.5f" zd="%.5f" r="%.4f"/>' % (*vox[i], *tree['xyz'][i], tree['r'][i])
    loc = {0: (1, 0)}; k = 1
    out += ['  <path id="1" swctype="1" color="None" channel="1" frame="1" spines="0" usefitted="false" primary="true" name="Soma">', pt(0), '  </path>']
    for i in range(1, n):
        a = par[i]
        if a > 0 and best[a] == i and typ[a] == typ[i]:
            continue                                      # continues its parent's path
        k += 1; seq = [i]
        while best[seq[-1]] >= 0 and typ[best[seq[-1]]] == typ[i]:
            seq.append(best[seq[-1]])
        for j, q in enumerate(seq):
            loc[q] = (k, j + 1)
        out.append('  <path id="%d" swctype="%d" color="None" channel="1" frame="1" spines="0" usefitted="false" startson="%d" startsindex="%d" startx="%.5f" starty="%.5f" startz="%.5f" name="%s (%d)">'
                   % (k, typ[i], *loc[a], *tree['xyz'][a], {2: 'Axon', 3: 'Dendrite'}[int(typ[i])], k))
        out += [pt(a)] + [pt(q) for q in seq] + ['  </path>']
    with gzip.open(fn, 'wb') as f:
        f.write('\n'.join(out + ['</tracings>\n']).encode('utf-8'))
    return k


def default_out(image, out_dir=None):
    """<image stem>_auto.traces in out_dir (default: next to the image); never overwrites."""
    from pathlib import Path
    image = Path(image)
    d = Path(out_dir) if out_dir else image.parent
    d.mkdir(parents=True, exist_ok=True)
    stem = image.stem[:-5] if image.stem.endswith('_cell') else image.stem
    out = d / (stem + '_auto.traces'); k = 1
    while out.exists():
        k += 1; out = d / ('%s_auto_%d.traces' % (stem, k))
    return str(out)


def split_cells(st, merge_um=12.0):
    """Group the starter into cells: [(soma paths, dendrite paths), ...]. Soma paths closer than merge_um are one soma.
    A dendrite goes with the soma it is attached to (startson), otherwise with the nearest soma."""
    sp = np.array(st['spacing']); paths = st['paths']; byid = {q['id']: q for q in paths}
    soma = [q for q in paths if q['swctype'] == '1']
    if not soma:
        raise ValueError('starter has no soma path (swctype 1)')
    gap = lambda a, b: np.sqrt((((a['pts'][:, None] - b['pts'][None]) * sp) ** 2).sum(2)).min()
    group = []                                            # list of lists of soma paths
    for q in soma:
        hit = [g for g in group if any(gap(q, o) < merge_um for o in g)]
        group = [g for g in group if g not in hit] + [[q] + [o for g in hit for o in g]]
    group.sort(key=lambda g: min(soma.index(o) for o in g))
    cells = [([q for q in soma if q in g], []) for g in group]
    for q in paths:
        if q['swctype'] in ('1', '2'):
            continue
        top, seen = q, set()
        while top.get('startson') in byid and top['id'] not in seen and top['swctype'] != '1':
            seen.add(top['id']); top = byid[top['startson']]
        i = [k for k, c in enumerate(cells) if top in c[0]]
        i = i[0] if i else int(np.argmin([min(gap(dict(pts=top['pts'][:1]), o) for o in c[0]) for c in cells]))
        cells[i][1].append(q)
    for k, c in enumerate(cells):
        if not c[1]:
            raise ValueError('cell %d has a soma path but no starter dendrites' % (k + 1))
    return cells


def run(image, starter=None, out=None, params=None, manual=None, out_dir=None, engine='adaptive', spacing=None):
    """Trace the cell(s) of one image. starter: SNT file, or None to find the soma(ta) automatically (adaptive engine).
    params: dict overriding the engine's DEFAULTS. Returns the .traces path (a list if there are several cells);
    the adaptive engine writes an .swc with the same name next to it."""
    from pathlib import Path
    t0 = time.time()
    if engine not in ('adaptive', 'classic'):
        raise ValueError("engine must be 'adaptive' or 'classic'")
    if engine == 'classic' and not starter:
        raise ValueError('the classic engine needs a starter')
    if engine == 'adaptive':
        import adaptive_engine
    defaults = DEFAULTS if engine == 'classic' else adaptive_engine.DEFAULTS
    p = dict(defaults)
    if params:
        unknown = set(params) - set(defaults)
        if unknown:
            raise KeyError('unknown parameter(s) for the %s engine: %s' % (engine, sorted(unknown)))
        p.update(params)
    out = out or default_out(image, out_dir)
    img = load_image(image)
    if starter:
        st = read_traces(starter); sx, sy, sz = st['spacing']; W, H, D = st['size']
        if img.shape != (D, H, W):
            raise ValueError('image shape %s does not match starter imagesize (Z,Y,X)=%s' % (img.shape, (D, H, W)))
    else:
        sx, sy, sz = spacing or image_spacing(image)
    p['spacing'] = (sz, sy, sx)
    print('image %s  %s, spacing (x,y,z) %.4f %.4f %.4f um, %s engine%s' % (image, img.shape, sx, sy, sz, engine, '' if starter else ', no starter'))
    if engine == 'classic':
        norm = preprocess(img, p); del img
        T = trace(norm, st, p)
        par = prune(T, norm, p)
        new = decompose(par, T['seedset'])
        n = write_traces(out, st, T['soma'], T['dend'], new, T['shape'])
        print('wrote %s: %d paths (%d new), %.0f s' % (out, n, len(new), time.time() - t0))
        results = [out]; capsule = T['capsule']
    else:
        cells = split_cells(st) if starter else None
        axons = [q for q in st['paths'] if q['swctype'] == '2'] if starter else []
        trees, C = adaptive_engine.trace_cells(img, cells, axons, p); capsule = C['capsule']; results = []; o = Path(out)
        if o.suffix != '.traces':
            o = o.with_suffix('.traces')
        for k, t in enumerate(trees):
            name = o if len(trees) == 1 else o.with_name('%s_cell%d.traces' % (o.stem, k + 1))
            write_tree_traces(str(name), t, (sx, sy, sz), img.shape[::-1]); write_swc(str(name.with_suffix('.swc')), t, image, (sx, sy, sz)); results.append(str(name))
            print('wrote %s and .traces: %d points, dendrites %.0f um, axon %.0f um, %.0f s' % (name.with_suffix('.swc'), len(t['r']),
                  adaptive_engine.tree_length(t, 3), adaptive_engine.tree_length(t, 2), time.time() - t0))
    if manual and len(results) == 1:
        man = read_traces(manual); au = read_traces(results[0])
        auto_d = [q['pts'] for q in au['paths'] if q['swctype'] not in ('1', '2')]
        gt_d = [q['pts'] for q in man['paths'] if q['swctype'] not in ('1', '2')]
        pr, rc, f1 = score(auto_d, gt_d, p['spacing'][::-1], capsule)
        print('vs manual (soma body excluded, 3 um): precision %.3f  recall %.3f  F1 %.3f' % (pr, rc, f1))
    elif manual:
        print('several cells: not scored against the manual trace')
    return results[0] if len(results) == 1 else results


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('inputs', nargs='+', help='CELL_FOLDER  or  IMAGE.tif [STARTER.traces [OUT.traces]]')
    ap.add_argument('--out-dir', help='folder for the output (folder mode / no OUT given)')
    ap.add_argument('--params', help='JSON file overriding defaults')
    ap.add_argument('--manual', help='manual .traces to score against (folder mode finds *manual*.traces itself)')
    ap.add_argument('--engine', choices=('adaptive', 'classic'), default='adaptive', help='classic = v0.2.1 algorithm')
    ap.add_argument('--spacing', nargs=3, type=float, metavar=('X', 'Y', 'Z'), help='voxel size in um, if the image does not contain it (no-starter mode)')
    a = ap.parse_args(argv)
    params = json.load(open(a.params)) if a.params else None
    if len(a.inputs) == 1 and a.inputs[0].lower().endswith(('.tif', '.tiff')):
        run(a.inputs[0], None, None, params, a.manual, a.out_dir, a.engine, a.spacing)
    elif len(a.inputs) == 1:
        image, starter, manual = find_inputs(a.inputs[0])
        run(image, starter, None, params, a.manual or manual, a.out_dir, a.engine, a.spacing)
    elif len(a.inputs) in (2, 3):
        out = a.inputs[2] if len(a.inputs) == 3 else None
        run(a.inputs[0], a.inputs[1], out, params, a.manual, a.out_dir, a.engine)
    else:
        ap.error('give a cell folder, or IMAGE STARTER [OUT]')


if __name__ == '__main__':
    if len(sys.argv) > 1:
        main()          # command line: python auto_dendrite.py <folder>  |  <image> <starter> [out]
    else:
        # ---- run from PyCharm / an IDE: edit below ------------------------------------------------
        CELL_FOLDER = r'H:\Automatic_tracer\data_sample\c1'   # needs one .tif; starter.traces is optional
        OUT_DIR = None        # None -> write next to the image as <cell>_auto.traces (never overwrites)
        ENGINE = 'adaptive'   # 'classic' = the v0.2.1 algorithm
        PARAMS = {}           # optional overrides, e.g. {'keep_bias': 0.3} (adaptive) or {'T_fg': 350} (classic)
        SCORE = True          # score against *manual*.traces if one is in the folder

        image, starter, manual = find_inputs(CELL_FOLDER)
        run(image, starter, params=PARAMS, manual=manual if SCORE else None, out_dir=OUT_DIR, engine=ENGINE)
