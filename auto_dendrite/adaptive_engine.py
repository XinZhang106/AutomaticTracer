"""adaptive_engine.py -- tracing engine of auto_dendrite v0.4 (no fixed intensity thresholds)

    1. ridge filter (thin bright lines at three widths) instead of raw brightness
    2. detection threshold set per image (ridge quantile / noise / starter brightness)
    3. one shortest-path search from all starter dendrites at once. Other cells (extra somata in the starter, or bright
       somata found automatically) are extra sources, so each of them claims its own branches
    4. generous candidate tree: every detected voxel not yet covered by a path is traced back to its source
    5. a small neural network (auto_dendrite_model.json, trained on human traces of RGCs and amacrine cells) scores
       ~8 um pieces; the best connected set of pieces is kept; duplicate paths in the depth blur and small spurs are removed

Distances are in um, arrays are (z, y, x). See HANDOFF.md for tests and limitations.
"""
import json, os
from heapq import heappush, heappop
import numpy as np
from numba import njit
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

DEFAULTS = dict(
    scales_um=(0.45, 0.9, 1.8),   # ridge widths (sigma, xy); detection uses the first two
    sigma_z_um=1.0,
    fg_max=0.02,                  # at most this fraction of the volume is treated as candidate
    noise_k=5.0,                  # threshold >= noise_k * noise sd
    rel_min=0.02,                 # threshold >= rel_min * starter dendrite brightness
    min_voxels=20,                # ignore specks smaller than this
    halo_um=2.0,                  # paths may leave the detected voxels by this much (bridges gaps between varicosities)
    cover_z_um=2.0, cover_xy_um=1.2,   # a path covers its surroundings to this distance
    piece_um=8.0,
    keep_bias=0.4,                # lower = keep more doubtful branches, higher = stricter (0..1)
    spur_min_um=6.0, spur_reach_um=5.0, spur_long_um=25.0,   # side branches: min length, and min sideways reach unless long
    blur_xy_um=1.5, blur_z_um=5.0, blur_ratio=1.5, blur_share=0.5,   # paths in the depth blur of a brighter dendrite
    # soma / other cells
    soma_r_um=15.0, soma_open_um=2.0, soma_tip_um=3.0,
    find_other_cells=True, other_rel=0.35, other_min_r_um=3.0, other_max=4,
    cell_signatures=True, sig_rounds=1, sig_w_z=0.5, sig_w_b=0.0, sig_min_z_um=2.0, sig_min_logb=0.3, sig_min_nodes=300,
    sig_r0_um=15.0, sig_r1_um=30.0,                      # several cells: second assignment by depth and brightness (cell_signatures)
    pass_by=True, pass_miss=0.45, pass_hit=0.8, pass_reach_um=15.0, pass_gap_um=4.0,   # a process that only passes a neighbouring soma (see passing_processes)
    auto_core_min=0.75, auto_elong_max=4.0,              # automatic start: soma at least this bright (vs the brightest), not elongated
    # one line per process
    merge_pad_um=0.6, merge_z=1.6, merge_z_min_um=2.0, merge_gap_um=1.5,
    # radius
    radius_max_um=5.0, radius_min_um=0.15, radius_smooth=6, blur_z_sigma_um=0.8, smooth_xyz=2,
    soma_level_prob=0.6,
    # automatic axon (skipped if the starter contains an axon)
    find_axon=True, axon_min_um=50.0, axon_edge_um=6.0, axon_start_um=75.0, axon_level_um=3.0, axon_above_um=5.0,
    # axons drawn in the starter
    axon_r_um=1.5, axon_penalty=10.0, axon_run_um=10.0, axon_zone_um=2.5,
)
MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'auto_dendrite_model.json')


# ----------------------------------------------------------------------------- helpers
def _ellipsoid(r_um, sp):
    r = [int(np.ceil(a / s)) for a, s in zip(r_um, sp)]
    z, y, x = np.ogrid[-r[0]:r[0] + 1, -r[1]:r[1] + 1, -r[2]:r[2] + 1]
    return (z * sp[0] / r_um[0]) ** 2 + (y * sp[1] / r_um[1]) ** 2 + (x * sp[2] / r_um[2]) ** 2 <= 1


def _dilate(mask, r_um, sp):
    return ndi.maximum_filter(mask.view(np.uint8), size=[2 * int(round(r_um / s)) + 1 for s in sp]).view(bool)


def _vox(paths, shape):
    v = np.round(np.vstack([q['pts'] for q in paths])[:, ::-1]).astype(int)
    if (v < 0).any() or (v >= np.array(shape)).any():
        raise ValueError('starter has points outside the image')
    return np.unique(v, axis=0)


def _stamp(vox, shape, r_um, sp):
    m = np.zeros(shape, bool); se = _ellipsoid((r_um,) * 3, sp)
    for o in np.argwhere(se) - np.array(se.shape) // 2:
        q = vox + o; q = q[((q >= 0) & (q < np.array(shape))).all(1)]; m[tuple(q.T)] = True
    return m


# ----------------------------------------------------------------------------- image features
def flatten_background(img):
    """float32 copy, minus each slice's median. Empty (exactly 0) margins of stitched mosaics whose real background
    is well above zero are filled first, otherwise they shift the slice medians and create false edges."""
    a = img.astype(np.float32); zero = img == 0; frac = zero.mean(); pad = None
    if 0.005 < frac < 0.9:
        s = img[~zero]; s = s[::max(1, s.size // 400000)]
        lo = np.percentile(s, 1)
        if lo > 0.2 * np.median(s) and lo > 20:
            pad = ndi.binary_opening(zero, np.ones((1, 5, 5)))
    if pad is not None and pad.any():
        n_ok = (~pad).reshape(len(a), -1).sum(1)
        for k in range(len(a)):
            a[k][pad[k]] = np.median(a[k][~pad[k]]) if n_ok[k] > 100 else 0
        if (n_ok <= 100).any():
            a[n_ok <= 100] = np.median(a)
    a -= np.median(a.reshape(len(a), -1), axis=1)[:, None, None]
    if pad is not None:
        a[ndi.binary_dilation(pad, np.ones((3, 5, 5)))] = 0
    return a


def ridge(z, s, sp):
    """strength of a bright line of width ~s in the xy plane (minus the most negative Hessian eigenvalue, scaled)"""
    sy, sx = s / sp[1], s / sp[2]
    g = lambda o: ndi.gaussian_filter(z, [0, sy, sx], order=[0] + o, truncate=3.0)
    yy = g([2, 0]); yy *= sy * sy
    xx = g([0, 2]); xx *= sx * sx
    xy = g([1, 1]); xy *= sx * sy
    d = np.sqrt(((yy - xx) / 2) ** 2 + xy * xy); d -= (yy + xx) / 2; d *= 2
    return d


# ----------------------------------------------------------------------------- somata
def soma_mask(sm, soma_vox, p):
    """bright body around the soma line, opened so that dendrite stems are not part of it"""
    sp = p['spacing']; shape = sm.shape; r = np.ceil(p['soma_r_um'] / np.array(sp)).astype(int)
    lo = np.maximum(soma_vox.min(0) - r, 0); hi = np.minimum(soma_vox.max(0) + r + 1, shape)
    bb = tuple(slice(a, b) for a, b in zip(lo, hi)); sub = sm[bb]; w = soma_vox - lo
    body = ndi.binary_opening((sub > 0.35 * np.median(sm[tuple(soma_vox.T)])) & _stamp(w, sub.shape, p['soma_r_um'], sp),
                              _ellipsoid((p['soma_open_um'],) * 3, sp))
    lb, _ = ndi.label(body); ids = np.unique(lb[tuple(w.T)]); c = np.isin(lb, ids[ids > 0]); c[tuple(w.T)] = True
    out = np.zeros(shape, bool); out[bb] = _dilate(c, 1.0, sp)
    return out


def find_bodies(sm, p, ref=None, grid=0.8):
    """bright bodies thicker than a dendrite, on a coarse ~0.8 um grid. ref: brightness of a filled soma (default: the
    brightest thick thing in the image). Returns (list of bodies, label image, zoom, grid spacing, coarse image)"""
    sp = np.array(p['spacing']); f = np.minimum(sp / grid, 1.0)
    f = np.maximum(1, np.round(np.array(sm.shape) * f)) / np.array(sm.shape)
    s = ndi.zoom(ndi.uniform_filter(sm, np.maximum(1, np.round(1 / f)).astype(int)), f, order=1)
    g3 = sp * np.array(sm.shape) / np.array(s.shape); core = ndi.gaussian_filter(s, 2.0 / g3)
    top = float(core.max()); ref = top if ref is None else ref(s, f, g3)
    m = ndi.binary_opening(np.pad(s > p['other_rel'] * ref, 3, mode='edge'), _ellipsoid((2.0,) * 3, g3))[3:-3, 3:-3, 3:-3]
    ed = ndi.distance_transform_edt(np.pad(m, 1, mode='edge'), sampling=g3)[1:-1, 1:-1, 1:-1]
    pk = peak_local_max(ndi.gaussian_filter(ed, .8), min_distance=max(1, int(4 / g3.mean())),
                        threshold_abs=.8 * p['other_min_r_um'], exclude_border=False, labels=m.astype(int))
    L = np.zeros(s.shape, int); out = []
    if len(pk) == 0:
        return out, L, f, g3, ref
    L[tuple(pk.T)] = np.arange(1, len(pk) + 1); L = watershed(-ed, L, mask=m)
    n = len(pk); R = np.array([0] + [ed[tuple(q)] for q in pk]); root = list(range(n + 1))

    def find(a):
        while root[a] != a:
            a = root[a]
        return a
    neck = {}
    for ax in range(3):                                   # re-join bodies split by the watershed (wide neck)
        a = np.take(L, range(L.shape[ax] - 1), ax); b = np.take(L, range(1, L.shape[ax]), ax)
        e = np.take(ed, range(L.shape[ax] - 1), ax); k = (a != b) & (a > 0) & (b > 0)
        for i, j, t in zip(a[k], b[k], e[k]):
            q = (min(i, j), max(i, j)); neck[q] = max(neck.get(q, 0), t)
    for (i, j), t in neck.items():
        if t > .78 * min(R[i], R[j]):
            root[find(i)] = find(j)
    M = np.array([find(i) for i in range(n + 1)]); L = M[L]
    for i in np.unique(L):
        if i == 0:
            continue
        w = np.argwhere(L == i); xyz = tuple(float(v) for v in ((w.mean(0) + .5) * g3 - .5 * sp)[::-1])
        ev = np.sqrt(np.linalg.eigvalsh(np.cov((w * g3).T) + np.eye(3) * .1)) if len(w) > 3 else np.ones(3)
        out.append(dict(id=int(i), xyz_um=xyz, r_um=float(max(R[j] for j in range(1, n + 1) if M[j] == i)),
                        bright=float(np.median(s[L == i])) / ref, core=float(core[L == i].max()) / top, elong=float(ev[2] / ev[1])))
    return out, L, f, g3, ref


def _full(mask, shape, f):
    ix = [np.minimum((np.arange(a) + .5) * k, b - 1).astype(int) for a, k, b in zip(shape, f, mask.shape)]
    return mask[np.ix_(*ix)]


def find_other_somata(sm, soma_voxs, p):
    """other bright compact bodies (neighbouring filled cells, pipette) when the traced somata are known"""
    lines = []

    def ref(s, f, g3):
        v = []
        for q in soma_voxs:
            w = np.clip(np.round(q * f).astype(int), 0, np.array(s.shape) - 1); lines.append(w); e = np.ceil(8 / g3).astype(int)
            v.append(np.percentile(s[tuple(slice(a, b) for a, b in zip(np.maximum(w.min(0) - e, 0), w.max(0) + e + 1))], 99.5))
        return min(v)
    B, L, f, _, _ = find_bodies(sm, p, ref); own = set()
    for w in lines:
        l = L[tuple(w.T)]; l = l[l > 0]
        if len(l):
            own.add(int(np.bincount(l).argmax()))
    B = [b for b in B if b['id'] not in own and b['r_um'] >= p['other_min_r_um'] and b['bright'] >= .5]
    if len(B) > p['other_max']:                           # labelled background cells, not neighbouring filled cells
        return []
    return [dict(mask=_full(L == b['id'], sm.shape, f), r_um=b['r_um'], xyz_um=b['xyz_um']) for b in B]


def find_cells(sm, p):
    """automatic start: (filled somata, other bright bodies), each with a full-resolution mask"""
    B, L, f, _, _ = find_bodies(sm, p); B = [b for b in B if b['core'] >= p['auto_core_min']]
    B.sort(key=lambda b: -b['core'] * min(b['r_um'], 6))
    som = [b for b in B if b['elong'] <= p['auto_elong_max']] or B[:1]
    if len(som) > p['other_max']:                         # many labelled cells: keep the large, bright (filled) ones
        big = max(b['r_um'] for b in som); full = [b for b in som if b['r_um'] >= .75 * big and b['core'] >= .95]
        som = full if len(som) <= 2 * p['other_max'] and 0 < len(full) <= p['other_max'] else som[:1]
    rest = [b for b in B if b not in som][:p['other_max']] if len(B) <= 2 * p['other_max'] else []
    for b in som + rest:
        b['mask'] = _full(L == b['id'], sm.shape, f)
    return som, rest


def cell_signatures(um, lab, logb, body, p):
    """Several filled cells in one image usually differ in depth (stratification) or in brightness (how well they are
    filled). From the first assignment: per cell, a plane through its dendrites away from the somata with the spread
    around it, and the median log brightness with its spread. Used to make a second assignment in which a path through
    voxels unlike its own cell costs more. A cell with a diffuse or two-layered arbor gets a wide spread = no effect."""
    sig = np.zeros((len(body) + 1, 13), np.float32); C = np.array([b['xyz_um'] for b in body])
    far = np.linalg.norm(um[:, None, :2] - C[None, :, :2], axis=2).min(1) > p['sig_r0_um']
    for l, b in enumerate(body):
        k = far & (lab == l + 1)
        if k.sum() < p['sig_min_nodes']:
            continue
        A = np.c_[um[k, 0], um[k, 1], np.ones(k.sum())]; z = um[k, 2]; co = np.linalg.lstsq(A, z, rcond=None)[0]
        for _ in range(3):                                # robust plane
            r = z - A @ co; s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-3; g = np.abs(r - np.median(r)) < 2.5 * s
            co = np.linalg.lstsq(A[g], z[g], rcond=None)[0]
        r = z - A @ co; co[2] += np.median(r); sz = max(1.4826 * np.median(np.abs(r - np.median(r))), p['sig_min_z_um'])
        mb = np.median(logb[k]); sb = max(1.4826 * np.median(np.abs(logb[k] - mb)), p['sig_min_logb'])
        sig[l + 1] = (1, co[0], co[1], co[2], sz, b['xyz_um'][0], b['xyz_um'][1], p['sig_w_z'], mb, sb, p['sig_w_b'], p['sig_r0_um'], p['sig_r1_um'])
    return sig


# ----------------------------------------------------------------------------- shortest paths and candidate tree
@njit(cache=True)
def _dijkstra(cost, dom, sz, sy, sx, seeds, labs, sig, lb):
    # sig[l] = (on, a, b, c, s_z, soma x, soma y, w_z, mean log brightness, s_b, w_b, r0, r1): see cell_signatures
    Z, Y, X = dom.shape; df = dom.ravel(); cf = cost.ravel(); idx = np.full(Z * Y * X, -1, np.int32); n = 0
    for i in range(len(df)):
        if df[i]:
            idx[i] = n; n += 1
    vox = np.empty(n, np.int64)
    for i in range(len(df)):
        if df[i]:
            vox[idx[i]] = i
    dist = np.full(n, np.inf, np.float32); par = np.full(n, -2, np.int32); lab = np.zeros(n, np.int16)
    order = np.empty(n, np.int32); done = np.zeros(n, np.bool_); m = 0
    h = [(np.float32(0), np.int32(0))]; h.pop()
    for s, l in zip(seeds, labs):
        j = idx[s]
        if j >= 0:
            dist[j] = 0; par[j] = -1; lab[j] = l; heappush(h, (np.float32(0), j))
    while h:
        d, u = heappop(h)
        if done[u]:
            continue
        done[u] = True; order[m] = u; m += 1
        g = vox[u]; z = g // (Y * X); y = (g // X) % Y; x = g % X; cu = cf[g]
        lu = lab[u]; on = lu < sig.shape[0] and sig[lu, 0] > 0
        for a in range(-1, 2):
            zz = z + a
            if zz < 0 or zz >= Z:
                continue
            for e in range(-1, 2):
                yy = y + e
                if yy < 0 or yy >= Y:
                    continue
                for f in range(-1, 2):
                    xx = x + f
                    if xx < 0 or xx >= X:
                        continue
                    j = idx[(zz * Y + yy) * X + xx]
                    if j < 0 or done[j]:
                        continue
                    w = 1.0
                    if on:                                # this cell's own depth and brightness: other voxels cost more
                        q = sig[lu]; px = xx * sx; py = yy * sy
                        ramp = (np.sqrt((px - q[5]) ** 2 + (py - q[6]) ** 2) - q[11]) / (q[12] - q[11])
                        if ramp > 0:
                            rz = (zz * sz - (q[1] * px + q[2] * py + q[3])) / q[4]; rb = (lb[vox[j]] - q[8]) / q[9]
                            w = 1.0 + min(ramp, 1.0) * (q[7] * min(rz * rz, 9.0) + q[10] * min(rb * rb, 9.0))
                    nd = np.float32(d + w * .5 * (cu + cf[vox[j]]) * np.sqrt(a * a * sz * sz + e * e * sy * sy + f * f * sx * sx))
                    if nd < dist[j]:
                        dist[j] = nd; par[j] = u; lab[j] = lab[u]; heappush(h, (nd, j))
    return vox, idx, dist, par, lab, order[:m]


@njit(cache=True)
def _cover(vox, idx, par, order, ok, shape, rz, ry, rx):
    """far to near: an uncovered detected voxel starts a path back to the tree; each path covers its surroundings"""
    Z, Y, X = shape; n = len(vox); cov = np.zeros(n, np.bool_); keep = np.zeros(n, np.bool_); off = []
    for a in range(-rz, rz + 1):
        for e in range(-ry, ry + 1):
            for f in range(-rx, rx + 1):
                if (a / max(rz, .5)) ** 2 + (e / max(ry, .5)) ** 2 + (f / max(rx, .5)) ** 2 <= 1.01:
                    off.append((a, e, f))
    for i in range(n):
        if par[i] == -1:
            keep[i] = True
    for t in range(len(order) - 1, -1, -1):
        u = order[t]
        if cov[u] or keep[u] or not ok[u]:
            continue
        w = u
        while w >= 0 and not keep[w]:
            keep[w] = True; g = vox[w]; z = g // (Y * X); y = (g // X) % Y; x = g % X
            for a, e, f in off:
                zz = z + a; yy = y + e; xx = x + f
                if zz < 0 or yy < 0 or xx < 0 or zz >= Z or yy >= Y or xx >= X:
                    continue
                j = idx[(zz * Y + yy) * X + xx]
                if j >= 0:
                    cov[j] = True
            w = par[w]
    return keep


def candidates(img, cells, axons, p, log=print):
    """cells: list of (soma paths, dendrite paths), or None to find the somata. Returns the generous candidate forest."""
    sp = p['spacing']; shape = img.shape; Y, X = shape[1:]
    a = flatten_background(img); z = ndi.gaussian_filter1d(a, p['sigma_z_um'] / sp[0], axis=0); del a
    R1, R2, R3 = [ridge(z, s, sp) for s in p['scales_um']]; R = np.maximum(R1, R2)
    sm = ndi.gaussian_filter(z, [0, .45 / sp[1], .45 / sp[2]]); del z
    flat = lambda v: (v[:, 0] * Y + v[:, 1]) * X + v[:, 2]
    seeds, labs, somas = [], [], []; cap = np.zeros(shape, bool); body = []
    auto = cells is None
    if auto:
        found, rest = find_cells(sm, p)
        if not found:
            raise ValueError('no soma found; draw a starter')
        blk = np.zeros(shape, bool)
        for o in found + rest:
            o['mask'] = _dilate(o['mask'], 0.5, sp); blk |= o['mask']
        for l, o in enumerate(found + rest):
            e = np.flatnonzero(_dilate(o['mask'], 1.0, sp) & ~blk); seeds.append(e)
            labs.append(np.full(len(e), l + 1 if l < len(found) else 101 + l)); cap |= o['mask']
        body = [dict(xyz_um=o['xyz_um'], r_um=(3 * o['mask'].sum() * np.prod(sp) / (4 * np.pi)) ** (1 / 3)) for o in found]
        others = [{k: o[k] for k in ('xyz_um', 'r_um')} for o in rest]
        for o in found:
            log('  soma found at x,y,z = %.0f, %.0f, %.0f um (radius ~%.0f um)' % (*o['xyz_um'], o['r_um']))
        for o in others:
            log('  other bright body (pipette?) at x,y,z = %.0f, %.0f, %.0f um: left out' % o['xyz_um'])
    else:
        for l, (soma, dend) in enumerate(cells):
            v = _vox(dend, shape); seeds.append(flat(v)); labs.append(np.full(len(v), l + 1)); somas.append(_vox(soma, shape))
            m = soma_mask(sm, somas[-1], p); cap |= m; w = np.argwhere(m)
            body.append(dict(xyz_um=tuple((w.mean(0) * sp)[::-1]), r_um=(3 * len(w) * np.prod(sp) / (4 * np.pi)) ** (1 / 3)))
        others = []; own = np.concatenate(seeds)
        if p['find_other_cells']:
            for o in find_other_somata(sm, somas, p):
                m = o.pop('mask'); shell = _dilate(m, 1.0, sp) & ~m; shell.ravel()[own] = False; cap |= m
                e = np.flatnonzero(shell); others.append(o); seeds.append(e); labs.append(np.full(len(e), 100 + len(others)))
                log('  other bright body at x,y,z = %.0f, %.0f, %.0f um (radius ~%.0f um): its branches are left out' % (*o['xyz_um'], o['r_um']))
    seeds = np.concatenate(seeds).astype(np.int64); labs = np.concatenate(labs).astype(np.int16); own = seeds[labs < 100]

    # detection threshold for this image
    free = own[~cap.ravel()[own]]; free = free if len(free) > 20 else own
    if auto:                                              # brightness of the primary dendrites: ridges 3-20 um from the soma
        near = np.zeros(shape, bool)
        for b in body:
            c = np.array(b['xyz_um'])[::-1] / sp; e = np.ceil((b['r_um'] + 20) / np.array(sp)).astype(int)
            near[tuple(slice(max(0, int(u - w)), int(u + w) + 1) for u, w in zip(c, e))] = True
        near &= ~_dilate(cap, 2.0, sp); v = R[near]; v = v[v > 0]; I = float(np.quantile(v, .985)) if len(v) else 1.
        del near
    else:
        I = float(np.median(ndi.maximum_filter(R, size=(1, 3, 3)).ravel()[free]))
    s = R.ravel()[::max(1, R.size // 2000000)]; nz = s[s != 0]; noise = 0.
    if len(nz) > .3 * len(s):
        med = np.median(nz); neg = nz[nz < med]; noise = 1.4826 * float(np.median(np.abs(neg - med))) if len(neg) else 0.
    T = max(float(np.quantile(s, 1 - p['fg_max'])), p['rel_min'] * I, p['noise_k'] * noise)
    fg = R > T; lb, _ = ndi.label(fg, np.ones((3, 3, 3))); size = np.bincount(lb.ravel()); size[0] = 0
    fg = (size >= p['min_voxels'])[lb]; del lb
    dom = _dilate(fg, p['halo_um'], sp); dom[cap] = False; dom.ravel()[seeds] = True
    cost = np.clip(R, .05 * T, None); cost = (((cost + T) / cost) ** 2).astype(np.float32)   # ~1 when bright, 4 at T
    tip = _dilate(cap, p['soma_tip_um'], sp)
    if axons:                                             # crossing an axon is possible, running along it is expensive
        tube = _stamp(_vox(axons, shape), shape, p['axon_r_um'], sp); tube.ravel()[own] = False
        cost[tube] *= p['axon_penalty']; tip |= _stamp(_vox(axons, shape), shape, p['axon_zone_um'], sp)
    n = lambda u, s: max(1, int(round(u / s))); nosig = np.zeros((1, 13), np.float32); logR = np.zeros(1, np.float32)
    cov = lambda: _cover(vox, idx, par, order, fg.ravel()[vox] & ~tip.ravel()[vox], shape, n(p['cover_z_um'], sp[0]),
                         n(p['cover_xy_um'], sp[1]), n(p['cover_xy_um'], sp[2]))
    vox, idx, dist, par, lab, order = _dijkstra(cost, dom, sp[0], sp[1], sp[2], seeds, labs, nosig, logR); keep = cov()
    if p['cell_signatures'] and len(body) > 1:            # second assignment by each cell's depth and brightness
        logR = np.log(np.clip(R, .05 * T, None)).ravel().astype(np.float32)
        for _ in range(p['sig_rounds']):
            k = keep & (lab < 100) & fg.ravel()[vox]; zz, yy, xx = np.unravel_index(vox[k], shape)
            sig = cell_signatures(np.c_[xx * sp[2], yy * sp[1], zz * sp[0]], lab[k], logR[vox[k]], body, p)
            for l in range(len(body)):
                if sig[l + 1, 0]:
                    log('  cell %d: depth of the dendrites +-%.1f um, log brightness %.2f +-%.2f' % (l + 1, sig[l + 1, 4], sig[l + 1, 8], sig[l + 1, 9]))
            if sig[:, 0].sum() < 2:
                break
            vox, idx, dist, par, lab, order = _dijkstra(cost, dom, sp[0], sp[1], sp[2], seeds, labs, sig, logR); keep = cov()
        del logR
    del cost, dom
    keep &= lab < 100; k = order[keep[order]]             # parents always precede their children
    new = np.full(len(vox), -1, np.int32); new[k] = np.arange(len(k)); pr = np.where(par[k] >= 0, new[par[k]], -1)
    g = vox[k]; zz, yy, xx = np.unravel_index(g, shape); um = np.c_[xx * sp[2], yy * sp[1], zz * sp[0]]

    # node features (all are ratios, so they do not depend on the intensity scale of the image)
    clut = ndi.gaussian_filter(np.clip(R, 0, 2 * T)[:, ::2, ::2], [2 / sp[0], 3 / sp[1], 3 / sp[2]])
    bg = ndi.gaussian_filter(sm[:, ::2, ::2], [2 / sp[0], 2.5 / sp[1], 2.5 / sp[2]])
    at = lambda A: A[zz, np.minimum(yy // 2, A.shape[1] - 1), np.minimum(xx // 2, A.shape[2] - 1)]
    L = lambda v: np.log(np.clip(v, .05 * T, None)); r = R.ravel()[g]
    F = np.c_[L(r) - np.log(T), L(r) - np.log(I), L(r) - L(at(clut)), L(sm.ravel()[g]) - L(at(bg)),
              L(R1.ravel()[g]) - L(R2.ravel()[g]), L(R3.ravel()[g]) - L(R2.ravel()[g]), L(r) - L(sm.ravel()[g])].astype(np.float32)
    return dict(par=pr, vox=g, um=um, lab=lab[k], F=F, shape=shape, capsule=cap, others=others, seeds=own, body=body, sm=sm, auto=auto,
                T=T, I=I, noise=noise)


# ----------------------------------------------------------------------------- pieces, features, model
@njit(cache=True)
def _split(par, nc, st, lmax):
    n = len(par); pid = np.full(n, -1, np.int32); pl = [0.0]; pl.pop(); pp = [0]; pp.pop()
    for i in range(n):
        q = par[i]
        if q < 0:
            continue
        if par[q] < 0 or nc[q] > 1 or pl[pid[q]] + st[i] > lmax:
            pid[i] = len(pl); pl.append(st[i]); pp.append(pid[q])
        else:
            pid[i] = pid[q]; pl[pid[i]] += st[i]
    return pid, np.array(pl), np.array(pp)


def _steps(par, um):
    return np.where(par >= 0, np.linalg.norm(um - um[par], axis=1), 0.)


def piece_features(par, um, F, lmax=8.0):
    """cut the forest at forks and every lmax um; one feature vector per piece. Returns X, piece of node, length, parent piece"""
    pid, L, pp = _split(par, np.bincount(par[par >= 0], minlength=len(par)), _steps(par, um), lmax)
    m = len(L); k = np.where(pid >= 0)[0]; p = pid[k]; F = F.astype(np.float64); X = []
    cnt = np.bincount(p, minlength=m).astype(float); start = np.r_[0, np.cumsum(cnt)[:-1]].astype(int)
    for j in range(7):
        f = F[k, j]; mu = np.bincount(p, f, m) / cnt; X.append(mu)
        if j in (0, 2, 3):
            X.append(f[np.lexsort((f, p))][start + (0.15 * cnt).astype(int)])
        if j in (0, 2):
            X.append(np.sqrt(np.maximum(np.bincount(p, f * f, m) / cnt - mu * mu, 0)))
    first = np.full(m, -1); last = np.full(m, -1); last[p] = k; first[p[::-1]] = k[::-1]
    a = um[par[first]]; b = um[last]; ch = np.linalg.norm(b - a, axis=1)
    X += [np.minimum(L, 8), ch / np.maximum(L, .1), np.abs(b[:, 2] - a[:, 2]) / np.maximum(ch, .5)]
    X.append((np.bincount(pp[pp >= 0], minlength=m) == 0).astype(float))
    G = np.array([X[i] for i in (0, 3, 6)]).T; sl = L.copy(); sg = G * L[:, None]
    for i in range(m - 1, -1, -1):                        # what lies downstream
        if pp[i] >= 0:
            sl[pp[i]] += sl[i]; sg[pp[i]] += sg[i]
    up = G.copy(); dep = np.zeros(m); mn = G.copy()
    for i in range(m):                                    # what lies between here and the starter
        q = pp[i]
        if q >= 0:
            up[i] = .75 * up[q] + .25 * G[i]; dep[i] = dep[q] + L[q]; mn[i] = np.minimum(mn[q], G[i])
    X += [np.log1p(sl), np.log1p(dep)] + list((sg / sl[:, None]).T) + list(up.T) + list(mn.T)
    d = (b - a) / np.maximum(ch, .1)[:, None]; X.append(np.where(pp >= 0, (d * d[pp]).sum(1), 1.))
    X.append(np.log1p(cKDTree(um[k][::3]).query_ball_point(um[last], 8.0, return_length=True)))
    return np.array(X).T.astype(np.float32), pid, L, pp


def predict(X, model):
    X = np.clip(X, -15, 15); out = 0
    for net in model['nets']:
        h = (X - np.array(net['mean'])) / np.array(net['scale'])
        for W, b in zip(net['W'][:-1], net['b'][:-1]):
            h = np.maximum(h @ np.array(W) + np.array(b), 0)
        out = out + 1 / (1 + np.exp(-(h @ np.array(net['W'][-1]) + np.array(net['b'][-1]))[:, 0]))
    return out / len(model['nets'])


@njit(cache=True)
def _best_subtree(g, pp):
    """connected-to-the-starter set of pieces with the largest total gain"""
    s = g.copy(); keep = np.zeros(len(g), np.bool_)
    for i in range(len(g) - 1, -1, -1):
        if pp[i] >= 0 and s[i] > 0:
            s[pp[i]] += s[i]
    for i in range(len(g)):
        keep[i] = s[i] > 0 and (pp[i] < 0 or keep[pp[i]])
    return keep


@njit(cache=True)
def _drop_spurs(par, st, um, keep, smin, reach, long):
    """at each fork keep the longest branch; keep the others only if they are at least smin long and either reach
    sideways (not just in depth) or are really long"""
    n = len(par); H = np.zeros(n); tip = np.arange(n); best = np.full(n, -1, np.int32); o = np.zeros(n, np.bool_)
    for i in range(n - 1, -1, -1):
        q = par[i]
        if q >= 0 and keep[i] and H[i] + st[i] > H[q]:
            H[q] = H[i] + st[i]; best[q] = i; tip[q] = tip[i]
    for i in range(n):
        q = par[i]
        if q < 0:
            o[i] = True
        elif keep[i] and o[q]:
            if best[q] == i and par[q] >= 0:
                o[i] = True
            else:
                d = H[i] + st[i]; t = tip[i]
                o[i] = d >= smin and (d >= long or np.sqrt((um[t, 0] - um[q, 0]) ** 2 + (um[t, 1] - um[q, 1]) ** 2) >= reach)
    return o


def _in_blur(um, bright, keep, p):
    """nodes just above/below a clearly brighter kept node: out-of-focus light of that dendrite, not a second one"""
    k = np.where(keep)[0]; out = np.zeros(len(um), bool)
    if len(k) == 0:
        return out
    X = um[k] / np.array([p['blur_xy_um'], p['blur_xy_um'], p['blur_z_um']]); f = bright[k]
    D, I = cKDTree(X).query(X, k=60, distance_upper_bound=1.0); ok = np.isfinite(D); I = np.where(ok, I, 0)
    dz = np.abs(um[k][:, 2][:, None] - um[k][:, 2][I])
    out[k] = (ok & (f[I] > f[:, None] + np.log(p['blur_ratio'])) & (dz > 1.0)).any(1)
    return out


# ----------------------------------------------------------------------------- radius
@njit(cache=True)
def _upstream(par, st, span):
    out = np.arange(len(par))
    for i in range(len(par)):
        u = i; s = 0.
        while par[u] >= 0 and s < span:
            s += st[u]; u = par[u]
        out[i] = u
    return out


def direction_xy(par, um, span=2.5):
    d = um[:, :2] - um[_upstream(par, _steps(par, um), span)][:, :2]; l = np.linalg.norm(d, axis=1)
    k = np.where((l < .3) & (par >= 0))[0]; first = np.full(len(par), -1); w = np.where(par >= 0)[0]; first[par[w]] = w
    for i in np.where(l < .3)[0]:                         # start of a branch, or a stretch in depth: look downstream
        j = first[i]
        for _ in range(8):
            if j < 0:
                break
            if np.linalg.norm(um[j, :2] - um[i, :2]) > .3:
                d[i] = um[j, :2] - um[i, :2]; break
            j = first[j]
    l = np.linalg.norm(d, axis=1); d[l < 1e-6] = (1, 0)
    return d / np.maximum(np.linalg.norm(d, axis=1), 1e-6)[:, None]


def half_width(sm, um, d, sp, rmax, step=0.1):
    """half width at half height of the brightness profile across each node, in the image plane (um)"""
    t = np.arange(-rmax - 1, rmax + 1 + step / 2, step); nrm = np.c_[-d[:, 1], d[:, 0]]; out = np.zeros(len(um)); c = len(t) // 2
    ix = np.arange(len(t)); w = int(1.0 / step); size = len(t)
    for a in range(0, len(um), 20000):
        u, m, e = um[a:a + 20000], nrm[a:a + 20000], d[a:a + 20000]; P = 0; r = np.arange(len(u))
        for s in (-.6, 0, .6):                            # mean of three profiles along the process
            P = P + ndi.map_coordinates(sm, [np.repeat(u[:, 2:3] / sp[0], size, 1), (u[:, 1:2] + m[:, 1:2] * t + e[:, 1:2] * s) / sp[1],
                                             (u[:, 0:1] + m[:, 0:1] * t + e[:, 0:1] * s) / sp[2]], order=1, mode='nearest') / 3
        j = c - w + np.argmax(P[:, c - w:c + w + 1], 1); pk = P[r, j]
        bg = np.minimum(np.minimum(np.percentile(P[:, :c], 20, axis=1), np.percentile(P[:, c + 1:], 20, axis=1)), pk)
        h = bg + .5 * (pk - bg); low = P < h[:, None]; side = []
        for k, sg in ((np.where(low & (ix > j[:, None]), ix, 10 ** 6).min(1), 1), (np.where(low & (ix < j[:, None]), ix, -10 ** 6).max(1), -1)):
            ok = np.abs(k) < 10 ** 5; kk = np.clip(k, 1, size - 2); lo, hi = P[r, kk], P[r, kk - sg]
            side.append(np.where(ok, (np.abs(k - j) - np.clip((h - lo) / np.maximum(hi - lo, 1e-9), 0, 1)) * step, np.inf))
        out[a:a + 20000] = np.minimum(*side)              # the narrower side: the other may touch a neighbour
    return np.minimum(out, rmax)


def smooth_tree(par, v, it):
    v = v.astype(float).copy(); k = par >= 0
    for _ in range(it):
        s = v.copy(); c = np.ones(len(v)); s[k] += v[par[k]]; c[k] += 1; np.add.at(s, par[k], v[k]); np.add.at(c, par[k], 1); v = s / c
    return v


# ----------------------------------------------------------------------------- one line per process
@njit(cache=True)
def _longest(par, st, keep):
    n = len(par); H = np.zeros(n); best = np.full(n, -1, np.int64); start = np.zeros(n, np.bool_)
    for i in range(n - 1, -1, -1):
        q = par[i]
        if keep[i] and q >= 0 and H[i] + st[i] > H[q]:
            H[q] = H[i] + st[i]; best[q] = i
    for i in range(n):
        q = par[i]
        if keep[i] and q >= 0 and (best[q] != i or par[q] < 0):
            start[i] = True
    return H, best, start


@njit(cache=True)
def _inside(i, um, r, head, nxt, nx, ny, x0, y0, g, reach, pad, kz, zmin):
    cx = int((um[i, 0] - x0) // g); cy = int((um[i, 1] - y0) // g); b = -1; bd = 1.0000001
    for a in range(max(0, cx - reach), min(nx, cx + reach + 1)):
        for c in range(max(0, cy - reach), min(ny, cy + reach + 1)):
            j = head[a * ny + c]
            while j >= 0:
                R = max(1.0, r[j] + pad); Z = max(zmin, kz * r[j] + pad)
                q = ((um[i, 0] - um[j, 0]) ** 2 + (um[i, 1] - um[j, 1]) ** 2) / (R * R) + ((um[i, 2] - um[j, 2]) / Z) ** 2
                if q < bd:
                    bd = q; b = j
                j = nxt[j]
    return b


@njit(cache=True)
def _merge(par, um, st, keep, r, order, best, pad, kz, zmin, gap):
    """longest branches first; the part of a branch that runs inside an accepted process is dropped, the rest re-attached to it"""
    n = len(par); new = np.full(n, -2, np.int64); alias = np.full(n, -1, np.int64); acc = np.zeros(n, np.bool_); g = 2.0
    x0 = um[:, 0].min(); y0 = um[:, 1].min(); nx = int((um[:, 0].max() - x0) // g) + 1; ny = int((um[:, 1].max() - y0) // g) + 1
    head = np.full(nx * ny, -1, np.int64); nxt = np.full(n, -1, np.int64); reach = int((r.max() + pad) // g) + 1
    seq = np.empty(n, np.int64); hit = np.empty(n, np.int64)

    def add(i):
        c = int((um[i, 0] - x0) // g) * ny + int((um[i, 1] - y0) // g); nxt[i] = head[c]; head[c] = i
    for i in range(n):
        if par[i] < 0:
            new[i] = -1; acc[i] = True; add(i)
    for s in order:
        m = 0; u = s
        while u >= 0:
            seq[m] = u; hit[m] = _inside(u, um, r, head, nxt, nx, ny, x0, y0, g, reach, pad, kz, zmin); m += 1; u = best[u]
        a = 0
        while a < m:                                      # skip the leading part that is inside (ignoring short excursions)
            while a < m and hit[a] >= 0:
                a += 1
            e = a; L = 0.
            while e < m and hit[e] < 0:
                L += st[seq[e]]; e += 1
            if e < m and L < gap:
                a = e
            else:
                break
        z = m
        while z > a and hit[z - 1] >= 0:                  # and the trailing part
            z -= 1
        for k in range(m):
            if hit[k] >= 0 and (k < a or k >= z):
                alias[seq[k]] = hit[k]
        if a >= z:
            continue
        att = par[seq[0]] if a == 0 else hit[a - 1]
        t = 0
        while att >= 0 and not acc[att] and t < 100:
            att = alias[att]; t += 1
        if att < 0 or not acc[att]:
            continue
        new[seq[a]] = att
        for k in range(a + 1, z):
            new[seq[k]] = seq[k - 1]
        for k in range(a, z):
            acc[seq[k]] = True; add(seq[k])
    return new


def _compact(new):
    """node order with parents first; new parents"""
    ch = {}; st = []
    for i in np.where(new > -2)[0]:
        if new[i] >= 0:
            ch.setdefault(int(new[i]), []).append(int(i))
        else:
            st.append(int(i))
    o = []
    while st:
        u = st.pop(); o.append(u); st += ch.get(u, [])
    ix = {u: i for i, u in enumerate(o)}; o = np.array(o, np.int64)
    return o, np.array([ix[int(new[u])] if new[u] >= 0 else -1 for u in o], np.int64)


def one_line_per_process(par, um, keep, r, p):
    st = _steps(par, um); keep = keep & (par >= 0); H, best, start = _longest(par, st, keep)
    order = np.where(start)[0]; order = order[np.argsort(-(H[order] + st[order]), kind='stable')]
    return _merge(par.astype(np.int64), um, st, keep, r, order, best, p['merge_pad_um'], p['merge_z'], p['merge_z_min_um'], p['merge_gap_um'])


# ----------------------------------------------------------------------------- blur correction of the radius
_R = np.array([.05, .1, .15, .2, .3, .4, .5, .6, .8, 1., 1.3, 1.7, 2.2, 3., 4., 5.])


def _expected_width(sp, blur_xy, blur_z, radii=_R):
    """half width this program would measure for uniform cylinders of known radius, at this voxel size and blur"""
    pz, px = sp[0], sp[2]; W = []
    for r in radii:
        v = []
        for ang in (.3, 1.1):
            half = max(6., r * 2 + 4); t = np.arange(-half, half, px); y, x = np.meshgrid(t, t, indexing='ij'); du = .05
            u = np.arange(-half * 1.5, half * 1.5, du); z = np.arange(-r - 4 * blur_z - 1, r + 4 * blur_z + 1, du)
            g = np.exp(-z ** 2 / 2 / (blur_z ** 2 + .25 + pz ** 2 / 12)); g /= g.sum()
            q = ndi.gaussian_filter1d(np.clip((r - np.hypot(u[:, None], z[None])) / du + .5, 0, 1) @ g, np.sqrt(blur_xy ** 2 + px ** 2 / 12) / du)
            im = ndi.gaussian_filter(np.interp(-x * np.sin(ang) + y * np.cos(ang), u, q), .2 / px)[None].repeat(2, 0)
            s = np.arange(-1.5, 1.5, .21); m = np.c_[half + s * np.cos(ang), half + s * np.sin(ang), 0 * s]
            v.append(np.median(half_width(im, m, np.repeat([[np.cos(ang), np.sin(ang)]], len(s), 0), sp, 6.)))
        W.append(np.mean(v))
    return np.maximum.accumulate(W) + np.arange(len(W)) * 1e-4


def true_radius(w, use, sp, p):
    """measured half width -> radius. The lateral blur is taken from the thinnest processes of the same image (assumed
    ~0.15 um radius). Returns radius and the size below which radii are not resolved."""
    floor = np.percentile(w[use], 5) if use.sum() > 50 else .3; blur = (.08, .15, .22, .3, .4, .5, .7)
    b = float(np.interp(floor, [_expected_width(sp, q, p['blur_z_sigma_um'], [.15])[0] for q in blur], blur))
    W = _expected_width(sp, b, p['blur_z_sigma_um']); limit = float(np.interp(W[1] * 1.35, W, _R))
    return np.clip(np.interp(w, W, _R), p['radius_min_um'], p['radius_max_um']), limit


# ----------------------------------------------------------------------------- axon
def arbor_height(par, um, soma):
    """height of every node relative to the soma, + towards the dendrites, after removing the tilt of the arbor.
    Returns height, length-weighted median height of the arbor, tilt, node weights; None if the cell is too small"""
    st = _steps(par, um); c = np.array(soma['xyz_um']); w = st * (np.linalg.norm(um - c, axis=1) > soma['r_um'] + 10)
    if w.sum() < 150:
        return None
    dz = um[:, 2] - c[2]; A = np.c_[(um[:, :2] - c[:2]) / 100., np.ones(len(um))]; k = np.where(w > 0)[0]; b = np.zeros(3); v = w[k].copy()
    b[2] = np.median(dz[k])
    for _ in range(12):                                   # plane through the arbor (retina is often tilted), robust
        b = np.linalg.solve((A[k] * v[:, None]).T @ A[k] + np.diag([.02, .02, 0]) * v.sum(), (A[k] * v[:, None]).T @ dz[k])
        v = w[k] / np.maximum(np.abs(dz[k] - A[k] @ b), 1.0)
    s = dz - A[:, :2] @ b[:2]; o = k[np.argsort(s[k])]; cw = np.cumsum(w[o]); mid = float(s[o][np.searchsorted(cw, cw[-1] / 2)])
    side = 1. if mid >= 0 else -1.
    return s * side, mid * side, b[:2], w


def doubtful_at_soma_level(par, um, prob, soma, axon, p):
    """Away from the soma, the soma layer holds the axon but hardly any dendrites: branches there need stronger evidence."""
    n = len(par); cut = np.zeros(n, bool); h = arbor_height(par, um, soma)
    if h is None or h[1] < 2:
        return cut
    s, mid = h[:2]; d = np.linalg.norm(um[:, :2] - np.array(soma['xyz_um'])[:2], axis=1); st = _steps(par, um)
    here = (s < min(.5 * mid, mid - 3)) & (d > soma['r_um'] + 15); T = st.copy(); F = st * here; W = st * prob
    for i in range(n - 1, -1, -1):
        q = par[i]
        if q >= 0:
            T[q] += T[i]; F[q] += F[i]; W[q] += W[i]
    for i in range(n):
        q = par[i]
        if q >= 0:
            cut[i] = (cut[q] or (here[i] and F[i] > .6 * T[i] and W[i] < p['soma_level_prob'] * T[i])) and not axon[i]
    return cut


def find_axon(par, um, soma, extent, p):
    """The axon leaves the soma on the side away from the dendrites and stays there: a long, straight, hardly branched
    process that runs above the arbor and leaves the image. par: parents first. Returns a mask of its nodes, and a description."""
    n = len(par); st = _steps(par, um); none = np.zeros(n, bool); h = arbor_height(par, um, soma)
    if h is None:
        return none, None
    s, mid, _, w = h
    T = w.copy(); S = w * s; H = np.zeros(n); tip = np.arange(n); depth = np.zeros(n)
    for i in range(n - 1, -1, -1):
        q = par[i]
        if q >= 0:
            T[q] += T[i]; S[q] += S[i]
            if H[i] + w[i] > H[q]:
                H[q] = H[i] + w[i]; tip[q] = tip[i]
    for i in range(n):
        if par[i] >= 0:
            depth[i] = depth[par[i]] + st[i]
    mean = S / np.maximum(T, 1e-6); e = um[tip][:, :2]
    edge = np.minimum(e, np.array(extent[:2]) - e).min(1) < p['axon_edge_um']
    straight = np.linalg.norm(um[tip] - um, axis=1) / np.maximum(H, 1e-6); single = H / np.maximum(T, 1e-6)
    ok = (par >= 0) & (depth < p['axon_start_um']) & edge & (single >= .5)
    clear = (H >= p['axon_min_um']) & (straight >= .6) & (mean <= max(p['axon_level_um'], .25 * mid)) & (mid - mean >= p['axon_above_um'])
    flat = (H >= 100) & (straight >= .85) & (mean <= 0) & (mid - mean >= .5 * p['axon_above_um'])   # thin stacks: judge by shape
    ok &= clear | flat
    for i in np.where(ok)[0]:                             # it must already be above the arbor where it begins, not climb out of it
        j = tip[i]; v = []
        while j != i and par[j] >= 0:
            v.append(s[j]); j = par[j]
        ok[i] = len(v) > 5 and mid - np.median(v[-40:]) >= .6 * p['axon_above_um']
    if not ok.any():
        return none, None
    q = np.where(ok)[0]; i = int(q[np.argmax(H[q] * (mid - mean[q]))]); m = none.copy(); m[i] = True
    for j in range(i + 1, n):
        if par[j] >= 0 and m[par[j]]:
            m[j] = True
    return m, dict(length_um=float(T[i]), above_dendrites_um=float(mid - mean[i]), node=i)


# ----------------------------------------------------------------------------- whole pipeline
def _starter_forest(cell, shape, sp):
    """starter dendrites of one cell as nodes: um, parent (-1 = soma)"""
    um, par, first = [], [], {}
    for q in cell[1]:
        P = q['pts'] * np.array(sp)[::-1]; i0 = len(um); a = -1; o = q.get('startson')
        if o in first:
            i, n = first[o]; a = i + int(np.argmin(np.linalg.norm(np.array(um[i:i + n]) - P[0], axis=1)))
        first[q['id']] = (i0, len(P)); um += list(P); par += [a] + list(range(i0, i0 + len(P) - 1))
    return np.array(um), np.array(par, np.int64)


def passing_processes(par, um, lab, body, p, log=print):
    """Several filled somata side by side: a dendrite of cell A that runs past the soma of cell B is cut there, and the far
    part starts on B's surface, so it was given to B. Such a part leaves B sideways (its line misses the middle of B) and,
    followed backwards, runs into soma A. It is given back to A. Returns the corrected labels."""
    n = len(par); lab = lab.copy()
    if len(body) < 2 or n == 0:
        return lab
    st = _steps(par, um); sub = st.copy(); heavy = np.full(n, -1); best = np.zeros(n)
    for i in range(n - 1, -1, -1):                        # parents precede children
        q = par[i]
        if q >= 0:
            sub[q] += sub[i]
            if sub[i] > best[q]:
                best[q] = sub[i]; heavy[q] = i
    C = np.array([b['xyz_um'] for b in body]); Rb = np.array([b['r_um'] for b in body]); moved = {}
    cross = lambda u, v: abs(u[0] * v[1] - u[1] * v[0])
    trees = {}
    for t in np.flatnonzero(par < 0):
        l = int(lab[t]) - 1
        if not 0 <= l < len(body) or sub[t] < 10:
            continue
        i = t; arc = 0.; a0 = None
        while heavy[i] >= 0 and arc < 10:
            i = heavy[i]; arc += st[i]
            if a0 is None and arc >= 2:
                a0 = i
        if a0 is None or arc < 8:
            continue
        d = um[i, :2] - um[a0, :2]; m = np.linalg.norm(d)
        if m < 3:
            continue
        d /= m
        if cross(um[t, :2] - C[l, :2], d) < p['pass_miss'] * Rb[l]:      # leaves this soma outwards: its own process
            continue
        for k in range(len(body)):
            if k == l:
                continue
            v = C[k, :2] - um[t, :2]; back = -float(v @ d)
            if 0 < back <= 2 * Rb[l] + Rb[k] + p['pass_reach_um'] and cross(v, d) <= p['pass_hit'] * Rb[k] + 1 \
                    and abs(C[k, 2] - um[t, 2]) <= Rb[k] + 6:
                # where the two somata are apart, cell k must have been traced along that line up to this soma
                q = um[t, :2] - np.arange(0., back, 1.)[:, None] * d
                q = q[(np.linalg.norm(q - C[l, :2], axis=1) > Rb[l] + 1) & (np.linalg.norm(q - C[k, :2], axis=1) > Rb[k] + 1)]
                if len(q) > p['pass_gap_um']:
                    if k not in trees:
                        w = np.flatnonzero(lab == k + 1); trees[k] = cKDTree(um[w, :2]) if len(w) else None
                    if trees[k] is None or (trees[k].query(q)[0] <= 2.5).mean() < .6:
                        continue
                moved[t] = k + 1; break
    if moved:
        new = np.zeros(n, np.int64)
        for i in range(n):
            new[i] = moved.get(i, 0) if par[i] < 0 else new[par[i]]
        lab[new > 0] = new[new > 0]
        for t, k in moved.items():
            log('  process starting beside another soma at x,y = %.0f, %.0f um runs back to soma %d: given to cell %d (%.0f um of candidates)'
                % (um[t, 0], um[t, 1], k, k, sub[t]))
    return lab


def trace_cells(img, cells, axons, p, log=print, model=None):
    """cells: [(soma paths, dendrite paths), ...] or None to start from automatically found somata.
    Returns one tree per cell: dict(xyz um, r um, type (1 soma, 2 axon, 3 dendrite), parent (-1 root, parents first), ...)"""
    sp = p['spacing']; C = candidates(img, cells, axons, p, log); par, um = C['par'].astype(np.int64), C['um']; node = np.zeros(len(par), bool)
    if p.get('pass_by', True) and C['auto']:
        C['lab'] = passing_processes(par, um, C['lab'], C['body'], p, log)
    st = _steps(par, um); conf = np.ones(len(par))
    if (par >= 0).any():
        X, pid, L, pp = piece_features(par, um, C['F'], p['piece_um'])
        if model is None:
            model = json.load(open(MODEL))
        prob = predict(X, model); k = pid >= 0; conf[k] = prob[pid[k]]; count = np.bincount(pid[k], minlength=len(L))
        node[k] = _best_subtree(L * (prob - p['keep_bias']), pp)[pid[k]]
        blur = np.bincount(pid[k], _in_blur(um, C['F'][:, 0], node, p)[k], len(L)) / count
        prob = np.where(blur > p['blur_share'], np.minimum(prob, .1), prob); gain = L * (prob - p['keep_bias'])
        if axons:                                         # drop runs along a hand-drawn axon and whatever hangs on them
            A = [q['pts'] * np.array(sp)[::-1] for q in axons]
            A = np.vstack([a + np.linspace(0, 1, 8)[:, None] * (b - a) for P in A for a, b in zip(P[:-1], P[1:])])
            near = cKDTree(A).query(um)[0] < p['axon_zone_um']; run = np.zeros(len(par)); cut = np.zeros(len(par), bool)
            for i in range(len(par)):
                q = par[i]
                if q >= 0:
                    run[i] = run[q] + st[i] if near[i] else 0.; cut[i] = cut[q] or run[i] > p['axon_run_um']
            gain[np.bincount(pid[k], cut[k], len(L)) / count > .5] = -1e9
        node[k] = _best_subtree(gain, pp)[pid[k]]
        if axons:
            node &= ~cut
    else:
        log('  nothing found beyond the start')
    node &= par >= 0
    # brightness with little smoothing, for the radius
    fine = ndi.gaussian_filter(flatten_background(img), [.5 / sp[0], .2 / sp[1], .2 / sp[2]]); trees = []; extent = np.array(img.shape[::-1]) * np.array(sp)[::-1]
    for l, body in enumerate(C['body']):
        use = np.zeros(len(par), bool); use[node & (C['lab'] == l + 1)] = True; use[par[use]] = True      # the used roots come along
        o, q = _compact(np.where(use, np.where(node, par, -1), -2)); U = um[o]; cf = conf[o]
        width = lambda q, U: smooth_tree(q, half_width(fine, U, direction_xy(q, U), sp, p['radius_max_um']), p['radius_smooth']) if len(U) else np.zeros(0)
        if len(U):
            w = np.clip(width(q, U), .15, None); w[q < 0] = .3
            o, q = _compact(one_line_per_process(q, U, q >= 0, w, p)) if (q >= 0).any() else (np.arange(len(U)), q); U = U[o]; cf = cf[o]
            k = q >= 0; ax = np.zeros(len(U), bool)
            if p['find_axon'] and not axons:              # protect a possible axon, seen on the tree joined at the soma
                ax = find_axon(np.r_[-1, np.where(q >= 0, q + 1, 0)], np.vstack([np.array(body['xyz_um'])[None], U]), body, extent, p)[0][1:]
            k &= ~doubtful_at_soma_level(q, U, cf, body, ax, p)
            for _ in range(2):
                k = _drop_spurs(q, _steps(q, U), U, k, p['spur_min_um'], p['spur_reach_um'], p['spur_long_um']) & (q >= 0)
            used = k.copy(); used[q[k]] = True; o, q = _compact(np.where(used, np.where(k, q, -1), -2)); U = U[o]
        c = np.array(body['xyz_um'])
        if cells is None:                                 # every process starts on the soma surface: join them to the soma
            xyz = np.vstack([c[None], U]); parent = np.r_[-1, np.where(q >= 0, q + 1, 0)].astype(np.int64)
        else:                                             # hand-drawn starter dendrites, then what was traced from them
            sU, sq = _starter_forest(cells[l], C['shape'], sp); n = len(sU); near = cKDTree(sU).query(U)[1] if len(U) else np.zeros(0, int)
            xyz = np.vstack([c[None], sU, U]); parent = np.r_[-1, np.where(sq >= 0, sq + 1, 0), np.where(q >= 0, q + 1 + n, near + 1)].astype(np.int64)
        kind = np.full(len(xyz), 3); kind[0] = 1
        if axons and l == int(np.argmin([min(np.linalg.norm(a['pts'] * np.array(sp)[::-1] - np.array(b['xyz_um']), axis=1).min() for a in axons) for b in C['body']])):
            for a in axons:
                P = a['pts'] * np.array(sp)[::-1]; n = len(xyz); j = int(np.argmin(np.linalg.norm(xyz[:n] - P[0], axis=1)))
                xyz = np.vstack([xyz, P]); parent = np.r_[parent, j, np.arange(n, n + len(P) - 1)]; kind = np.r_[kind, np.full(len(P), 2)]
        info = None
        o, parent = _compact(parent); xyz = xyz[o]; kind = kind[o]
        if not axons and p['find_axon']:
            m, info = find_axon(parent, xyz, body, extent, p); kind[m] = 2
            if info:
                log('  cell %d: axon found, %.0f um in this image, %.0f um above the dendrites' % (l + 1, info['length_um'], info['above_dendrites_um']))
        w = width(parent, xyz); away = np.linalg.norm(xyz - c, axis=1) > body['r_um'] + 3
        r, limit = true_radius(w, away, sp, p); r[0] = body['r_um']
        keep = xyz[0].copy(); xyz = np.c_[[smooth_tree(np.where(parent == 0, -1, parent), xyz[:, a], p['smooth_xyz']) for a in range(3)]].T; xyz[0] = keep
        trees.append(dict(xyz=xyz, r=r, type=kind, parent=parent, r_limit=limit, soma=body, axon=info))
    return trees, C


def tree_length(t, kind=None):
    k = t['parent'] > 0; k = k if kind is None else k & (t['type'] == kind)
    return float(np.linalg.norm(t['xyz'][k] - t['xyz'][t['parent'][k]], axis=1).sum())
