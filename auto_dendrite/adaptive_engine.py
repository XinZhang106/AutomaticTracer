"""adaptive_engine.py -- tracing engine of auto_dendrite v0.3 (no fixed intensity thresholds)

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


def find_other_somata(sm, soma_voxs, p, grid=0.8):
    """other bright compact bodies (neighbouring filled cells, pipette). Works on a coarse ~0.8 um grid."""
    sp = np.array(p['spacing']); f = np.minimum(sp / grid, 1.0)
    f = np.maximum(1, np.round(np.array(sm.shape) * f)) / np.array(sm.shape)
    s = ndi.zoom(ndi.uniform_filter(sm, np.maximum(1, np.round(1 / f)).astype(int)), f, order=1)
    sh = np.array(s.shape); g3 = sp * np.array(sm.shape) / sh; lines = []; ref = []
    for v in soma_voxs:
        w = np.clip(np.round(v * f).astype(int), 0, sh - 1); lines.append(w); e = np.ceil(8 / g3).astype(int)
        ref.append(np.percentile(s[tuple(slice(a, b) for a, b in zip(np.maximum(w.min(0) - e, 0), w.max(0) + e + 1))], 99.5))
    m = ndi.binary_opening(np.pad(s > p['other_rel'] * min(ref), 3, mode='edge'), _ellipsoid((2.0,) * 3, g3))[3:-3, 3:-3, 3:-3]
    ed = ndi.distance_transform_edt(np.pad(m, 1, mode='edge'), sampling=g3)[1:-1, 1:-1, 1:-1]
    pk = peak_local_max(ndi.gaussian_filter(ed, .8), min_distance=max(1, int(4 / g3.mean())),
                        threshold_abs=.8 * p['other_min_r_um'], exclude_border=False, labels=m.astype(int))
    if len(pk) == 0:
        return []
    mk = np.zeros(s.shape, int); mk[tuple(pk.T)] = np.arange(1, len(pk) + 1)
    L = watershed(-ed, mk, mask=m); n = len(pk); R = np.array([0] + [ed[tuple(q)] for q in pk]); root = list(range(n + 1))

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
    M = np.array([find(i) for i in range(n + 1)]); L = M[L]; own = set()
    for w in lines:
        l = L[tuple(w.T)]; l = l[l > 0]
        if len(l):
            own.add(int(np.bincount(l).argmax()))
    rad = {i: max(R[j] for j in range(1, n + 1) if M[j] == i) for i in np.unique(L) if i > 0}
    ids = [i for i in rad if i not in own and rad[i] >= p['other_min_r_um']]
    ids = [i for i in ids if np.median(s[L == i]) >= .5 * min(ref)]
    if len(ids) > p['other_max']:                         # labelled background cells, not neighbouring filled cells
        return []
    ix = [np.minimum((np.arange(a) + .5) * k, b - 1).astype(int) for a, k, b in zip(sm.shape, f, s.shape)]
    return [dict(mask=(L == i)[np.ix_(*ix)], r_um=float(rad[i]),
                 xyz_um=tuple(float(np.mean(t) * x) for t, x in zip(np.nonzero(L == i), g3))[::-1]) for i in ids]


# ----------------------------------------------------------------------------- shortest paths and candidate tree
@njit(cache=True)
def _dijkstra(cost, dom, sz, sy, sx, seeds, labs):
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
                    nd = np.float32(d + .5 * (cu + cf[vox[j]]) * np.sqrt(a * a * sz * sz + e * e * sy * sy + f * f * sx * sx))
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
    """cells: list of (soma paths, dendrite paths). Returns the generous candidate forest with node features."""
    sp = p['spacing']; shape = img.shape; Y, X = shape[1:]
    a = flatten_background(img); z = ndi.gaussian_filter1d(a, p['sigma_z_um'] / sp[0], axis=0); del a
    R1, R2, R3 = [ridge(z, s, sp) for s in p['scales_um']]; R = np.maximum(R1, R2)
    sm = ndi.gaussian_filter(z, [0, .45 / sp[1], .45 / sp[2]]); del z
    flat = lambda v: (v[:, 0] * Y + v[:, 1]) * X + v[:, 2]
    seeds, labs, somas = [], [], []; cap = np.zeros(shape, bool)
    for l, (soma, dend) in enumerate(cells):
        v = _vox(dend, shape); seeds.append(flat(v)); labs.append(np.full(len(v), l + 1))
        somas.append(_vox(soma, shape)); cap |= soma_mask(sm, somas[-1], p)
    own = np.concatenate(seeds); others = []
    if p['find_other_cells']:
        for o in find_other_somata(sm, somas, p):
            m = o.pop('mask'); shell = _dilate(m, 1.0, sp) & ~m; shell.ravel()[own] = False; cap |= m
            e = np.flatnonzero(shell); others.append(o); seeds.append(e); labs.append(np.full(len(e), 100 + len(others)))
            log('  other bright body at x,y,z = %.0f, %.0f, %.0f um (radius ~%.0f um): its branches are left out' % (*o['xyz_um'], o['r_um']))
    seeds = np.concatenate(seeds).astype(np.int64); labs = np.concatenate(labs).astype(np.int16)

    # detection threshold for this image
    free = own[~cap.ravel()[own]]; free = free if len(free) > 20 else own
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
    vox, idx, dist, par, lab, order = _dijkstra(cost, dom, sp[0], sp[1], sp[2], seeds, labs); del cost, dom
    n = lambda u, s: max(1, int(round(u / s)))
    keep = _cover(vox, idx, par, order, fg.ravel()[vox] & ~tip.ravel()[vox], shape, n(p['cover_z_um'], sp[0]),
                  n(p['cover_xy_um'], sp[1]), n(p['cover_xy_um'], sp[2]))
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
    return dict(par=pr, vox=g, um=um, lab=lab[k], F=F, shape=shape, capsule=cap, others=others, seeds=own,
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


def trace_cells(img, cells, axons, p, log=print, model=None):
    """returns (list of {child voxel: parent voxel} per cell, candidate dict)"""
    C = candidates(img, cells, axons, p, log); par, um = C['par'], C['um']
    if not (par >= 0).any():
        log('  nothing found beyond the starter'); return [{} for _ in cells], C
    X, pid, L, pp = piece_features(par, um, C['F'], p['piece_um'])
    if model is None:
        model = json.load(open(MODEL))
    prob = predict(X, model); st = _steps(par, um); k = pid >= 0; count = np.bincount(pid[k], minlength=len(L))
    kp = _best_subtree(L * (prob - p['keep_bias']), pp); node = np.zeros(len(par), bool); node[k] = kp[pid[k]]
    blur = np.bincount(pid[k], _in_blur(um, C['F'][:, 0], node, p)[k], len(L)) / count
    prob = np.where(blur > p['blur_share'], np.minimum(prob, .1), prob); gain = L * (prob - p['keep_bias'])
    if axons:                                             # drop runs along an axon and whatever hangs on them
        A = np.vstack([q['pts'] for q in axons]) * np.array(p['spacing'])[::-1]
        A = np.vstack([a + np.linspace(0, 1, 8)[:, None] * (b - a) for a, b in zip(A[:-1], A[1:]) if np.linalg.norm(b - a) < 10] or [A])
        near = cKDTree(A).query(um)[0] < p['axon_zone_um']; run = np.zeros(len(par)); cut = np.zeros(len(par), bool)
        for i in range(len(par)):
            q = par[i]
            if q >= 0:
                run[i] = run[q] + st[i] if near[i] else 0.; cut[i] = cut[q] or run[i] > p['axon_run_um']
        gain[np.bincount(pid[k], cut[k], len(L)) / count > .5] = -1e9
    kp = _best_subtree(gain, pp); node = np.zeros(len(par), bool); node[k] = kp[pid[k]]
    if axons:
        node &= ~cut
    for _ in range(2):
        node = _drop_spurs(par, st, um, node, p['spur_min_um'], p['spur_reach_um'], p['spur_long_um']) & (par >= 0)
    return [{int(a): int(b) for a, b in zip(C['vox'][i], C['vox'][par[i]])}
            for i in (np.where(node & (C['lab'] == l + 1))[0] for l in range(len(cells)))], C
