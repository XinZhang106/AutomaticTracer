"""prototype: local (per-tile) background and noise for stitched mosaics"""
import numpy as np, sys, os, json
from scipy import ndimage as ndi
def _block(a, f, fn):
    H, W = a.shape; h, w = H // f, W // f
    return fn(a[:h * f, :w * f].reshape(h, f, w, f).transpose(0, 2, 1, 3).reshape(h, w, f * f), axis=2)
def _up(m, f, shape):
    u = np.repeat(np.repeat(m, f, 0), f, 1); H, W = shape
    return np.pad(u, ((0, H - u.shape[0]), (0, W - u.shape[1])), mode='edge')
def local_maps(img, sp_xy, cell_um=2.0, win_um=40.0):
    """per slice, at low resolution: local background (median) and local noise (mean abs deviation)"""
    f = max(1, int(round(cell_um / sp_xy))); k = int(round(win_um / (f * sp_xy))) | 1
    B = []; S = []
    for s in img:
        s = s.astype(np.float32); L = _block(s, f, np.median); M = ndi.median_filter(L, size=k, mode='nearest')
        D = _block(np.abs(s - _up(M, f, s.shape)), f, np.mean); B.append(M); S.append(ndi.median_filter(D, size=k, mode='nearest'))
    return np.array(B), np.array(S), f
def stats(img, sp_xy):
    B, S, f = local_maps(img, sp_xy); zero = np.array([_block((s == 0).astype(np.float32), f, np.mean) for s in img]) > .5
    ok = ~ndi.binary_dilation(zero, np.ones((1, 3, 3))); 
    if ok.sum() < 100: return dict(bg=0., gain=1.)
    Bc = B - np.array([np.median(b[o]) if o.any() else 0 for b, o in zip(B, ok)])[:, None, None]; s_ref = np.median(S[ok]) + 1e-6
    return dict(bg=float((np.percentile(Bc[ok], 97.5) - np.percentile(Bc[ok], 2.5)) / s_ref), gain=float(np.percentile(S[ok], 97.5) / (np.percentile(S[ok], 2.5) + 1e-6)), sref=float(s_ref), zero=float((img[::2,::4,::4]==0).mean()))
def flatten_local(img, sp_xy, norm=True):
    B, S, f = local_maps(img, sp_xy); zero = np.array([_block((s == 0).astype(np.float32), f, np.mean) for s in img]) > .5; ok = ~ndi.binary_dilation(zero, np.ones((1, 3, 3)))
    s_ref = np.median(S[ok]) if ok.any() else 1.; out = np.empty(img.shape, np.float32)
    for z, s in enumerate(img):
        s = s.astype(np.float32); sm = ndi.uniform_filter(s, 3); M = np.pad(B[z], 1, mode='edge'); best = None; err = None; h, w = B[z].shape
        for dy in (0, 1, 2):
            for dx in (0, 1, 2):
                c = _up(M[dy:dy + h, dx:dx + w], f, s.shape); e = np.abs(sm - c)
                if best is None: best = c; err = e
                else: k = e < err; best = np.where(k, c, best); err = np.where(k, e, err)
        a = s - best
        if norm: a *= _up(np.clip(s_ref / np.maximum(S[z], 1e-6), .25, 4.), f, s.shape)
        a[_up(ndi.binary_dilation(zero[z], np.ones((3, 3))), f, s.shape) | (s == 0)] = 0; out[z] = a
    return out
def _f(c):
    from common import img, swc
    try: im = img(c); sp = swc(c)[3]; r = stats(im, sp[0]); r.update(cell=c, dtype=str(im.dtype), shape=list(im.shape)); return r
    except Exception as ex: return dict(cell=c, err=repr(ex)[:100])
if __name__ == '__main__':
    import multiprocessing as mp; D = os.path.dirname(os.path.abspath(__file__)); S = json.load(open(D + '/split.json')); S.update(json.load(open(D + '/new_test.json'))); R = []
    with mp.Pool(8) as p:
        for k in S:
            for r in p.imap(_f, S[k]): r['split'] = k; R.append(r); print(k, r['cell'], 'bg %.1f gain %.1f zero %.2f %s' % (r.get('bg', -1), r.get('gain', -1), r.get('zero', -1), r.get('dtype', r.get('err'))), flush=True)
    json.dump(R, open(os.path.dirname(os.path.abspath(__file__)) + '/mosaic_stats.json', 'w'))

def flatten_local2(img, sp_xy, k_seam=3.0, info=None):
    """v2: smooth local background everywhere; snap to the right side only next to a sharp step (tile seam)"""
    B, S, f = local_maps(img, sp_xy); zero = np.array([_block((s == 0).astype(np.float32), f, np.mean) for s in img]) > .5; ok = ~ndi.binary_dilation(zero, np.ones((1, 3, 3)))
    s_ref = float(np.median(S[ok])) if ok.any() else 1.; out = np.empty(img.shape, np.float32); nseam = 0
    for z, s in enumerate(img):
        s = s.astype(np.float32); M = B[z]; rng = ndi.maximum_filter(M, 3) - ndi.minimum_filter(M, 3)
        seam = (rng > k_seam * np.maximum(S[z], s_ref)) & ok[z]; nseam += seam.sum()
        best = ndi.uniform_filter(ndi.uniform_filter(_up(M, f, s.shape), f), f)
        if seam.any():
            sm = ndi.uniform_filter(s, 3); Mp = np.pad(M, 1, mode='edge'); h, w = M.shape; snap = None; err = None
            for dy in (0, 1, 2):
                for dx in (0, 1, 2):
                    c = _up(Mp[dy:dy + h, dx:dx + w], f, s.shape); e = np.abs(sm - c)
                    if snap is None: snap = c; err = e
                    else: k = e < err; snap = np.where(k, c, snap); err = np.where(k, e, err)
            zone = _up(ndi.binary_dilation(seam, np.ones((3, 3))), f, s.shape); best = np.where(zone, snap, best)
        a = s - best; a[_up(ndi.binary_dilation(zero[z], np.ones((3, 3))), f, s.shape) | (s == 0)] = 0; out[z] = a
    if info is not None: info['seam_frac'] = float(nseam / max(ok.sum(), 1))
    return out

def equalise_tiles(img, sp_xy, k_seam=3.0, min_slices=5, min_um=30.0, info=None):
    """Stitched mosaics: tiles with different baseline levels. Finds the seams (sharp steps of the local background that sit at the same place
    in several slices), splits the image into tiles and shifts every tile of every slice to the slice's overall baseline.
    Nothing inside a tile changes. Returns img unchanged (same object) when there are no seams."""
    B, S, f = local_maps(img, sp_xy); zero = np.array([_block((s == 0).astype(np.float32), f, np.mean) for s in img]) > .5; ok = ~ndi.binary_dilation(zero, np.ones((1, 3, 3)))
    if ok.sum() < 100: return img
    s_ref = float(np.median(S[ok])); votes = np.zeros(B.shape[1:], int)
    for z in range(len(B)):
        rng = ndi.maximum_filter(B[z], 3) - ndi.minimum_filter(B[z], 3); votes += (rng > k_seam * np.maximum(S[z], s_ref)) & ok[z]
    seam = votes >= min_slices; lab, n = ndi.label(~seam)
    if info is not None: info['seam_frac'] = float(seam.mean())
    if n < 2: return img
    size = np.bincount(lab.ravel(), minlength=n + 1); big = [l for l in range(1, n + 1) if size[l] * (f * sp_xy) ** 2 >= min_um ** 2]
    if len(big) < 2: return img
    keep = np.isin(lab, big); idx = ndi.distance_transform_edt(~keep, return_distances=False, return_indices=True); lab = lab[tuple(idx)]   # seams and specks -> nearest tile
    L = _up(lab, f, img.shape[1:]); out = img.astype(np.float32); nshift = 0
    for z in range(len(out)):
        s = out[z]; nzm = img[z] != 0
        if nzm.sum() < 1000: continue
        ref = np.median(s[nzm][::7])
        for l in big:
            m = (L == l) & nzm
            if m.sum() < 1000: continue
            d = np.median(s[m][::3]) - ref
            if d != 0: s[m] -= d; nshift += 1
    if info is not None: info['tiles'] = len(big); info['shifts'] = nshift
    return out
