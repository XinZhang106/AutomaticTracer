# AutomaticTracer: handoff notes

For: anyone (human or Claude) picking up development of `auto_dendrite`.
Written: 2026-12-21, by Claude (Opus 5.5) with Xin Zhang, who built and tested it with me.
Repo: https://github.com/XinZhang106/AutomaticTracer (`auto_dendrite/auto_dendrite.py`, v0.2.1).
The user-facing guide is the top-level `README.md` (Xin's). This file covers how the code works,
what has been tested, and what is known to be wrong or missing.

---

## 1. What it does

It traces the dendritic arbor of one retinal ganglion cell (RGC) in a single-channel confocal z-stack
of flat-mounted mouse retina. Inputs:
- the image (`*.tif`, Z×Y×X, uint16)
- a short manual "starter" made in ImageJ/SNT

Output: one SNT tree (`.traces`) made of the starter's soma and dendrites plus every branch the program
adds. Axons are never part of the output. Everything runs locally in Python (no AI, no ImageJ at run time).

### Starter conventions (input contract)

| SNT path type | Meaning | How the program uses it |
|---|---|---|
| soma (swctype 1) | one line across the soma | defines the soma body; written to the output unchanged |
| axon (swctype 2) | **every** axon in the image (own and passing) | excluded from tracing; not written to the output |
| anything else (3 basal, 4 apical, 0 untagged…) | **all** primary dendrites (partial is fine), plus optional extras | seeds; written unchanged; new branches attach only to these |

Rules that follow from this design:
- New branches never attach to the soma (`soma_branching=False`). A primary dendrite missing from the
  starter is lost, or gets attached to a neighbour.
- The soma body cannot be crossed. Tips within 3 µm of it are ignored.
- Dendrites that run alongside an axon are usually blocked together with it. Workaround: trace them in the
  starter (see §5.2).

### Running it

```
# IDE: edit CELL_FOLDER / OUT_DIR / PARAMS at the bottom of auto_dendrite.py, then run the file
python auto_dendrite.py <cell_folder>                       # one *.tif + starter.traces (+ optional *manual*.traces)
python auto_dendrite.py image.tif starter.traces [out.traces] [--manual manual.traces] [--params p.json] [--out-dir D]
```
- Output is `<cell>_auto.traces`. It never overwrites an existing file; it adds `_2`, `_3`, … instead.
- `--manual` (or a `*manual*.traces` in the folder) prints precision/recall/F1 against that manual trace.
- Dependencies: numpy, scipy, scikit-image, tifffile, numba (see `requirements.txt`). Install from
  conda-forge if you use conda; don't mix it with pip in the same environment.
- The first run compiles the numba kernel (~10 s). The compiled kernel is cached next to the script.

---

## 2. Algorithm (function map)

All code is in one file, `auto_dendrite.py`. Units: everything internal is in voxel indices (z, y, x).
Distances in parameters are in µm and are converted using the starter's `samplespacing`.

1. **`preprocess`**: 3D Gaussian smoothing (σ = 0.35 µm), then subtract each slice's median → `norm`.
2. **`trace`**:
   - Foreground `fg = norm > T_fg`. The search domain is `fg` grown by `halo_um`, so small dark gaps
     can be crossed.
   - **Soma body**: foreground within 15 µm of the soma line, morphologically opened (2 µm) to strip off
     dendrite stems, keeping only the part connected to the soma line.
   - **Axon mask**: voxels brighter than `T_axon` inside a cylinder around each axon path (xy radius
     3.5 µm, z reach ±12 µm), connected to the path, then padded by 0.8 µm. It follows the axon's real
     extent in z; the SNT centreline can sit several µm off-centre in z.
   - **Shortest-path search** (`_geodesic`, numba): Dijkstra from every starter-dendrite voxel at once,
     26-connected, with real (anisotropic) step lengths. Cost per voxel = `(I_ref / norm)^2`, capped at
     `cost_cap`. The soma body, the axon mask and everything outside the domain are impassable.
   - **Tips**: *every* skeleton voxel of the reached foreground (not only skeleton endpoints) is traced
     back to the seeds; the union of those paths is the tree. Using every voxel matters: where dendrites
     touch in 3D the arbor contains loops, and with endpoints only, the segment between two contact points
     is never traced (this cost ~6% recall on c1).
   - **Re-routing** (up to 4 rounds): a traced run lying inside the zone around the axon mask
     (`par_r_um`) for more than `par_len_um` is added to the impassable mask and the search is redone.
     Without this, the tracer uses the axon as a shortcut to reach dendrites elsewhere.
3. **`prune`**:
   - Cut any subtree reached across a dark run (`norm < T_dark`) longer than `gap_max_um`.
   - Strip dark tips.
   - Remove terminal spurs shorter than `spur_min_um`, iterated.
4. **`decompose`**: longest-path decomposition into SNT paths. Each new path starts at its fork point on
   its parent path (`startson` / `startsindex`).
5. **`write_traces`**: gzipped SNT XML. The DTD header is copied from the starter. Starter soma and
   dendrite paths keep their types; new paths get swctype 3.

Evaluation (`score`) works on the paths themselves:
- both traces are densified to points every 0.5 µm, and points inside the soma body are dropped;
- precision = share of auto points within 3 µm of a manual point;
- recall = share of manual points within 3 µm of an auto point.

---

## 3. Parameters (`DEFAULTS`)

**Absolute intensities.** These were tuned on one cell (c1, 12-bit, Nikon AX, 40× oil) and are the main
weakness; see §5.1.

| Key | Value | Role |
|---|---|---|
| `T_fg` | 450 | foreground threshold (background-subtracted) |
| `T_dark` | 300 | "dark" voxel when pruning gaps and tips |
| `T_axon` | 1100 | axon core threshold |
| `I_ref`, `cost_cap` | 2000, 2000 | path cost scale |

**Geometric (µm):**

| Key | Value |
|---|---|
| `sigma_um` | 0.35 |
| `halo_um` | 1.5 |
| `axon_r_um` | (z 3.0, y 3.5, x 3.5) |
| `axon_zreach_um` | 12 |
| `axon_pad_um` | 0.8 |
| `par_r_um` | (2, 3, 3) |
| `par_len_um` | 10 |
| `block_pad_um` | 1.0 |
| `soma_r_um` | 15 |
| `soma_open_um` | 2 |
| `soma_pad_um` | 1 |
| `soma_keep_um` | 8 |
| `halo_extra_um` | 3 |
| `gap_max_um` | 3 |
| `spur_min_um` | 5 |

**Iteration counts:** `reroute_iters` = 4, `spur_iters` = 4.
**Switch:** `soma_branching` = False.

---

## 4. Test results (fixed parameters for all cells)

Data lives on Xin's machine (`H:\Automatic_tracer\data_sample\c1…c5`); it is not in the repo.
Per-run figures and notes are in `H:\Automatic_tracer\training_notes\`.
Run times and RAM were measured on a 2-core cloud workspace.

| Cell | Voxel size xy / z (µm) | Notes | Precision | Recall | F1 | Run time / peak RAM |
|---|---|---|---|---|---|---|
| c1 | 0.432 / 0.363 | bright; one passing axon crosses the arbor | 0.945 | 0.946 | 0.945 | ~60 s |
| c2 | 0.432 / 0.363 | mildly degenerating, fragmented dendrites | 0.831* | 0.958 | 0.890 | 37 s / 3.1 GB |
| c3 | 0.432 / 0.267 | dim | 0.992 | 0.868 | 0.926 | 42 s |
| c4 | 0.311 / 0.225 | bright; own axon runs alongside dendrites | no manual trace | | | 162 s / 4.7 GB |
| c5 | 0.311 / 0.225 | bushy arbor; 4 axons | no manual trace | | | 100 s / 4.0 GB |

\*c2's manual trace is incomplete (part of a deeper arbor in an uneven retina was not traced by hand),
so its precision is understated.

What went wrong where:
- **c3**: missed dim distal tips. About 45% of the missed points are below `T_fg`.
- **c4**: the lower-left quadrant is mostly untraced. Dendrites touching the bright axon fell inside the
  axon mask (`T_axon` 1100 < dendrite median ~2200).
- **c5**: looked good on visual check.

Median background-subtracted intensity along each starter, dendrite / axon:

| Cell | Dendrite | Axon |
|---|---|---|
| c1 | 2896 | 3310 |
| c2 | 2923 | 1412 |
| c3 | 1104 | 1330 |
| c4 | 2218 | 2513 |
| c5 | 1384 | 577 |

---

## 5. Known problems and next steps (by priority)

1. **Fixed intensity thresholds.** This one cause explains both c3 (dim tips lost) and c4 (dendrites
   absorbed into the axon mask). Proposed fix: set `T_fg`, `T_dark`, `I_ref` from each cell's starter
   dendrite intensity, and `T_axon` from both its starter axon and dendrite intensities (it has to sit
   above the dendrites). Keep a parameter to override this. Re-run c1–c5 and compare with §4 before
   accepting.
2. **Dendrites running alongside axons.** These are blocked, and the threshold fix will not separate
   dendrites that truly run bundled with an axon. Agreed workaround: the user traces those dendrites in
   the starter. Two gaps remain:
   - Only the starter path's own voxels are exempt from the axon mask, so a branch leaving the starter
     inside the zone is still blocked. Fix: free a ~1 µm tube around each starter dendrite.
   - The user can't see where the zone is. Fix: write a preview of the mask/zone plus a list of bright
     regions the trace didn't reach.
3. **Bug: along-axon run length.** `len(c) * 0.45` (line ~331) assumes ~0.45 µm per path step, which
   fits c1's 0.43 µm pixels. At 0.31 µm pixels (c4, c5) it overestimates length by about 45%, so runs
   are blocked at ~7 µm instead of 10. Fix: sum the real step lengths.
4. **Spurs around the soma** when the soma sits at the edge of the stack (c2: soma at z 0–1), because
   the soma body is detected only partly. Option: an optional user-drawn soma ROI (discussed, not built).
5. **Fragmented / degenerating dendrites.** Fragments past a dark gap longer than 3 µm are dropped
   (c2). It is an open question whether they should be bridged.
6. **Memory.** Peak RAM is ~15–18× the tif size (c4: a 268 MB tif peaks at 4.7 GB), because the code
   keeps several full-volume float32/int64 arrays. The README's hardware line ("RAM larger than the
   image") understates this. Options:
   - crop to the bounding box of the reachable domain;
   - store parent indices as int32.
7. **Batch mode and UI.** Both are planned in the README; neither is started.
8. **Limitations the PI raised about image types.** Not yet documented; Xin to fill in:
   - …

---

## 6. Conventions for whoever continues

- Don't change the input contract (§1) without Xin. Starter paths are written back unchanged, and
  primaries are always user-defined.
- Treat c1–c5 as the regression set. Report the §4 table before and after any algorithm change, with the
  same parameters for every cell.
- Look at overlays, not just scores. The manual traces are incomplete in places, and depth matters: a
  max projection hides z separation.
  - The overlay convention used so far: green = auto matches manual, red = auto only, blue = manual
    only, yellow = starter axons.
  - The plotting scripts are not in the repo yet.
- Xin's environment: Windows, conda, PyCharm. The script must keep running with no arguments from the
  IDE block at the bottom of the file.
