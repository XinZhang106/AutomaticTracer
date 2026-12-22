# AutomaticTracer: handoff notes

**Read this part first. It covers v0.3.0 (branch `claude/amacrine-support`). The v0.2.1 notes follow unchanged from "v0.2.1 handoff"
on; they still describe `--engine classic`.**

Written 2026-12-21 by Claude (Opus 5.6) with Greg Schwartz.

## A. What changed

`auto_dendrite.py` now has two engines:
- `adaptive` (new default): `adaptive_engine.py` + `auto_dendrite_model.json`. For RGCs **and** amacrine cells, one or several cells.
- `classic`: the v0.2.1 algorithm. Output checked byte-identical to v0.2.1 on two cells (062017Bc1, 090914Ac9).

**Before merging to main:** c1-c5 were not available to me. Run them with both engines and compare with section 4 below.

The input contract is unchanged, with two additions:
- **Several cells:** draw one soma path per cell plus that cell's primaries. Output: `<cell>_auto_cell1.traces`, `_cell2`, ...
- A bright soma **without** a starter is reported, and its branches are left out of the traced cell.

**Tag axons (swctype 2).** An untagged axon is traced as if it were a dendrite.

## B. How the adaptive engine works

1. `flatten_background`: slice medians, with the empty margins of stitched mosaics handled.
2. `ridge`: thin-line filter at 3 widths. Broad background (somata, tissue) gives little response.
3. Threshold per image: max of (top 2% of ridge values, 5 x noise, 2% of starter brightness).
4. `find_other_somata`: other bright compact bodies, at least half as bright as the traced soma. More than 4 = labelled
   background cells, ignored. An unattached pipette is usually caught here too.
5. `_dijkstra`: one search from all cells at once; each voxel belongs to the source that reaches it most cheaply.
   Axons: a 1.5 um tube costs 10x, so dendrites can cross but not follow; runs > 10 um along an axon are cut.
6. `_cover`: every detected voxel not yet covered is traced back. This is deliberately generous (~95-100% recall, low precision).
7. `piece_features` + `predict`: pieces of <= 8 um, 29 scale-free features, 3 small networks (24 hidden units, plain numpy).
8. `_best_subtree`: best connected set of pieces. Then `_in_blur` (duplicates above/below a bright dendrite) and `_drop_spurs`.

Useful parameters (`PARAMS` / `--params`): `keep_bias` (0.4; lower keeps more dim branches), `spur_min_um`, `find_other_cells`.

## C. Data and test

- Amacrine cells: `SchwartzLab/dAC_images/done` (275 usable cells). RGCs: `SchwartzLab/Archive/Images/{Confocal,2P}`
  (81 single-channel cells whose trace matches the image). I used 44 + 24. Cell type of the archive cells was taken as RGC.
- Amacrine cells: one per imaging date, random, dates split between tuning (24) and held-out (20). RGCs: hand-picked for variety
  before any result was seen, 12 + 12.
- **Starters were derived from the human traces** (everything within 25 um of path from the soma), not drawn by a person. That part is
  excluded from the scores. No axons were tagged, which lowers RGC precision.
- Scores as in section 2 below (3 um tolerance). "visible" = share of the human trace that is > 3 noise SD above its surroundings.
  "Good image" = visible >= 0.90, a cut-off chosen on the tuning cells.

Held-out result, mean / median F1:

| | cells | v0.2.1 | v0.3.0 |
|---|---|---|---|
| amacrine, good images | 15 | 0.17 / 0.00 | **0.90 / 0.91** |
| amacrine, all | 20 | 0.13 / 0.00 | 0.86 / 0.90 |
| RGC, good images | 9 | 0.41 / 0.38 | **0.87 / 0.88** |
| RGC, all | 12 | 0.34 / 0.37 | 0.70 / 0.86 |

v0.3.0 was better on 31 of 32 cells and tied at 0 on one.

Honesty note: the held-out cells were scored twice. After the first pass (medians 0.85 amacrine, 0.85 RGC, all cells) I added the blur and
spur rules. They were tuned on tuning cells only, but the idea came partly from looking at held-out overlays (062017Ac4, 042419Ac24).

| type | cell | visible | F1 v0.2.1 | P | R | F1 v0.3.0 | time / RAM (2 cores) |
|---|---|---|---|---|---|---|---|
| amacrine | 021926Ac3 | 1.00 | 0.00 † | 0.91 | 0.83 | 0.87 | 16 s / 1.4 GB |
| amacrine | 102825Ac2 | 1.00 | 0.00 † | 0.91 | 0.91 | 0.91 | 47 s / 3.4 GB |
| amacrine | 090122Ac1 | 0.99 | 0.84 | 0.94 | 0.99 | 0.96 | 28 s / 1.2 GB |
| amacrine | 071924Ac4 | 0.99 | 0.00 † | 0.98 | 0.95 | 0.97 | 21 s / 1.0 GB |
| amacrine | 021025Ac2 | 0.99 | 0.00 † | 0.99 | 0.94 | 0.96 | 22 s / 1.0 GB |
| amacrine | 070323Ac11 | 0.99 | 0.13 | 0.85 | 0.69 | 0.76 | 58 s / 3.1 GB |
| amacrine | 011726Ac2 | 0.99 | 0.00 † | 0.86 | 0.81 | 0.84 | 7 s / 0.7 GB |
| amacrine | 050526Ac2 | 0.99 | 0.00 † | 0.85 | 0.98 | 0.91 | 14 s / 1.1 GB |
| amacrine | 042726Ac5 | 0.98 | 0.00 † | 0.93 | 0.98 | 0.95 | 8 s / 0.8 GB |
| amacrine | 062723Ac3 | 0.98 | 0.00 † | 0.97 | 0.97 | 0.97 | 25 s / 1.1 GB |
| amacrine | 121224Bc2 | 0.97 | 0.74 | 0.98 | 0.90 | 0.94 | 30 s / 1.5 GB |
| amacrine | 091322Ac5 | 0.97 | 0.72 | 0.97 | 0.87 | 0.92 | 26 s / 1.2 GB |
| amacrine | 060525Ac4 | 0.94 | 0.00 † | 0.94 | 0.76 | 0.84 | 61 s / 2.0 GB |
| amacrine | 080723Bc10 | 0.94 | 0.10 | 0.76 | 0.85 | 0.80 | 115 s / 3.8 GB |
| amacrine | 111722Ac2 | 0.92 | 0.00 † | 0.83 | 1.00 | 0.91 | 98 s / 3.3 GB |
| amacrine | 072825Ac4 | 0.89 | 0.03 | 0.91 | 0.81 | 0.86 | 71 s / 1.8 GB |
| amacrine | 092222Ac2 | 0.84 | 0.00 † | 0.66 | 0.99 | 0.79 | 133 s / 3.0 GB |
| amacrine | 111822Ac4 | 0.71 | 0.00 † | 0.94 | 0.83 | 0.88 | 131 s / 5.6 GB |
| amacrine | 082224Bc4 | 0.69 | 0.00 † | 0.83 | 0.48 | 0.61 | 30 s / 1.3 GB |
| amacrine | 083023Ac3 | 0.20 | 0.00 † | 0.53 | 0.49 | 0.51 | 177 s / 4.9 GB |
| RGC | 032615Bc6 | 1.00 | 0.62 | 0.92 | 0.97 | 0.94 | 56 s / 1.9 GB |
| RGC | 062017Ac4 | 1.00 | 0.15 | 0.88 | 0.83 | 0.86 | 61 s / 1.9 GB |
| RGC | 050818Bc6 | 0.99 | 0.12 | 0.95 | 0.97 | 0.96 | 22 s / 0.8 GB |
| RGC | 081716Bc2 | 0.99 | 0.30 | 0.91 | 0.85 | 0.88 | 41 s / 1.8 GB |
| RGC | 061417Bc3 | 0.99 | 0.75 | 0.87 | 0.98 | 0.92 | 43 s / 1.4 GB |
| RGC | 021820Ac2 | 0.99 | 0.38 | 0.79 | 0.75 | 0.77 | 72 s / 2.4 GB |
| RGC | 081121Ac2 | 0.99 | 0.35 | 0.91 | 0.93 | 0.92 | 41 s / 1.7 GB |
| RGC | 012820Ac5 | 0.99 | 0.61 | 0.81 | 0.62 | 0.70 | 37 s / 1.4 GB |
| RGC | 061617Ac2 | 0.96 | 0.39 | 0.92 | 0.83 | 0.87 | 140 s / 3.8 GB |
| RGC | 083019Ac1 | 0.90 | 0.46 | 0.42 | 0.78 | 0.54 | 66 s / 2.3 GB |
| RGC | 041619Ac1 | 0.86 | 0.00 | 0.00 | 0.00 | 0.00 | 35 s / 2.6 GB |
| RGC | 052220Ac28 | 0.10 | 0.00 | 0.06 | 0.01 | 0.02 | 100 s / 3.1 GB |

† v0.2.1 crashed (nothing above threshold) or ran past 300 s.

- 041619Ac1: my derived starter ran along the soma edge and contained no primary dendrite. Not a fair test of either engine.
- 052220Ac28: the human trace is shifted in depth relative to the image; it cannot be scored in 3D.

Other checks:
- **Axons** tagged in the starter (2 cells, 032615Bc6 and 061417Bc3): trace on the axon fell from ~800 um to < 20 um, recall unchanged,
  F1 0.94 -> 0.97 and 0.92 -> 0.96.
- **Several cells** (091125Ac3, 062623Ac7, 012219Ac1; neighbours' starters made automatically): the human-traced cell keeps 0.92, 0.83 and
  0.93 of its dendrite in its own file. The neighbours have no human trace, so they were only checked by eye.
- **More than the human:** 032615Bc6, 090122Ac1, 050818Bc6 and 081121Ac2 have clear dendrites (30-77 um each) missing from the human trace.
  Most of the *longest* extras were untagged axons, so check before believing an extra branch.

## D. Known problems, by priority

1. **c1-c5 not run** (see A).
2. **Crossings between cells.** A branch beyond a crossing can go to the wrong cell, because only path cost counts, not direction.
   Idea: at contact points compare direction and brightness on both sides. Eyewire II skeletons (public:
   huggingface.co/datasets/eulerlab/eyewire2-data, `swc.zip`) could be rendered into synthetic two-cell images with known truth.
3. **Pipette still attached to the traced soma** can be followed (101623Ac3). Workaround: tag it as an axon (untested).
4. **Thick, bright processes** can get two or three parallel paths, because a path covers only 1.2 um around itself. This inflates total length.
   Fix: make the covering radius depend on local width. **Check this before using dendrite length as a measurement.**
5. **Dim distal tips** are the main loss of recall. Try `keep_bias` 0.3.
6. **Poor fills / very noisy images** (visible < 0.7) are unreliable. By request these were not a target.
7. RAM up to 5.6 GB and ~3 min for large mosaics. Mosaics above ~260 MB were not tested.

## E. To continue

Only 68 of ~350 usable cells were used, so more training data is the cheapest improvement. No GPU is needed. Steps: `dev/README.md`.
Images and traces are not in this repo (it is public); figures were given to Greg separately.

---

# v0.2.1 handoff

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
