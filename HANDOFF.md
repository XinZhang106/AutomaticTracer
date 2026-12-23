# AutomaticTracer: handoff notes

**Read this part first. It covers v0.4.0 (branch `claude/amacrine-support`). The v0.2.1 notes follow unchanged from "v0.2.1 handoff" on;
they describe `--engine classic`, which is still included and unchanged.**

Written 2026-12-22 by Claude (Opus 5.6) with Greg Schwartz. Last checked 2026-12-22, afternoon: up to date with Xin's commit c711177
(PyCharm project files and a quote style in the IDE block; no change to the algorithm). `main` is still v0.2.1.

## Start here (next session, on a machine with fast server access)

1. `git clone -b claude/greg-tracer-dev https://github.com/XinZhang106/AutomaticTracer`, then `pip install -r auto_dendrite/requirements.txt`.
   **Branches:** Greg's sessions push only to `claude/greg-tracer-dev`. Xin and her Claude agent work on `claude/amacrine-support`: do not push there,
   and do not push to `main`; Greg and Xin review first. The two branches were identical up to c52f252 (2026-12-22).
   At the start of each session run `git fetch origin` and `git log HEAD..origin/claude/amacrine-support`. If Xin has new commits, read them, merge them
   into this branch, and repeat the check in step 3. If both sides changed the same algorithm code, ask Greg before choosing. Never force-push.
2. Set `TRACER_SHARE` to the SchwartzLab share (see `dev/README.md`). Treat the share as read-only.
3. Check the setup: `cd dev`, `python e4.py auto 033116Ac2,062723Ac3 check.json` should give F1 0.949 and 0.936.
4. **First job: a clean test.** `python pick_new.py 30 20 1`, then `qc.py` and `e4.py` as in `dev/README.md`. Report these numbers before changing anything.
5. **Second job: Xin's RGCs c1-c5** (not in the repo; Xin keeps them in `H:\Automatic_tracer\data_sample`). Run both engines on them.
6. Then section E, in order. Use the new cells for tuning only after step 4 is recorded, and keep some untouched.

## Fresh test 1 (2026-12-22, evening; v0.4.0 unchanged, no starter)

Done on the Windows analysis machine (share at `Z:\`). Setup check reproduced exactly (F1 0.949 / 0.936). `pick_new.py 30 20 1` found 185 unused amacrine
cells and 84 unused archive RGCs and drew 30 + 20; the cell list is `dev/results/fresh_test1_cells.json`, scores `dev/results/v0.4.0_fresh_test1_no_starter.json`,
image quality added to `dev/qc.json`. **These 50 cells are now used once; do not count them as unseen again.** 155 amacrine and 64 RGC remain untouched.

| median F1 (mean) | cells | fresh test 1 | section D "test" cells |
|---|---|---|---|
| amacrine, good images | 18 | 0.83 (0.77) | 0.89 |
| amacrine, all | 30 | 0.81 (0.70) | 0.87 |
| RGC, good images | 17 | 0.92 (0.88) | 0.84 |
| RGC, all | 20 | 0.89 (0.83) | 0.82 |

- One cell gave no output: 022924Bc3, "no soma found" (image quality 0.98). All other SWC files were structurally valid.
- Amacrine F1 below 0.6 on good images: 082323Ac1 (0.56, 2 cells found). Worst overall: 082323Bc1 0.11 (3 cells), 080723Bc4 0.20, 081523Bc6 0.30, 081523Bc5 0.40.
- RGC F1 below 0.7 on good images: 022118Ac6 0.68, 061919Bc1 0.61 (P 0.44), 072616Ac3 0.70 (P 0.55).
- Axon labelled in 4 of 30 amacrine cells (011625Ac5, 070323Ac6, 082323Bc1, 091125Ac2) and 1 of 20 RGCs (022118Ac6); not yet checked by eye.
- Windows: `qc.py` and `e4.py` stalled in `ProcessPoolExecutor(max_tasks_per_child=...)` (no workers, no output, 3 h). Use `python run_win.py qc SPLITS` and
  `python run_win.py e4 auto SPLITS out.json` instead: same functions through `multiprocessing.Pool`. 50 cells took about 8 minutes with `TRACER_JOBS=6`.
- Xin's c1-c5 are not on the share. `Z:\Automatic_cell_tracing\Data_example\rgc` has five other RGCs with full manual traces (voxel sizes differ from c1-c5).

### Stitched mosaics with uneven tiles (tried 2026-12-22, nothing adopted)

About 12 of the 118 cells used so far are mosaics whose tiles have different baseline levels (most are 8-bit, e.g. one tile at 17 and its neighbours
at 56) and often different contrast; 9 of them are among the 30 fresh amacrine cells. The single per-slice median in `flatten_background` is wrong for
them, and the trace follows seams and image borders. Three corrections were tried (`dev/mosaic.py`, run with `python try_mosaic.py bg|bgn|eq CELLS out.json`).
F1 on the 12 mosaics, no starter:

| | mean | median | notes |
|---|---|---|---|
| v0.4.0 | 0.54 | 0.58 | |
| `bg`: local background (40 um median), snapped at seams | 0.58 | 0.59 | 080723Bc4 0.20 -> 0.60, 100522Ac2 0.58 -> 0.85, 083023Ac3 0.34 -> 0.58; but 111822Ac4 0.91 -> 0.49, 041619Ac1 0.77 -> 0.48 |
| `bgn`: the same plus local noise equalisation | 0.45 | 0.43 | helps 082323Bc1 (0.11 -> 0.38) and 081523Bc5 (0.40 -> 0.70), breaks most others |
| `eq`: find seams, shift each tile to the slice baseline | 0.56 | 0.57 | 070323Ac11 0.68 -> 0.80, 080723Bc4 0.20 -> 0.44; 083023Ac3 0.34 -> 0.22; 4 of 12 not split into tiles |

- Local background must not be applied to ordinary images: 040419Ac3 fell from 0.95 to 0.81 and 033116Ac2 to 0. The out-of-focus glow of the cell is
  evidence the later steps use. `eq` leaves ordinary images exactly unchanged (checked on 040419Ac3, 033116Ac2, 062723Ac3, 091125Ac3).
- A seam test separates the two groups cleanly so far: the share of background cells next to a sharp step is 0.000 in ordinary images and at least 0.012 in mosaics.
- Not solved: tiles also differ in contrast (gain), and seams with wide blend zones are not closed, so tiles are not always separated.

### Re-stitching from the raw tiles (2026-12-22, works; tracer unchanged)

Greg confirmed the original tiles exist. They are in the cell folders: 123 of the 279 folders in `dAC_images/done`
hold a stitch, and 113 of those also hold the raw ScanImage tiles (16-bit, 3 channels, stage position in the header;
one cell has them in a subfolder). The old stitches were made after each tile was scaled to 8 bits on its own,
which is where the uneven levels come from; in some, a tile was squeezed to a few grey levels and the data are gone.

`dev/restitch.py OUTDIR CELLS` rebuilds the image from the raw tiles in the frame of the old stitch, so the human
trace still fits: each tile minus its own dark level (median), no gain change, weighted mean in overlaps, written
as 16 bit to OUTDIR (never to the share). `dev/tile_reg.py` places the tiles: one cell channel per image, best tile
matched to the old stitch as anchor, the others searched near their stage position (stage positions are off by up
to ~15 %), and tiles the old stitch cannot place are registered against the raw tiles already placed. The check
that matters is raw tile against raw tile in their overlap (`overlap_r`, 0.5-0.98 when right, near 0 when wrong);
`ok` in `restitch.json` needs it. `dev/try_rs.py RSDIR CELLS out.json` scores the tracer on the rebuilt images.

Nine of the eleven stitched amacrine cells of the mosaic set (082323Bc1: the tiles in `old version` do not match its
stitch; 111822Ac4: no raw tiles). v0.4.0, no starter, F1 old stitch -> rebuilt:

| cell | old | rebuilt | P / R rebuilt | note |
|---|---|---|---|---|
| 080723Bc4 | 0.20 | 0.76 | 0.72 / 0.80 | |
| 100522Ac2 | 0.58 | 0.96 | 0.96 / 0.96 | |
| 103023Ac3 | 0.57 | 0.83 | 0.75 / 0.93 | |
| 081523Bc5 | 0.40 | 0.60 | 0.76 / 0.50 | two filled cells in one image |
| 062822Ac2 | 0.80 | 0.92 | 0.90 / 0.94 | |
| 070323Ac11 | 0.68 | 0.73 | 0.59 / 0.95 | image holds cells 10 and 11 |
| 081523Ac5 | 0.81 | 0.78 | 0.65 / 0.98 | |
| 081523Bc6 | 0.30 | 0.28 | 0.21 / 0.46 | two filled cells in one image |
| 083023Ac3 | 0.34 | 0.22 | 0.13 / 0.64 | tracer follows the larger neighbouring cell |
| mean / median | 0.52 / 0.57 | 0.68 / 0.76 | | |

Recall is now 0.8-0.98 except where two filled cells share the image; what is left on these images is the
two-cell problem (section E), not the tiles. Not done: the other ~100 stitched cells have not been rebuilt, the
rebuilt images are only local (`local/rs6`, not in the repo, not on the share), and the RGC mosaic 041619Ac1
(Archive/Images/Confocal) was not looked at. One thing found on the way: a zero strip 1-2 px wide at the frame
border makes the tracer draw a line along it (restitch.py fills such slivers; the tracer itself is unchanged).
Scores and tile placement: see the next section.

### Re-stitching, all cells (2026-12-23)

`restitch.py` was run on every `dAC_images/done` folder with numbered raw tiles (140). 100 rebuilt with all raw
tiles agreeing in their overlaps (`ok`), all local in `local/rs_all` (11 GB, not in the repo, not on the share).
The 40 others: tiles that belong to another version of the image or to several cells (overlap r near 0, mostly
folders with 5-11 tiles), 5 folders with 2-channel tiles (bug fixed afterwards, not re-run), a few unreadable
files, and folders whose numbered files are functional-imaging movies, not tiles (now filtered out).
The first `ok` rule compared covered volume with the old image's nonzero fraction; that was wrong (many old
images have zeros inside) and was dropped. Placement table: `dev/results/restitch_all_registration.json`.

Tracer v0.4.0, no starter, on the rebuilt image against the old one, for the 22 rebuilt cells that are in the fresh
test (12), the old test set (8) or the tune set (2). 22 cells: mean 0.74 -> 0.79, median 0.82 -> 0.87; better by >0.03: 8, worse by >0.03: 4.

| cell | F1 old | F1 rebuilt | P / R rebuilt |
|---|---|---|---|
| 080723Bc4 | 0.20 | 0.76 | 0.72 / 0.80 |
| 100522Ac2 | 0.58 | 0.96 | 0.96 / 0.96 |
| 103023Ac3 | 0.57 | 0.83 | 0.75 / 0.93 |
| 081523Bc5 | 0.40 | 0.60 | 0.76 / 0.50 |
| 062822Ac2 | 0.80 | 0.92 | 0.90 / 0.94 |
| 070323Ac6 | 0.81 | 0.87 | 0.78 / 0.99 |
| 070323Ac11 | 0.68 | 0.73 | 0.59 / 0.95 |
| 111722Ac2 | 0.87 | 0.90 | 0.84 / 0.98 |
| 022224Ac3 | 0.82 | 0.83 | 0.77 / 0.90 |
| 120222Ac4 | 0.93 | 0.93 | 0.97 / 0.90 |
| 021025Ac2 | 0.95 | 0.95 | 0.99 / 0.93 |
| 061025Ac5 | 0.97 | 0.97 | 0.98 / 0.96 |
| 051625Bc2 | 0.96 | 0.96 | 0.98 / 0.94 |
| 082323Ac6 | 0.89 | 0.88 | 0.82 / 0.96 |
| 050526Ac2 | 0.89 | 0.88 | 0.82 / 0.96 |
| 021924Ac2 | 0.88 | 0.88 | 0.92 / 0.84 |
| 071924Ac4 | 0.96 | 0.95 | 0.97 / 0.93 |
| 081523Bc6 | 0.30 | 0.28 | 0.21 / 0.46 |
| 081523Ac5 | 0.81 | 0.78 | 0.65 / 0.98 |
| 083023Ac3 | 0.34 | 0.22 | 0.13 / 0.64 |
| 102825Ac2 | 0.87 | 0.67 | 0.55 / 0.86 |
| 080723Bc10 | 0.78 | 0.58 | 0.59 / 0.56 |

Fresh test 1, amacrine, all 30 cells, with the 12 rebuilt ones substituted: median 0.81 -> 0.83, mean 0.70 -> 0.75.
The cells whose old stitch was already even do not change (within 0.01). Four got worse by more than 0.03. 081523Ac5 only just (0.81 -> 0.78, not looked at). The other three, by eye:
080723Bc10 and 083023Ac3 have a second filled cell next to the soma and the cleaner image lets the tracer follow
it (two-cell problem); 102825Ac2 gains short false twigs along one dendrite, cause not established.
Next for mosaics: decide where rebuilt images should live (Greg), re-run the 5 two-channel folders, and look at
the multi-cell tile folders. The remaining errors on these images are section E, item 1.

### Two filled cells side by side (2026-12-23): one change adopted, `passing_processes`

By eye, the "two-cell" failures are four different things:
1. A dendrite of cell A runs past the soma of cell B. Paths cannot cross a soma, so the far part starts on B's
   surface and all of it went to B (081523Bc5/Bc6: half an arbor; 062623Ac11; 082323Ac1). **Fixed, below.**
2. The second soma is not found: dimmer than 75 % of the brightest (083023Ac3 core 0.59, 070323Ac11 0.74) or fused
   with its neighbour into one body (080723Bc10). Lowering `auto_core_min` to 0.55 was tried on 14 images:
   083023Ac3 0.22 -> 0.48, but 062623Ac12 0.96 -> 0.76 and 070323Ac11 0.73 -> 0.60. Not adopted.
3. A false second soma (a bright thick stretch of dendrite) takes part of the arbor (082323Ac1). Not addressed.
4. Arbors that cross far from the somata (062623Ac7, the case in section E). Not addressed.

`passing_processes` (adaptive_engine.py, called at the start of `trace_cells`, automatic start only, only when
there are at least two somata): a primary process is given to another cell when (a) its first 2-10 um do not point
away from the soma it starts on (its line misses the soma centre by >= 0.45 soma radius), (b) followed backwards,
the line hits the other soma (within 0.8 radius + 1 um, no more than 15 um beyond both somata, similar depth), and
(c) if the two somata are more than 4 um apart along that line, the other cell has candidates along >= 60 % of the
gap. (c) was added after the first version moved a main dendrite of an RGC to a small bright body 30 um away
(021820Ac11 0.78 -> 0.58; with (c) 0.78). The moved process is joined to the soma of its new cell by a straight
line (it stays a root); that is a short false segment past the neighbouring soma. Switch off: `pass_by=False`.

All 118 scored cells, old images, no starter, F1 median / mean:

| set | n | v0.4.0 | with `passing_processes` |
|---|---|---|---|
| tune | 24 | 0.909 / 0.720 | 0.909 / 0.720 |
| rtune | 12 | 0.939 / 0.895 | 0.939 / 0.895 |
| test | 20 | 0.868 / 0.816 | 0.868 / 0.816 |
| rtest | 12 | 0.822 / 0.759 | 0.822 / 0.759 |
| newac | 30 | 0.808 / 0.704 | 0.808 / 0.719 |
| newrgc | 20 | 0.888 / 0.827 | 0.888 / 0.827 |

111 cells identical. Changed: 081523Bc5 0.40 -> 0.78, 082323Ac1 0.56 -> 0.65, 062623Ac11 0.70 -> 0.74,
081523Bc6 0.30 -> 0.27, 091125Ac3 0.765 -> 0.759, 012820Ac5 0.805 -> 0.804. On the rebuilt mosaics the pair is
081523Bc5 0.60 -> 0.85 and 081523Bc6 0.28 -> 0.58; 062623Ac10 0.61 -> 0.59; nine others unchanged.
The threshold 0.45 was set on 081523Bc5 (0.6 did nothing, measured values there 0.51-0.55), so these cells are
now tuning cells for this rule, not test cells. Scores: `dev/results/passby_*.json`, `dev/results/v0.4.0_two_cell_set_rebuilt.json`.
`dev/try_rs.py` now takes parameters (`TRACER_P='{"pass_by": false}'`) and an output name (`TRACER_V`).
Pairs with a human trace for both cells of one image, useful as truth: 081523Bc5/Bc6, 062623Ac10/11/12,
062623Ac6/7/8, 080723Bc4/Bc5, 080723Bc9/Bc10, 070323Ac10/11.

### Second soma and which cell a branch belongs to (2026-12-23): depth adopted, the rest not

Question: can a dimmer second soma be accepted (`auto_core_min` 0.75 -> 0.55)? Alone, no (previous section). The
reason, by eye: once the second soma is found, the arbors are split by path cost only, and where two arbors
overlap that split is wrong (070323Ac11: the tracer's two cells look sensible, but each gets the near half of both
arbors). So the question became how to assign branches.

Measured on six images where both cells have a human trace (`local/pair.py`, not in the repo): the dendrites of the
two cells differ in depth or in brightness in five of them (rank separation, 0.5 = none, 1 = complete):
070323Ac11/Ac10 depth 0.96 brightness 0.89; 062623Ac7/Ac6 depth 0.93; 080723Bc4/Bc5 depth 0.84;
080723Bc10/Bc9 brightness 0.86; 062623Ac11/Ac10 brightness 0.84; 081523Bc5/Bc6 neither (0.54, 0.56).

Built: `cell_signatures` + a second `_dijkstra` (only when at least two somata are found). From the first
assignment each cell gets a plane through its dendrites (>15 um from the somata) with a robust spread; in the
second run a path of that cell pays up to 1 + 0.5 * min(z-score^2, 9) per voxel away from its own plane, ramped in
between 15 and 30 um from its soma. Brightness was built the same way and tested:

Two-cell set (rebuilt images where available), F1 with `passing_processes` only -> with:

| cell | pass-by only | depth (adopted) | depth x3 weight, 2 rounds | depth + brightness |
|---|---|---|---|---|
| 062623Ac7 | 0.813 | 0.857 | 0.876 | 0.798 |
| 062623Ac6 | 0.788 | 0.820 | 0.910 | 0.780 |
| 082323Ac1 | 0.650 | 0.676 | 0.633 | 0.691 |
| 081523Bc5 | 0.849 | 0.852 | 0.840 | 0.799 |
| 081523Bc6 | 0.580 | 0.579 | 0.588 | 0.293 |
| 080723Bc4 | 0.762 | 0.758 | 0.746 | 0.656 |
| 062623Ac10 | 0.593 | 0.598 | 0.586 | 0.357 |
| 062623Ac11 | 0.735 | 0.738 | 0.729 | 0.564 |
| 062623Ac12 | 0.963 | 0.956 | 0.935 | 0.962 |

- **Depth, weight 0.5, one round: adopted** (`cell_signatures=True`, `sig_w_z=0.5`). Never worse by more than 0.01
  here; 062623Ac7 is the crossing case of section E.
- Stronger depth helps the 062623Ac6/7 image more and costs 0.01-0.05 elsewhere. Not adopted; worth a proper tune.
- **Brightness: harmful** as built (`sig_w_b=0.0`, code left in). Brightness along a dendrite varies too much, and
  the first assignment it is estimated from is the wrong one.
- **Dimmer second somata with depth assignment: still not adopted.** 083023Ac3 0.22 -> 0.52, but 062623Ac12
  0.96 -> 0.74, 070323Ac11 0.73 -> 0.60, 021820Ac11 (RGC) 0.79 -> 0.59. So the missed second soma is NOT solved.
  What it needs: signatures that do not come from the proximity split (e.g. cluster the candidate branches by
  depth first), and a test for a false soma (082323Ac1, 021820Ac11). Fused somata (080723Bc10) untouched.

All 118 scored cells, old images, no starter, F1 median / mean, v0.4.0 -> pass-by + depth:

| set | n | v0.4.0 | now |
|---|---|---|---|
| tune | 24 | 0.909 / 0.720 | 0.909 / 0.719 |
| rtune | 12 | 0.939 / 0.895 | 0.939 / 0.895 |
| test | 20 | 0.868 / 0.816 | 0.868 / 0.816 |
| rtest | 12 | 0.822 / 0.759 | 0.828 / 0.761 |
| newac | 30 | 0.808 / 0.704 | 0.808 / 0.721 |
| newrgc | 20 | 0.888 / 0.827 | 0.887 / 0.826 |

Only images with two or more found somata can change (18 of 118). Against pass-by only: 062623Ac7 +0.04,
082323Ac1 +0.03, 012820Ac5 +0.02, 081523Bc6 +0.02, 021820Ac2 +0.01, 012820Ac2 -0.01, 100522Ac4 0.35 -> 0.28.
Scores: `dev/results/passby_depth_no_starter_old_images.json`, `dev/results/depth*_two_cell_set_rebuilt.json`.
Time: one more shortest-path run on multi-soma images only.

What Greg asked for: it must work on amacrine cells **and** RGCs without breaking either; aim for good-quality images, not poor fills; trace every filled cell
in an image separately; axon as its own class; proper SWC with radii; save examples where the automatic trace beats the human one.
Unpublished example images may go in the repo (Greg, 2026-12-22).

A GPU is not used by the current method. More CPU cores help (`TRACER_JOBS`). A GPU would only matter for a new approach, such as a 3D segmentation
network trained on the ~350 human traces, which could be compared with these numbers.

## A. What it does now

`python auto_dendrite.py IMAGE.tif` is enough. No starter, no parameters. For every filled cell it writes
- `<cell>_auto.swc`: one tree, root = soma, types 1 soma / 2 axon / 3 dendrite, um, a radius at every point
- `<cell>_auto.traces`: the same tree for SNT
(`_cell1`, `_cell2`, ... if there are several cells). Voxel size is read from the TIFF; if it is incomplete, the program stops and asks for `--spacing`.

A hand-drawn `starter.traces` still works as before and is a little more accurate (section D).
Examples: `docs/figures/`.

**Correction to v0.3.0:** that version drew two or three parallel lines along bright processes. Its total length was 2.2-2.3x the human length, and
its precision was flattered because correct branches were counted several times. Do not use lengths from v0.3.0. Fixed here.

**Before merging to main:** c1-c5 were still not in the repo. Run them (`--engine classic` and default) and compare with section 4 below.

## B. How it works (`adaptive_engine.py`)

1. `flatten_background`, `ridge`, threshold per image: as in v0.3 (thin-line filter, no fixed intensities).
2. `find_cells`: bright bodies thicker than a dendrite. Filled soma = at least 75% of the brightest one and not elongated (> 4 = pipette).
3. `_dijkstra` from the surface of all somata at once; `_cover` makes a generous candidate tree; `predict` (small network, weights unchanged
   since v0.3.0) scores ~8 um pieces; `_best_subtree` picks the best connected set.
4. `one_line_per_process`: longest branches first. Any part of a branch running inside an accepted process (measured width + 0.6 um) is dropped and
   the rest is re-attached to that process.
5. `arbor_height`: height relative to the soma after removing the tilt of the arbor.
   - `find_axon`: starts near the soma, leaves the image, long, straight, hardly branched, at or above soma level, above the arbor from the start.
   - `doubtful_at_soma_level`: other branches at soma level, away from the soma, need stronger evidence. (Most false RGC branches were there.)
6. Radius: half width at half height across the process in the image plane (`half_width`), then `true_radius` corrects for blur by simulating
   cylinders at the voxel size of the image.

## C. Radius: what to trust

- Simulated dendrites: mean error 7-13% above the resolution limit; 1.5-3 um radii come out 5-20% too small.
- **Below ~0.45-0.7 um (stated in each SWC header) radii are not resolved.** Values there are guesses between 0.15 um and the limit. Many distal dendrites are in this range.
- The blur is not measured with beads. It is inferred by assuming the thinnest processes in the image have ~0.15 um radius. A measured PSF would be better.
- Tried and rejected: using brightness to size thin dendrites. In 12 real cells it did not correlate with width (r about 0), so dye is not uniform enough.
- There is no ground truth for radius in the human traces. Radii of real cells were not validated.

## D. Test

Same images and scoring as v0.3 (3 um tolerance; soma excluded; dendrites only for precision), but read back from the SWC files, and the human trace is
smoothed like ours, because voxel zigzag alone adds 10-20% to its length. "Good image" = at least 90% of the human trace visible above background.

| median F1 | cells | no starter | hand-type starter | length vs human (no starter) |
|---|---|---|---|---|
| amacrine, good images | 15 | 0.89 | 0.91 | 0.96 |
| amacrine, all | 20 | 0.87 | 0.88 | 0.96 |
| RGC, good images | 9 | 0.84 | 0.90 | 0.93 |
| RGC, all | 12 | 0.82 | 0.84 | 0.93 |
| tuning cells, good (18 amacrine / 11 RGC) | 29 | 0.93 / 0.94 | 0.93 / 0.95 | 0.88 / 0.88 |

"Length vs human" compares only the parts both traces have. All 68 images ran without a starter and gave structurally valid SWC files.

**These "test" cells are no longer truly unseen.** They have been scored several times, and looking at their overlays suggested the soma-level rule, the
axon rule and the many-cells rule (parameters were set on tuning cells, except the axon limits, which were also adjusted on test RGCs).
A fresh test needs new cells: ~230 amacrine cells and ~57 single-channel RGCs on the server have never been used (the server was offline on 12-22).

Axon, judged by eye: found in 7 RGCs where it is clearly visible (070320Ac12, 012120Ac11, 040419Ac3, 033116Ac2, 061417Bc3, 081716Bc2, 032615Bc6).
Missed in 041619Ac1 (broken up at a mosaic edge) and 083019Ac1 (turns back inside the image). False axon in 2 of 44 amacrine cells (112624Ac2, 060525Ac4):
for amacrine cells use `PARAMS = {'find_axon': False}`.

| type | cell | visible | P | R | F1 no starter | length ratio | cells | axon um | F1 with starter | time / RAM |
|---|---|---|---|---|---|---|---|---|---|---|
| amacrine | 021926Ac3 | 1.00 | 0.46 | 0.92 | 0.62 | 1.05 | 1 | 0 | 0.83 | 15 s / 1.3 GB |
| amacrine | 102825Ac2 | 1.00 | 0.84 | 0.90 | 0.87 | 1.08 | 1 | 0 | 0.88 | 35 s / 3.5 GB |
| amacrine | 090122Ac1 | 0.99 | 0.91 | 0.95 | 0.93 | 0.97 | 1 | 0 | 0.95 | 19 s / 1.2 GB |
| amacrine | 071924Ac4 | 0.99 | 0.97 | 0.94 | 0.96 | 0.95 | 1 | 0 | 0.95 | 16 s / 1.1 GB |
| amacrine | 021025Ac2 | 0.99 | 0.98 | 0.92 | 0.95 | 0.91 | 1 | 0 | 0.95 | 16 s / 1.1 GB |
| amacrine | 070323Ac11 | 0.99 | 0.69 | 0.66 | 0.68 | 0.73 | 2 | 0 | 0.74 | 41 s / 3.3 GB |
| amacrine | 011726Ac2 | 0.99 | 0.85 | 0.83 | 0.84 | 1.02 | 1 | 0 | 0.81 | 6 s / 0.6 GB |
| amacrine | 050526Ac2 | 0.99 | 0.85 | 0.93 | 0.89 | 1.05 | 1 | 0 | 0.91 | 13 s / 1.0 GB |
| amacrine | 042726Ac5 | 0.98 | 0.94 | 0.93 | 0.94 | 0.91 | 1 | 0 | 0.95 | 7 s / 0.7 GB |
| amacrine | 062723Ac3 | 0.98 | 0.92 | 0.96 | 0.94 | 0.93 | 1 | 0 | 0.96 | 17 s / 1.1 GB |
| amacrine | 121224Bc2 | 0.97 | 0.96 | 0.85 | 0.90 | 0.82 | 1 | 0 | 0.92 | 25 s / 1.6 GB |
| amacrine | 091322Ac5 | 0.97 | 0.93 | 0.87 | 0.90 | 0.95 | 1 | 0 | 0.91 | 21 s / 1.3 GB |
| amacrine | 060525Ac4 | 0.94 | 0.88 | 0.76 | 0.82 | 0.96 | 1 | 82 | 0.77 | 43 s / 2.1 GB |
| amacrine | 080723Bc10 | 0.94 | 0.73 | 0.83 | 0.78 | 0.98 | 1 | 0 | 0.83 | 76 s / 3.8 GB |
| amacrine | 111722Ac2 | 0.92 | 0.78 | 0.98 | 0.87 | 1.15 | 1 | 0 | 0.89 | 77 s / 3.5 GB |
| amacrine | 072825Ac4 | 0.89 | 0.89 | 0.82 | 0.86 | 0.98 | 1 | 0 | 0.86 | 43 s / 1.9 GB |
| amacrine | 092222Ac2 | 0.84 | 0.49 | 0.93 | 0.64 | 1.02 | 1 | 0 | 0.74 | 71 s / 3.1 GB |
| amacrine | 111822Ac4 | 0.71 | 0.96 | 0.86 | 0.91 | 0.89 | 2 | 0 | 0.88 | 111 s / 6.0 GB |
| amacrine | 082224Bc4 | 0.69 | 0.81 | 0.62 | 0.70 | 0.86 | 1 | 0 | 0.60 | 23 s / 1.3 GB |
| amacrine | 083023Ac3 | 0.20 | 0.22 | 0.78 | 0.34 | 0.96 | 1 | 0 | 0.52 | 113 s / 4.9 GB |
| RGC | 032615Bc6 | 1.00 | 0.97 | 0.94 | 0.95 | 0.91 | 1 | 237 | 0.97 | 27 s / 1.9 GB |
| RGC | 062017Ac4 | 1.00 | 0.85 | 0.83 | 0.84 | 0.93 | 1 | 0 | 0.84 | 35 s / 2.0 GB |
| RGC | 050818Bc6 | 0.99 | 0.93 | 0.97 | 0.95 | 0.97 | 1 | 0 | 0.95 | 12 s / 0.8 GB |
| RGC | 081716Bc2 | 0.99 | 0.97 | 0.87 | 0.92 | 0.82 | 1 | 146 | 0.90 | 22 s / 1.8 GB |
| RGC | 061417Bc3 | 0.99 | 0.69 | 0.97 | 0.81 | 0.95 | 1 | 111 | 0.92 | 25 s / 1.4 GB |
| RGC | 021820Ac2 | 0.99 | 0.67 | 0.91 | 0.77 | 0.93 | 2 | 0 | 0.76 | 64 s / 2.5 GB |
| RGC | 081121Ac2 | 0.99 | 0.90 | 0.91 | 0.91 | 0.99 | 1 | 0 | 0.91 | 30 s / 1.8 GB |
| RGC | 012820Ac5 | 0.99 | 0.76 | 0.86 | 0.81 | 0.91 | 2 | 0 | 0.66 | 24 s / 1.4 GB |
| RGC | 061617Ac2 | 0.96 | 0.84 | 0.83 | 0.84 | 0.97 | 2 | 0 | 0.85 | 68 s / 3.8 GB |
| RGC | 083019Ac1 | 0.90 | 0.40 | 0.66 | 0.50 | 1.03 | 1 | 0 | 0.51 | 40 s / 2.4 GB |
| RGC | 041619Ac1 | 0.86 | 0.66 | 0.93 | 0.77 | 0.98 | 1 | 0 | - | 62 s / 2.7 GB |
| RGC | 052220Ac28 | 0.10 | 0.06 | 0.05 | 0.05 | 0.82 | 1 | 0 | 0.01 | 44 s / 3.1 GB |

- 052220Ac28: the human trace is shifted in depth; it cannot be scored. 041619Ac1 with starter: my derived starter misses the primaries.
- 083019Ac1, 021926Ac3, 092222Ac2 and 083023Ac3 are the weak ones: a depth offset, speckled tissue, a second cell or noise.

## E. Known problems, by priority

1. **c1-c5 not run**, and no fresh test cells (see D).
2. **Crossings between cells**: beyond a crossing a branch can go to the wrong cell (e.g. 062623Ac7). Only path cost counts, not direction. Eyewire II skeletons
   (huggingface.co/datasets/eulerlab/eyewire2-data) could be rendered into two-cell images with known truth.
3. **Flat RGC stacks** (arbor < ~3 um below the soma, e.g. 061417Bc3) cannot use the soma-level rule. False branches remain; a starter helps (F1 0.81 -> 0.9).
4. **Pipette attached to the soma** can be traced as a short stub (033116Ac2, inside the axon label).
5. **Images full of labelled cells** (021924Ac3): the wrong soma may be chosen. Use a starter.
6. A cell whose soma is outside the image is joined to the nearest traced cell (012120Ac11).
7. RAM up to 6 GB for large mosaics.

Tried without benefit, so not included: retraining the network on starter-free candidates with neighbours and axons excluded (tie), matching the brightness reference
to hand starters (no change), cutting steep climbs in depth (loses real dendrite).

## F. To continue

See "Start here" at the top and `dev/README.md`. Recorded scores: `dev/results/`.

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
