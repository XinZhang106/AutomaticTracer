# auto_dendrite (prototype v0.4.0)

The "Method" section below describes `--engine classic` (v0.2.1). The default adaptive engine is described in ../HANDOFF.md, part B.

Seeded automatic dendrite tracing for SNT. Input: single-channel z-stack (.tif) + starter .traces.
Output: one tree (.traces) = starter soma + starter dendrites + traced branches. Axons are excluded.

## Install / run
```
conda create -n tracer -c conda-forge python=3.12 numpy scipy scikit-image tifffile numba   # or see requirements.txt
```
- PyCharm / IDE: set CELL_FOLDER (optionally OUT_DIR, PARAMS) at the bottom of auto_dendrite.py, then run the file.
- Command line:
```
python auto_dendrite.py H:\Automatic_tracer\data_sample\c1                 # folder mode
python auto_dendrite.py c1_cell.tif starter.traces [c1_auto.traces] [--manual c1_manual.traces]
options: --out-dir DIR   --params params.json
```
Folder mode needs exactly one .tif and a starter.traces in the folder; a *manual*.traces there is used for scoring.
Output: <cell>_auto.traces next to the image (or in OUT_DIR); an existing file is never overwritten (_2, _3, ...).
First run compiles the numba kernel (~10 s extra). c1 (1024x1024x61) takes ~60-75 s; c4 (1024x1024x128) ~2.7 min / ~4.7 GB RAM.

## Starter conventions
- soma: swctype 1 (one path through the soma)
- axon: swctype 2 (own axon and passing axons; trace the passing ones too)
- dendrite: any other type. The starter must contain ALL primary dendrites (extras are fine);
  they are kept as-is and new branches attach only to them, never to the soma
  (soma_branching=False). The soma body is impassable and tips within 3 um of it are ignored.

## Method
1. Gaussian smoothing (0.35 um), per-slice median background subtraction.
2. Foreground = intensity > T_fg. The tracer can step up to halo_um outside it to cross small gaps.
3. Axon exclusion: bright core (> T_axon) around each axon path, followed in z, made impassable.
4. Geodesic shortest paths (Dijkstra, 26-neighbour, anisotropic) from every soma/starter voxel,
   cost = (I_ref / I)^2.
5. Every skeleton voxel of the reached foreground is traced back to the seeds; the union is the tree.
   Using all skeleton voxels, not just endpoints, recovers dendrite segments that sit between two
   junctions (3D loops/touches), which endpoint-only tracing misses.
6. Re-routing: traced runs > par_len_um lying alongside an axon core are blocked and the geodesic
   is recomputed (4 rounds), so dendrites are not reached by using the axon as a highway.
7. Pruning: subtrees behind dark gaps > gap_max_um are cut, dark tips are stripped, and terminal spurs
   < spur_min_um are removed.
8. Longest-path decomposition into SNT paths attached to the starter paths.

## Change log
- v0.4.0: no starter needed (somata found automatically), one line per process (v0.3.0 drew ~2.2x the real length), axon label, radii, SWC output.
  Median F1 without starter on good images: amacrine 0.89, RGC 0.84. Not yet run on c1-c5.
- v0.3.0: adaptive engine for RGCs and amacrine cells, per-image thresholds, several cells per image, small trained network.
  Held-out median F1 on good images: amacrine 0.91, RGC 0.88 (v0.2.1 on the same cells: 0.00, 0.38). Not yet run on c1-c5.
- v0.2.1: folder mode, IDE config block, run() function, no-overwrite output naming. Tracing unchanged.
- v0.1 (training_notes/first_run): new branches could attach anywhere on the soma ->
  many false branches inside / around the soma body. P 0.944, R 0.952, F1 0.948.
- v0.2 (training_notes/run2_no_soma_branching): no new branches from the soma; soma body
  impassable; tips within 3 um of soma ignored. P 0.945, R 0.946, F1 0.945
  (scores exclude the soma body, so the soma clean-up is not reflected in them).
Known misses: dendrites hugging the axons (blocked with them), and some dim tips.
Known false positives: short side spurs (puncta/varicosities), a few unmanualed fragments.
Parameters are tuned on one cell only.
