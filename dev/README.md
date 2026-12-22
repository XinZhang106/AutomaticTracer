# Development scripts (v0.3, v0.4)

Research code used to build, train and test the adaptive engine. Kept for reproducibility, not polished: paths are hard-coded
to the cloud workspace (`common.py: B` = image root, `/home/claude/...` elsewhere). The released code is in `auto_dendrite/`.

| File | Purpose |
|---|---|
| `split.json` | tuning / held-out cells (`tune`, `test` = amacrine; `rtune`, `rtest` = RGC) |
| `common.py`, `h.py`, `t2.py` | load images and human traces, derive a starter from a human trace, score |
| `core.py`, `multi.py`, `learn.py` | prototype of what became `adaptive_engine.py` (candidates, other somata, features) |
| `build.py` -> `train2.py` -> `fin.py` | make candidate trees, cross-validate, train and export `auto_dendrite_model.json` |
| `sp.py`, `sh.py` | tuning of the spur and depth-blur rules (tuning cells only) |
| `e2e.py` | end-to-end test of the released script through .traces files: `python e2e.py adaptive|classic <split> out.json` |
| `qc.py` | image quality ("visible" fraction) |
| `mc.py`, `axt.py` | several cells per image; axon exclusion |
| `ov.py`, `ovf.py`, `extra.py`, `crop.py` | overlays; places where the automatic trace has more than the human one |

v0.4:

| File | Purpose |
|---|---|
| `e4.py` | **main test**: `python e4.py auto|hand <split,...> out.json` runs the released script and scores the SWC files |
| `swcheck.py` | structural check of SWC files |
| `autot.py`, `ev4.py` | cache starter-free candidates; fast prototype of selection, merging and scoring |
| `post.py`, `dup.py` | parallel-path merging |
| `somafind.py` | finding somata, compared with the human roots |
| `axon.py`, `axd.py`, `axall.py` | axon detection: prototype, diagnosis of one cell, all cells |
| `radtest.py`, `radcheck.py`, `radcal.py` | radius on simulated dendrites; brightness vs width in real cells (rejected) |
| `layer.py`, `layer2.py` | soma-level rule |
| `train4.py`, `iref.py`, `ibias.py`, `vert.py` | experiments that did not help |
| `view4.py`, `fig4.py` | overlays and figures |

`v021n.py` is v0.2.1 with an import fix; `v030.py` holds only the early background step used by `core.py`.
