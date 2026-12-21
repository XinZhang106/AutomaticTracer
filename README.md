#### What is this
Auto_dendrite: A vibe coded automatic tracing program in python by Claude Opus 5.5, currently only available for tracing dendritic arbor of RGC, with a small input of manual tracing for starting (excluded axons, soma + primary dendrites as starter). The program will finish the rest of the tracing locally, no further AI usage needed. 

#### Set up/Requirement 
**Python env**
In a conda/python environment, install the listed librariesI:
1. numpy>=1.24          # [2.5.3]
2. scipy>=1.10          # [1.18.1]  ndimage, spatial
3. scikit-image>=0.21   # [0.26.0]  3D skeletonize
4. tifffile>=2023.1     # [2026.9.20]
5. numba>=0.58          # [0.68.1]  geodesic kernel; must match your numpy version

**ImageJ**
In addition to conda environment, you will need to have ImageJ and able to run Neuroanatomy-SNT plug-in of the ImageJ.

#### Hardware
Your RAM should be larger than the size the single-channel image you want to trace

#### Data requirement
- A single channel 3d confocal image (format: tif) of a RGC in flat-mounted retina, with only 1 cell in the image.
- Cell should be in reasonably good-shape and filled with fluorescent molecules in the whole dendritic arborization. The more degenerated cell is, the less accurate the program will be. 

#### Input/Output pipeline -- How to use it
1. In a folder *Your_path/c1*, save a single channel .tif image *c1_cell.tif*
2. Using ImageJ SNT plug in, finish the tasks below:
	1. Trace all axons in this image, and label them as '*axon*', using the **Path Manager -> Tag ->Type**
	2. Across the soma body, draw a line, label it as '*Soma*'
	3. Trace **all** primary dendrites (doesn't have to complete), and label them as either *(basal) dendrite* or *apical dendrite*
	4. To increase the quality, also trace secondary dendrites that originate from a location near soma (the program is set to avoid soma/axon, which need manual input). Save the traces as 'starter.traces'.
  5. Change the **CELL_FOLDER** parameter at the end of auto_dendrite.py to the path you have your image.
Estimated run time: ~ 1 minute for 1 image on my laptop (will depend on image size and individual hardware).

Example picture of the starter traces in the SNT path manager
<img width="370" height="741" alt="image" src="https://github.com/user-attachments/assets/fd3a5410-eae9-481a-a0de-fa97fc63e3a3" />

Example picture of the image with starter trace
<img width="1152" height="1152" alt="image" src="https://github.com/user-attachments/assets/ed493fcf-37e8-44f9-a2b1-5db12eedccba" />

Result
<img width="1152" height="1152" alt="image" src="https://github.com/user-attachments/assets/e68c711e-4a99-49e5-87d1-a68d69dbfaca" />

#### Plans
- Better user interface
- Batch running
- Better performance at dealing soma or axon-crossing dendrites
