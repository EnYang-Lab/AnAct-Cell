from pathlib import Path
from suite2p.run_s2p import default_ops

DEFAULT_PATH = Path('/tmp/anact-cell')

DEFAULT_TEMP_FILE       = '__raw_movie.dat'
RASTERIZED_HEATMAP_FILE = '__rasterized_intensity_heatmap.png'
POTENTIAL_MASKS_FILE    = '__potential_masks.tif'
SELECTED_MASK_FILE      = '__selected_mask.tif'
REF_IMG_FILE            = '__ref_img.tif'

TIF_2D = {'imagej': True, 'metadata': {'axes': 'YX'}}
TIF_3D = {'imagej': True, 'metadata': {'axes': 'ZYX'}}
TIF_4D = {'imagej': True, 'metadata': {'axes': 'TZYX'}}

class _EXTS:
    HDF5 = 'hdf5'
    TIF  = 'tif'
    NPY  = 'npy'
    DAT  = 'dat'
    H5   = 'h5'
EXTS = _EXTS()

class _LABELS:
    NUCLEI    = 'nuclei'
    CYTOSOLIC = 'cytosolic'
LABELS = _LABELS()

class _DTYPES:
    FLOAT32 = 'float32'
    UINT16  = 'uint16'
    INT16   = 'int16'
    UINT8   = 'uint8'
DTYPES = _DTYPES()

class _MICROSCOPES:
    TWO_PHOTON = 'two-photon'
    ONE_PHOTON = 'one-photon'
MICROSCOPES = _MICROSCOPES()

OPS = default_ops()

423 - 157 = 266
----------------
3 - 7 = -4
20 - 50 = -30
400 - 100 = 300
----------------
300 - 30 - 4 = 266






