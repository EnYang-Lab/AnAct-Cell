"""
Copyright © 2026 AndrejLozevski
"""

from pathlib import Path
from suite2p.run_s2p import default_ops

DEFAULT_PATH      = Path.cwd()
DEFAULT_REG_PATH  = Path.cwd() / 'reg_files'
DEFAULT_TEMP_PATH = Path('/tmp/anact-cell')

DEFAULT_TEMP_FILE       = '__raw_movie.dat'
RASTERIZED_HEATMAP_FILE = '__rasterized_intensity_heatmap.png'
POTENTIAL_MASKS_FILE    = '__potential_masks.tif'
SELECTED_MASK_FILE      = '__selected_mask.tif'
REF_IMG_FILE            = '__ref_img.tif'
DEFAULT_OUTPUT_FILE     = 'anact_cell_data.h5'
DEFAULT_PARAMS_FILE     = 'anact_cell_params.pkl'

TIF_2D = {'imagej': True, 'metadata': {'axes': 'YX'}}
TIF_3D = {'imagej': True, 'metadata': {'axes': 'ZYX'}}
TIF_4D = {'imagej': True, 'metadata': {'axes': 'TZYX'}}

class _EXTS:
    HDF5 = 'hdf5'
    TIFF = 'tiff'
    TIF  = 'tif'
    NPY  = 'npy'
    DAT  = 'dat'
    H5   = 'h5'

    def list(self):
        return self.HDF5, self.TIF, self.NPY, self.DAT, self.H5
EXTS = _EXTS()

class _LABELS:
    NUCLEI    = 'nuclei'
    CYTOSOLIC = 'cytosolic'
    def list(self):
        return self.NUCLEI, self.CYTOSOLIC
LABELS = _LABELS()

class _DTYPES:
    FLOAT32 = 'float32'
    UINT16  = 'uint16'
    INT16   = 'int16'
    UINT8   = 'uint8'
    def list(self):
        return self.FLOAT32, self.UINT16, self.INT16, self.UINT8
DTYPES = _DTYPES()

class _MICROSCOPES:
    TWO_PHOTON = 'two-photon'
    ONE_PHOTON = 'one-photon'
    def list(self):
        return self.TWO_PHOTON, self.ONE_PHOTON
MICROSCOPES = _MICROSCOPES()

class _ANATOMY_METHODS:
    CELLPOSE = 'cellpose'
    TOPSEG   = 'topseg'
    def list(self):
        return self.CELLPOSE, self.TOPSEG
ANATOMY_METHODS = _ANATOMY_METHODS()

class _ANATOMICAL_IMG_TYPES:
    REF_IMG  = 'ref_img'
    MEAN_IMG = 'mean_img'
    def list(self):
        return self.REF_IMG, self.MEAN_IMG
ANATOMICAL_IMG_TYPES = _ANATOMICAL_IMG_TYPES()

class _REGISTRATION_TYPES:
    ANTS = 'ants'
    PXC  = 'pxc'
    def list(self):
        return self.ANTS, self.PXC
REGISTRATION_TYPES = _REGISTRATION_TYPES()

S2P_OPS = default_ops()

