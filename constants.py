
RASTERIZED_HEATMAP_FILE = '__rasterized_intensity_heatmap.png'
POTEHTIAL_MASKS_FILE    = '__potential_masks.tif'
SELECTED_MASK_FILE      = '__selected_mask.tif'

TIF_2D = {'imagej': True, 'metadata': {'axes': 'YX'}}
TIF_3D = {'imagej': True, 'metadata': {'axes': 'ZYX'}}
TIF_4D = {'imagej': True, 'metadata': {'axes': 'TZYX'}}

class EXTS:
    HDF5 = 'hdf5'
    TIF  = 'tif'
    NPY  = 'npy'
    DAT  = 'dat'
    H5   = 'h5'

class LABELS:
    NUCLEI    = 'nuclei'
    CYTOSOLIC = 'cytosolic'

class DTYPES:
    FLOAT32 = 'float32'
    UINT16  = 'uint16'
    INT16   = 'int16'
    UINT8   = 'uint8'

class MICROSCOPES:
    TWO_PHOTON = 'two-photon'
    ONE_PHOTON = 'one-photon'

