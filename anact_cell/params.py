"""
Copyright © 2026 AndrejLozevski
"""

import logging

import h5py as hp
import numpy as np

from pathlib import Path
from copy import copy, deepcopy
from dask.distributed import Client

from .utils import circle_mask, prep_dir
from .constants import EXTS, LABELS, DTYPES, MICROSCOPES, S2P_OPS, DEFAULT_PATH, DEFAULT_REG_PATH, DEFAULT_TEMP_PATH, DEFAULT_TEMP_FILE, DEFAULT_OUTPUT_FILE, DEFAULT_PARAMS_FILE, ANATOMY_METHODS, ANATOMICAL_IMG_TYPES, REGISTRATION_TYPES
from dataclasses import dataclass

log = logging.getLogger(__name__)


@dataclass
class Shape:
    Lt: int
    Lz: int
    Ly: int
    Lx: int

    def unpack(self):
        return self.Lt, self.Lz, self.Ly, self.Lx

    def set(self, Lt, Lz, Ly, Lx):
        self.Lt = Lt
        self.Lz = Lz
        self.Ly = Ly
        self.Lx = Lx
        return

@dataclass
class Resolution:
    fps: float
    Rz:  float
    Ry:  float
    Rx:  float

    def unpack(self):
        return self.fps, self.Rz, self.Ry, self.Rx

    def set(self, fps, Rz, Ry, Rx):
        self.fps = fps
        self.Rz = Rz
        self.Ry = Ry
        self.Rx = Rx
        return

@dataclass
class ThresholdingParams:
    steps:      tuple
    thresholds: tuple
    mask_step:  float

@dataclass
class LowPassParams:
    coef:  float
    sigma: float

@dataclass
class DeconvolveParams:
    psf:                np.ndarray | None
    size:               int
    niter:              int
    wavelength:         float
    numerical_aperture: float
    psf_ops:            dict
    source:             str | None

@dataclass
class ContrastParams:
    size:        int
    nbins:       int
    limit:       float
    percentiles: tuple[float, float]

@dataclass
class RegistrationParams:
    registration_type:  str
    registration_level: str
    planes_pad:         int
    ops_ants:           dict
    ops_s2p:            dict

@dataclass
class PreprocessingParams:
    thresholding: ThresholdingParams
    low_pass:     LowPassParams
    deconvolve:   DeconvolveParams
    contrast:     ContrastParams

@dataclass
class AnatomyParams:
    method:     str
    diameter:   float
    min_size:   int
    blur_sigma: float
    roi_mask:   np.ndarray | None
    s2p_ops:    dict | None

@dataclass
class FilteringParams:
    force_activity_mask: bool
    force_anatomy_mask:  bool

    anatomy_filtering:  bool
    activity_filtering: bool
    check_convexity:    bool

    kernel_width:             int
    normalization_percentile: tuple[float, float]
    anatomy_weights:          tuple[float, float]
    anatomy_percentile:       float

    voxels_range:    tuple[int, int]
    diameter_range:  tuple[float, float]
    min_roundness:   float
    min_convexity:   float

    anatomy_passthrough_ids: list[int]
    anatomical_img:          str

@dataclass
class DaskParams:
    client:             Client | None
    address:            str    | None
    n_workers:          int
    n_cores_per_worker: int
    memory_limit:       str
    cluster_type:       str

    def init_client(self):
        if self.client is None:
            if self.address is not None:
                address = self.address if 'tcp://' in self.address else f'tcp://{address}'
                self.client = Client(address)
            else:
                self.client = Client(
                    n_workers=self.n_workers,
                    threads_per_worker=self.n_cores_per_worker,
                    memory_limit=self.memory_limit
                )
        return

    def close_client(self):
        if not self.client is None:
            self.client.close()
            self.client = None
        return

@dataclass
class Params:
    input_dir:   Path
    output_dir:  Path
    reg_dir:     Path
    temp_dir:    Path
    temp_file:   str
    output_file: str
    params_file: str

    filetype:   str
    data_key:   str
    reg_key:    str
    data_dtype: str
    shape:      Shape
    resolution: Resolution

    microscope: str
    label_type: str
    tuning:     bool

    dask:      DaskParams
    b_size:    int

    skip_completed:     bool
    registered:         bool
    preprocessed:       bool
    anatomy_segmented:  bool
    activity_segmented: bool
    cells_filtered:     bool
    cells_fused:        bool

    registration:  RegistrationParams
    preprocessing: PreprocessingParams
    anatomy:       AnatomyParams
    activity:      dict 
    filtering:     FilteringParams

    ref_img:  np.ndarray | None
    mean_img: np.ndarray | None
    mask_img: np.ndarray | None

    def __post_init__(self):
        for key in ('registration', 'preprocessing', 'anatomy', 'activity', 'filtering'):
            setattr(self, key, deepcopy(getattr(self, key)))
        self.dask = copy(self.dask)
        return

    def validate(self):
        self.input_dir  = prep_dir(self.input_dir,  False)
        self.temp_dir   = prep_dir(self.temp_dir,   True)
        self.reg_dir    = prep_dir(self.reg_dir,    True)
        self.output_dir = prep_dir(self.output_dir, True)

        if self.filetype not in EXTS.list():
            log.warning("Input data filetype '%s' not recognized. Unexpected behavior may occur", self.filetype)

        if self.data_dtype not in DTYPES.list():
            log.warning("Input data dtype '%s' not recognized. Unexpected behavior may occur", self.data_dtype)

        if self.label_type not in LABELS.list():
            log.error("Fluorescent labeling option '%s' not recognized", self.label_type)
            raise ValueError

        if self.microscope not in MICROSCOPES.list():
            log.error("Microscopy type '%s' not recognized", self.microscope)
            raise ValueError

        if self.registration.registration_type not in REGISTRATION_TYPES.list():
            log.error("Registration type '%s' not recognized", self.registration.registration_type)
            raise ValueError

        if self.anatomy.method not in ANATOMY_METHODS.list():
            log.error("Anatomy method '%s' not recognized", self.anatomy.method)
            raise ValueError

        if self.filtering.anatomical_img not in ANATOMICAL_IMG_TYPES.list():
            log.error("Anatomical image type '%s' not recognized", self.filtering.anatomical_img)
            raise ValueError

        if isinstance(self.preprocessing.deconvolve.psf, np.ndarray):
            if not all(dim % 2 == 1 for dim in self.preprocessing.deconvolve.psf.shape):
                log.error("PSF cannot have a width of even size")
                raise ValueError

            if not self.preprocessing.deconvolve.psf.ndim in [2, 3]:
                log.error("PSFs of dimension %s are not currently supported", self.preprocessing.deconvolve.psf.ndim)
                raise ValueError
            
        if not self.preprocessing.deconvolve.size % 2 == 1:
            log.error("PSF size must be an odd integer")
            raise ValueError
        return

    def summarize(self):
        log.info("  Input data directory: '%s'", self.input_dir)
        log.info("  Output data directory: '%s'", self.output_dir)
        log.info("  Temporary data directory: '%s'", self.temp_dir)
        log.info("  Data shape (Lt, Lz, Ly, Lx): (%s, %s, %s, %s)", *self.shape.unpack())
        log.info("  Data resolution (fps, Rz, Ry, Rx): (%s, %s, %s, %s)", *self.resolution.unpack())
        log.info("  Microscopy type: '%s'", self.microscope)
        log.info("  Anatomical segmentation method: '%s'", self.anatomy.method)
        return

    def preset_tuning(self):
        if not self.tuning:
            return

        if self.anatomy.method == ANATOMY_METHODS.TOPSEG:
            self.anatomy.min_size = int(self.anatomy.diameter**2 // 2)
            ops = self.anatomy.s2p_ops
            ops['roidetect'] = False
            if self.anatomy.roi_mask is None:
                d = round(self.anatomy.diameter)
                d = d + 1 if d % 2 == 0 else d
                self.anatomy.roi_mask = circle_mask(int(d))
        elif self.anatomy.method == ANATOMY_METHODS.CELLPOSE:
            ops = self.anatomy.s2p_ops
            ops['anatomical_only'] = 2
            ops['sparse_mode'] = False
            ops['diameter'] = self.anatomy.diameter
            ops['cellprob_threshold'] = -8
            ops['flow_threshold'] = -4
            ops['pretrained_model'] = 'cpsam'
        return

####################################################################################################


default_registration_params = RegistrationParams(
    registration_type  = REGISTRATION_TYPES.ANTS,
    registration_level = 'high',
    planes_pad         = 6,
    ops_ants           = {},
    ops_s2p            = {}
)

default_thresholding_params = ThresholdingParams(
    steps      = [10000, 2500, 1000, 500, 250, 100],
    thresholds = [1, 2, 3],
    mask_step  = 0.1,
)

default_low_pass_params = LowPassParams(
    coef  = 1.0,
    sigma = 3.0
)

default_deconvolve_params = DeconvolveParams(
    psf                = None,
    size               = 31,
    niter              = 15,
    wavelength         = 0.510,
    numerical_aperture = 0.80,
    psf_ops            = {},
    source             = None
)

default_contrast_params = ContrastParams(
    size        = 64,
    nbins       = 256,
    limit       = 0.0075,
    percentiles = (1.0, 99.95)
)

default_preprocessing_params = PreprocessingParams(
    thresholding = default_thresholding_params,
    low_pass     = default_low_pass_params,
    deconvolve   = default_deconvolve_params,
    contrast     = default_contrast_params,
)

default_filtering_params = FilteringParams(
    force_anatomy_mask  = False,
    force_activity_mask = False,

    anatomy_filtering  = True,
    activity_filtering = True,
    check_convexity    = False,

    kernel_width             = 11,
    normalization_percentile = (1, 99),
    anatomy_weights          = (0.8, 0.2),
    anatomy_percentile       = 55,

    voxels_range   = (50, 500),
    diameter_range = (8, 28),
    min_roundness  = 0.3,
    min_convexity  = 0.3,

    anatomy_passthrough_ids = [],
    anatomical_img          = ANATOMICAL_IMG_TYPES.REF_IMG
)

default_activity_params = {
    'detrending':   'robust',
    'thr_mask':     0.75,
    'ds':           1
}

default_anatomy_params = AnatomyParams(
    method     = ANATOMY_METHODS.CELLPOSE,
    diameter   = 5,
    min_size   = 5,
    blur_sigma = 0.0,
    roi_mask   = None,
    s2p_ops    = S2P_OPS
)

default_dask_params = DaskParams(
    client             = None,
    address            = None,
    n_workers          = 64,
    n_cores_per_worker = 2,
    memory_limit       = '8GB',
    cluster_type       = 'local'
)

default_params = Params(
    input_dir   = DEFAULT_PATH,
    output_dir  = DEFAULT_PATH,
    reg_dir     = DEFAULT_REG_PATH,
    temp_dir    = DEFAULT_TEMP_PATH,
    temp_file   = DEFAULT_TEMP_FILE,
    output_file = DEFAULT_OUTPUT_FILE,
    params_file = DEFAULT_PARAMS_FILE,

    filetype   = EXTS.H5,
    data_key   = 'data',
    data_dtype = DTYPES.UINT16,
    reg_key    = 'volume',
    shape      = Shape(0, 0, 0, 0),
    resolution = Resolution(1.0, 1.0, 0.406, 0.406),

    microscope = MICROSCOPES.TWO_PHOTON,
    label_type = LABELS.NUCLEI,

    dask   = default_dask_params,
    b_size = 1000,

    tuning         = True,
    skip_completed = True,

    registered         = False,
    preprocessed       = False,
    anatomy_segmented  = False,
    activity_segmented = False,
    cells_filtered     = False,
    cells_fused        = False,

    registration  = default_registration_params,
    preprocessing = default_preprocessing_params,
    anatomy       = default_anatomy_params,
    activity      = default_activity_params,
    filtering     = default_filtering_params,

    ref_img        = None,
    mean_img       = None,
    mask_img       = None
)

def get_default_params() -> Params:
    return deepcopy(default_params)

