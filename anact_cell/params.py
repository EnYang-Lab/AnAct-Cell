import numpy as np
import psfmodels as pm

from pathlib import Path
from types import SimpleNamespace
from dask.distributed import Client

from .utils import circle_mask
from .constants import EXTS, LABELS, DTYPES, MICROSCOPES, S2P_OPS, DEFAULT_PATH, DEFAULT_TEMP_PATH, DEFAULT_TEMP_FILE, DEFAULT_OUTPUT_FILE, ANATOMY_METHODS, ANATOMICAL_IMG_TYPES
from dataclasses import dataclass


@dataclass
class Shape:
    Lt: int
    Lz: int
    Ly: int
    Lx: int

    def unpack(self):
        return self.Lt, self.Lz, self.Ly, self.Lx

@dataclass
class Resolution:
    fps: float
    Rz:  float
    Ry:  float
    Rx:  float

    def unpack(self):
        return self.fps, self.Rz, self.Ry, self.Rx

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
    registration: str
    save_volume:  bool
    planes_pad:   int
    ops_ants:     float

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
    roi_mask:   np.ndarray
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

@dataclass
class DaskParams:
    client:             Client | None
    n_workers:          int
    n_cores_per_worker: int
    memory_limit:       str
    cluster_type:       str

    def init_client(self):
        self.client = Client()
        return

@dataclass
class Params:
    input_dir:   Path
    output_dir:  Path
    reg_dir:     Path
    temp_dir:    Path
    temp_file:   str
    output_file: str

    filetype:   str
    data_key:   str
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

    def validate(self):
        if isinstance(self.input_dir, str):
            self.input_dir = Path(self.input_dir)

        if isinstance(self.temp_dir, str):
            self.temp_dir = Path(self.temp_dir)

        if isinstance(self.output_dir, str):
            self.output_dir = Path(self.output_dir)

        if self.client is None:
            log.error("Dask client not initialized")
            raise ValueError

        if self.filetype not in EXTS.list():
            log.warning("Input data filetype '%s' not recognized. Unexpected behavior may occur", self.filetype)

        if self.dtype not in DTYPES.list():
            log.warning("Input data dtype '%s' not recognized. Unexpected behavior may occur", self.dtype)

        if self.label_type not in LABELS.list():
            log.error("Fluorescent labeling option '%s' not recognized", self.labels)
            raise ValueError

        if self.microscope not in MICROSCOPES.list():
            log.error("Microscopy type '%s' not recognized", self.microscope)
            raise ValueError

        if self.anatomy.method not in ANATOMY_METHODS.list():
            log.error("Anatomy method '%s' not recognized", self.anatomy.method)
            raise ValueError

        if self.filtering.anatomical_img not in ANATOMICAL_IMG_TYPES.list():
            log.error("Anatomical image type '%s' not recognized", self.filtering.anatomical_img)
            raise ValueError

        if isinstance(self.preprocessing.psf.psf, np.ndarray):
            if not self.preprocessing.psf.psf.size % 2 == 1:
                log.error("PSF cannot have a width of even size")
                raise ValueError

            if not self.preprocessing.psf.psf.ndim == 2:
                log.error("PSFs of dimension %s are not currently supported", self.preprocessing.psf.psf.ndim)
                raise ValueError
            
        if not self.preprocessing.psf.size % 2 == 1:
            log.error("PSF size must be an odd integer")
            raise ValueError

        return self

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
            return self

        if self.anatomy.method == ANATOMY_METHODS.TOPSEG:
            self.anatomy.min_size = self.anatomy.diameter**2 // 2 
        elif self.anatomy.method == ANATOMY_METHODS.CELLPOSE:
            ops = self.anatomy.s2p_ops
            ops['diameter'] = self.anatomy.diameter
            ops['cellprob_threshold'] = -8
            ops['flow_threshold'] = -4
            ops['pretrained_model'] = 'cpsam'
        return self

####################################################################################################


default_registration_params = RegistrationParams(
    registration = 'high',
    save_volume  = True,
    planes_pad   = 6,
    ops_ants     = {}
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

    anatomy_passthrough_ids = []
)

default_activity_params = {
    'detrending':   'robust',
    'thr_mask':     0.75
}

default_anatomy_params = AnatomyParams(
    method     = ANATOMY_METHODS.CELLPOSE,
    diameter   = 5,
    min_size   = 5,
    blur_sigma = 0.0,
    roi_mask   = circle_mask(5).astype(np.uint8),
    s2p_ops    = S2P_OPS
)

default_dask_params = DaskParams(
    client             = None,
    n_workers          = 64,
    n_cores_per_worker = 2,
    memory_limit       = '8GB',
    cluster_type       = 'local'
)

default_params = Params(
    input_dir   = DEFAULT_PATH,
    output_dir  = DEFAULT_PATH,
    reg_dir     = DEFAULT_PATH,
    temp_dir    = DEFAULT_TEMP_PATH,
    temp_file   = DEFAULT_TEMP_FILE,
    output_file = DEFAULT_OUTPUT_FILE,

    filetype   = EXTS.H5,
    data_key   = 'data',
    data_dtype = DTYPES.UINT16,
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

