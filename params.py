import numpy as np

from pathlib import Path
from types import SimpleNamespace
from .constants import EXTS, LABELS, DTYPES, MICROSCOPES, OPS, DEFAULT_PATH, TEMP_DATA_FILE, DEFAULT_OUTPUT_FILE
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
class PreprocessingParams:
    steps:      list[int]
    thresholds: list[float]
    mask_step:  float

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
class Params:
    input_dir:   Path | str
    output_dir:  Path | str
    temp_dir:    Path | str
    temp_file:   str
    output_file: str

    filetype:   str
    data_key:   str
    data_dtype: str
    data_shape: Shape
    microscope: str

    b_size:    int
    n_workers: int

    skip_completed:     bool
    registered:         bool
    preprocessed:       bool
    anatomy_segmented:  bool
    activity_segmented: bool
    cells_filtered:     bool
    cells_fused:        bool

    registration:  RegistrationParams
    preprocessing: PreprocessingParams
    activity:      dict 
    anatomy:       dict
    filtering:     dict
    fusion:        dict

    min_size: int
    roi_mask: np.ndarray

    ref_img: np.ndarray | None

    def summarize(self):
        log.info("  Input data directory: '%s'", self.input_dir)
        log.info("  Output data directory: '%s'", self.output_dir)
        log.info("  Temporary data directory: '%s'", self.temp_dir)
        log.info("  Data shape (Lt, Lz, Ly, Lx): (%s, %s, %s, %s)", *self.shape.unpack())
        log.info("  Data resolution (fps, Rz, Ry, Rx): (%s, %s, %s, %s)", *self.resolution.unpack())
        log.info("  Microscopy type: '%s'", self.microscope)
        log.info("  Anatomical segmentation method: '%s'", self.anatomy.method)
        return

####################################################################################################

default_preprocessing_params = PreprocessingParams(
    steps      = [10000, 2500, 1000, 500, 250, 100],
    thresholds = [1, 2, 3],
    mask_step  = 0.1,
)

default_filtering_params = FilteringParams(
    force_anatomy_mask  = False,
    force_activity_mask = False,

    anatomy_filtering  = True,
    activity_filtering = True,
    check_convexity    = False,

    kernel_width             = 11,
    normalization_percentile = (1, 99),
    anatomy_weights:         = (0.8, 0.2),
    anatomy_percentile       = 55,

    voxels_range   = (50, 500),
    diameter_range = (8, 28),
    min_roundness  = 0.3,
    min_convexity  = 0.3,

    anatomy_passthrough_ids = []
)


default_params = Params(
    input_dir   = DEFAULT_PATH,
    output_dir  = DEFAULT_PATH,
    temp_dir    = DEFAULT_PATH,
    temp_file   = DEFAULT_TEMP_FILE,
    output_file = DEFAULT_OUTPUT_FILE,

    filetype   = EXTS.H5,
    data_key   = 'data',
    data_dtype = DTYPES.UINT16,
    data_shape = Shape(0, 0, 0, 0),
    data_resolution = Resolution(1.0, 1.0, 1.0, 1.0),
    microscope = MICROSCOPES.TWO_PHOTON,

    label_type = LABELS.NUCLEI,

    b_size    = 1000,
    n_workers = 8,

    skip_completed     = True,
    registered         = False,
    preprocessed       = False,
    anatomy_segmented  = False,
    activity_segmented = False,
    rois_filtered      = False,
    rois_fused         = False,

    registration  = default_registration_params,
    preprocessing = default_preprocessing_params,
    activity      =  
    anatomy       = 
    filtering     = 
    fusion        = 

    min_size = 5,
    roi_mask = np.array([
        [0, 1, 1, 1, 0],
        [1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1],
        [0, 1, 1, 1, 0]
    ]),
    
    ref_img = None
)

