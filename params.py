import numpy as np

from pathlib import Path
from .constants import EXTS, LABELS, DTYPES, MICROSCOPES, OPS
from dataclasses import dataclass


DEFAULT_PATH = Path('/tmp/anact-cell')

@dataclass
class Shape:
    Lt: int
    Lz: int
    Ly: int
    Lx: int

    def unpack(self):
        return self.Lt, self.Lz, self.Ly, self.Lx

@dataclass
class Params:
    input_dir:  Path | str
    output_dir: Path | str
    temp_dir:   Path | str
    temp_file:  str

    ops: dict,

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
    rois_filtered:      bool
    rois_fused:         bool

    steps:      list[int]
    thresholds: list[float]
    mask_step:  float

    min_size: int
    roi_mask: np.ndarray

    ref_img: np.ndarray | None

params = Params(
    input_dir  = DEFAULT_PATH,
    output_dir = DEFAULT_PATH,
    temp_dir   = DEFAULT_PATH,
    temp_file  = '__raw_movie.dat',

    ops = OPS,

    filetype   = EXTS.H5,
    data_key   = 'data',
    data_dtype = DTYPES.UINT16,
    data_shape = Shape(0, 0, 0, 0),
    microscope = MICROSCOPES.TWO_PHOTON,

    label_type = LABELS.NUCLEI,

    b_size    = 1000,
    n_workers = 8,

    skip_completed     = True,
    registered         = False,
    preprocessed       = False,
    anatomy_segmented  = False,
    activity_segmented = False,
    rois_filtered:     = False,
    rois_fused:        = False,

    steps      = [10000, 2500, 1000, 500, 250, 100],
    thresholds = [1, 2, 3],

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
