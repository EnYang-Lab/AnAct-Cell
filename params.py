import numpy as np

from pathlib import Path
from .constants import EXTS, LABELS, DTYPES, MICROSCOPES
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

    filetype:   str
    data_key:   str
    data_dtype: str
    data_shape: Shape
    microscope: str

    b_size:    int
    n_workers: int

    skip_conversion:   bool
    skip_registration: bool

    steps:      list[int]
    thresholds: list[float]
    mask_step:  float

    min_size: int
    roi_mask: np.array(dtype=bool)

params = Params(
    input_dir  = DEFAULT_PATH,
    output_dir = DEFAULT_PATH,
    temp_dir   = DEFAULT_PATH,
    temp_file  = 'raw_movie.dat',

    filetype   = EXTS.H5,
    data_key   = 'data',
    data_dtype = DTYPES.UINT16,
    data_shape = Shape(0, 0, 0, 0),
    microscope = MICROSCOPES.TWO_PHOTON,

    label_type = LABELS.NUCLEI,

    b_size    = 1000,
    n_workers = 8,

    skip_conversion   = True,
    skip_registration = False,
    skip_save_tiffs   = False,

    steps      = [10000, 2500, 1000, 500, 250, 100],
    thresholds = [1, 2, 3],
    mask_step  = 0.25,

    min_size = 5,
    roi_mask = np.array([
        [0, 1, 1, 1, 0],
        [1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1],
        [0, 1, 1, 1, 0]
    ])
)
