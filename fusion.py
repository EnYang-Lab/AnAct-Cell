import math
import logging
import h5py as hp
import numpy as np
import scipy as sp
import skimage as ski

from tqdm import tqdm
from pathlib import Path
from functools import partial
from .params import params, Params

log = logging.getLogger(__name__)

def circle_mask(
    d: int
    ) -> np.ndarray:
    return mask

def local_standard_deviation(
    z:   int,
    w:   int,
    vol: np.ndarray
    ) -> tuple[int, np.ndarray]:
    return z, stdv

def scale_range(
    diameter_range: tuple[float, float],
    res:            tuple[float, float, float]
    ) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    return min_dims, max_dims


def filter_and_fuse(
    params: Params
    ) -> Params:

    Vcells, Vtraces, Vimg, Vshape       = load_voluseg_data(params.input_dir, mode='raw')
    Scells, Straces, Simg, Sshape, Sops = load_suite2p_data(params.input_dir, mode='raw')

    VLc = Vshape[0]
    SLc = Sshape[0]

    if params.filtering_params.force_activity_mask:
        log.info('Removing anatomically-derived cells outside of activity mask')
        with hp.File(params.input_dir / 'volume0.hdf5', 'r') as file:
            Vmask = file['volume_mask'][:]

        Scells[~Vmask] = Srois.min()
        Scells, keep, _ = adjust_cells(Scells)
        Straces = Straces[keep,:]
        SLc = len(keep)
        del Vmask, keep, _
    
    batches = it.batched(range(SLc), params.b_size)
    pfxn = (
        filter_cells,
        res=params.resolution.unpack()[1:],
        voxels_range=params.filtering.voxels_range,
        ...
    )

    remove = []
    jobs = params.client.map(pfxn, batches)
    for result in tqdm(as_completed(jobs), total=len(batches), desc=format_log('Filtering anatomically-derived cells')):
        remove.extend(result)
    if len(params.filtering.anatomy_passthrough_ids) > 0:
        remove = [cell for cell in remove if cell not in params.filtering.anatomy_passthrough_ids]
    Lr = len(remove)

    Scells = remove_cells(Scells, remove)
    Scells, keep, _ = adjust_cells(Scells)
    Straces = Straces[keep,:]
    SLc = len(keep)
    del remove, keep, _


def filter_cells(
    batch:          list[int] | np.ndarray,
    cells:          np.ndarray,
    res:            tuple[float, float, float],
    voxels_range:   tuple[int, int],
    diameter_range: tuple[float, float],
    min_roundness:  float,
    min_convexity:  float
    ) -> list[int]
    return remove
