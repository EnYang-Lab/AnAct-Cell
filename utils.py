import h5py
import logging
import voluseg

import numpy as np
import tifffile as tf

from pathlib import Path
from typing import TypeVar
from datetime import datetime


log = logging.getLogger(__name__)
T = TypeVar('T')

def normalize(
    arr:        np.ndarray,
    vmin:       float | None,
    vmax:       float | None,
    clip:       bool
    ) -> np.ndarray

    arr = arr.astype(np.float32)
    if not vmin:
        vmin = arr.min()
    if not vmax:
        vmax = arr.max()
    if vmin == vmax:
        lnk.meta.Error("Cannot normalize array where vmin equals vmax", error=ZeroDivisionError)

    if clip:
        arr = np.clip(arr, vmin, vmax)

    arr -= vmin
    arr /= (vmax - vmin)
    return arr

def pnormalize(
    arr:  np.ndarray,
    pmin: float,
    pmax: float,
    clip: bool
    ) -> np.ndarray

    if not pmin < pmax:
        lnk.meta.Error("Min percentile must be less than max percentile", error=ValueError)

    vmin = np.percentile(arr, pmin)
    vmax = np.percentile(arr, pmax)
    arr = normalize(arr, vmin, vmax, clip)
    return arr

def norm_uint16(
    arr: np.ndarray
    ) -> np.ndarray:

    arr = normalize(arr, clip=False)
    arr *= 65535
    arr = np.round(arr).astype(np.uint16)
    return arr

def circle_mask(
    d: int
    ) -> np.ndarray:

    r    = d/2
    y, x = np.ogrid[:d,:d]
    mask = (x - r + 0.5)**2 + (y - r + 0.5)**2 <= r**2
    return mask

def safe_input(
    prompt: str,
    dtype: type[T]
    ) -> T:

    while True: 
        try:
            response = input(format_log(prompt))
            parsed = dtype(response)
            return parsed
        except (ValueError, TypeError):
            log.info('Input must be of type %s. Try again', dtype)
    return

def format_log(
    message: str
    ) -> str:

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S,%f")[:-3]
    formatted = f"{timestamp} - INFO - {message}"
    return formatted

def format_time(
    delta_t: float
    ) -> str:

    secs = delta_t % 60
    mins = int((delta_t % 3600) // 60)
    hour = int(delta_t // 3600)
    
    if hour > 0:
        return f"{hour}h {mins}m {secs:.2f}s"
    if mins > 0:
        return f"{mins}m {secs:.2f}s"
    else:
        return f"{secs:.2f}s"

def load_voluseg_params(
    params: Params
    ) -> dict:

    voluseg_params = voluseg.step0_define_parameters(
        dir_input    = params.input_dir,
        dir_output   = params.output_dir,
        registration = params.registration.mode,
        planes_pad   = params.registration.planes_pad,
        opts_ants    = params.registration.ops_ants,

        diam_cell    = params.anatomy.diameter,
        res_z        = params.resolution.Rz,
        res_y        = params.resolution.Ry,
        res_x        = params.resolution.Rx,
        f_volume     = params.resolution.fps
    )
    for key, val in params.activity.keys():
        voluseg_params[key] = val

    voluseg_params = voluseg.load_parameters(voluseg_params)

    dask_params = params.dask
    voluseg_params['dask_config'] = {
        'n_workers':          dask_params.n_workers,
        'n_cores_per_worker': dask_params.n_cores_per_worker,
        'memory_limit':       dask_params.memory_limit,
        'cluster_type':       dask_params.cluster_type
    }
    return voluseg_params

def load_suite2p_params(
    params: Params
    ) -> Params:

    ops = params.anatomy.s2p_ops
    updates = {
        'data_path':    params.input_dir,
        'save_path0':   params.ouptut_dir,
        'fast_disk':    params.ouptut_dir,
        'reg_file':     params.ouptut_dir,
        'ops_path':     params.ouptut_dir,

        'delete_bin':       False,
        'combined':         True,
        'do_registration':  False,
        'roidetect':        False,
        'do_detection':     False,
        'spikedetect':      True,
        'rerun_pipeline':   False,
        'allow_overlap':    True,
        'sparse_mode':      False,

        'nframes':    params.shape.Lt,
        'nplanes':    params.shape.Lz,
        'Ly':         params.shape.Ly,
        'Lx':         params.shape.Lx,
        'fs':         params.resolution.fps,
        'yrange':     np.array([0, Ly]),
        'xrange':     np.array([0, Lx]),
        'batch_size': params.b_size,
        'diameter':   params.anatomy.diameter
    }

    ops.update(updates)
    return params

