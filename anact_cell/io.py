import os
import pickle
import voluseg
import logging

import h5py as hp
import numpy as np
import tifffile as tf

from tqdm import tqdm
from pathlib import Path
from dask.distributed import Client

from .utils import format_log
from .params import Params
from .constants import EXTS

log = logging.getLogger(__name__)


def read_h5(
    filepath: Path,
    data_key: str
    ) -> np.ndarray:

    with hp.File(filepath, 'r') as file:
        data = file[data_key][:]
    return np.array(data)

def read_tif(
    filepath: Path
    ) -> np.ndarray:

    data = tf.imread(filepath)
    return np.array(data)

def read_npy(
    filepath: Path
    ) -> np.ndarray:

    data = np.load(filepath)
    return data
    
def read_file(
    filepath: Path,
    ) -> np.ndarray:

    if filepath.suffix in [EXTS.H5, EXTS.HDF5]:
        return read_h5(filepath, params.data_key)
    if filepath.suffix == EXTS.TIF:
        return read_tif(filepath)
    if filepath.suffix == EXTS.NPY:
        return read_npy(filepath)

    log.error('No file data found in %s', str(filepath))
    raise FileNotFoundError

def read_dims(
    filepath: Path,
    ) -> tuple:

    shape = read_file(filepath)
    if len(shape) == 3:
        return shape
    if len(shape) == 2:
        return 1, *shape
    
    log.error('Invalid data shape found in %s: %s', str(filepath), shape)
    raise ValueError

def copy_to_memmap(
    params: Params
    ) -> None:
    
    mem = np.memmap(params.temp_dir / params.temp_file, mode='w+', shape=params.shape.unpack(), dtype=params.dtype)

    files = sorted([file for file in params.input_dir.iterdir() if file.suffix[1:] == params.filetype])
    for i, file in tqdm(enumerate(files), desc=format_log('Copying files to memory-mapped file')):
        mem[i,:,:,:] = read_file(file)
    del mem
    return 

def load_memmap(
    params: Params,
    readonly=True
    ) -> np.memmap:

    mode = 'r' if readonly else 'r+'
    mem = np.memmap(params.temp_dir / params.temp_file, mode=mode, shape=params.shape.unpack(), dtype=params.dtype)
    return mem

def delete_memmap(
    params: Params
    ) -> np.memmap:

    filepath = params.temp_dir / params.temp_file
    if not filepath.exists():
        return

    try:
        os.remove(filepath)
    except e as Exception:
        log.error('Error occured when attempting to delete memmap file')
        raise e
    return

def save_params(
    params: Params
    ) -> None:
    if isinstance(params.dask.client, Client):
        params.dask.client.close()
        params.dask.client = None

    with open(params.output_dir / params.params_file, 'wb') as file:
        pickle.dump(params, file)
    return

def load_params(
    params: Params
    ) -> None:
    with open(params.output_dir / params.params_file, 'rb') as file:
        params = pickle.load(file)
    return params


def load_mask(
    path: Path
    ) -> np.ndarray:
    with hp.File(path, 'r') as file:
        mask = file['volume_mask'][:]
    return mask

def load_mean(
    path: Path
    ) -> np.ndarray:
    with hp.File(path, 'r') as file:
        mean = file['volume_mean'][:].astype(np.float32)
    return mean

def load_suite2p_data(
    params: Params
    ) -> tuple[np.ndarray, np.ndarray, int]:

    path = params.output_dir / 'suite2p' / 'combined'

    cell_locations = np.load(path / 'stat.npy', allow_pickle=True)
    cell_traces    = np.load(path / 'F.npy',    allow_pickle=True).astype(np.float32)
    s2p_ops        = np.load(path / 'ops.npy',  allow_pickle=True)

    Lt, Lz, Ly, Lx = params.shape.unpack()
    if not all(Lt == cell_traces.shape[1], Lz == ops['nplanes'], Ly == ops['Ly'], Lx == ops['Lx']):
        log.error('Suite2p output data does not match shape of input data')
        raise ValueError
    Lc = cell_traces.shape[0]

    rois = -1 * np.ones((Lz,Ly,Lx), np.int64)
    for c in range(Lc):
        ypix = cell_locations[c]['ypix']
        xpix = cell_locations[c]['xpix']
        zloc = cell_locations[c].get('iplane', 0)
        if not len(ypix) == len(xpix):
            log.error('Malformed ROI has unequal ypix and xpix')
            raise ValueError

        for i in range(len(ypix)):
            rois[zloc, divmod(ypix[i], Ly)[1], divmod(xpix[i], Lx)[1]] = c
    return rois, cell_traces, Lc

def load_voluseg_data(
    params: Params
    ) -> tuple[np.ndarray, np.ndarray, int]:

    path = params.output_dir

    with hp.File(path / 'cells0_clean.hdf5', 'r') as file:
        rois        = file['volume_id'][:].T.astype(np.int64)
        cell_traces = file['cell_timeseries_raw'][:].astype(np.float32)

    Lt, Lz, Ly, Lx = params.shape.unpack()
    if not all(Lt == cell_traces.shape[1], Lz == rois.shape[0], Ly == rois.shape[1], Lx == rois.shape[2]):
        log.error('VoluSeg output data does not match shape of input data')
        raise ValueError
    Lc = cell_traces.shape[0]
    return rois, cell_traces, Lc

def load_suite2p_params(
    params: Params
    ) -> Params:

    ops = params.anatomy.s2p_ops
    updates = {
        'data_path':    [params.input_dir],
        'save_path0':   str(params.output_dir),
        'fast_disk':    str(params.output_dir),
        'reg_file':     str(params.output_dir),
        'ops_path':     str(params.output_dir),

        'h5py_key':     params.data_key,
        'input_format': params.filetype,

        'delete_bin':       False,
        'combined':         True,
        'do_registration':  False,
        'roidetect':        False,
        'spikedetect':      True,
        'rerun_pipeline':   False,
        'allow_overlap':    True,
        'sparse_mode':      False,

        'nframes':    params.shape.Lt,
        'nplanes':    params.shape.Lz,
        'Ly':         params.shape.Ly,
        'Lx':         params.shape.Lx,
        'fs':         params.resolution.fps,
        'yrange':     np.array([0, params.shape.Ly]),
        'xrange':     np.array([0, params.shape.Lx]),
        'batch_size': params.b_size,
        'diameter':   params.anatomy.diameter
    }

    ops.update(updates)
    return params

def load_voluseg_params(
    params: Params
    ) -> dict:

    voluseg_params = voluseg.step0_define_parameters(
        dir_input    = str(params.input_dir),
        dir_output   = str(params.output_dir),
        registration = params.registration.registration,
        save_volume  = params.registration.save_volume,
        planes_pad   = params.registration.planes_pad,
        opts_ants    = params.registration.ops_ants,

        diam_cell    = params.anatomy.diameter * (params.resolution.Rx + params.resolution.Ry) / 2,
        res_z        = params.resolution.Rz,
        res_y        = params.resolution.Ry,
        res_x        = params.resolution.Rx,
        f_volume     = params.resolution.fps
    )

    voluseg_params = voluseg.load_parameters(voluseg_params)
    for key, val in params.activity.items():
        voluseg_params[key] = val

    dask_params = params.dask
    voluseg_params['dask_config'] = {
        'n_workers':          dask_params.n_workers,
        'n_cores_per_worker': dask_params.n_cores_per_worker,
        'memory_limit':       dask_params.memory_limit,
        'cluster_type':       dask_params.cluster_type
    }
    return voluseg_params

def save_fused_data(
    params:   Params,
    cells:    np.ndarray,
    traces:   np.ndarray,
    anat_ids: np.ndarray,
    act_ids:  np.ndarray
    ) -> None:

    fps, Lt, Lz, Ly, Lx = params.resolution.unpack()
    Lt, Lz, Ly, Lx = params.shape.unpack()
    SLc = len(anat_ids)
    VLc = len(act_ids)
    FLc = SLc + VLc

    params.client = None
    
    with hp.File(params.output_dir / params.output_file, 'w') as file:
        file.create_dataset('cells',      data=cells)
        file.create_dataset('traces',     data=traces)
        file.create_dataset('shape',      data=np.array([FLc, SLc, VLc, Lt, Lz, Ly, Lx], dtype=np.int64))
        file.create_dataset('resolution', data=np.array([               Rt, Rz, Ry, Rx], dtype=np.float64))

        file.create_dataset('ref_img',  data=params.ref_img)
        file.create_dataset('mean_img', data=params.mean_img)
        file.create_dataset('mask_img', data=params.mask_img)

        file.create_dataset('anat_ids', data=anat_ids)
        file.create_dataset('act_ids',  data=act_ids)
        file.flush()
    return
    
