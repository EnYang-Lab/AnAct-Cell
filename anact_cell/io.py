"""
Copyright © 2026 AndrejLozevski
"""

import os
import pickle
import logging

import h5py as hp
import numpy as np
import scipy as sp
import tifffile as tf

from copy import copy
from tqdm import tqdm
from pathlib import Path
from natsort import natsorted
from functools import partial
from suite2p.io import compute_dydx, save_mat
from dask.distributed import Client, as_completed

from .utils import format_log
from .params import Params, default_params
from .constants import EXTS, REGISTRATION_TYPES, ANATOMY_METHODS

log = logging.getLogger(__name__)


TIF2D = {'imagej': True, 'metadata': {'axes': 'YX'}}
TIF3D = {'imagej': True, 'metadata': {'axes': 'ZYX'}}
TIF4D = {'imagej': True, 'metadata': {'axes': 'TZYX'}}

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
    data_key: str
    ) -> np.ndarray:

    if not Path(filepath).exists():
        log.error('No file data found in %s', str(filepath))
        raise FileNotFoundError

    suffix = Path(filepath).suffix.lower().lstrip('.')
    if suffix in (EXTS.H5, EXTS.HDF5):
        return read_h5(filepath, data_key)
    if suffix == (EXTS.TIF, EXTS.TIFF):
        return read_tif(filepath)
    if suffix == EXTS.NPY:
        return read_npy(filepath)
    
    log.error('Unsupported file format: %s', str(filepath))
    raise ValueError

def read_dims(
    filepath: Path,
    data_key: str
    ) -> tuple:

    shape = read_file(filepath, data_key=data_key).shape
    if len(shape) == 3:
        return shape
    if len(shape) == 2:
        return (1, *shape)
    
    log.error('Invalid data shape found in %s: %s', str(filepath), shape)
    raise ValueError

def copy_to_memmap(
    params: Params
    ) -> None:
    
    filetype = EXTS.HDF5  if params.registration.registration_type == REGISTRATION_TYPES.ANTS else EXTS.H5
    dtype    = np.float32 if params.registration.registration_type == REGISTRATION_TYPES.ANTS else np.int16

    params.temp_dir.mkdir(parents=True, exist_ok=True)
    mem = np.memmap(params.temp_dir / params.temp_file, mode='w+', shape=params.shape.unpack(), dtype=dtype)

    files = sorted([file for file in params.reg_dir.iterdir() if file.suffix[1:] == filetype])
    for i, file in tqdm(enumerate(files), total=len(files), desc=format_log('Copying files to memory-mapped file')):
        mem[i,:,:,:] = read_file(file, params.reg_key)
    del mem
    return 

def load_memmap(
    params:    Params,
    readonly:  bool = True
    ) -> np.memmap:

    dtype = np.float32 if params.registration.registration_type == REGISTRATION_TYPES.ANTS else np.int16

    mode = 'r' if readonly else 'r+'
    mem = np.memmap(params.temp_dir / params.temp_file, mode=mode, shape=params.shape.unpack(), dtype=dtype)
    return mem

def delete_memmap(
    params: Params
    ) -> np.memmap:

    filepath = params.temp_dir / params.temp_file
    if not filepath.exists():
        return

    try:
        os.remove(filepath)
    except Exception as e:
        log.error('Error occured when attempting to delete memmap file')
        raise e
    return

def save_params(
    params: Params
    ) -> None:

    current             = copy(params)
    current.dask        = copy(params.dask)
    current.dask.client = None

    params.output_dir.mkdir(parents=True, exist_ok=True)
    dest = params.output_dir / params.params_file
    temp = dest.with_suffix(dest.suffix + '.tmp')

    with open(temp, 'wb') as file:
        pickle.dump(current, file)
    os.replace(temp, dest)
    return

def load_params(
    params: Params
    ) -> None:
    filepath = params.output_dir / params.params_file
    if not filepath.exists():
        return params

    with open(filepath, 'rb') as file:
        params = pickle.load(file)
    return params

def load_mask(
    params: Params
    ) -> np.ndarray:

    path = params.output_dir / 'volume0.hdf5'
    with hp.File(path, 'r') as file:
        mask = file['volume_mask'][:]

        ds = params.activity['ds']
        if ds >= 1:
            mask = sp.ndimage.zoom(mask, (1,ds,ds), order=0)
    return mask.astype(bool)

def load_mean(
    params: Params
    ) -> np.ndarray:

    path = params.output_dir / 'volume0.hdf5'
    with hp.File(path, 'r') as file:
        mean = file['volume_mean'][:].astype(np.float32)

        ds = params.activity['ds']
        if ds >= 1:
            mean = sp.ndimage.zoom(mean, (1,ds,ds), order=3)
    log.info('Mean imgage is shaped like thus: %s', mean.shape)
    return mean

def load_suite2p_data(
    params: Params
    ) -> tuple[np.ndarray, np.ndarray, int]:

    path = params.output_dir / 'suite2p' / 'combined'

    cell_locations = np.load(path / 'stat.npy', allow_pickle=True)
    cell_traces    = np.load(path / 'F.npy',    allow_pickle=True).astype(np.float32)
    s2p_ops        = np.load(path / 'ops.npy',  allow_pickle=True).item()

    Lt, Lz, Ly, Lx = params.shape.unpack()
    if not all([
        cell_traces.shape[1] == Lt,
        s2p_ops['nplanes'] == Lz,
        s2p_ops['Ly'] % Ly == 0,
        s2p_ops['Lx'] % Lx == 0,
        (s2p_ops['Ly'] // Ly) * (s2p_ops['Lx'] // Lx) >= Lz
    ]):
        log.error('Suite2p output data does not match shape of input data: %s, %s, %s, %s', params.shape.unpack(), cell_traces.shape, (s2p_ops['nplanes'], s2p_ops['Ly'], s2p_ops['Lx']), [
            cell_traces.shape[1] == Lt,
            s2p_ops['nplanes'] == Lz,
            s2p_ops['Ly'] % Ly == 0,
            s2p_ops['Lx'] % Lx == 0,
            (s2p_ops['Ly'] // Ly) * (s2p_ops['Lx'] // Lx) >= Lz
        ])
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
    import voluseg

    path = params.output_dir

    with hp.File(path / 'cells0_clean.hdf5', 'r') as file:
        rois        = file['volume_id'][:].T.astype(np.int64)
        cell_traces = file['cell_timeseries_raw'][:].astype(np.float32)

    Lt, Lz, Ly, Lx = params.shape.unpack()
    if params.activity['ds'] == 2:
        rois = np.repeat(np.repeat(rois, 2, axis=1), 2, axis=2)

    if not all([
        Lt == cell_traces.shape[1],
        Lz == rois.shape[0],
        Ly == rois.shape[1],
        Lx == rois.shape[2]
    ]):
        log.error('VoluSeg output data does not match shape of input data')
        raise ValueError

    Lc = cell_traces.shape[0]
    return rois, cell_traces, Lc

def load_suite2p_params(
    params:   Params
    ) -> Params:

    ops       = params.anatomy.s2p_ops
    data_dir  = params.reg_dir if params.registered else params.input_dir
    data_key  = params.reg_key if params.registered else params.data_key
    file_type = 'h5'           if params.registered else params.filetype

    updates  = {
        'data_path':    [str(data_dir)],
        'save_path0':   str(params.output_dir),
        'fast_disk':    str(params.output_dir),
        'reg_file':     str(params.output_dir),
        'ops_path':     str(params.output_dir),

        'h5py_key':     data_key,
        'input_format': file_type,

        'delete_bin':       False,
        'combined':         False,
        'do_registration':  False,
        'roidetect':        params.anatomy.method != ANATOMY_METHODS.TOPSEG,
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

def load_reg_bin(
    path: Path
    ) -> tuple[list, tuple[int, int, int], int]:

    dirs = natsorted(path.glob('plane[0-9]*'))
    arrs = []
    for _dir in dirs:
        ops   = np.load(_dir / 'ops.npy', allow_pickle=True).item()
        shape = (int(ops['Ly']), int(ops['Lx']))
        Lt    = int(ops['nframes'])

        arrs.append(
            np.memmap(
                ops['reg_file'],
                dtype=np.int16,
                mode='r',
                shape=(Lt, *shape)
            )
        )

    return arrs, shape, Lt

def save_reg_file(
    t:           int,
    plane_paths: list,
    shape:       tuple[int,int],
    reg_dir:     Path,
    reg_key:     str
    ) -> None:

    Ly, Lx = shape
    img = np.stack([
        np.memmap(plane_path, dtype=np.int16, mode='r').reshape(-1, Ly, Lx)[t]
        for plane_path in plane_paths
    ], axis=0)

    reg_dir.mkdir(parents=True, exist_ok=True)
    filepath = reg_dir / f'img_{t:05d}.h5'
    with hp.File(filepath, 'w') as file:
        file.create_dataset(reg_key, data=img)
    return

def save_reg_files(
    params: Params
    ) -> None:

    reg_dir = params.reg_dir
    s2p_dir = params.output_dir / 'suite2p'

    plane_bins, shape, Lt = load_reg_bin(s2p_dir)

    plane_paths = [b.filename for b in plane_bins]
    Lz          = len(plane_bins) 

    pfxn = partial(
        save_reg_file,
        plane_paths=plane_paths,
        shape=shape,
        reg_dir=reg_dir,
        reg_key=params.reg_key
    )
    jobs = params.dask.client.map(pfxn, range(Lt))
    for job in tqdm(as_completed(jobs), total=Lt, desc=format_log('Saving registered movie')):
        job.result()
    return

def load_voluseg_params(
    params: Params
    ) -> dict:
    import voluseg

    data_dir  = params.reg_dir if params.registered else params.input_dir
    reg_level = params.registration.registration_level if params.registration.registration_type == REGISTRATION_TYPES.ANTS else 'none'
    save_vols = True if params.registration.registration_type == REGISTRATION_TYPES.ANTS else False
    padding = params.registration.planes_pad if params.registration.registration_type == REGISTRATION_TYPES.ANTS else 0

    voluseg_params = voluseg.step0_define_parameters(
        dir_input    = str(data_dir),
        dir_output   = str(params.output_dir),
        registration = reg_level,
        save_volume  = save_vols,
        planes_pad   = padding,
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
    rois:     np.ndarray,
    traces:   np.ndarray,
    anat_ids: np.ndarray,
    act_ids:  np.ndarray
    ) -> None:

    Lt,  Lz, Ly, Lx = params.shape.unpack()
    fps, Rz, Ry, Rx = params.resolution.unpack()
    SLc = len(anat_ids)
    VLc = len(act_ids)
    FLc = SLc + VLc

    with hp.File(params.output_dir / params.output_file, 'w') as file:
        file.create_dataset('rois',       data=rois)
        file.create_dataset('traces',     data=traces)
        file.create_dataset('shape',      data=np.array([FLc, SLc, VLc, Lt,  Lz, Ly, Lx], dtype=np.int64))
        file.create_dataset('resolution', data=np.array([               fps, Rz, Ry, Rx], dtype=np.float64))

        file.create_dataset('ref_img',  data=params.ref_img)
        file.create_dataset('mean_img', data=params.mean_img)
        file.create_dataset('mask_img', data=params.mask_img)

        file.create_dataset('anat_ids', data=anat_ids)
        file.create_dataset('act_ids',  data=act_ids)
        file.flush()
    return

def create_combined_fixed(
    save_folder,
    save=True
    ) -> tuple:

    plane_folders = natsorted([
        f.path for f in os.scandir(save_folder) if f.is_dir() and f.name[:5] == "plane"
    ])
    ops1 = [
        np.load(os.path.join(f, "ops.npy"), allow_pickle=True).item()
        for f in plane_folders
    ]
    dy, dx = compute_dydx(ops1)
    Ly = np.array([ops["Ly"] for ops in ops1])
    Lx = np.array([ops["Lx"] for ops in ops1])
    LY = int(np.amax(dy + Ly))
    LX = int(np.amax(dx + Lx))
    meanImg = np.zeros((LY, LX))
    meanImgE = np.zeros((LY, LX))
    print(ops1[0]["nchannels"], plane_folders)
    if ops1[0]["nchannels"] > 1:
        meanImg_chan2 = np.zeros((LY, LX))
    if any(["meanImg_chan2_corrected" in ops for ops in ops1]):
        meanImg_chan2_corrected = np.zeros((LY, LX))
    if any(["max_proj" in ops for ops in ops1]):
        max_proj = np.zeros((LY, LX))

    Vcorr = np.zeros((LY, LX))
    Nfr = np.amax(np.array([ops["nframes"] for ops in ops1]))
    ii = 0
    for k, ops in enumerate(ops1):
        fpath = plane_folders[k]
        if not os.path.exists(os.path.join(fpath, "stat.npy")):
            continue
        stat0 = np.load(os.path.join(fpath, "stat.npy"), allow_pickle=True)
        xrange = np.arange(dx[k], dx[k] + Lx[k])
        yrange = np.arange(dy[k], dy[k] + Ly[k])
        meanImg[np.ix_(yrange, xrange)] = ops["meanImg"]
        #meanImgE[np.ix_(yrange, xrange)] = ops["meanImgE"]
        meanImgE[np.ix_(yrange, xrange)] = ops.get("meanImgE", np.zeros((Ly[k], Lx[k]), np.float32))
        if ops["nchannels"] > 1:
            if "meanImg_chan2" in ops:
                meanImg_chan2[np.ix_(yrange, xrange)] = ops["meanImg_chan2"]
        if "meanImg_chan2_corrected" in ops:
            meanImg_chan2_corrected[np.ix_(yrange,
                                           xrange)] = ops["meanImg_chan2_corrected"]

        xrange = np.arange(dx[k] + ops["xrange"][0], dx[k] + ops["xrange"][-1])
        yrange = np.arange(dy[k] + ops["yrange"][0], dy[k] + ops["yrange"][-1])
        Vcorr[np.ix_(yrange, xrange)] = ops.get("Vcorr", np.zeros_like(ops['meanImg']))
        if "max_proj" in ops:
            max_proj[np.ix_(yrange, xrange)] = ops["max_proj"]
        for j in range(len(stat0)):
            stat0[j]["xpix"] += dx[k]
            stat0[j]["ypix"] += dy[k]
            stat0[j]["med"][0] += dy[k]
            stat0[j]["med"][1] += dx[k]
            stat0[j]["iplane"] = k
        F0 = np.load(os.path.join(fpath, "F.npy"))
        Fneu0 = np.load(os.path.join(fpath, "Fneu.npy"))
        spks0 = np.load(os.path.join(fpath, "spks.npy"))
        iscell0 = np.load(os.path.join(fpath, "iscell.npy"))
        if os.path.isfile(os.path.join(fpath, "redcell.npy")):
            redcell0 = np.load(os.path.join(fpath, "redcell.npy"))
            hasred = True
        else:
            redcell0 = []
            hasred = False
        nn, nt = F0.shape
        if nt < Nfr:
            fcat = np.zeros((nn, Nfr - nt), "float32")
            #print(F0.shape)
            #print(fcat.shape)
            F0 = np.concatenate((F0, fcat), axis=1)
            spks0 = np.concatenate((spks0, fcat), axis=1)
            Fneu0 = np.concatenate((Fneu0, fcat), axis=1)
        if ii == 0:
            F, Fneu, spks, stat, iscell, redcell = F0, Fneu0, spks0, stat0, iscell0, redcell0
        else:
            F = np.concatenate((F, F0))
            Fneu = np.concatenate((Fneu, Fneu0))
            spks = np.concatenate((spks, spks0))
            stat = np.concatenate((stat, stat0))
            iscell = np.concatenate((iscell, iscell0))
            if hasred:
                redcell = np.concatenate((redcell, redcell0))
        ii += 1
        print("appended plane %d to combined view" % k)
    #print(meanImg_chan2.shape)
    ops["meanImg"] = meanImg
    ops["meanImgE"] = meanImgE
    if ops["nchannels"] > 1:
        ops["meanImg_chan2"] = meanImg_chan2
    if "meanImg_chan2_corrected" in ops:
        ops["meanImg_chan2_corrected"] = meanImg_chan2_corrected
    if "max_proj" in ops:
        ops["max_proj"] = max_proj
    ops["Vcorr"] = Vcorr
    ops["Ly"] = LY
    ops["Lx"] = LX
    ops["xrange"] = [0, ops["Lx"]]
    ops["yrange"] = [0, ops["Ly"]]

    fpath = os.path.join(save_folder, "combined")

    if not os.path.isdir(fpath):
        os.makedirs(fpath)

    ops["save_path"] = fpath

    # need to save iscell regardless (required for GUI function)
    np.save(os.path.join(fpath, "iscell.npy"), iscell)
    if hasred:
        np.save(os.path.join(fpath, "redcell.npy"), redcell)
    else:
        redcell = np.zeros_like(iscell)

    if save:
        np.save(os.path.join(fpath, "F.npy"), F)
        np.save(os.path.join(fpath, "Fneu.npy"), Fneu)
        np.save(os.path.join(fpath, "spks.npy"), spks)
        np.save(os.path.join(fpath, "ops.npy"), ops)
        np.save(os.path.join(fpath, "stat.npy"), stat)

        # save as matlab file
        if ops.get("save_mat"):
            matpath = os.path.join(ops["save_path"], "Fall.mat")
            save_mat(ops, stat, F, Fneu, spks, iscell, redcell)

    return (stat, ops, F, Fneu, spks, 
            iscell[:,0], iscell[:,1], 
            redcell[:,0], redcell[:,1], hasred)
    
