"""
Copyright © 2026 AndrejLozevski
"""

import math
import logging

import cv2   as cv
import numpy as np
import scipy as sp

from copy import copy
from tqdm import tqdm
from pathlib import Path
from functools import partial
from dask.distributed import Client, as_completed
from suite2p.io import h5py_to_binary
from suite2p.run_s2p import run_s2p
from suite2p.detection import detect
from suite2p.extraction import enhanced_mean_image, preprocess, oasis, create_masks_and_extract
from suite2p.classification import classify, builtin_classfile

from .io import load_suite2p_params, save_params, create_combined_fixed
from .utils import norm_uint16, format_log
from .params import Params
from .constants import ANATOMY_METHODS

log = logging.getLogger(__name__)


def run_topseg_on_plane(
    z:         int,
    min_size:  int,
    mask_cell: np.ndarray,
    img:       np.ndarray
    ) -> tuple[np.ndarray, int]:
    
    r     = mask_cell.shape[0] // 2
    data  = norm_uint16(img[z,:,:]) 
    padd  = np.pad(data, pad_width=r, mode='constant', constant_values=0)
    cells = np.zeros(padd.shape, np.int64)

    bin_mask = np.zeros(cells.shape, bool)
    nopad = (slice(r, r + data.shape[0]), slice(r, r + data.shape[1]))

    bin_mask[nopad]      = True
    bin_mask[padd == 0]  = False

    peak_mask = bin_mask.copy()
    
    roi = 1
    for i in np.unique(data)[::-1]:
        stratum  = (padd == i).astype(np.uint8)
        stratum *= peak_mask

        if np.sum(stratum) > 0:
            labels = cv.connectedComponents(stratum)[1]

            values = range(1, np.max(labels)+1)
            avgs = {
                label: data[labels[nopad] == label].mean()
                for label in values
            }
            ordered = sorted(values, key=lambda l: avgs[l], reverse=True)

            for j in ordered:
                cy, cx = np.where((peak_mask * labels) == j)
                if len(cx) > 0 or len(cy) > 0:
                    my = int(np.median(cy))
                    mx = int(np.median(cx))

                    cell = np.zeros(padd.shape, bool)
                    cell[my-r:my+r+1, mx-r:mx+r+1] = mask_cell
                    cell *= bin_mask
                    dilated = sp.ndimage.binary_dilation(cell)

                    if np.sum(cell) >= min_size:
                        cells[cell]        = roi
                        bin_mask[cell]     = False
                        peak_mask[dilated] = False
                        roi += 1
                        
    rois = cells[nopad]
    return rois, z

def run_topseg(
    ref_img:    np.ndarray,
    mask_img:   np.ndarray,
    mask_cell:  np.ndarray,
    min_size:   int,
    blur_sigma: float,
    shape:      tuple,
    client:     Client
    ) -> np.ndarray:

    Lz, Ly, Lx = shape

    if blur_sigma > 0.0:
        ref_img = sp.ndimage.gaussian_filter(ref_img, sigma=(0.0, blur_sigma, blur_sigma))
    ref_img *= mask_img

    pfxn = partial(
        run_topseg_on_plane,
        min_size=min_size,
        mask_cell=mask_cell,
        img=ref_img
    )

    rois = np.zeros((Lz,Ly,Lx), np.int32)
    jobs = client.map(pfxn, range(Lz))
    for job in tqdm(as_completed(jobs), total=Lz, desc=format_log('Segmenting planes with TopSeg')):
        cells, z = job.result()
        rois[z,:,:] = cells
    log.info('Segmented %s cells', sum([len(np.unique(rois[z,:,:])) for z in range(Lz)]) - Lz)
    return rois 

def calc_compact(
    mask: np.ndarray
    ) -> float:

    area = np.count_nonzero(mask)
    peri = np.count_nonzero(sp.ndimage.binary_dilation(mask) ^ mask)

    if area == 0:
        return np.inf
    return (peri ** 2) / (4 * np.pi * area)

def build_stat_on_plane(
    z:        int,
    path:     Path,
    rois:     np.ndarray,
    min_size: int
    ) -> None:

    path = path / f'plane{z}'
    path.mkdir(exist_ok=True) 

    rois = rois[z,:,:]
    stat = []
    for i in np.unique(rois):
        if i <= 0:
            continue

        mask = (rois == i)
        
        ypix, xpix = np.array(np.nonzero(mask)).astype(np.int64)
        ymed, xmed = np.median(ypix), np.median(xpix)
        npix       = len(xpix)

        yrad = int(math.ceil((np.max(ypix) - np.min(ypix)) / 2))
        xrad = int(math.ceil((np.max(xpix) - np.min(xpix)) / 2))
        lam  = mask[ypix, xpix].astype(np.float32)

        aspect_ratio = 2 * yrad / (0.01 + yrad + xrad)
        compact = calc_compact(mask)

        if npix >= min_size:
            stat.append({
                'xpix':         xpix,
                'ypix':         ypix,
                'npix':         npix,
                'lam':          lam,
                'med':          np.array([ymed, xmed], dtype=np.float32),
                'radius':       max(yrad, xrad),
                'compact':      compact,
                'footprint':    1.0,
                'aspect_ratio': aspect_ratio
            })

    np.save(path / 'stat.npy', np.array(stat))
    #with open(path / 'stat.npy', 'wb') as file:
    #    np.save(file, np.array(stat))
    #    file.flush()
    return

def build_stat(
    path:     Path,
    rois:     np.ndarray,
    min_size: int,
    Lz:       int,
    client:   Client
    ) -> None:

    path = path / 'suite2p'
    path.mkdir(exist_ok=True) 
    pfxn = partial(build_stat_on_plane, path=path, rois=rois, min_size=min_size)

    jobs = client.map(pfxn, range(Lz))
    for job in tqdm(as_completed(jobs), total=Lz, desc=format_log('Building stat.npy files')):
        job.result()
    return 

def build_ops_on_plane(
    z:        int,
    path:     Path,
    mean_img: np.ndarray,
    Lt:       int,
    ops:      dict
    ) -> None:

    path = path / 'suite2p' / f'plane{z}'

    ops['save_path']    = str(path)
    ops['ops_path']     = str(path / 'ops.npy')
    ops['reg_file']     = str(path / 'data.bin')
    ops['input_format'] = 'binary'
    ops['meanImg']      = mean_img[z,:,:]
    ops['nframes']      = Lt
    ops['frame']        = z

    with open(path / 'ops.npy', 'wb') as file:
        np.save(file, ops)
        file.flush()
    return

def build_ops(
    path:     Path,
    mean_img: np.ndarray,
    ops:      dict,
    Lz:       int,
    Lt:       int,
    client:   Client,
    ) -> None:

    pfxn = partial(build_ops_on_plane, path=path, mean_img=mean_img, Lt=Lt, ops=copy(ops))

    jobs = client.map(pfxn, range(Lz))
    for job in tqdm(as_completed(jobs), total=Lz, desc=format_log('Building ops.npy files')):
        job.result()
    return 

def run_suite2p_on_plane(
    z:          int,
    output_dir: Path
    ) -> None:

    path = output_dir / 'suite2p' / f'plane{z}'
    ops  = np.load(path / 'ops.npy',  allow_pickle=True).item()
    stat = np.load(path / 'stat.npy', allow_pickle=True)

    ops['data_path']    = [str(path / 'data.bin')]
    ops['input_format'] = 'binary'

    #ops, stat = detect(ops)
    stat, F, Fneu, _, _ = create_masks_and_extract(ops=ops, stat=stat)
    np.save(path / 'stat.npy', stat)
    np.save(path / 'F.npy',    F)
    np.save(path / 'Fneu.npy', Fneu)

    iscell = classify(stat=stat, classfile=builtin_classfile)
    np.save(path / 'iscell.npy', iscell)

    dF = F.copy() - ops['neucoeff'] * Fneu
    dF = preprocess(
        F=dF,
        baseline=ops['baseline'],
        win_baseline=ops['win_baseline'],
        sig_baseline=ops['sig_baseline'],
        fs=ops['fs'],
        prctile_baseline=ops['prctile_baseline']
    )

    spks = oasis(
        F=dF,
        batch_size=ops['batch_size'],
        tau=ops['tau'],
        fs=ops['fs']
    )
    np.save(path / 'spks.npy', spks)

    ops = enhanced_mean_image(ops=ops)
    if not isinstance(ops['meanImgE'], np.ndarray):
        ops['meanImgE'] = ops['meanImg']
    np.save(path / 'ops.npy', ops, allow_pickle=True)
    return

def run_suite2p(
    input_dir:  Path,
    output_dir: Path,
    Lz:         int,
    client:     Client,
    ) -> None:

    pfxn = partial(run_suite2p_on_plane, output_dir=output_dir)

    jobs = client.map(pfxn, range(Lz))
    for job in tqdm(as_completed(jobs), total=Lz, desc=format_log('Running Suite2p on planes')):
        job.result()
    stat, ops, F, Fneu, spks, _, _, _, _, _ = create_combined_fixed(str(output_dir / 'suite2p'), save=True)
    return

def run_suite2p_direct(
    params:  Params
    ) -> None:

    ops = copy(params.anatomy.s2p_ops)
    ops['meanImg'] = params.ref_img

    ops = run_s2p(ops=ops)
    stat, ops, F, Fneu, spks, _, _, _, _, _ = create_combined_fixed(str(params.output_dir / 'suite2p'), save=True)
    params.anatomy.s2p_ops.update(ops)
    return

def update_ops(
    params: Params
    ) -> Params:

    path = params.output_dir / 'suite2p' / 'combined'
    ops  = np.load(path / 'ops.npy',  allow_pickle=True).item()
    params.anatomy.s2p_ops = ops
    return params

def segment_by_anatomy(
    params: Params
    ) -> Params:

    params.dask.init_client()
    if params.anatomy_segmented and params.skip_completed:
        log.info('Skipping anatomical segmentation')
        return params

    params  = load_suite2p_params(params)
    log.info('Anatomical parameters for Suite2p: %s', params.anatomy.s2p_ops)

    ref_img        = params.ref_img.copy()
    anatomy_params = params.anatomy

    if anatomy_params.method == ANATOMY_METHODS.TOPSEG:
        rois = run_topseg(ref_img, params.mask_img, anatomy_params.roi_mask, anatomy_params.min_size, anatomy_params.blur_sigma, params.shape.unpack()[1:], params.dask.client)

        build_stat(params.output_dir, rois, anatomy_params.min_size, params.shape.Lz, params.dask.client)

        anatomy_params.s2p_ops['reg_file'] = params.reg_dir
        build_ops(params.output_dir, params.mean_img, anatomy_params.s2p_ops, params.shape.Lz, params.shape.Lt, params.dask.client)

        log.info('Saving registered files to binary')
        h5py_to_binary(copy(anatomy_params.s2p_ops))

        run_suite2p(params.input_dir, params.output_dir, params.shape.Lz, params.dask.client)
    elif anatomy_params.method == ANATOMY_METHODS.CELLPOSE:
        run_suite2p_direct(params)
        
    else:
        log.error("Anatomical segmentation method '%s' not recognized", params.anatomy.method)
        raise ValueError

    params = update_ops(params)
    params.anatomy_segmented = True
    save_params(params)
    return params

