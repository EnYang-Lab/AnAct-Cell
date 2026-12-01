import math
import logging

import cv2   as cv
import numpy as np
import scipy as sp
import itertools as it

from tqdm import tqdm
from functools import partial
from dask.distributed import Client

from .utils import norm_u16
from .params import Params
from .constants import ANATOMY_METHODS

def run_topseg_on_plane(
    ref_img:   np.ndarray,
    mask_cell: np.ndarray,
    min_size:  int,
    z:         int
    ) -> np.ndarray, int:
    
    r     = mask_cell.shape[0] // 2
    data  = norm_uint16(ref_img[z,:,:]) 
    padd  = np.pad(data, pad_width=r, mode='constant', constant_values=0)
    cells = np.zeros(padd.shape, bool)

    bin_mask = np.zeros(cells.shape, bool)
    bin_mask[r:-r, r:-r] = True
    bin_mask[padd == 0]  = False

    peak_mask = bin_mask.copy()
    
    roi = 1
    for i in range(np.max(data), np.min(data), -1):
        stratum  = (pad == i).astype(np.uint8)
        stratum *= peak_mask

        if np.sum(stratum) > 0:
            labels = cv.connectedComponents(stratum)[1]

            values = range(1, np.max(labels)+1)
            avgs = {
                label: data[labels[r:-r, r:-r] == label].mean()
                for label in values
            }
            ordered = sorted(values, key=lambda l: avgs[l], reverse=True)

            for j in ordered:
                cy, cx = np.where((peak_mask * labels) == j)
                if len(cx) > 0 or len(cy) > 0:
                    my = int(np.median(cy))
                    mx = int(np.median(cx))

                    cell = np.zeros(pad.shape, bool)
                    cell[my-r:my+r+1, mx-r:mx+r+1] = mask_cell
                    cell *= bin_mask
                    dilated = sp.ndimage.binary_dilation(cell)

                    if np.sum(cell) >= min_size:
                        cells[cell]        = roi
                        bin_mask[cell]     = False
                        peak_mask[dilated] = False
                        
    rois = cells[r:-r, r:-r]
    return cells, z

def run_topseg(
    ref_img:    np.ndarray,
    mask_cell:  np.ndarray,
    min_size:   int,
    blur_sigma: float,
    shape:      tuple,
    ) -> np.ndarray:

    Lz, Ly, Lx = shape

    if blur_sigma > 0.0:
        ref_img = sp.ndimage.gaussian_filter(ref_img, sigma=(0.0, blur_sigma, blur_sigma))

    pfxn = partial(run_topseg_on_plane, ref_img=ref_img, mask_cell=mask_cell, min_size=min_size)

    rois = np.zeros((Lz,Ly,Lx), np.int32)
    jobs = params.dask.client.map(pfxn, range(Lz))
    for result in tqdm(as_completed(jobs), total=Lz, desc=format_log('Segmenting planes with TopSeg')):
        cells, z = result
        rois[z,:,:] = cells
        #rois[z,:,:] = (cells + rois.max()) * (cells > cells.min())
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
    path:     Path,
    rois:     np.ndarray,
    min_size: int,
    z:        int
    ) -> None:

    rois = [z,:,:]
    stat = []
    for i in np.unqiue(rois):
        if i <= 0:
            continue

        mask = (rois == i)
        
        ypix, xpix = np.nonzero(mask).astype(np.int64)
        ymed, xmed = np.median(ypix), np.median(xpix)
        npix       = len(xpix)

        yrad = int(math.ceil((np.max(ypix) - np.min(ypix)) / 2))
        xrad = int(math.ceil((np.max(xpix) - np.min(xpix)) / 2))
        lam  = mask[ypix, xpix].astaype(np.float32)

        aspect_ratio = 2 * yrad / (0.01 + yrad + xrad)
        compact = calc_compact(mask)

        if npix > min_size:
            stat.append({
                'xpix':         xpix,
                'ypix':         ypix,
                'npix':         npix,
                'lam':          lam,
                'med':          np.array([xmed, ymed], dtype=np.float32),
                'radius':       max(yrad, xrad),
                'compact':      compact,
                'footprint':    1.0,
                'aspect_ratio': aspect_ratio
            })

    with open(path / 'suite2p' / f'plane{z}' / 'stat.npy', 'wb') as file:
        np.save(file, np.array(stat))
        file.flush()
    return

def build_stat(
    path:     Path,
    rois:     np.ndarray,
    min_size: int,
    Lz:       int,
    client:   Client,
    ) -> None:

    pfxn = partial(build_stat_on_plane, path=path, rois=rois, min_size=min_size)

    jobs = client.map(pfxn, range(Lz))
    for result in tqdm(as_completed(jobs), total=Lz, desc=format_log('Building stat.npy files')):
        pass
    return 

def build_ops_on_plane(
    path:   Path,
    ops:    dict,
    z:      int
    ) -> None:



    return

def build_ops(
    path:   Path,
    ops:    dict,
    Lz:     int,
    client: Client,
    ) -> None:

    pfxn = partial(build_ops_on_plane, path=path)

    jobs = client.map(pfxn, range(Lz))
    for result in tqdm(as_completed(jobs), total=Lz, desc=format_log('Building ops.npy files')):
        pass
    return 

def segment_by_anatomy(
    params: Params
    ) -> Params:

    ref_img = params.ref_img.copy()
    anatomy_params = params.anatomy

    if anatomy_params.method == ANATOMY_METHODS.TOPSEG:
        rois = run_topseg(ref_img, anatomy_params.roi_mask, anatomy_params.min_size, anatomy_params.blur_sigma)

        build_stat(params.output_dir, rois, anatomy_params.min_size, params.shape.Lz, params.dask.client)

        build_ops()



    elif anatomy_params.method == ANATOMY_METHODS.CELLPOSE:
        pass
    else:
        log.error("Anatomical segmentation method '%s' not recognized", params.anatomy.method)
        raise ValueError


    log.info('Anatomical parameters for Suite2p: %s', suite2p_params)





    params.anatomy           = suite2p_params
    params.anatomy_segmented = True
    return params
