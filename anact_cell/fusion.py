"""
Copyright © 2026 AndrejLozevski
"""

import logging
import numpy as np
import skimage as ski

from tqdm import tqdm
from functools import partial
#from dask.distributed import as_completed
from distributed import as_completed

from .io import load_suite2p_data, load_voluseg_data, load_mask, save_fused_data, save_params
from .utils import create_batches, format_log
from .params import Params
from .filtering import local_standard_deviation, filter_cells
from .constants import ANATOMICAL_IMG_TYPES

log = logging.getLogger(__name__)


def adjust_rois(
    arr:  np.ndarray
    ) -> tuple[np.ndarray, list[int], list[int]]:

    uniq = np.unique(arr)
    uniq = uniq[uniq != -1]
    if uniq.size == 0:
        return np.zeros_like(arr, dtype=arr.dtype)
    assert all(uniq >= 0)

    lmin = 0
    lmax = int(uniq.max())

    offs   = lmin
    lut    = np.arange(lmax - lmin + 1, dtype=arr.dtype)
    lut[:] = -999

    lut[uniq - offs] = np.arange(len(uniq)) + offs

    out       = arr.copy()
    mask      = (arr >= lmin) & (arr <= lmax)
    out_vals  = arr[mask] - offs
    out[mask] = lut[out_vals.astype(np.int64)]

    full    = np.arange(lmin, lmax +1)
    mask    = np.in1d(full, uniq, assume_unique=True)
    missing = full[~mask].tolist()
    return out, uniq, missing

def remove_rois(
    arr:  np.ndarray,
    rois: np.ndarray | list[int],
    keep: bool
    ) -> np.ndarray:

    if keep:
        keep = np.array(rois)
        mask = np.isin(arr, rois)
        arr[~mask] = arr.min()
    else:
        lookup = np.zeros(arr.max() + 1, bool)
        lookup[rois] = True
        arr[lookup[arr]] = arr.min()
    return arr

def filter_and_fuse(
    params: Params
    ) -> Params:

    Vcells, Vtraces, VLc = load_voluseg_data(params)
    Scells, Straces, SLc = load_suite2p_data(params)

    filtering_params = params.filtering
    if filtering_params.anatomical_img == ANATOMICAL_IMG_TYPES.REF_IMG:
        img = params.ref_img
    elif filtering_params.anatomical_img == ANATOMICAL_IMG_TYPES.MEAN_IMG:
        img = params.mean_img
    else:
        log.error("Anatomical image type '%s' not recognized", filtering_params.anatomical_img)
        raise ValueError

    if filtering_params.anatomy_filtering:
        if filtering_params.force_activity_mask:
            log.info('Removing anatomically-derived cells outside of activity mask')
            Vmask = load_mask(params.output_dir / 'volume0.hdf5')

            Scells[~Vmask] = Srois.min()
            Scells, keep, _ = adjust_rois(Scells)
            Straces = Straces[keep,:]
            SLc = len(keep)
            log.info('Removed %s anatomically-derived cells outside of activity mask (SLc): %s', len(_), SLc)
            del Vmask, keep, _
        
        batches = create_batches(range(SLc), params.b_size)
        pfxn = partial(
            filter_cells,
            cells=Scells,
            dim=params.shape.unpack()[1:],
            res=params.resolution.unpack()[1:],
            voxels_range=filtering_params.voxels_range,
            diameter_range=filtering_params.diameter_range,
            min_roundness=filtering_params.min_roundness,
            min_convexity=filtering_params.min_convexity if filtering_params.check_convexity else 0.0
        )

        remove = []
        jobs = params.dask.client.map(pfxn, batches)
        for job in tqdm(as_completed(jobs), total=len(batches), desc=format_log('Filtering anatomically-derived cells')):
            remove.extend(job.result())
        if len(filtering_params.anatomy_passthrough_ids) > 0:
            remove = [cell for cell in remove if cell not in filtering_params.anatomy_passthrough_ids]

        Scells = remove_rois(Scells, remove, keep=False)
        Scells, keep, _ = adjust_rois(Scells)
        Straces = Straces[keep,:]
        SLc = len(keep)
        log.info('Removed %s anatomically-derived cells (SLc): %s', len(_), SLc)
        del batches, pfxn, jobs, remove, keep, _

    if filtering_params.activity_filtering:
        if filtering_params.force_anatomy_mask:
            log.info('Removing activity-derived cells outside of anatomical mask')
            pfxn = partial(
                local_standard_deviation,
                w=filtering_params.kernel_width,
                vol=img
            )

            anat_img = np.empty(params.shape.unpack()[1:], bool)
            jobs = params.dask.client.map(pfxn, range(params.shape.Lz))
            for job in tqdm(as_completed(jobs), total=params.shape.Lz, desc=format_log('Building anatomical img')):
                z, plane = job.result()
                anat_img[z,:,:] = plane
            
            p1, p2   = filtering_params.normalization_percentile
            norm_img = pnormalize(img,      p1, p2, clip=True)
            anat_img = pnormalize(anat_img, p1, p2, clip=True)

            w1, w2   = filtering_params.anatomy_weights
            anat_img = anat_img * w1 + norm_img * w2
            mask     = anat_img >= np.percentile(anat_img, params.anatomy_percentile)

            Vcells[~mask] = Vcells.min()
            Vcells, keep, _ = adjust_rois(Vcells)
            Vtraces = Vtraces[keep,:]
            VLc = len(keep)
            log.info('Removed %s activity-derived cells outside of anatomical mask (VLc): %s', len(_), VLc)
            del pfxn, jobs, p1, p2, w1, w2, norm_img, anat_img, mask, _

        batches = create_batches(range(VLc), params.b_size)
        pfxn = partial(
            filter_cells,
            cells=Vcells,
            dim=params.shape.unpack()[1:],
            res=params.resolution.unpack()[1:],
            voxels_range=filtering_params.voxels_range,
            diameter_range=filtering_params.diameter_range,
            min_roundness=filtering_params.min_roundness,
            min_convexity=filtering_params.min_convexity if filtering_params.check_convexity else 0.0
        )

        remove = []
        jobs = params.dask.client.map(pfxn, batches)
        for job in tqdm(as_completed(jobs), total=len(batches), desc=format_log('Filtering activity-derived cells')):
            remove.extend(job.result())

        Vcells = remove_rois(Vcells, remove, keep=False)
        Vcells, keep, _ = adjust_rois(Vcells)
        Vtraces = Vtraces[keep,:]
        VLc = len(keep)
        log.info('Removed %s activity-derived cells (VLc): %s', len(_), VLc)
        del batches, pfxn, jobs, remove, keep, _

    if filtering_params.anatomy_filtering or filtering_params.activity_filtering:
        params.cells_filtered = True
    else:
        params.cells_filtered = False

    Smask = Scells > Scells.min()
    Vcells[Smask] = Vcells.min()
    Vcells = ski.morphology.remove_small_objects(Vcells + 1, filtering_params.voxels_range[0]) - 1
    Vcells, keep, _ = adjust_rois(Vcells)
    Vtraces = Vtraces[keep,:]
    VLc = len(keep)
    log.info('Removed %s redundant activity-derived cells (VLc): %s', len(_), VLc)
    del keep, _

    FLc = SLc + VLc
    Fcells = Vcells.copy()
    Fcells[Smask] = Scells[Smask] + VLc
    log.info('Fused anatomy- and activity-derived cells (FLc): %s', FLc)

    Ftraces = np.empty((FLc, params.shape.Lt), np.float32)
    Ftraces[:VLc,:]  = Vtraces
    Ftraces[-SLc:,:] = Straces

    Lt, Lz, Ly, Lx = params.shape.unpack()
    log.info('Data joined (FLc, SLc, VLc, Lt, Lz, Ly, Lx): (%s, %s, %s, %s, %s, %s, %s)', FLc, SLc, VLc, Lt, Lz, Ly, Lx)

    act_ids  = np.arange(0, VLc)
    anat_ids = np.arange(FLc - SLc, FLc)

    params.dask.close_client()
    save_fused_data(params, Fcells, Ftraces, anat_ids, act_ids)
    log.info("Fused segmentation results saved to '%s'", params.output_dir / params.output_file)

    params.cells_fused = True
    save_params(params)
    return params

