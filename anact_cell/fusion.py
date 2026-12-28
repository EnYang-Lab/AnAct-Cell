"""
Copyright © 2026 AndrejLozevski
"""

import logging
import numpy as np
import skimage as ski

from tqdm import tqdm
from functools import partial
from dask.distributed import as_completed

from .io import load_suite2p_data, load_voluseg_data, load_mask, save_fused_data, save_params
from .utils import create_batches, format_log, pnormalize
from .params import Params
from .filtering import local_standard_deviation, filter_cells
from .constants import ANATOMICAL_IMG_TYPES

log = logging.getLogger(__name__)


def adjust_rois(
    arr:  np.ndarray
    ) -> tuple[np.ndarray, list[int], list[int]]:

    uniq = np.unique(arr[arr > 0])
    out  = np.full(arr.shape, -1, dtype=np.int64)
    rois = arr >= 0

    if uniq.size:
        out[rois] = np.searchsorted(uniq, arr[rois])
        missing   = np.setdiff1d(np.arange(int(uniq[-1]) + 1), uniq).tolist()
    else:
        missing = []
    return out, uniq, missing


def remove_rois(
    arr:  np.ndarray,
    rois: np.ndarray | list[int],
    keep: bool
    ) -> np.ndarray:

    selected = np.isin(arr, rois)
    arr[~selected if keep else selected] = -1
    return arr

def filter_and_fuse(
    params: Params
    ) -> Params:
    params.dask.init_client()
    Vrois, Vtraces, VLc = load_voluseg_data(params)
    Srois, Straces, SLc = load_suite2p_data(params)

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
            Vmask = load_mask(params)

            Srois[~Vmask] = -1
            Srois, keep, _ = adjust_rois(Srois)
            Straces = Straces[keep,:]
            SLc = len(keep)
            log.info('Removed %s anatomically-derived cells outside of activity mask (SLc): %s', len(_), SLc)
            del Vmask, keep, _
        
        batches = create_batches(range(SLc), params.b_size)
        pfxn = partial(
            filter_cells,
            cells=Srois,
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

        Srois = remove_rois(Srois, remove, keep=False)
        Srois, keep, _ = adjust_rois(Srois)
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

            anat_img = np.empty(params.shape.unpack()[1:], np.float32)
            jobs = params.dask.client.map(pfxn, range(params.shape.Lz))
            for job in tqdm(as_completed(jobs), total=params.shape.Lz, desc=format_log('Building anatomical img')):
                z, plane = job.result()
                anat_img[z,:,:] = plane
            
            p1, p2   = filtering_params.normalization_percentile
            norm_img = pnormalize(img,      p1, p2, clip=True)
            anat_img = pnormalize(anat_img, p1, p2, clip=True)

            w1, w2   = filtering_params.anatomy_weights
            anat_img = anat_img * w1 + norm_img * w2
            mask     = anat_img >= np.percentile(anat_img, filtering_params.anatomy_percentile)

            Vrois[~mask] = Vrois.min()
            Vrois, keep, _ = adjust_rois(Vrois)
            Vtraces = Vtraces[keep,:]
            VLc = len(keep)
            log.info('Removed %s activity-derived cells outside of anatomical mask (VLc): %s', len(_), VLc)
            del pfxn, jobs, p1, p2, w1, w2, norm_img, anat_img, mask, _

        batches = create_batches(range(VLc), params.b_size)
        pfxn = partial(
            filter_cells,
            cells=Vrois,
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

        Vrois = remove_rois(Vrois, remove, keep=False)
        Vrois, keep, _ = adjust_rois(Vrois)
        Vtraces = Vtraces[keep,:]
        VLc = len(keep)
        log.info('Removed %s activity-derived cells (VLc): %s', len(_), VLc)
        del batches, pfxn, jobs, remove, keep, _

    if filtering_params.anatomy_filtering or filtering_params.activity_filtering:
        params.cells_filtered = True
    else:
        params.cells_filtered = False

    Smask = Srois > -1
    Vrois[Smask] = Vrois.min()
    _rois, _sizes = np.unique(Vrois[Vrois >= 0], return_counts=True)
    Vrois = remove_rois(Vrois, _rois[_sizes < filtering_params.voxels_range[0]], keep=False)
    Vrois, keep, _ = adjust_rois(Vrois)
    Vtraces = Vtraces[keep,:]
    VLc = len(keep)
    log.info('Removed %s redundant activity-derived cells (VLc): %s', len(_), VLc)
    del _rois, _sizes, keep, _

    FLc = SLc + VLc
    Frois = Vrois.copy()
    Frois[Smask] = Srois[Smask] + VLc
    log.info('Fused anatomy- and activity-derived cells (FLc): %s', FLc)

    Ftraces = np.concatenate((Vtraces, Straces), axis=0).astype(np.float32, copy=False)

    Lt, Lz, Ly, Lx = params.shape.unpack()
    log.info('Data joined (FLc, SLc, VLc, Lt, Lz, Ly, Lx): (%s, %s, %s, %s, %s, %s, %s)', FLc, SLc, VLc, Lt, Lz, Ly, Lx)

    act_ids  = np.arange(0, VLc)
    anat_ids = np.arange(FLc - SLc, FLc)

    params.dask.close_client()
    save_fused_data(params, Frois, Ftraces, anat_ids, act_ids)
    log.info("Fused segmentation results saved to '%s'", params.output_dir / params.output_file)

    params.cells_fused = True
    save_params(params)
    return params

