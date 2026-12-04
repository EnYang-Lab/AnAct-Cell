"""
Copyright © 2026 AndrejLozevski
"""

import logging
import numpy as np
import skimage as ski

from tqdm import tqdm
from functools import partial

from .io import load_suite2p_data, load_voluseg_data, load_mask, save_fused_data, load_params
from .params import Params
from .filtering import local_standard_deviation, filter_cells
from .constants import ANATOMICAL_IMG_TYPES

log = logging.getLogger(__name__)


def filter_and_fuse(
    params: Params
    ) -> Params:

    Vcells, Vtraces, VLc = load_voluseg_data(params)
    Scells, Straces, SLc = load_suite2p_data(params)

    if fusion.filtering.anatomical_img == ANATOMICAL_IMG_TYPES.REF_IMG:
        img = params.ref_img
    elif fusion.filtering.anatomical_img == ANATOMICAL_IMG_TYPES.MEAN_IMG:
        img = params.mean_img
    else:
        log.error("Anatomical image type '%s' not recognized", params.filtering.anatomical_img)
        raise ValueError

    if params.filtering.anatomy_filtering:
        if params.filtering_params.force_activity_mask:
            log.info('Removing anatomically-derived cells outside of activity mask')
            Vmask = load_mask(params.output_dir / 'volume0.hdf5')

            Scells[~Vmask] = Srois.min()
            Scells, keep, _ = adjust_cells(Scells)
            Straces = Straces[keep,:]
            SLc = len(keep)
            log.info('Removed %s anatomically-derived cells outside of activity mask (SLc): %s', len(_), SLc)
            del Vmask, keep, _
        
        batches = it.batched(range(SLc), params.b_size)
        pfxn = partial(
            filter_cells,
            cells=Scells,
            res=params.resolution.unpack()[1:],
            voxels_range=params.filtering.voxels_range,
            diameter_range=params.filtering.diameter_range,
            min_roundness=params.filtering.min_roundness,
            min_convexity=params.filtering.min_convexity if params.filtering.check_convexity else 0.0
        )

        remove = []
        jobs = params.client.map(pfxn, batches)
        for result in tqdm(as_completed(jobs), total=len(batches), desc=format_log('Filtering anatomically-derived cells')):
            remove.extend(result)
        if len(params.filtering.anatomy_passthrough_ids) > 0:
            remove = [cell for cell in remove if cell not in params.filtering.anatomy_passthrough_ids]

        Scells = remove_cells(Scells, remove)
        Scells, keep, _ = adjust_cells(Scells)
        Straces = Straces[keep,:]
        SLc = len(keep)
        log.info('Removed %s anatomically-derived cells (SLc): %s', len(_), SLc)
        del batches, pfxn, jobs, remove, keep, _

    if params.filtering_params.activity_filtering:
        if params.filtering_params.force_anatomy_mask:
            log.info('Removing activity-derived cells outside of anatomical mask')
            pfxn = partial(
                local_standard_deviation,
                w=params.filtering.kernel_width,
                vol=img
            )

            anat_img = np.empty(params.shape.unpack()[1:], bool)
            jobs = params.client.map(pfxn, range(params.shape.Lz))
            for result in tqdm(as_completed(jobs), total=params.shape.Lz, desc=format_log('Building anatomical img')):
                z, plane = result
                anat_img[z,:,:] = plane
            
            p1, p2   = params.filtering.normalization_percentile
            norm_img = pnormalize(img,      p1, p2, clip=True)
            anat_img = pnormalize(anat_img, p1, p2, clip=True)

            w1, w2   = params.filtering.anatomy_weights
            anat_img = anat_img * w1 + norm_img * w2
            mask     = anat_img >= np.percentile(anat_img, params.anatomy_percentile)

            Vcells[~mask] = Vcells.min()
            Vcells, keep, _ = adjust_cells(Vcells)
            Vtraces = Vtraces[keep,:]
            VLc = len(keep)
            log.info('Removed %s activity-derived cells outside of anatomical mask (VLc): %s', len(_), VLc)
            del pfxn, jobs, p1, p2, w1, w2, norm_img, anat_img, mask, _

        batches = it.batched(range(VLc), params.b_size)
        pfxn = partial(
            filter_cells,
            cells=Vcells,
            res=params.resolution.unpack()[1:],
            voxels_range=params.filtering.voxels_range,
            diameter_range=params.filtering.diameter_range,
            min_roundness=params.filtering.min_roundness,
            min_convexity=params.filtering.min_convexity if params.filtering.check_convexity else 0.0
        )

        remove = []
        jobs = params.client.map(pfxn, batches)
        for result in tqdm(as_completed(jobs), total=len(batches), desc=format_log('Filtering activity-derived cells')):
            remove.extend(result)

        Vcells = remove_cells(Vcells, remove)
        Vcells, keep, _ = adjust_cells(Vcells)
        Vtraces = Vtraces[keep,:]
        VLc = len(keep)
        log.info('Removed %s activity-derived cells (VLc): %s', len(_), VLc)
        del batches, pfxn, jobs, remove, keep, _

    if params.filtering.anatomy_filtering or params.filtering.activity_filtering:
        params.cells_filtered = True
    else:
        params.cells_filtered = False

    Smask = Scells > Scells.min()
    Vcells[Smask] = Vcells.min()
    Vcells = ski.remove_small_objects(Vcells + 1, params.filtering.voxels_range[0]) - 1
    Vcells, keep, _ = adjust_cells(Vcells)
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

