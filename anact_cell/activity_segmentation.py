"""
Copyright © 2026 AndrejLozevski
"""

import logging

from .io import load_mask, load_voluseg_params, save_params
from .params import Params
from .constants import REGISTRATION_TYPES

log = logging.getLogger(__name__)


def segment_by_activity(
    params: Params
    ) -> Params:
    import voluseg

    params.dask.init_client()
    if params.activity_segmented and params.skip_completed:
        log.info('Skipping activity segmentation')
        return params

    voluseg_params  = load_voluseg_params(params)
    params.activity = voluseg_params
    log.info('Activity parameters for VoluSeg: %s', voluseg_params)

    if not params.registration.registration_type == REGISTRATION_TYPES.ANTS:
        voluseg.step1_process_volumes(voluseg_params)
        voluseg.step2_align_volumes(voluseg_params)
        voluseg.step3_mask_volumes(voluseg_params)
    else:
        params.reg_dir = params.output_dir / 'volumes' / '0'

    log.info('Detecting cells')
    voluseg.step4_detect_cells(voluseg_params)

    log.info('Cleaning cells')
    voluseg.step5_clean_cells(voluseg_params)

    params.mask_img           = load_mask(params)
    params.activity           = voluseg_params
    params.activity_segmented = True
    save_params(params)
    return params

