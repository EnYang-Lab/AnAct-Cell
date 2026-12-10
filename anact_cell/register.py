"""
Copyright © 2026 AndrejLozevski
"""

import logging

from .io import load_voluseg_params, save_params, load_mean
from .params import Params

log = logging.getLogger(__name__)


def register(
    params: Params
    ) -> Params:
    import voluseg

    if params.registered and params.skip_completed:
        log.info('Skipping registration')
        return params

    voluseg_params = load_voluseg_params(params)
    log.info('Registration parameters for VoluSeg: %s', voluseg_params)
    
    log.info('Processing images')
    voluseg.step1_process_volumes(voluseg_params)

    log.info('Registering images')
    voluseg.step2_align_volumes(voluseg_params)

    log.info('Masking images')
    voluseg.step3_mask_volumes(voluseg_params)

    params.mean_img   = load_mean(params.output_dir / 'volume0.hdf5')
    params.activity   = voluseg_params
    params.registered = True

    save_params(params)
    return params

