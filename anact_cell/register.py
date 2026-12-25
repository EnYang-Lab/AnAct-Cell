"""
Copyright © 2026 AndrejLozevski
"""

import logging

from .io import load_voluseg_params, save_params, load_mean, load_suite2p_params, save_reg_files
from .params import Params
from .constants import REGISTRATION_TYPES

log = logging.getLogger(__name__)


def register(
    params: Params
    ) -> Params:
    import voluseg

    params.dask.init_client()
    params.reg_dir = params.output_dir / 'voluseg' / 'volumes' / '0'
    if params.registered and params.skip_completed:
        log.info('Skipping registration')
        return params

    if params.registration.registration_type == REGISTRATION_TYPES.ANTS:
        voluseg_params = load_voluseg_params(params)
        log.info('Registration parameters for VoluSeg: %s', voluseg_params)
        
        log.info('Processing images')
        voluseg.step1_process_volumes(voluseg_params)

        log.info('Registering images')
        voluseg.step2_align_volumes(voluseg_params)

        log.info('Masking images')
        voluseg.step3_mask_volumes(voluseg_params)

        params.reg_dir    = params.output_dir / 'voluseg' / 'volumes' / '0'
        params.mean_img   = load_mean(params)
        params.activity   = voluseg_params
        params.registered = True
    elif params.registration.registration_type == REGISTRATION_TYPES.PXC:
        s2p_params = load_suite2p_params(params)
        log.info('Registration parameters for Suite2p-powered PXC : %s', s2p_params)


        params.reg_dir    = params.output_dir / 'voluseg' / 'volumes' / '0'
        params.mean_img   = load_mean(params)
        params.activity   = voluseg_params
        params.registered = True
    else:
        log.error("Registration type '%s' not recognized", params.registration.registration_type)
        raise ValueError

    save_params(params)
    return params

