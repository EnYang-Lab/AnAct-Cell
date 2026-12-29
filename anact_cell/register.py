"""
Copyright © 2026 AndrejLozevski
"""

import logging

from suite2p.run_s2p import run_s2p

from .io import load_voluseg_params, load_suite2p_params, save_params, load_suite2p_params, save_reg_files
from .utils import prep_dir
from .params import Params
from .constants import REGISTRATION_TYPES

log = logging.getLogger(__name__)


def register_pxc(
    params: Params
    ) -> Params:

    params  = load_suite2p_params(params)
    ops     = params.anatomy.s2p_ops
    updates = {
        'do_registration': 2,
        'roidetect':       False,
        'spikedetect':     False
    }
    ops.update(updates)
    ops = run_s2p(ops=ops)
    return params

def register(
    params: Params
    ) -> Params:
    import voluseg

    params.dask.init_client()
    params.reg_dir = params.output_dir / 'volumes' / '0'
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

        params.reg_dir    = prep_dir(params.output_dir / 'volumes' / '0', mkdir=False)
        params.reg_key    = 'volume'
        params.activity   = voluseg_params
        params.registered = True
    elif params.registration.registration_type == REGISTRATION_TYPES.PXC:
        params = load_suite2p_params(params)
        log.info('Registration parameters for Suite2p-powered PXC : %s', s2p_params)

        register_pxc(params)

        log.info('Saving registered movie')
        params.reg_dir = prep_dir(params.reg_dir, True)
        save_reg_files(params)

        params.activity   = voluseg_params
        params.registered = True
    else:
        log.error("Registration type '%s' not recognized", params.registration.registration_type)
        raise ValueError

    save_params(params)
    return params

