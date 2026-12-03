import logging
import voluseg

from pathlib import Path

from .io import load_voluseg_params
from .params import Params


log = logging.getLogger(__name__)


def register(
    params: Params
    ) -> Params:

    if params.registered and params.skip_completed:
        return params

    voluseg_params = load_voluseg_params(params)

    client = voluseg.configure_dask_from_parameters(voluseg_params, force_new=False)
    log.info('Registration parameters for VoluSeg: %s', voluseg_params)
    
    log.info('Processing images')
    voluseg.step1_process_volumes(voluseg_params)

    log.info('Registering images')
    voluseg.step2_align_volumes(voluseg_params)

    log.info('Masking images')
    voluseg.step3_mask_volumes(voluseg_params)
    client.close()

    params.activity   = voluseg_params
    params.registered = True
    return params

