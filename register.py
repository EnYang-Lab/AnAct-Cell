import logging
import voluseg

from pathlib import Path
from .params import Params


log = logging.getLogger(__name__)

def load_voluseg_params(
    params: Params
    ) -> dict:

    if len(params.activity.keys()) == 0:
        voluseg_params = voluseg.step0_define_parameters(
            dir_input    = params.input_dir,
            dir_output   = params.output_dir,
            registration = params.registration.mode,
            diam_cell    = params.anatomy.diameter,
            f_volume     = 2.0
        )
        voluseg_params = voluseg.load_parameters(voluseg_params)
    else:
        voluseg_params = params.activity

    dask_params = params.dask
    voluseg_params['dask_config'] = {
        'n_workers':          dask_params.n_workers,
        'n_cores_per_worker': dask_params.n_cores_per_worker,
        'memory_limit':       dask_params.memory_limit,
        'cluster_type':       dask_params.cluster_type
    }
    return voluseg_params

def register(
    params: Params
    ) -> None:

    voluseg_params = load_voluseg_params(params)

    client = voluseg.configure_dask_from_parameters(voluseg_params)
    log.info('Voluseg parameters: %s', voluseg_params)
    
    log.info('Processing images')
    voluseg.step1_process_volumes(voluseg_params)

    log.info('Registering images')
    voluseg.step2_align_volumes(voluseg_params)

    log.info('Masking images')
    voluseg.step3_mask_volumes(voluseg_params)

    params.activity   = voluseg_params
    params.registered = True
    return params

