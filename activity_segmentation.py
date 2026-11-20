import numpy as np

from .params import Params

log = logging.getLogger(__name__)

def load_voluseg_params(
    params: Params
    ) -> dict:

    voluseg_params = voluseg.step0_define_parameters(
        dir_input    = params.input_dir,
        dir_output   = params.output_dir,
        registration = params.registration.mode,
        diam_cell    = params.anatomy.diameter,
        f_volume     = 2.0,
        **params.activity
    )
    voluseg_params = voluseg.load_parameters(voluseg_params)

    dask_params = params.dask
    voluseg_params['dask_config'] = {
        'n_workers':          dask_params.n_workers,
        'n_cores_per_worker': dask_params.n_cores_per_worker,
        'memory_limit':       dask_params.memory_limit,
        'cluster_type':       dask_params.cluster_type
    }
    return parameters

def segment_by_activity(
    params: Params
    ) -> Params:

    voluseg_params
