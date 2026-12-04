import voluseg
import logging

from .io import load_mask, load_voluseg_params, load_params, save_params
from .params import Params

log = logging.getLogger(__name__)


def segment_by_activity(
    params: Params
    ) -> Params:

    if params.activity_segmented and params.skip_completed:
        load_params(params)
        return params

    voluseg_params  = load_voluseg_params(params)
    params.activity = voluseg_params
    log.info('Activity parameters for VoluSeg: %s', voluseg_params)

    #client = voluseg.get_dask_client()
    #log.info('Dask dashboard: %s', client.dashboard_link)

    log.info('Detecting cells')
    voluseg.step4_detect_cells(voluseg_params)

    log.info('Cleaning cells')
    voluseg.step5_clean_cells(voluseg_params)

    params.reg_dir            = params.output_dir / 'volumes' / '0'
    params.mask_img           = load_mask(params.output_dir / 'volume0.hdf5')
    params.activity           = voluseg_params
    params.activity_segmented = True
    save_params(params)
    return params

