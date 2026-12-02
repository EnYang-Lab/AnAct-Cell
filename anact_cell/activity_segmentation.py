import voluseg
import numpy as np

from .io import load_mask
from .utils import load_voluseg_params
from .params import Params

log = logging.getLogger(__name__)


def segment_by_activity(
    params: Params
    ) -> Params:

    voluseg_params = load_voluseg_params(params)
    log.info('Activity parameters for VoluSeg: %s', voluseg_params)

    client = voluseg.configure_dask_from_parameters(params)
    log.info('Dask dashboard: %s', client.dashboard_link)

    log.info('Detecting cells')
    voluseg.step4_detect_cells(voluseg_params)

    log.info('Cleaning cells')
    voluseg.step5_detect_cells(voluseg_params)

    params.reg_dir            = params.output_dir / 'volumes' / '0'
    params.mask_img           = load_mask(params.output_dir / 'volume0.hdf5')
    params.activity           = voluseg_params
    params.activity_segmented = True
    return params

