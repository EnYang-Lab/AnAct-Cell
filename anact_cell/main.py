"""
Copyright © 2026 AndrejLozevski
"""

import time
import logging

from .utils import format_time
from .params import Params, default_params
from .register import register
from .activity_segmentation import segment_by_activity
from .preprocessing import preprocess_data
from .anatomical_segmentation import segment_by_anatomy
from .fusion import filter_and_fuse

log = logging.getLogger(__name__)


def run_pipeline(
    params: Params
    ) -> Params:

    t0 = time.time()
    params.validate()

    try:
        #params.dask.init_client()
        params.preset_tuning()

        log.info('Running pipeline with params:')
        params.summarize()

        log.info('>>> Starting registeration step <<<')
        params = register(params)

        log.info('>>> Starting activity-guided segmentation step <<<')
        params = segment_by_activity(params)

        log.info('>>> Starting preprocessing step <<<')
        params = preprocess_data(params)

        log.info('>>> Starting anatomically-guided segmentation step <<<')
        params = segment_by_anatomy(params)

        log.info('>>> Starting filtering and fusing cells step <<<')
        params = filter_and_fuse(params)

        dt = time.time() - t0
        log.info('Segmentation pipeline completed in %s', format_time(dt))
    finally:
        params.dask.close_client()
    return params


if __name__ == '__main__':
    _ = run_pipeline(default_params)
