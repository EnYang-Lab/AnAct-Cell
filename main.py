import time
import logging

import numpy as np
import scipy as sp
import skimage as ski
import suite2p as s2p
import tifffile as tf

from pathlib import Path
from dataclasses import dataclass

from .utils import format_time
from .params import Params, default_params
from .register import register
from .constants import MICROSCOPES, LABELS
from .preprocessing import preprocess_data
from .fusion import filter_and_fuse

######

import multiprocessing
from dask                   import delayed
from distributed            import Client, as_completed

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def run_pipeline(
    params: Params
    ) -> None:

    t0 = time.time()
    params.validate()
    params.preset_tuning()

    log.info('Running pipeline with params:')
    params.summarize()

    log.info('>>> Starting registeration step <<<')
    params.dask.init_client()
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
    return params


if __name__ == '__main__':
    _ = run_pipeline(default_params)
