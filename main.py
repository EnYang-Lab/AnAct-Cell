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

import os
import sys
import time
import shutil
import logging
import multiprocessing

from dask                   import delayed
from distributed            import Client, as_completed

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def run_pipeline(
    params: Params
    ) -> None:

    t0 = time.time()
    params.validate()

    log.info('Running pipeline with params:')
    params.summarize()

    log.info('>>> Registering images <<<')
    params = register(params)

    log.info('>>> Preprocessing images <<<')
    data = preprocess_data(params)

    log.info('>>> Running anatomically-guided segmentation <<<')

    log.info('>>> Running activity-guided segmentation <<<')

    log.info('>>> Filtering and fusing cells <<<')
    params = filter_and_fuse(params)

    dt = time.time() - t0
    log.info('Segmentation pipeline completed in %s', format_time(dt))
    return params


if __name__ == '__main__':
    _ = run_pipeline(default_params)
