import logging

import numpy as np
import skimage as ski
import suite2p as s2p
import tifffile as tf

from pathlib import Path
from .params import Params, default_params
from .preprocessing import preprocess_2p_data, preprocess_1p_data
from .register import register
from .constants import MICROSCOPES, LABELS
from dataclasses import dataclass

######

import os
import sys
import time
import h5py
import math
import shutil
import logging
import multiprocessing

import cv2                   as cv
import zarr                  as zr
import numpy                 as np
import tifffile              as tiff
import matplotlib.pyplot     as plt
import xml.etree.ElementTree as ET

from tqdm                   import tqdm
from dask                   import delayed
from pathlib                import Path
from suite2p.io             import combined
from suite2p.io.h5          import h5py_to_binary
from suite2p.io.tiff        import tiff_to_binary
from suite2p.run_s2p        import run_s2p, default_ops
from suite2p.detection      import detect
from suite2p.extraction     import create_masks_and_extract, enhanced_mean_image, preprocess, oasis
from suite2p.classification import classify, builtin_classfile
from matplotlib.colors      import LogNorm
from distributed            import Client, as_completed
from scipy.ndimage          import maximum_filter, binary_dilation
from skimage.morphology import binary_dilation as bin_d
from skimage.morphology import binary_erosion as bin_e

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def run_pipeline(
    params: Params
    ) -> None:

    log.info('Running pipeline with params:')
    params.summarize()

    log.info('Registering images')
    params = register(params)

    log.info('Preprocessing images')
    if params.microscope == MICROSCOPES.TWO_PHOTON:
        preprocess_2p_data(params)
    if params.microscope == MICROSCOPES.ONE_PHOTON:
        preprocess_1p_data(params)
    else:
        log.error("Microscopy type '%s' not recognized", params.microscope)
        raise ValueError






    return


if __name__ == '__main__':
    run_pipeline(default_params)
