import h5py
import logging
import voluseg

import numpy as np
import tifffile as tf

from pathlib import Path
from typing import TypeVar
from datetime import datetime

log = logging.getLogger(__name__)
T = TypeVar('T')

def normalize(
    arr:        np.ndarray,
    vmin:       float | None,
    vmax:       float | None,
    clip:       bool
    ) -> np.ndarray:

    arr = arr.astype(np.float32)
    if not vmin:
        vmin = arr.min()
    if not vmax:
        vmax = arr.max()
    if vmin == vmax:
        lnk.meta.Error("Cannot normalize array where vmin equals vmax", error=ZeroDivisionError)

    if clip:
        arr = np.clip(arr, vmin, vmax)

    arr -= vmin
    arr /= (vmax - vmin)
    return arr

def pnormalize(
    arr:  np.ndarray,
    pmin: float,
    pmax: float,
    clip: bool
    ) -> np.ndarray:

    if not pmin < pmax:
        lnk.meta.Error("Min percentile must be less than max percentile", error=ValueError)

    vmin = np.percentile(arr, pmin)
    vmax = np.percentile(arr, pmax)
    arr = normalize(arr, vmin, vmax, clip)
    return arr

def norm_uint16(
    arr: np.ndarray
    ) -> np.ndarray:

    arr = normalize(arr, clip=False)
    arr *= 65535
    arr = np.round(arr).astype(np.uint16)
    return arr

def circle_mask(
    d: int
    ) -> np.ndarray:

    r    = d/2
    y, x = np.ogrid[:d,:d]
    mask = (x - r + 0.5)**2 + (y - r + 0.5)**2 <= r**2
    return mask

def safe_input(
    prompt: str,
    dtype: type[T]
    ) -> T:

    while True: 
        try:
            response = input(format_log(prompt))
            parsed = dtype(response)
            return parsed
        except (ValueError, TypeError):
            log.info('Input must be of type %s. Try again', dtype)
    return

def format_log(
    message: str
    ) -> str:

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S,%f")[:-3]
    formatted = f"{timestamp} - INFO - {message}"
    return formatted

def format_time(
    delta_t: float
    ) -> str:

    secs = delta_t % 60
    mins = int((delta_t % 3600) // 60)
    hour = int(delta_t // 3600)
    
    if hour > 0:
        return f"{hour}h {mins}m {secs:.2f}s"
    if mins > 0:
        return f"{mins}m {secs:.2f}s"
    else:
        return f"{secs:.2f}s"


