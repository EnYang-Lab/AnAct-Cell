"""
Copyright © 2026 AndrejLozevski
"""

import logging

import numpy as np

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

    if vmin is None:
        vmin = arr.min()
    if vmax is None:
        vmax = arr.max()

    arr = arr.astype(np.float32)
    if not vmin:
        vmin = arr.min()
    if not vmax:
        vmax = arr.max()
    if vmin == vmax:
        return np.zeros_like(arr, dtype=np.float32)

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
        log.error("Min percentile must be less than max percentile")
        raise ValueError

    vmin = np.percentile(arr, pmin)
    vmax = np.percentile(arr, pmax)
    arr = normalize(arr, vmin, vmax, clip)
    return arr

def norm_uint16(
    arr: np.ndarray
    ) -> np.ndarray:

    arr = normalize(arr, vmin=arr.min(), vmax=arr.max(), clip=False)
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

def create_batches(
    arr:    list,
    b_size: int
    ) -> list[list]:

    q, r = divmod(len(arr), b_size)
    Lb   = q if r == 0 else q + 1

    batches = [
        [arr[i] for i in range(
            b * b_size,
            min((b+1) * b_size, len(arr)))
        ] for b in range(Lb)
    ]
    return batches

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

def prep_dir(
    _dir,
    mkdir=False
    ) -> Path:

    if isinstance(_dir, str):
        _dir = Path(_dir)
    elif not isinstance(_dir, Path):
        log.error('Directory must be a path: %s', _dir)
        raise ValueError

    if mkdir:
        _dir.mkdir(exist_ok=True)
    elif not _dir.exists():
        log.error('Directory does not exist: %s', _dir)
        raise FileNotFoundError
    return _dir

