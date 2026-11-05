import os
import h5py
import logging

import numpy as np
import tifffile as tf

from tqdm import tqdm
from pathlib import Path

from .utils import format_log
from .constants import EXTS


log = logging.getLogger(__name__)

def read_h5(
    filepath: Path,
    data_key: str
    ) -> np.ndarray:

    with h5py.File(filepath, 'r') as file:
        data = file[data_key][:]
    return np.array(data)

def read_tif(
    filepath: Path
    ) -> np.ndarray:

    data = tf.imread(filepath)
    return np.array(data)

def read_npy(
    filepath: Path
    ) -> np.ndarray:

    data = np.load(filepath)
    return data
    
def read_file(
    filepath: Path,
    ) -> np.ndarray

    if filepath.suffix in [EXTS.H5, EXTS.HDF5]:
        return read_h5(filepath, params.data_key)
    if filepath.suffix == EXTS.TIF:
        return read_tif(filepath)
    if filepath.suffix == EXTS.NPY:
        return read_npy(filepath)

    log.error('No file data found in %s', str(filepath))
    raise FileNotFoundError

def read_dims(
    filepath: Path,
    ) -> tuple:

    shape = read_file(filepath)
    if len(shape) == 3:
        return shape
    if len(shape) == 2:
        return 1, *shape
    
    log.error('Invalid data shape found in %s: %s', str(filepath), shape)
    raise ValueError

def copy_to_memmap(
    params: Params
    ) -> None:
    
    mem = np.memmap(params.temp_dir / params.temp_file, mode='w+', shape=params.shape.unpack(), dtype=params.dtype)

    files = sorted([file for file in params.input_dir.iterdir() if file.suffix[1:] == params.filetype])
    for i, file in tqdm(enumerate(files), desc=format_log('Copying files to memory-mapped file')):
        mem[i,:,:,:] = read_file(file)
    del mem
    return 

def load_memmap(
    params: Params
    readonly=True
    ) -> np.memmap:

    mode = 'r' if readonly else 'r+'
    mem = np.memmap(params.temp_dir / params.temp_file, mode=mode, shape=params.shape.unpack(), dtype=params.dtype)
    return mem

def delete_memmap(
    params: Params
    ) -> np.memmap:

    filepath = params.temp_dir / params.temp_file
    if not filepath.exists():
        return

    try:
        os.remove(filepath)
    except e as Exception:
        log.error('Error occured when attempting to delete memmap file')
        raise e
    return

    

    
