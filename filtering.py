import math
import logging
import h5py as hp
import numpy as np
import scipy as sp
import skimage as ski

from tqdm import tqdm
from pathlib import Path
from functools import partial
from .params import params, Params

log = logging.getLogger(__name__)


def circle_mask(
    d: int
    ) -> np.ndarray:

    r    = d/2
    y, x = np.ogrid[:d,:d]
    mask = (x - r + 0.5)**2 + (y - r + 0.5)**2 <= r**2
    return mask

def local_standard_deviation(
    z:   int,
    w:   int,
    vol: np.ndarray
    ) -> tuple[int, np.ndarray]:

    img    = vol[z,:,:]
    mask   = circle_mask(w)
    Ly, Lx = img.shape
    
    r      = w//2
    padded = np.pad(img, r, mode='reflect')
    stdv   = np.empty((Ly,Lx), np.float32)

    for y, x in it.product(range(r, Ly - r), range(r, Lx - r)):
        kernel = padded[y-r:y+r+1, x-r:x+r+1][mask]
        stdv[y-r, x-r] = np.std(kernel)
    return z, stdv

def scale_range(
    diameter_range: tuple[float, float],
    res:            tuple[float, float, float]
    ) -> tuple[tuple[float, float, float], tuple[float, float, float]]:

    Rz, Ry, Rx = res

    scale = (Ry + Rx)/(2 * Rz)
    dmin, dmax = diameter_range
    min_dims = (
        max(1, min(math.floor(dmin * scale), Lz)),
        dmin,
        dmin
    )
    max_dims = (
        max(1, min(math.ceil(dmax * scale), Lz)),
        dmax,
        dmax
    )
    return min_dims, max_dims

def filter_cells(
    batch:          list[int] | np.ndarray,
    cells:          np.ndarray,
    res:            tuple[float, float, float],
    voxels_range:   tuple[int, int],
    diameter_range: tuple[float, float],
    min_roundness:  float,
    min_convexity:  float
    ) -> list[int]

    Rz, Ry, Rx = res
    min_dims, max_dims = scale_range(diameter_range, res)
    locs = sp.ndimage.find_objects(cells + 1, max_label=np.max(cells) + 1)

    remove = [] 
    for i, c in enumerate(batch):
        cell = locs[c]
        if cell is None:
            remove.append(c)
            continue

        dims = np.array(dim.stop - dim.start for dim in cell])
        if any(dim < dmin or dim > dmax for dim, dmin, dmax in zip(dims, min_dims, max_dims)):
            remove.append(c)
            continue
        dz, dy, dx = [d*r for d, r in zip(dims, res)]
        
        loc = np.argwhere(cells[cell] == c).astype(np.float32)
        voxels = len(loc)
        if not (voxels_range[0] <= voxels <= voxels_range[1]):
            remove.append(c)
            continue

        if not (roundness_range[0] <= min(dy/dx, dx/dy) <= roundness_range[1]):
            remove.append(c)
            continue

        if min_convexity > 0.0:
            loc  = np.array(loc) * np.array([Rz,Ry,Rx])[None,:]
            rank = np.sum([dim > 1 for dim in dims])
            if rank <= 1:
                remove.append(c)
                continue
            elif rank == 2:
                if dims[0] == 1:
                    hull = sp.spatial.ConvexHull(loc[:,[1,2]]).volume
                if dims[1] == 1:
                    hull = sp.spatial.ConvexHull(loc[:,[0,2]]).volume
                else:
                    hull = sp.spatial.ConvexHull(loc[:,[0,1]]).volume

            V_hull = hull + dy + dx + 1.0
            V_voxels = voxels * Ry * Rx
        elif rank == 3:
            hull = sp.spatial.ConvexHull(loc).volume
            
            A_zy = sp.spatial.ConvexHull(loc[:,[0,1]]).volume
            A_zx = sp.spatial.ConvexHull(loc[:,[0,2]]).volume
            A_yx = sp.spatial.ConvexHull(loc[:,[0,1]]).volume

            V_hull = hull + (A_zy + A_zx + A_yx) + (dz + dy + dx) + 1.0
            V_voxels = voxels * Rz * Ry * Rx

        if V_voxels / V_hull < min_convexity:
            remove.append(c)
            continue
    return remove

