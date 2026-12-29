"""
Copyright © 2026 AndrejLozevski
"""

import logging

import numpy as np
import skimage as ski
import tifffile as tf
import psfmodels as pm
import matplotlib as mpl
import multiprocessing as mp
import matplotlib.pyplot as plt

from tqdm import tqdm
from pathlib import Path
from functools import partial
from dask.distributed import as_completed

from .io import read_file, read_dims, load_memmap, copy_to_memmap, delete_memmap, save_params, load_mean
from .utils import format_log, create_batches, prep_dir
from .params import Params, DeconvolveParams
from .constants import RASTERIZED_HEATMAP_FILE, POTENTIAL_MASKS_FILE, SELECTED_MASK_FILE, REF_IMG_FILE, MICROSCOPES

log = logging.getLogger(__name__)


####################################################################################################
#   General Functions
####################################################################################################

def preprocess_data(
    params: Params
    ) -> Params:

    params.dask.init_client()
    if params.preprocessed and params.skip_completed:
        log.info('Skipping preprocessing')
        return params

    params.mean_img = load_mean(params)

    if params.microscope == MICROSCOPES.TWO_PHOTON:
        params = preprocess_2p_data(params)
    elif params.microscope == MICROSCOPES.ONE_PHOTON:
        params = preprocess_1p_data(params)
    else:
        log.error("Microscopy type '%s' not recognized", params.microscope)
        raise ValueError
    params.preprocessed = True
    save_params(params)
    return params

####################################################################################################
#   Functions for Two-Photon Microscopy Data
####################################################################################################

def scan_intensities(
    filepath: Path,
    steps:    list[int],
    data_key: str
    ) -> tuple[list, list, list, list]:

    data = read_file(filepath, data_key).ravel()
    means, stdvs, hists, edges = [], [], [], []

    for n in range(len(steps)):
        bins = np.linspace(0, steps[n], 100)

        means.append(np.mean(data))
        stdvs.append(np.std(data))
        hists.append(np.histogram(data, range=(0, steps[n]), bins=bins)[0])
        edges.append((bins[0], bins[1]))
    return means, stdvs, hists, edges

def batch_scan(
    filepaths: list[Path],
    steps:     list[int],
    indices:   list[int],
    data_key:  str
    ) -> list:

    distributions = []
    for i in indices:
        distributions.append(i, scan_intensities(filepaths[i], steps, data_key))
    return distributions

def graph_distributions(
        distributions: list,
        params: Params
    ) -> None:

    thresholding_params = params.preprocessing.thresholding_params

    plt.figure()
    for i in range(len(thresholding_params.steps)):
        means = [d[0][i] for d in distributions]
        stdvs = [d[1][i] for d in distributions]
        hists = [d[2][i] for d in distributions]
        edges = distributions[0][3][i]

        plt.subplot(3, 2, i+1)
        plt.imshow(
            hists,
            aspect='auto',
            cmap='inferno',
            origin='upper',
            interpolator='nearest',
            extent=[edges[0], edges[1], 0, Lt],
            norm=mpl.colors.LogNorm(vmin=1, vmax=hists.max())
        )
        plt.colorbar(label='Log(Count)', cmap='inferno')

        markers = [0]*len(means)
        for j in range(len(thresholding_params.thresholds)):
            visible = True
            for jj in range(len(means)):
                markers[jj] = means[jj] + thresholding_params.thresholds[j] * stdvs[jj]
                if markers[jj] > thresholding_params.steps[i]:
                    visible = False
            if visible:
                plt.scatter(
                    markers,
                    np.arange(Lt) + 0.5,
                    color='green',
                    marker='-',
                    s=0.25,
                    edgecolor='none',
                    alpha=0.25*thresholding_params.thresholds[j]
                )

        plt.suptitle('Rasterized Intensity Heatmap of Pixel Intensities Across Frames')
        plt.tight_layout()
        plt.savefig(params.ouput_dir / RASTERIZED_HEATMAP_FILE, dpi=600)
    return

def find_clip_threshold(
    params: Params
    ) -> float:

    files = sorted([f for f in params.reg_dir if f.suffix == params.filetype])
    Lz, Ly, Lx = read_dims(files[0], params.reg_key)
    Lt = len(files)
    
    log.info('Building intensity distributions across %s frames', Lt)
    q, r = divmod(Lt, params.b_size)
    Lb = q + 1 if r > 0 else q
    batches = [range(b*params.b_size, min((b+1)*params.b_size, Lt)) for b in range(Lb)]
    pfxn = partial(batch_scan,
        filepaths=files,
        steps=params.steps
    )

    distributions = []
    cntx = mp.get_context('spawn')
    with cntx.Pool(processes=params.n_workers) as pool:
        for batch in tqdm(
            pool.imap_unordered(pfxn, [batches[b] for b in range(Lb)]),
            desc=format_log('Scanning frames'),
            total=Lb
        ):
            distributions.extend(batch)
    distributions = [d[1] for d in sorted(distributions, key=lambda d: d[0])]

    log.info('Building intensity distribution graph', Lt)
    graph_distributions(distributions, params)
    log.info('Rasterized intensity heatmap saved to %s. Check before selecting multiplier', params.out_dir / RASTERIZED_HEATMAP_FILE)

    threshold = safe_input('Select a number of standard deviations to remove: ', float)
    log.info('User selected %.3f standard deviations as threshold', threshold)
    return threshold

def clip_background(
    threshold: float,
    params: Params
    ) -> None:

    if not (params.temp_dir / params.temp_file).exists():
        copy_to_memmap(params, data_key=params.reg_key)
    mem = load_memmap(params, readonly=False)

    for t in tqdm(range(params.shape.Lt), desc=format_log('Clipping background per frame')):
        frame = mem[t,:,:,:]
        mem[t,:,:,:] = np.clip(frame, frame.mean() + (frame.std() * threshold), None)
    del mem
    return

def ref_from_memmap(
    params: Params
    ) -> Params:

    if isinstance(params.ref_img, np.ndarray) and params.skip_completed:
        return params.ref_img

    if not (params.temp_dir / params.temp_file).exists():
        copy_to_memmap(params, data_key=params.reg_key)
    mem = load_memmap(params, readonly=False)

    log.info('Creating reference images')
    ref_img = np.mean(mem[:], axis=0).astype(np.float32)

    params.ops['meanImg'] = ref_img
    params.ops['refImg'] = ref_img
    params.ref_img = ref_img
    return params

def find_mask_index(
    params: Params
    ) -> float:

    if isinstance(params.ref_img, np.ndarray) and params.skip_completed:
        ref_img = params.ref_img
    else:
        params = refs_from_memmap(params)
        ref_img = params.ref_img

    log.info('Building array of potential masks')
    Lt, Lz, Ly, Lx = params.shape.unpack()
    masks = np.empty((100, Lz, Ly, Lx), np.uint8)

    step = ref_img.std()
    for i in range(100):
        threshold = ref_img.min() + (i * 0.1 * step)
        mask = (ref_img >= threshold)
        mask = ski.morphology.remove_small_objects(mask, max_size=params.anatomy.min_size - 1)
        masks[i,:,:,:] = mask
    tf.imwrite(params.out_dir / POTENTIAL_MASKS_FILE, masks*255, **TIF4D)
    log.info('Potential masks array saved to %s. Check before selecting a mask', POTENTIAL_MASKS_FILE)

    mask_indx = safe_input('Select the mask by index (starting from 0): ', int)
    log.info('User selected %s mask index of %s as threshold', mask_indx)
    return mask_indx

def mask_background(
    mask_indx: int,
    params: Params
    ) -> Params:

    if isinstance(params.ref_img, np.ndarray) and params.skip_completed:
        ref_img = params.ref_img
    else:
        ref_img = average_img_from_memmap(params)

    threshold = ref_img.min() + (mask_indx * 0.1 * ref_img.std())
    mask = (ref_img >= threshold)
    tf.imwrite(params.out_dir / SELECTED_MASK_FILE, mask.astype(np.uint8)*255, **TIF3D)

    ref_img[~mask] = np.min(ref_img[mask])
    tf.imwrite(params.out_dir / REF_IMG_FILE, ref_img, **TIF3D)

    params.ops['meanImg'] = ref_img
    params.ops['refImg']  = ref_img
    params.ref_img        = ref_img
    params.mask_img       = mask
    return params

def preprocess_2p_data(
    parmas: Params
    ) -> Params:

    thresholding_params = params.preprocessing.thresholding_params

    files   = sorted([f for f in params.reg_dir if f.suffix == params.filetype])
    pfxn    = partial(batch_scan, files=files, steps=thresholding_params.steps, data_key=params.reg_key)
    batches = create_batches(range(len(files)), params.b_size)

    distributions = []
    jobs = params.dask.client.map(pfxn, batches)
    for job in tqdm(as_completed(jobs), total=len(batches), desc=format_log('Scanning images')):
        distributions.extend(job.result())
    graph_distributions(distributions, params)

    clip_threshold = find_clip_threshold(params)
    clip_background(clip_threshold, params)

    params = average_img_from_memmap(params)
    index  = find_mask_index(params)
    params = mask_background(index, params)

    delete_memmap(params)
    params.preprocessed = True    
    return params

####################################################################################################
#   Functions for One-Photon Microscopy Data
####################################################################################################

def create_psf(
    params: DeconvolveParams,
    dxy:    float
    ) -> np.ndarray:

    if params.psf is None:
        psf_source = 'default Gibson-Lanni model'
        ops = {
            'z':         1,
            'dxy':       dxy,
            'nx':        params.size,
            'wvl':       params.wavelength,
            'NA':        params.numerical_aperture,
            'model':     'scalar',
            'normalize': True,
        }
        ops.update(params.psf_ops)

        psf = pm.make_psf(**ops)
    elif isinstance(params.psf, np.ndarray):
        psf_source = 'custom'
        psf = params.psf.astype(np.float32)

    return psf, psf_source

def deconvolve(
    img:   np.ndarray,
    psf:   np.ndarray,
    niter: int
    ) -> np.ndarray:

    if img.ndim == 2:
        img = np.expand_dims(img, axis=0)
    elif not img.ndim == 3:
        log.error('Cannot deconvolve img with %s dimensions', img.ndim)
        raise ValueError
    Lz, Ly, Lx = img.shape

    log.info('Deconvolving img')
    new_img = np.empty((Lz,Ly,Lx), np.float32)
    vmin, vmax = img.min(), img.max()

    normalized = (img - vmin) / (vmax - vmin)
    deconvolved = ski.restoration.richardson_lucy(normalized, psf, num_iter=niter, clip=False)
    new_img = deconvolved * (vmax - vmin) + vmin
    return new_img

def low_pass_filter(
    img:   np.ndarray,
    coef:  float,
    sigma: float,
    ) -> np.ndarray:

    if img.ndim == 2:
        img = np.expand_dims(img, axis=0)
    elif not img.ndim == 3:
        log.error('Cannot apply low pass filter on img with %s dimensions', img.ndim)
        raise ValueError
    Lz, Ly, Lx = img.shape
    
    log.info('Applying low pass filter to img')
    high_freq = np.empty((Lz,Ly,Lx), np.float32)
    for z in range(Lz):
        plane = img[z,:,:]
        
        blurred = ski.filters.gaussian(plane, sigma=sigma, mode='reflect', preserve_range=True)
        high_freq[z,:,:] = plane - blurred
    
    high_freq  = np.median(high_freq, axis=0)
    high_freq -= np.median(high_freq)

    new_img = img - coef * high_freq[None,:,:]
    return new_img

def contrast(
    img:         np.ndarray,
    size:        int,
    limit:       float,
    nbins:       int,
    percentiles: tuple[float,float]
    ) -> np.ndarray:

    if img.ndim == 2:
        img = np.expand_dims(img, axis=0)
    elif not img.ndim == 3:
        log.error('Cannot contrast img with %s dimensions', img.ndim)
        raise ValueError
    Lz, Ly, Lx = img.shape
    
    log.info('Applying contrast to filter to img')
    new_img = np.empty((Lz,Ly,Lx), np.float32)
    for z in range(Lz):
        plane = img[z,:,:]
        vmin, vmax = np.percentile(plane, percentiles)

        if vmin >= vmax:
            new_img[z,:,:] = 0.0
            continue

        normalized = np.clip((plane - vmin) / (vmax - vmin), 0.0, 1.0)
        contrasted = ski.exposure.equalize_adapthist(
            normalized,
            kernel_size=(size, size),
            clip_limit=limit,
            nbins=nbins
        ).astype(np.float32)

        new_img[z,:,:] = contrasted * (vmax - vmin) + vmin
    return new_img

def preprocess_1p_data(
    params: Params
    ) -> Params:

    low_pass_params   = params.preprocessing.low_pass
    deconvolve_params = params.preprocessing.deconvolve
    contrast_params   = params.preprocessing.contrast

    dxy                      = float(sum([params.resolution.Ry, params.resolution.Rx]) / 2)
    psf, source              = create_psf(deconvolve_params, dxy)
    deconvolve_params.psf    = psf
    deconvolve_params.source = source

    ref_img = params.mean_img.copy()
    ref_img = low_pass_filter(ref_img, low_pass_params.coef, low_pass_params.sigma) 
    ref_img = deconvolve(ref_img, psf, deconvolve_params.niter)
    ref_img = contrast(ref_img, contrast_params.size, contrast_params.limit, contrast_params.nbins, contrast_params.percentiles)

    params.ref_img = ref_img
    params.preprocessed = True    
    return params

