import h5py

import skimage as ski
import tifffile as tf
import itertools as it
import mathplotlib as mpl
import multiprocessing as mp
import mathplotlib.pyplot as plt

from tqdm import tqdm
from pathlib import Path
from functools import partial

from .io import load_memmap, copy_to_memmap 
from .utils import read_file, read_dims, format_log
from .params import Params, params
from .constants import RASTERIZED_HEATMAP_FILE, POTENTIAL_MASKS_FILE, SELECTED_MASK_FILE, REF_IMG_FILE

####################################################################################################
#   General Functions
####################################################################################################



####################################################################################################
#   Functions for Two-Photon Microscopy Data
####################################################################################################

def scan_intensities(
    filepath: Path
    steps:    list[int]
    ) -> list, list, list, list:

    data = read_file(filepath).ravel()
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
    steps:     list[int]
    indices:   list[int]
    ) -> list:

    distributions = []
    for i in indices:
        distributions.append(i, scan_intensities(filepaths[i], steps))
    return distributions

def graph_distributions(
        distributions: list,
        params: Params
    ) -> None:

    plt.figure()
    for i in range(len(params.steps)):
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
        for j in range(len(params.thresholds)):
            visible = True
            for jj in range(len(means)):
                markers[jj] = means[jj] + params.thresholds[j] * stdvs[jj]
                if markers[jj] > params.steps[i]:
                    visible = False
            if visible:
                plt.scatter(
                    markers,
                    np.arange(Lt) + 0.5,
                    color='green',
                    marker='-',
                    s=0.25,
                    edgecolor='none'
                    alpha=0.25*params.thresholds[j]
                )

        plt.suptitle('Rasterized Intensity Heatmap of Pixel Intensities Across Frames')
        plt.tight_layout()
        plt.savefig(params.ouput_dir / RASTERIZED_HEATMAP_FILE, dpi=600)
    return

def find_clip_threshold(
    params: Params = params,
    ) -> float:

    files = sorted([f for f in params.input_dir if f.suffix == params.filetype])
    Lz, Ly, Lx = read_dims(files[0])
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
        copy_to_memmap(params)
    mem = load_memmap(params, readonly=False)

    for t in tqdm(range(params.shape.Lt), desc=format_log('Clipping background per frame')):
        frame = mem[t,:,:,:]
        mem[t,:,:,:] = np.clip(frame, frame.mean() + (frame.std() * threshold), None)
    del mem
    return

def ref_from_memmap(
    params: Params
    ) -> params:

    if isinstance(params.ref_img, np.ndarray) and params.skip_completed:
        return params.ref_img

    if not (params.temp_dir / params.temp_file).exists():
        copy_to_memmap(params)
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
        mask = ski.morphology.remove_small_objects(mask, max_size=params.min_size - 1)
        masks[i,:,:,:] = mask
    tf.imwrite(params.out_dir / POTENTIAL_MASKS_FILE, masks*255, **TIF4D)
    log.info('Potential masks array saved to %s. Check before selecting a mask', POTENTIAL_MASKS_FILE)

    mask_indx = safe_input('Select the mask by index (starting from 0): ', int)
    log.info('User selected %s mask index of %s as threshold', mask_indx)
    return mask_indx

def mask_background(
    mask_indx: int,
    params: Params
    ) -> Params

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
    params.ops['refImg'] = ref_img
    params.ref_img = ref_img
    return params

def preprocess_2p_data(
    parmas: Params
    ) -> Params:

    if params.preprocessed and params.skip_completed:
        return params

    files = sorted([f for f in params.input_dir if f.suffix == params.filetype])

    pfxn = partial(batch_scan, files=files, steps=params.steps)
    batches = it.batched(range(len(files)), params.b_size)

    distributions = []
    jobs = params.client.map(pfxn, batches)
    for result in tqdm(as_completed(jobs), total=len(batches), desc=format_log('Scanning images')):
        distributions.extend(result)
    graph_distributions(distributions, params)

    clip_threshold = find_clip_threshold(params)
    clip_background(clip_threshold, params)

    params = average_img_from_memmap(params)
    mask_indx = find_mask_index(params)
    params = mask_background(mask_indx, params)

    params.preprocessed = True    
    return params

####################################################################################################
#   Functions for One-Photon Microscopy Data
####################################################################################################

def create_psf(
    params: Params
    ) -> np.ndarray:


    return


