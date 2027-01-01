# AnAct-Cell

**An integrated framework fusing anatomy and activity for neural signal extraction across imaging modalities.**

AnAct-Cell provides a configurable Python pipeline for neural imaging analysis. The example below configures ANTs registration, Cellpose-based anatomical segmentation, activity-mask parameters, and Dask worker settings.

## Installation Instructions
```bash
git clone https://github.com/EnYang-Lab/AnAct-Cell.git
cd AnAct-Cell
python -m pip install .
```

### Verify Installation
```bash
python -c 'import anact_cell; print("success")'
```

## Example Script
```python
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'

from pathlib import Path

if __name__ == '__main__':
    import logging
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    log = logging.getLogger(__name__)

    import anact_cell as anact
    params = anact.params.get_default_params()

    params.input_dir  = Path('/path/to/input/directory')
    params.output_dir = Path('/path/to/output/directory')

    params.data_key  = 'data'

    params.dask.address = '<address>:<port>'
    params.dask.n_cores_per_worker = 1
    params.dask.n_workers = 16
    params.dask.memory_limit = '8GB'

    params.shape.set(200, 41, 1024, 2048)
    params.resolution.set(1.14, 5.0, 0.406, 0.406)
    params.microscope = 'one-photon'

    params.registration.registration_type = 'ants'

    params.anatomy.diameter   = 15
    params.anatomy.method     = 'cellpose'
    params.anatomy.blur_sigma = 2.0
    params.anatomy.min_size   = 50

    params.activity['thr_mask']  = 0.5
    params.activity['type_mask'] = 'mean'
    params.activity['ds']        = 1

    params = anact.anact.run_pipeline(params)
```

See `anact/params.py` for a list of available parameters.

## Citation
If you use AnAct-Cell in your research, cite the accompanying preprint:  
Lozevski AY, Zhang J, Nguyen M, Chu Z, Miller A, Yao S, Moonjeli TP, Mehra M, Hige T, Kato HK, Rubinov M, Yang E. AnAct-Cell: an integrated framework fusing anatomy and activity for neural signal extraction across imaging modalities [preprint]. bioRxiv. 2026. doi:10.64898/2026.12.24.774063.

## License
Software is distributed under a GNU General Public License v3.0, see LICENSE
