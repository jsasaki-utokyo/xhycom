#!/bin/bash
#PJM -L rscgrp=a-batch
#PJM -L vnode=1
#PJM -L vnode-core=4
#PJM -L elapse=01:00:00
#PJM -N xhycom_env
#PJM -j
#PJM -X
# Create (or update) the conda env `xhycom` from environment.yml, install the package in editable mode, run tests.
set -uo pipefail
cd "${HOME}/Github/xhycom"
set +u; source "${HOME}/mambaforge/etc/profile.d/conda.sh"; set -u
if conda env list | awk '{print $1}' | grep -qx xhycom; then
  "${HOME}/mambaforge/bin/mamba" env update -n xhycom -f environment.yml || exit 1
else
  "${HOME}/mambaforge/bin/mamba" env create -f environment.yml || exit 1
fi
set +u; conda activate xhycom; set -u
pip install -e . --no-deps --no-build-isolation || exit 1
python -c "import xarray, netCDF4, pandas; print('xarray', xarray.__version__, 'netCDF4', netCDF4.__version__, 'pandas', pandas.__version__)"
python -m pytest tests
