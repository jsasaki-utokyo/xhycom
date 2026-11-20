#!/bin/bash
#PJM -L rscgrp=a-batch
#PJM -L vnode=1
#PJM -L vnode-core=1
#PJM -L elapse=24:00:00
#PJM -N xhycom_dl
#PJM -j
#PJM -X
# One HYCOM download stream over a UTC day range (resumable: rerun the same command to continue).
# Variables (pjsub -x, prefixed to avoid PJM's own names):
#   XH_START, XH_END   first/last UTC day (inclusive), required
#   XH_SOURCE          force one source (default: the dataset map in xhycom/datasets.py)
#   XH_ROOT            archive root (default $DATA_DIR/HYCOM)
#   XH_REGION, XH_LON, XH_LAT  region name and box (default: extended Sagami mesh region + margin)
set -uo pipefail
: "${XH_START:?XH_START required}" "${XH_END:?XH_END required}"
if [[ -z "${XH_ROOT:-}" ]]; then
  : "${DATA_DIR:?DATA_DIR is not set (submit with #PJM -X from a login shell)}"
  XH_ROOT="${DATA_DIR}/HYCOM"
fi
XH_REGION="${XH_REGION:-lat33.0-36.5_lon137.5-141.8}"
XH_LON="${XH_LON:-137.5 141.8}"
XH_LAT="${XH_LAT:-33.0 36.5}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HDF5_USE_FILE_LOCKING=FALSE
export NCRCENV_RC="${HOME}/Github/xhycom/jobs/ncrc"   # request time-outs (see jobs/ncrc)
PY="${HOME}/mambaforge/envs/xhycom/bin/python"
echo "host $(hostname) job ${PJM_JOBID:-none} root ${XH_ROOT} region ${XH_REGION} ${XH_START}..${XH_END} source ${XH_SOURCE:-map}"
args=(--root "${XH_ROOT}" --region "${XH_REGION}" --lon ${XH_LON} --lat ${XH_LAT} --start "${XH_START}" --end "${XH_END}")
[[ -n "${XH_SOURCE:-}" ]] && args+=(--source "${XH_SOURCE}")
"${PY}" -m xhycom.download "${args[@]}"
